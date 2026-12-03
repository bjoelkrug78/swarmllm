// A (simulated) cluster: the model's tensors are split over node directories, each with
// its own weight file, exactly as they would sit on separate machines' disks.
//   <root>/cluster.txt          manifest (config + node count)
//   <root>/node<i>/weights.bin  that node's tensors (pipeline split: contiguous layers;
//                               node 0 also holds embeddings, last node the head)
// Everything that touches weights goes through resolve(name) -> pointer, so swapping a
// directory for a remote process later does not change the model code.
#pragma once
#include "os.hpp"
#include <sys/stat.h>
#include <filesystem>
#include <fstream>
#include <memory>
#include "json.hpp"
#include "model.hpp"

namespace swarm {
#ifdef _WIN32
inline long disk_allocated(const struct stat& st) { return (long)st.st_size; }   // (no st_blocks on Windows)
#else
inline long disk_allocated(const struct stat& st) { return (long)st.st_blocks * 512; }
#endif

class Cluster {
 public:
  struct Node {
    int id; std::string dir; WeightStore ws; std::vector<std::string> names;
    size_t params = 0; size_t quota = 0; int lo = -1, hi = -1; bool embed = false, head = false;
  };
  Config cfg; std::string root; std::vector<std::unique_ptr<Node>> nodes;

  static int owner(const Config& c, int n_nodes, const std::string& name) {
    if (name[0] == 'l' && isdigit((unsigned char)name[1])) return std::min(n_nodes - 1, atoi(name.c_str() + 1) * n_nodes / c.layers);
    return (name == "tok_emb" || name == "pos_emb") ? 0 : n_nodes - 1;
  }

  // quotas[i] = max bytes node i may use for model data (0/absent = unlimited). A cap, not a
  // preallocation: files are sparse, so the rest of the disk stays free for other uses.
  static void create(const std::string& root, const Config& c, int n_nodes, const std::vector<size_t>& quotas = {}) {
    namespace fs = std::filesystem;
    fs::create_directories(root);
    std::vector<std::vector<TensorSpec>> per(n_nodes);
    for (auto& s : model_specs(c)) per[owner(c, n_nodes, s.name)].push_back(s);
    for (int i = 0; i < n_nodes; i++) {
      fs::create_directories(root + "/node" + std::to_string(i));
      std::string wf = root + "/node" + std::to_string(i) + "/weights.bin";
      WeightStore::create(wf, per[i]);
      size_t q = i < (int)quotas.size() ? quotas[i] : 0, need = fs::file_size(wf);
      if (q && need > q) throw std::runtime_error("node" + std::to_string(i) + " needs " + std::to_string(need) + " bytes but quota is " + std::to_string(q));
      std::ofstream(root + "/node" + std::to_string(i) + "/node.txt") << "quota_bytes " << q << "\n";
    }
    std::ofstream f(root + "/cluster.txt");
    f << "config " << c.vocab << ' ' << c.d << ' ' << c.layers << ' ' << c.heads << ' ' << c.ctx << ' ' << c.ff << "\nnodes " << n_nodes << "\n";
  }

  // ram = true: read each node's weights into private memory instead of mapping the file. A mapped file is written back by the OS
  // again and again while training updates it (the whole model every few seconds): that wears SSDs for nothing. A RAM-resident
  // cluster writes only when save() is called.
  bool ram_resident = false;
  void open(const std::string& r, bool ram = false) {
    ram_resident = ram; root = r; std::ifstream f(root + "/cluster.txt"); std::string k; int n = 0;
    while (f >> k) {
      if (k == "config") f >> cfg.vocab >> cfg.d >> cfg.layers >> cfg.heads >> cfg.ctx >> cfg.ff;
      else if (k == "nodes") f >> n;
    }
    if (n <= 0) throw std::runtime_error("bad cluster manifest in " + root);
    for (auto& s : model_specs(cfg)) owner_of_[s.name] = owner(cfg, n, s.name);
    for (int i = 0; i < n; i++) {
      auto nd = std::make_unique<Node>(); nd->id = i; nd->dir = root + "/node" + std::to_string(i);
      if (ram) nd->ws.load(nd->dir + "/weights.bin"); else nd->ws.open(nd->dir + "/weights.bin");
      std::ifstream nf(nd->dir + "/node.txt"); std::string key; size_t qv = 0;
      while (nf >> key >> qv) if (key == "quota_bytes") nd->quota = qv;
      nodes.push_back(std::move(nd));
    }
    for (auto& s : model_specs(cfg)) {
      auto& nd = *nodes[owner_of_[s.name]]; nd.names.push_back(s.name); nd.params += spec_numel(s);
      if (s.name == "tok_emb") nd.embed = true;
      if (s.name == "lm_head") nd.head = true;
      if (s.name[0] == 'l' && isdigit((unsigned char)s.name[1])) {
        int l = atoi(s.name.c_str() + 1); if (nd.lo < 0 || l < nd.lo) nd.lo = l; nd.hi = std::max(nd.hi, l);
      }
    }
  }
  // Make the files hold the current weights: atomic (temp file, fsync, rename) when RAM-resident, an msync request when mapped.
  void save() {
    for (auto& n : nodes) {
      if (!ram_resident) { n->ws.flush(); continue; }
      const std::string path = n->dir + "/weights.bin", tmp = path + ".tmp";
      int fd = ::open(tmp.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644); if (fd < 0) throw std::runtime_error("cannot write " + tmp);
      const char* p = (const char*)n->ws.image(); size_t left = n->ws.image_size();
      while (left) { ssize_t w = ::write(fd, p, left); if (w <= 0) { ::close(fd); ::unlink(tmp.c_str()); throw std::runtime_error("write failed for " + tmp + " (disk full?)"); } p += w; left -= (size_t)w; }
      if (os::sync_fd(fd) != 0) { ::close(fd); ::unlink(tmp.c_str()); throw std::runtime_error("fsync failed for " + tmp); }
      ::close(fd); std::filesystem::rename(tmp, path);
    }
  }
  float* resolve(const std::string& name) { return nodes[owner_of_.at(name)]->ws.data(name); }
  Model::Resolver resolver() { return [this](const std::string& n) { return resolve(n); }; }

  Json status() {
    Json m = Json::object();
    size_t total = count_params(cfg);
    m.set("params", total).set("bytes_fp32", total * 4).set("layers", cfg.layers).set("d_model", cfg.d)
        .set("heads", cfg.heads).set("context", cfg.ctx).set("vocab", cfg.vocab);
    Json arr = Json::array();
    for (auto& n : nodes) {
      struct stat st{}; stat((n->dir + "/weights.bin").c_str(), &st);
      std::error_code fec; const auto fsp = std::filesystem::space(n->dir, fec); const long fs_free = fec ? 0 : (long)fsp.available;
      Json j = Json::object();
      j.set("id", n->id).set("dir", n->dir).set("state", "online (local simulation)")
          .set("layer_lo", n->lo).set("layer_hi", n->hi).set("holds_embeddings", n->embed).set("holds_head", n->head)
          .set("tensors", n->names.size()).set("params", n->params)
          .set("file_bytes", (long)st.st_size).set("disk_bytes_allocated", disk_allocated(st))
          .set("quota_bytes", n->quota).set("quota_unlimited", n->quota == 0)
          .set("quota_free_bytes", n->quota ? (long)n->quota - (long)st.st_size : -1L)
          .set("filesystem_free_bytes", fs_free);
      arr.push(j);
    }
    Json r = Json::object();
    r.set("node_count", nodes.size()).set("model", m).set("nodes", arr);
    return r;
  }
 private:
  std::map<std::string, int> owner_of_;
};

}  // namespace swarm
