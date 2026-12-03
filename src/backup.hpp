// Backups to drives you can unplug (docs/DESIGN.md, "Backups to drives you can unplug").
//
// The living model cannot go into git: it grows, and it is spread over the nodes' disks. A backup is a copy of the WHOLE model - every shard's weights and Adam state, optionally the corpus - on
// one or more VOLUMES, each a directory on a drive you can take away. When the model outgrows a drive, the backup goes on on the next one: every volume is self-describing, and the last one
// carries the manifest of the whole, so a restore knows which volumes it needs and which is missing. Layout of one volume (`DRIVE/swarmllm-backup/`, the name is yours to choose):
//     volume.txt        what this volume is (backup id, number, the swarm, the model's shape, version and optimizer step) and every file in it with its size and hash
//     shards/NAME.bin   a shard's weights, exactly the node's file;  shards/NAME.opt  its Adam state (SWOPT001: step, moments)
//     data/dNNNNNN      a chunk of the corpus, in the order of the manifest
//   and on the LAST volume, in volume.txt:  `last 1`, `volumes N` and `m VOLUME KIND NAME SIZE HASH` for every file of the backup.
// Nothing here talks to a swarm: this is the archive format (the writer rolls over to the next volume, the reader checks hashes and completeness).
#pragma once
#include "os.hpp"
#include <fcntl.h>
#include <sys/statvfs.h>
#include <unistd.h>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <functional>
#include <map>
#include <sstream>
#include <string>
#include <vector>
#include "data.hpp"

namespace swarm::backup {
namespace fs = std::filesystem;

struct Item { std::string kind, name; size_t size = 0; std::string hash; int volume = 0; };   // kind: "shard" (a file under shards/), "data" (a chunk of the corpus, under data/) or "meta" (the corpus' provenance records, meta/sources.json)
struct Header { std::string id, swarm_id, config; long version = 0, step = -1, created = 0; int replication = 0; bool weights_only = false, corpus = false; };
struct Volume { Header h; int number = 0; bool last = false; int volumes = 0; std::vector<Item> items, manifest; std::string dir; };   // dir: the volume's directory (DRIVE/swarmllm-backup)

inline std::string file_of(const std::string& vdir, const Item& it) { return vdir + (it.kind == "shard" ? "/shards/" : it.kind == "meta" ? "/meta/" : "/data/") + it.name; }

// Write a file and make sure it is on the drive (an external drive is unplugged soon after).
inline bool write_durable(const std::string& path, const std::string& bytes, std::string& err) {
  const int fd = ::open(path.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644); if (fd < 0) { err = "cannot create " + path + ": " + strerror(errno); return false; }
  size_t o = 0; while (o < bytes.size()) { const ssize_t n = ::write(fd, bytes.data() + o, bytes.size() - o); if (n <= 0) { err = "cannot write " + path + ": " + strerror(errno); ::close(fd); return false; } o += (size_t)n; }
  const bool synced = os::sync_fd(fd) == 0; ::close(fd);
  if (!synced) { err = "cannot flush " + path + " to the drive: " + strerror(errno); return false; }
  return true;
}
inline bool read_file(const std::string& path, std::string& out) {
  std::ifstream f(path, std::ios::binary); if (!f) return false;
  f.seekg(0, std::ios::end); const std::streamoff n = f.tellg(); f.seekg(0); out.resize((size_t)n); f.read(&out[0], n); return (bool)f;
}

inline std::string volume_text(const Volume& v) {
  std::ostringstream o; const Header& h = v.h;
  o << "swarmllm-backup 1\nid " << h.id << "\nvolume " << v.number << "\nswarm " << h.swarm_id << "\nconfig " << h.config << "\nreplication " << h.replication << "\nversion " << h.version << "\nstep " << h.step
    << "\ncreated " << h.created << "\nweights_only " << (h.weights_only ? 1 : 0) << "\ncorpus " << (h.corpus ? 1 : 0) << "\n";
  for (auto& it : v.items) o << "item " << it.kind << ' ' << it.name << ' ' << it.size << ' ' << it.hash << "\n";
  if (v.last) { o << "last 1\nvolumes " << v.volumes << "\n"; for (auto& it : v.manifest) o << "m " << it.volume << ' ' << it.kind << ' ' << it.name << ' ' << it.size << ' ' << it.hash << "\n"; }
  return o.str();
}

// Reads DRIVE/NAME/volume.txt.
inline bool read_volume(const std::string& vdir, Volume& v, std::string& err) {
  std::ifstream f(vdir + "/volume.txt"); if (!f) { err = vdir + " holds no finished backup volume (no volume.txt)"; return false; }
  std::string line; if (!std::getline(f, line) || line != "swarmllm-backup 1") { err = vdir + "/volume.txt is not a swarmllm backup (version 1)"; return false; }
  v = Volume(); v.dir = vdir;
  while (std::getline(f, line)) {
    std::istringstream ls(line); std::string k; if (!(ls >> k)) continue;
    if (k == "id") ls >> v.h.id; else if (k == "volume") ls >> v.number; else if (k == "swarm") ls >> v.h.swarm_id; else if (k == "replication") ls >> v.h.replication; else if (k == "version") ls >> v.h.version; else if (k == "step") ls >> v.h.step;
    else if (k == "created") ls >> v.h.created; else if (k == "weights_only") { int x = 0; ls >> x; v.h.weights_only = x; } else if (k == "corpus") { int x = 0; ls >> x; v.h.corpus = x; }
    else if (k == "config") { std::getline(ls, v.h.config); while (!v.h.config.empty() && v.h.config[0] == ' ') v.h.config.erase(0, 1); }
    else if (k == "item") { Item it; ls >> it.kind >> it.name >> it.size >> it.hash; it.volume = v.number; v.items.push_back(it); }
    else if (k == "last") { int x = 0; ls >> x; v.last = x; } else if (k == "volumes") ls >> v.volumes;
    else if (k == "m") { Item it; ls >> it.volume >> it.kind >> it.name >> it.size >> it.hash; v.manifest.push_back(it); }
  }
  if (v.h.id.empty() || v.number < 1) { err = vdir + "/volume.txt is damaged"; return false; }
  return true;
}

// What a set of volumes adds up to: complete when the last volume is there, every volume 1..N is there and every file of the manifest is in its volume with the right size and hash.
struct Check { bool complete = false; std::string id; int volumes = 0; size_t items = 0, bytes = 0; std::vector<std::string> problems; std::map<std::string, std::string> files; Header h; std::vector<Item> manifest; };   // files: "kind/name" -> path
inline Check check(const std::vector<std::string>& vdirs, bool hashes, const std::function<void(const std::string&)>& say = nullptr) {
  Check c; std::vector<Volume> vols;
  for (auto& d : vdirs) { Volume v; std::string e; if (!read_volume(d, v, e)) { c.problems.push_back(e); continue; }
    if (!vols.empty() && v.h.id != vols[0].h.id) { c.problems.push_back(d + " belongs to another backup (" + v.h.id + ", the others are " + vols[0].h.id + ")"); continue; }
    bool dup = false; for (auto& o : vols) if (o.number == v.number) dup = true; if (dup) { c.problems.push_back(d + ": volume " + std::to_string(v.number) + " was given twice"); continue; }
    vols.push_back(v); }
  if (vols.empty()) return c;
  c.id = vols[0].h.id; c.h = vols[0].h;
  const Volume* last = nullptr; for (auto& v : vols) if (v.last) last = &v;
  if (!last) c.problems.push_back("the last volume is not among them: this is not the whole backup (volume numbers given:" + [&] { std::string s; for (auto& v : vols) s += " " + std::to_string(v.number); return s; }() + ")");
  else {
    c.volumes = last->volumes; c.h = last->h;
    for (int n = 1; n <= last->volumes; n++) { bool have = false; for (auto& v : vols) if (v.number == n) have = true; if (!have) c.problems.push_back("volume " + std::to_string(n) + " of " + std::to_string(last->volumes) + " is missing"); }
  }
  for (auto& v : vols) {   // every file this volume says it holds
    size_t ok = 0;
    for (auto& it : v.items) {
      const std::string p = file_of(v.dir, it); std::error_code ec; const auto sz = fs::file_size(p, ec);
      if (ec) { c.problems.push_back("volume " + std::to_string(v.number) + ": " + it.kind + "/" + it.name + " is missing"); continue; }
      if (sz != it.size) { c.problems.push_back("volume " + std::to_string(v.number) + ": " + it.kind + "/" + it.name + " has " + std::to_string(sz) + " bytes, expected " + std::to_string(it.size)); continue; }
      if (hashes) { std::string b; if (!read_file(p, b) || data::content_hash(b) != it.hash) { c.problems.push_back("volume " + std::to_string(v.number) + ": " + it.kind + "/" + it.name + " is damaged (its hash does not match)"); continue; } }
      c.files[it.kind + "/" + it.name] = p; c.bytes += it.size; ok++;
    }
    if (say) say("volume " + std::to_string(v.number) + " (" + v.dir + "): " + std::to_string(ok) + " of " + std::to_string(v.items.size()) + " files" + (hashes ? " checked against their hashes" : ""));
  }
  if (last) {   // the whole backup, as the last volume lists it
    c.items = last->manifest.size(); c.manifest = last->manifest;
    for (auto& m : last->manifest) { bool found = false; for (auto& v : vols) if (v.number == m.volume) for (auto& it : v.items) if (it.kind == m.kind && it.name == m.name && it.size == m.size && it.hash == m.hash) found = true;
      if (!found && c.files.count(m.kind + "/" + m.name) == 0) c.problems.push_back(m.kind + "/" + m.name + " (volume " + std::to_string(m.volume) + ") is not there"); }
  }
  c.complete = c.problems.empty() && last;
  return c;
}

// Writes a backup volume by volume. `next_dir(n)` is asked for the directory of volume n+1 when the current one is full (it may prompt the person, or return "" for none).
class Writer {
 public:
  Writer(Header h, std::string name, std::vector<std::string> dirs, size_t max_bytes, std::function<std::string(int)> next_dir) : h_(std::move(h)), name_(std::move(name)), dirs_(std::move(dirs)), max_(max_bytes), next_(std::move(next_dir)) {}
  // Store one file (a shard's .bin / .opt, or a chunk) in the current volume, moving on to the next when it does not fit.
  bool put(const std::string& kind, const std::string& name, const std::string& bytes, std::string& err) {
    if (!open_ && !open_next(err)) return false;
    size_t need = bytes.size() + (1u << 20);   // (and room for volume.txt)
    while (!fits(need)) {
      if (cur_.items.empty()) { err = "a file of " + std::to_string(bytes.size()) + " bytes (" + kind + "/" + name + ") does not fit on one volume (" + (max_ ? "limit " + std::to_string(max_) + " bytes" : std::to_string(free_bytes()) + " bytes free on " + cur_.dir) + ")"; return false; }
      if (!close_volume(false, err) || !open_next(err)) return false;
    }
    Item it; it.kind = kind; it.name = name; it.size = bytes.size(); it.hash = data::content_hash(bytes); it.volume = cur_.number;
    if (!write_durable(file_of(cur_.dir, it), bytes, err)) return false;
    cur_.items.push_back(it); all_.push_back(it); used_ += bytes.size(); total_ += bytes.size(); return true;
  }
  void set_model(long version, long step) { h_.version = version; h_.step = step; }   // (before the first file: every volume's header says which version and optimizer step the backup holds)
  bool finish(std::string& err) { if (!open_ && !open_next(err)) return false; return close_volume(true, err); }
  const std::vector<std::string>& volume_dirs() const { return done_dirs_; }
  size_t total_bytes() const { return total_; } size_t files() const { return all_.size(); }
 private:
  Header h_; std::string name_; std::vector<std::string> dirs_; size_t max_; std::function<std::string(int)> next_; size_t di_ = 0;
  Volume cur_; bool open_ = false; size_t used_ = 0, total_ = 0; std::vector<Item> all_; std::vector<std::string> done_dirs_; int number_ = 0;
  size_t free_bytes() const { struct statvfs vf{}; if (statvfs(cur_.dir.c_str(), &vf) != 0) return 0; return (size_t)vf.f_bavail * vf.f_frsize; }
  bool fits(size_t need) const { if (max_ && used_ + need > max_ + (1u << 20)) return false; return free_bytes() >= need; }
  bool open_next(std::string& err) {
    std::string drive; if (di_ < dirs_.size()) drive = dirs_[di_++]; else if (next_) drive = next_(number_ + 1);
    if (drive.empty()) { err = "out of volumes: volume " + std::to_string(number_ + 1) + " is needed (" + std::to_string(total_) + " bytes are written so far; give another directory)"; return false; }
    std::error_code ec; if (!fs::is_directory(drive, ec)) { err = drive + " is not a directory (is the drive connected?)"; return false; }
    const std::string vd = drive + "/" + name_;
    if (fs::exists(vd + "/volume.txt", ec)) { err = vd + " already holds a finished backup volume: choose another drive or --name"; return false; }
    fs::create_directories(vd + "/shards", ec); fs::create_directories(vd + "/data", ec); fs::create_directories(vd + "/meta", ec); if (ec) { err = "cannot create " + vd + ": " + ec.message(); return false; }
    cur_ = Volume(); cur_.h = h_; cur_.number = ++number_; cur_.dir = vd; used_ = 0; open_ = true; return true;
  }
  bool close_volume(bool last, std::string& err) {
    cur_.last = last; if (last) { cur_.volumes = number_; cur_.manifest = all_; }
    const std::string text = volume_text(cur_), tmp = cur_.dir + "/volume.txt.tmp";
    if (!write_durable(tmp, text, err)) return false;
    std::error_code ec; fs::rename(tmp, cur_.dir + "/volume.txt", ec); if (ec) { err = "cannot finish " + cur_.dir + ": " + ec.message(); return false; }
    done_dirs_.push_back(cur_.dir); open_ = false; return true;
  }
};

}  // namespace swarm::backup
