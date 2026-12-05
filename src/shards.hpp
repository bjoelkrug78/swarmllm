// A shard is the unit of storage/replication/placement: one transformer layer ("l<i>"),
// the embeddings ("emb"), or the output head ("head"). Each is one WeightStore file.
#pragma once
#include <cstring>
#include <string>
#include <vector>
#include "model.hpp"

namespace swarm {

inline std::string shard_of(const std::string& t) {
  if (t == "tok_emb" || t == "pos_emb") return "emb";
  if (t == "final_norm" || t == "lm_head") return "head";
  return t.substr(0, t.find('.'));
}
inline std::vector<std::string> shard_names(const Config& c) {
  std::vector<std::string> v{"emb"}; for (int l = 0; l < c.layers; l++) { v.push_back("l" + std::to_string(l)); for (int g = 0; g < c.groups(); g++) v.push_back("l" + std::to_string(l) + "g" + std::to_string(g)); } v.push_back("head"); return v;   // (a block's group shards follow it: the order of a chain)
}
inline std::vector<TensorSpec> shard_specs(const Config& c, const std::string& sh) {
  std::vector<TensorSpec> r; for (auto& s : model_specs(c)) if (shard_of(s.name) == sh) r.push_back(s); return r;
}
inline size_t shard_bytes(const Config& c, const std::string& sh) {  // matches WeightStore file layout
  auto sp = shard_specs(c, sh); size_t n = (32 + sp.size() * 104 + 4095) & ~4095ull;
  for (auto& s : sp) n += (spec_numel(s) * 4 + 4095) & ~4095ull; return n;
}

inline size_t shard_numel(const Config& c, const std::string& sh) { size_t n = 0; for (auto& s : shard_specs(c, sh)) n += spec_numel(s); return n; }

// ---- what travels between nodes for one shard: the weights file image, plus (once training has run) the optimizer state ----
// Bundle: "SWBUNDL1" u64 weights_len weights u64 opt_len opt.  A plain weights image (no bundle) means "no optimizer state".
inline std::string make_bundle(const std::string& weights, const std::string& opt) {
  std::string b = "SWBUNDL1"; uint64_t wl = weights.size(), ol = opt.size();
  b.append((const char*)&wl, 8); b += weights; b.append((const char*)&ol, 8); b += opt; return b;
}
// Returns true if `b` was a bundle (weights/opt filled); otherwise weights = b and opt is empty.
inline bool split_bundle(const std::string& b, std::string& weights, std::string& opt) {
  if (b.size() < 24 || memcmp(b.data(), "SWBUNDL1", 8) != 0) { weights = b; opt.clear(); return false; }
  uint64_t wl, ol; memcpy(&wl, b.data() + 8, 8);
  if (16 + wl + 8 > b.size()) throw std::runtime_error("corrupt bundle");
  memcpy(&ol, b.data() + 16 + wl, 8);
  if (24 + wl + ol > b.size()) throw std::runtime_error("corrupt bundle");
  weights = b.substr(16, wl); opt = b.substr(24 + wl, ol); return true;
}
// Optimizer state of one shard: "SWOPT001" u64 step u64 nfloats, then AdamW m and v for all its tensors in shard_specs order.
inline std::string make_opt(long t, const std::vector<float>& m, const std::vector<float>& v) {
  std::string o = "SWOPT001"; uint64_t tt = (uint64_t)t, n = m.size();
  o.append((const char*)&tt, 8); o.append((const char*)&n, 8);
  o.append((const char*)m.data(), m.size() * 4); o.append((const char*)v.data(), v.size() * 4); return o;
}
inline bool parse_opt(const std::string& o, size_t nfloats, long& t, std::vector<float>& m, std::vector<float>& v) {
  if (o.size() != 24 + 8 * nfloats || memcmp(o.data(), "SWOPT001", 8) != 0) return false;
  uint64_t tt, n; memcpy(&tt, o.data() + 8, 8); memcpy(&n, o.data() + 16, 8); if (n != nfloats) return false;
  t = (long)tt; m.resize(nfloats); v.resize(nfloats);
  memcpy(m.data(), o.data() + 24, nfloats * 4); memcpy(v.data(), o.data() + 24 + nfloats * 4, nfloats * 4); return true;
}

}  // namespace swarm
