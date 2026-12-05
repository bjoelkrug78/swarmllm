// Wider residual stream, Net2Net-style (docs/DESIGN.md, "Growing in every direction", step 1). The model's width d (and with it the number of heads, and of key/value heads) is multiplied by an
// integer factor k: every channel of the residual stream is DUPLICATED k times (copy j of channel i is channel j*d + i), every head likewise (copy j of head h is head j*H + h; the head size stays).
//   * embeddings (token, position), norm gains, output columns of every layer that writes into the stream (wo, w2) and the q/k/v parts of wqkv: tiled k times;
//   * the INPUT rows of every layer that reads the stream (wqkv, w1, w3, lm_head) and of wo (which reads the heads): tiled, then divided by k, so that k equal inputs times w/k add up to w * input;
//   * RMSNorm sees k times the channels with the same values: the mean of the squares does not change, so the normalised stream is the old one, duplicated;
//   * grouped-query attention: the copies of a query head use the copies of its key/value head (the group size does not change). The MLP width ff is untouched.
// In real numbers the grown model computes what the old one did. In float32 it does so up to rounding (sums are added in another order; k = 2 or 4 keep the scale factors exact). The copies would also learn
// the same thing for ever (identical gradients), so `noise` multiplies every matrix element by (1 + noise * u), u in [-1, 1) from a fixed generator: the grown model is NEARLY the old one and its copies can part.
// Adam's moments are tiled the same way without scaling or noise (an estimate, good enough to carry on).
#pragma once
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>
#include <map>
#include "model.hpp"
#include "shards.hpp"

namespace swarm {

using TensorMap = std::map<std::string, std::vector<float>>;   // tensors by name (also declared in grow.hpp: the same type)
constexpr float kWidenNoise = 0.01f;   // relative noise that lets the copies of a channel part (the grown model is then nearly, not exactly, the old one)

inline Config widened_config(const Config& c, int k) { Config n = c; n.d = c.d * k; n.heads = c.heads * k; if (c.kvh > 0) n.kvh = c.kvh * k; return n; }

namespace detail {
inline uint64_t widen_mix(uint64_t& s) { s += 0x9e3779b97f4a7c15ull; uint64_t z = s; z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull; z = (z ^ (z >> 27)) * 0x94d049bb133111ebull; return z ^ (z >> 31); }
// A matrix [R][C] of the old model -> [R*kr][C*kc]: tiled kr times down, kc times across; `scale` multiplies it (1/k on rows that read the stream).
inline std::vector<float> tile2(const std::vector<float>& o, size_t R, size_t C, int kr, int kc, float scale) {
  std::vector<float> v((size_t)R * kr * C * kc); const size_t NC = C * kc;
  for (size_t r = 0; r < R * kr; r++) for (size_t c = 0; c < NC; c++) v[r * NC + c] = o[(r % R) * C + (c % C)] * scale;
  return v;
}
}  // namespace detail

// ONE tensor of the widened model (`name` as in the new model, `ov` the old tensor). weights = false: Adam's moments (no scaling, no noise). The noise of a tensor depends on its name and the seed only,
// so a shard widened on its own gets the same values as the whole model widened at once.
inline std::vector<float> widen_tensor(const Config& oc, int k, const std::string& name, const std::vector<float>& ov, bool weights, float noise = kWidenNoise, uint64_t seed = 1) {
  if (k < 2) throw std::runtime_error("the width grows by a factor of 2 or more");
  const float inv = weights ? 1.f / (float)k : 1.f; const size_t d = oc.d, kvd = oc.kvd(); std::vector<float> v;
  std::string part = name.find('.') == std::string::npos ? name : name.substr(name.find('.') + 1); bool matrix = true;
  if (part.size() > 3 && part[0] == 'e' && isdigit((unsigned char)part[1])) part = part.substr(part.find('.') + 1);   // an expert's matrix ("e3.w1") is widened like the dense one
  if (name == "tok_emb") v = detail::tile2(ov, oc.vocab, d, 1, k, 1.f);
  else if (name == "pos_emb") v = detail::tile2(ov, oc.ctx, d, 1, k, 1.f);
  else if (part == "norm1" || part == "norm2" || name == "final_norm") { v = detail::tile2(ov, 1, d, 1, k, 1.f); matrix = false; }
  else if (name == "lm_head") v = detail::tile2(ov, d, oc.vocab, k, 1, inv);
  else if (part == "wqkv") {   // [d][d + 2 kvd] = [q | k | v], each part tiled across; rows tiled down and divided by k
    const size_t W = d + 2 * kvd, NW = (d + 2 * kvd) * k; v.assign(d * k * NW, 0.f);
    for (size_t r = 0; r < d * k; r++) { size_t o = 0, n = 0; for (size_t w : {d, kvd, kvd}) { for (size_t c = 0; c < w * k; c++) v[r * NW + n + c] = ov[(r % d) * W + o + (c % w)] * inv; o += w; n += w * k; } }
  }
  else if (part == "router") v = detail::tile2(ov, d, oc.experts, k, 1, inv);   // [d, E]: reads the stream
  else if (part == "wo") v = detail::tile2(ov, d, d, k, k, inv);
  else if (part == "w1" || part == "w3") v = detail::tile2(ov, d, oc.ff, k, 1, inv);
  else if (part == "w2") v = detail::tile2(ov, oc.ff, d, 1, k, 1.f);
  else throw std::runtime_error("widen: unknown tensor " + name);
  if (weights && matrix && noise > 0) { uint64_t rng = seed * 0x2545F4914F6CDD1Dull + 7; for (char ch : name) rng = rng * 1099511628211ull + (unsigned char)ch; for (auto& x : v) x *= 1.f + noise * ((float)(detail::widen_mix(rng) >> 40) / 8388608.f - 1.f); }   // u in [-1, 1)
  return v;
}
// All tensors of the widened model, from the old ones by name.
inline TensorMap widen_tensors(const Config& oc, int k, const TensorMap& old, bool weights, float noise = 0.f, uint64_t seed = 1) {
  const Config nc = widened_config(oc, k); TensorMap out;
  for (auto& s : model_specs(nc)) { out[s.name] = widen_tensor(oc, k, s.name, old.at(s.name), weights, noise, seed); if (out[s.name].size() != spec_numel(s)) throw std::runtime_error("widen: tensor " + s.name + " has an unexpected size"); }
  return out;
}

}  // namespace swarm
