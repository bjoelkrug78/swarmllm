// Mixture of experts: the MLP of a block replaced by E parallel MLPs ("experts") of which each token uses the best `topk` (docs/DESIGN.md, "Mixture of experts"). This file is the MATH, on its own:
// the router, the experts' sum and the exact UPCYCLING of a dense block into experts - not yet wired into Model, the shards or the nodes.
//   router:  logits = xn2 . router  [d, E];  the topk largest (ties: the lower index), softmax over THOSE logits (Mixtral): gates that sum to 1.
//   output:  sum over the chosen experts of gate_e * mlp_e(xn2)  (an expert is the block's ordinary MLP: GELU for arch 0, SwiGLU for arch 1).
// UPCYCLING: every expert starts as a copy of the dense MLP. Whatever the router says, the gates sum to 1 and the experts are equal, so the block returns what the dense block returned (to rounding: the sum
// of the gates is 1 only to float precision). The router starts small and random, so tokens spread over the experts; `noise` (relative, per element) makes the copies differ so that they can specialise. The moments
// of the copies are copied, the router's are zero. Tensors: lN.router [d, E]; lN.eJ.w1 / w3 / w2 (as lN.w1 / w3 / w2 of a dense block).
#pragma once
#include <cmath>
#include <cstdint>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>
#include "activation.hpp"
#include "model.hpp"
#include "widen.hpp"

namespace swarm {
namespace moe {

// The topk best experts of one token and their gates (softmax over the chosen logits). Deterministic: on equal logits the lower index wins.
inline void route(const float* logits, int E, int k, int* idx, float* gate) {
  std::vector<bool> used((size_t)E, false);
  for (int j = 0; j < k; j++) { int b = -1; for (int e = 0; e < E; e++) if (!used[e] && (b < 0 || logits[e] > logits[b])) b = e; used[b] = true; idx[j] = b; }
  float mx = logits[idx[0]]; for (int j = 1; j < k; j++) mx = std::max(mx, logits[idx[j]]);
  float sum = 0; for (int j = 0; j < k; j++) { gate[j] = fm::exp(logits[idx[j]] - mx); sum += gate[j]; }
  for (int j = 0; j < k; j++) gate[j] /= sum;
}
// One ordinary MLP on one row: out[d] = w2 . act(x . w1 [, * x . w3]).
inline void mlp_row(const Config& c, const float* x, const float* w1, const float* w3, const float* w2, float* out) {
  const int d = c.d, ff = c.ff; std::vector<float> a((size_t)ff);
  for (int j = 0; j < ff; j++) {
    float h1 = 0; for (int i = 0; i < d; i++) h1 = fm::fma(x[i], w1[(size_t)i * ff + j], h1);
    if (c.llama()) { float h3 = 0; for (int i = 0; i < d; i++) h3 = fm::fma(x[i], w3[(size_t)i * ff + j], h3); a[j] = silu1(h1) * h3; } else a[j] = act::gelu1(h1);
  }
  for (int i = 0; i < d; i++) { float s = 0; for (int j = 0; j < ff; j++) s = fm::fma(a[j], w2[(size_t)j * d + i], s); out[i] = s; }
}
struct Expert { const float *w1, *w3, *w2; };
// The block's MLP as a mixture, for one row: `experts[e]` are the weights of expert e.
inline void mlp_row(const Config& c, int E, int k, const float* x, const float* router, const std::vector<Expert>& experts, float* out, int* chosen = nullptr) {
  std::vector<float> lg((size_t)E); for (int e = 0; e < E; e++) { float s = 0; for (int i = 0; i < c.d; i++) s = fm::fma(x[i], router[(size_t)i * E + e], s); lg[e] = s; }
  std::vector<int> idx((size_t)k); std::vector<float> g((size_t)k); route(lg.data(), E, k, idx.data(), g.data());
  std::vector<float> y((size_t)c.d); for (int i = 0; i < c.d; i++) out[i] = 0.f;
  for (int j = 0; j < k; j++) { const Expert& ex = experts[idx[j]]; mlp_row(c, x, ex.w1, ex.w3, ex.w2, y.data()); for (int i = 0; i < c.d; i++) out[i] = fm::fma(g[j], y[i], out[i]); if (chosen) chosen[j] = idx[j]; }
}

// The tensors of the upcycled blocks: for block l, `old` holds lN.w1 [w3] w2 (dense); the result holds lN.router and lN.eJ.w1 [w3] w2 for J < E. weights = false: Adam's moments (copies, router zero).
inline TensorMap upcycle_block(const Config& c, int l, int E, const TensorMap& old, bool weights, float noise = 0.01f, float router_std = 0.02f, uint64_t seed = 1) {
  if (E < 2) throw std::runtime_error("a mixture needs at least 2 experts");
  TensorMap out; uint64_t rng = seed * 0x9e3779b97f4a7c15ull + (uint64_t)l * 1000003ull + 11;
  auto u = [&] { return (float)(detail::widen_mix(rng) >> 40) / 8388608.f - 1.f; };   // uniform in [-1, 1)
  for (int e = 0; e < E; e++) for (const char* part : {"w1", "w3", "w2"}) {
    if (!c.llama() && std::string(part) == "w3") continue;
    std::vector<float> v = old.at(lname(l, part)); if (weights && noise > 0) for (auto& x : v) x *= 1.f + noise * u();
    out[lname(l, ("e" + std::to_string(e) + "." + part).c_str())] = std::move(v);
  }
  std::vector<float> r((size_t)c.d * E, 0.f);
  if (weights) for (auto& x : r) { float s = 0; for (int i = 0; i < 12; i++) s += u(); x = router_std * s / 2.f; }   // about N(0, router_std^2) (sum of 12 uniforms: variance 4)
  out[lname(l, "router")] = std::move(r);
  return out;
}

}  // namespace moe
}  // namespace swarm
