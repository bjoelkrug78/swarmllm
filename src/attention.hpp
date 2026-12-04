// Causal self-attention BACKWARD for all heads of one layer and one sequence (the forward row kernel, attend_row, lives in model.hpp
// because the KV-cache paths share it). Two phases, both parallel over (head, row block):
//   A: per query row t   dp[u] = dO[t].V[u],  ds[u] = p[u] (dp[u] - sum_u p dp) * scale,   dQ[t] = sum_u ds[u] K[u]
//   B: per key row u     dV[u] = sum_{t>=u} p[t][u] dO[t],   dK[u] = sum_{t>=u} ds[t][u] Q[t]
// Every output element is ONE sum in a fixed order computed by ONE task, so the bits do not depend on the thread count (the same contract the GEMM keeps):
// the dot products over the head size are 16 lane sums added by a fixed tree (fmath.hpp, dot16), the sums over positions are fma chains in ascending order.
// With AVX-512 and head sizes that are a multiple of 16 the sums live in zmm registers; the portable kernels compute the same numbers on any machine.
#pragma once
#include <algorithm>
#include <cstddef>
#include "fmath.hpp"
#include "parallel.hpp"
#if defined(__AVX512F__) && !defined(SWARM_FORCE_SCALAR)
#include <immintrin.h>
#define SWARM_ATT_AVX512 1
#endif

namespace swarm {
namespace att {

// Grouped-query attention (kvh < H key/value heads, each shared by G = H / kvh query heads): a packed row is [q: d | k: kvd | v: kvd] with kvd = kvh * hd, stride rs = d + 2 kvd. kvh = 0 (or = H):
// ordinary multi-head attention, rs = 3d - the same bits as before. Phase B runs per KEY head and sums over the group's query heads in ascending order (then over positions): ONE fixed order.
struct Args {                 // see the file comment for the layouts
  const float* qkv; const float* pr; const float* dO; float* dS; float* dqkv;
  int T, H, d, hd; float sc; int kvh = 0;
  size_t pr_row(int h, int t) const { return ((size_t)h * T + t) * T; }
  int kv() const { return kvh > 0 ? kvh : H; }
  int G() const { return H / kv(); }
  size_t kvd() const { return (size_t)kv() * hd; }
  size_t rs() const { return (size_t)d + 2 * kvd(); }
};

// ---- portable kernels (any head size) ----
inline void rowA_generic(const Args& a, int h, int t) {
  const float* prt = a.pr + a.pr_row(h, t); float* ds = a.dS + a.pr_row(h, t);
  const float* dot = a.dO + (size_t)t * a.d + h * a.hd;
  const size_t rs = a.rs(), g = (size_t)(h / a.G()) * a.hd; float sdp = 0;
  for (int u = 0; u <= t; u++) {
    const float* v = a.qkv + (size_t)u * rs + a.d + a.kvd() + g;
    const float s = fm::dot16(dot, v, a.hd);
    ds[u] = s; sdp += prt[u] * s;
  }
  float* dq = a.dqkv + (size_t)t * rs + h * a.hd;
  for (int j = 0; j < a.hd; j++) dq[j] = 0.f;
  for (int u = 0; u <= t; u++) {
    ds[u] = prt[u] * (ds[u] - sdp) * a.sc;
    const float* k = a.qkv + (size_t)u * rs + a.d + g;
    for (int j = 0; j < a.hd; j++) dq[j] = fm::fma(ds[u], k[j], dq[j]);
  }
}
inline void rowB_generic(const Args& a, int g, int u) {   // g: the KEY head
  const size_t rs = a.rs(); float* dv = a.dqkv + (size_t)u * rs + a.d + a.kvd() + (size_t)g * a.hd; float* dk = a.dqkv + (size_t)u * rs + a.d + (size_t)g * a.hd;
  for (int j = 0; j < a.hd; j++) { dv[j] = 0.f; dk[j] = 0.f; }
  for (int h = g * a.G(); h < (g + 1) * a.G(); h++)
    for (int t = u; t < a.T; t++) {
      const float p = a.pr[a.pr_row(h, t) + u], s = a.dS[a.pr_row(h, t) + u];
      const float* o = a.dO + (size_t)t * a.d + h * a.hd; const float* q = a.qkv + (size_t)t * rs + h * a.hd;
      for (int j = 0; j < a.hd; j++) { dv[j] = fm::fma(p, o[j], dv[j]); dk[j] = fm::fma(s, q[j], dk[j]); }
    }
}

#ifdef SWARM_ATT_AVX512
template <int NV> inline void rowA_avx(const Args& a, int h, int t) {   // NV = head size / 16
  const float* prt = a.pr + a.pr_row(h, t); float* ds = a.dS + a.pr_row(h, t);
  const float* dot = a.dO + (size_t)t * a.d + h * a.hd;
  const size_t rs = a.rs(), g = (size_t)(h / a.G()) * a.hd;
  const float* V0 = a.qkv + a.d + a.kvd() + g; const float* K0 = a.qkv + a.d + g;
  __m512 o[NV]; for (int v = 0; v < NV; v++) o[v] = _mm512_loadu_ps(dot + 16 * v);
  float sdp = 0;
  for (int u = 0; u <= t; u++) {
    const float* vu = V0 + u * rs;
    __m512 acc = _mm512_mul_ps(o[0], _mm512_loadu_ps(vu));
    for (int v = 1; v < NV; v++) acc = _mm512_fmadd_ps(o[v], _mm512_loadu_ps(vu + 16 * v), acc);
    const float s = fm::tree16_ps(acc);
    ds[u] = s; sdp += prt[u] * s;
  }
  for (int u = 0; u <= t; u++) ds[u] = prt[u] * (ds[u] - sdp) * a.sc;
  __m512 q[NV]; for (int v = 0; v < NV; v++) q[v] = _mm512_setzero_ps();
  for (int u = 0; u <= t; u++) {
    const float* ku = K0 + u * rs; __m512 b = _mm512_set1_ps(ds[u]);
    for (int v = 0; v < NV; v++) q[v] = _mm512_fmadd_ps(b, _mm512_loadu_ps(ku + 16 * v), q[v]);
  }
  float* dq = a.dqkv + (size_t)t * rs + h * a.hd;
  for (int v = 0; v < NV; v++) _mm512_storeu_ps(dq + 16 * v, q[v]);
}
template <int NV> inline void rowB_avx(const Args& a, int g, int u) {   // g: the KEY head
  const size_t rs = a.rs();
  __m512 dv[NV], dk[NV]; for (int v = 0; v < NV; v++) { dv[v] = _mm512_setzero_ps(); dk[v] = _mm512_setzero_ps(); }
  const float* pc = a.pr + u; const float* sc_ = a.dS + u;     // column u of the probability / score-gradient matrices
  for (int h = g * a.G(); h < (g + 1) * a.G(); h++)
    for (int t = u; t < a.T; t++) {
      const size_t r = a.pr_row(h, t);
      __m512 pb = _mm512_set1_ps(pc[r]), sb = _mm512_set1_ps(sc_[r]);
      const float* ot = a.dO + (size_t)t * a.d + h * a.hd; const float* qt = a.qkv + (size_t)t * rs + h * a.hd;
      for (int v = 0; v < NV; v++) { dv[v] = _mm512_fmadd_ps(pb, _mm512_loadu_ps(ot + 16 * v), dv[v]); dk[v] = _mm512_fmadd_ps(sb, _mm512_loadu_ps(qt + 16 * v), dk[v]); }
    }
  float* dvp = a.dqkv + (size_t)u * rs + a.d + a.kvd() + (size_t)g * a.hd; float* dkp = a.dqkv + (size_t)u * rs + a.d + (size_t)g * a.hd;
  for (int v = 0; v < NV; v++) { _mm512_storeu_ps(dvp + 16 * v, dv[v]); _mm512_storeu_ps(dkp + 16 * v, dk[v]); }
}
#endif

using RowFn = void (*)(const Args&, int, int);
inline bool pick(int hd, RowFn& A, RowFn& B) {      // choose the kernels for this head size; false => portable ones
  A = rowA_generic; B = rowB_generic;
#ifdef SWARM_ATT_AVX512
  switch (hd) {
    case 16: A = rowA_avx<1>; B = rowB_avx<1>; return true;
    case 32: A = rowA_avx<2>; B = rowB_avx<2>; return true;
    case 48: A = rowA_avx<3>; B = rowB_avx<3>; return true;
    case 64: A = rowA_avx<4>; B = rowB_avx<4>; return true;
    case 96: A = rowA_avx<6>; B = rowB_avx<6>; return true;
    case 128: A = rowA_avx<8>; B = rowB_avx<8>; return true;
    default: break;
  }
#endif
  (void)hd; return false;
}

// Gradients of the attention of one layer. `force_generic` is for tests (compare the fast kernels against the portable ones).
inline void backward(const Args& a, bool force_generic = false) {
  RowFn A, B; bool fast = pick(a.hd, A, B); if (force_generic) { A = rowA_generic; B = rowB_generic; fast = false; } (void)fast;
  const int RB = 8; const long nrb = (a.T + RB - 1) / RB;
  auto run = [&](bool phaseA) {
    const long tasks = (long)(phaseA ? a.H : a.kv()) * nrb;   // A: per query head; B: per key head
    auto task = [&](long i) {            // heaviest row blocks first: A costs ~t per row, B costs ~(T-t)
      const int h = (int)(i / nrb); long b = i % nrb; if (phaseA) b = nrb - 1 - b;
      const int r0 = (int)b * RB, r1 = std::min(a.T, r0 + RB);
      for (int r = r0; r < r1; r++) (phaseA ? A : B)(a, h, r);
    };
    if ((double)a.H * a.T * a.T * a.hd >= 5e5) pool().parallel_for(tasks, task); else for (long i = 0; i < tasks; i++) task(i);
  };
  run(true); run(false);
}

}  // namespace att
}  // namespace swarm
