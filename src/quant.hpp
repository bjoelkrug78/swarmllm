// Weight-only int8 for serving (docs/DESIGN.md, "int8 serving"). Training stays float32; a serving copy of a shard keeps its big matrices as signed bytes with ONE float scale per output column
// (activations stay float32). Decoding reads every weight once per step, so it is bound by memory bandwidth, and bytes are a quarter of floats: 3 to 5 times faster on the matrix products
// (tests/bench_int8.cpp). The arithmetic keeps the contract of everything else here: y[m][n] = scale[n] * (one fma chain over k in ascending order of x[m][k] * q[k][n]), so the bits of a row do not depend
// on the batch it is in, on the thread count, on the instruction set, or on the node - two nodes that hold the same int8 copy compute the same bits.
// Layout of a quantized K x N matrix: blocks of 32 output columns, each block [K][32] int8 (k-major), N padded to a multiple of 32 with zero columns; scales padded the same way.
#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
#include "fmath.hpp"
#include "parallel.hpp"
#if defined(__AVX512F__) && !defined(SWARM_FORCE_SCALAR)
#include <immintrin.h>
#define SWARM_Q8_AVX512 1
#elif defined(__aarch64__) && defined(__ARM_NEON) && !defined(SWARM_FORCE_SCALAR)
#include <arm_neon.h>
#define SWARM_Q8_NEON 1
#endif

namespace swarm {
namespace q8 {

// An EPOCH is a model version a node can serve (src/worker.hpp). The int8 copy of version v is epoch v | kEpochBit, so it travels through every place that handles epochs - the heartbeat inventory,
// route planning, the "noepoch" answer, the cache key - as just another number, and a worker that is asked for it reads the quantized file instead of the float one.
constexpr long kEpochBit = 1L << 40;
inline bool is_epoch(long e) { return e >= 0 && (e & kEpochBit) != 0; }
inline long epoch_version(long e) { return e & (kEpochBit - 1); }
inline long epoch_of(long version) { return version | kEpochBit; }
inline int nblocks(int N) { return (N + 31) / 32; }
inline size_t qbytes(int K, int N) { return (size_t)nblocks(N) * K * 32; }
inline size_t qfloats(int K, int N) { return qbytes(K, N) / 4; }   // (K * 32 bytes per block: a multiple of 4)
inline size_t sfloats(int N) { return (size_t)nblocks(N) * 32; }

// w [K][N] row-major float -> q (qbytes) and scale (sfloats). Per column: scale = max|w| / 127, q = round(w / scale) (half away from zero), in plain IEEE operations: the same bytes on every machine.
inline float levels() { static const float l = [] { const char* e = getenv("SYNCZERO_TEST_Q8_LEVELS"); const int v = e ? atoi(e) : 127; return (float)(v >= 1 && v <= 127 ? v : 127); }(); return l; }   // (tests make the rounding coarse so that int8 and float32 visibly differ)
inline void quantize(const float* w, int K, int N, int8_t* q, float* scale, float L = levels()) {
  const int nb = nblocks(N); std::memset(q, 0, qbytes(K, N)); for (size_t i = 0; i < sfloats(N); i++) scale[i] = 0.f;
  for (int n = 0; n < N; n++) { float mx = 0.f; for (int k = 0; k < K; k++) { const float a = std::fabs(w[(size_t)k * N + n]); if (a > mx) mx = a; } scale[n] = mx / L; }
  for (int k = 0; k < K; k++) for (int n = 0; n < N; n++) {
    const float s = scale[n]; if (s == 0.f) continue;
    const float r = w[(size_t)k * N + n] / s; int v = (int)(r >= 0.f ? r + 0.5f : r - 0.5f); const int lim = (int)L; if (v > lim) v = lim; if (v < -lim) v = -lim;
    q[((size_t)(n / 32) * K + k) * 32 + n % 32] = (int8_t)v;
  }
  (void)nb;
}

#ifdef SWARM_Q8_NEON
// ARM (NEON): 16 columns and R <= 4 rows per call (16 accumulator registers); the bytes are widened to float exactly (int8 -> int16 -> int32 -> float), then one fused multiply-add per element and k: the chain of the other kernels.
template <int R> inline void block16_neon(const float* x, size_t xs, int K, const int8_t* q, const float* scale, float* y, size_t ys, int ncols) {   // q: the block's 32 columns, this call does the 16 at `scale`/`y`
  float32x4_t a[R][4]; for (int m = 0; m < R; m++) for (int i = 0; i < 4; i++) a[m][i] = vdupq_n_f32(0.f);
  for (int k = 0; k < K; k++) {
    const int8x16_t w = vld1q_s8(q + (size_t)k * 32); const int16x8_t lo = vmovl_s8(vget_low_s8(w)), hi = vmovl_s8(vget_high_s8(w));
    const float32x4_t w0 = vcvtq_f32_s32(vmovl_s16(vget_low_s16(lo))), w1 = vcvtq_f32_s32(vmovl_s16(vget_high_s16(lo))), w2 = vcvtq_f32_s32(vmovl_s16(vget_low_s16(hi))), w3 = vcvtq_f32_s32(vmovl_s16(vget_high_s16(hi)));
    for (int m = 0; m < R; m++) { const float32x4_t xb = vdupq_n_f32(x[(size_t)m * xs + k]); a[m][0] = vfmaq_f32(a[m][0], w0, xb); a[m][1] = vfmaq_f32(a[m][1], w1, xb); a[m][2] = vfmaq_f32(a[m][2], w2, xb); a[m][3] = vfmaq_f32(a[m][3], w3, xb); }
  }
  for (int m = 0; m < R; m++) { float t[16]; for (int i = 0; i < 4; i++) vst1q_f32(t + 4 * i, vmulq_f32(a[m][i], vld1q_f32(scale + 4 * i))); for (int j = 0; j < ncols; j++) y[(size_t)m * ys + j] = t[j]; }
}
template <int R> inline void block_rows_neon(const float* x, size_t xs, int K, const int8_t* q, const float* scale, float* y, size_t ys, int ncols) {
  block16_neon<R>(x, xs, K, q, scale, y, ys, std::min(16, ncols));
  if (ncols > 16) block16_neon<R>(x, xs, K, q + 16, scale + 16, y + 16, ys, ncols - 16);   // (the second half of the block: the same k-major rows, 16 bytes further)
}
#endif
// One block of 32 output columns for MR rows. Stores only the columns < ncols (the last block of a matrix can be partial).
template <int MR> inline void block(const float* x, size_t xs, int K, const int8_t* q, const float* scale, float* y, size_t ys, int ncols) {
#ifdef SWARM_Q8_AVX512
  __m512 a0[MR], a1[MR]; for (int m = 0; m < MR; m++) { a0[m] = _mm512_setzero_ps(); a1[m] = _mm512_setzero_ps(); }
  for (int k = 0; k < K; k++) {
    const __m512 w0 = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128((const __m128i*)(q + (size_t)k * 32)))), w1 = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128((const __m128i*)(q + (size_t)k * 32 + 16))));
    for (int m = 0; m < MR; m++) { const __m512 xb = _mm512_set1_ps(x[(size_t)m * xs + k]); a0[m] = _mm512_fmadd_ps(xb, w0, a0[m]); a1[m] = _mm512_fmadd_ps(xb, w1, a1[m]); }
  }
  const __m512 s0 = _mm512_loadu_ps(scale), s1 = _mm512_loadu_ps(scale + 16);
  for (int m = 0; m < MR; m++) {
    if (ncols >= 32) { _mm512_storeu_ps(y + (size_t)m * ys, _mm512_mul_ps(a0[m], s0)); _mm512_storeu_ps(y + (size_t)m * ys + 16, _mm512_mul_ps(a1[m], s1)); }
    else { alignas(64) float t[32]; _mm512_store_ps(t, _mm512_mul_ps(a0[m], s0)); _mm512_store_ps(t + 16, _mm512_mul_ps(a1[m], s1)); for (int j = 0; j < ncols; j++) y[(size_t)m * ys + j] = t[j]; }
  }
#elif defined(SWARM_Q8_NEON)
  for (int m0 = 0; m0 < MR; m0 += 4) {
    const float* xr = x + (size_t)m0 * xs; float* yr = y + (size_t)m0 * ys;
    switch (std::min(4, MR - m0)) { case 1: block_rows_neon<1>(xr, xs, K, q, scale, yr, ys, ncols); break; case 2: block_rows_neon<2>(xr, xs, K, q, scale, yr, ys, ncols); break;
                                    case 3: block_rows_neon<3>(xr, xs, K, q, scale, yr, ys, ncols); break; default: block_rows_neon<4>(xr, xs, K, q, scale, yr, ys, ncols); break; }
  }
#else
  float acc[MR][32]; for (int m = 0; m < MR; m++) for (int j = 0; j < 32; j++) acc[m][j] = 0.f;
  for (int k = 0; k < K; k++) {
    float w[32]; for (int j = 0; j < 32; j++) w[j] = (float)q[(size_t)k * 32 + j];
    for (int m = 0; m < MR; m++) { const float xv = x[(size_t)m * xs + k]; for (int j = 0; j < 32; j++) acc[m][j] = fm::fma(xv, w[j], acc[m][j]); }
  }
  for (int m = 0; m < MR; m++) for (int j = 0; j < ncols; j++) y[(size_t)m * ys + j] = acc[m][j] * scale[j];
#endif
}

// y[M][N] = x[M][K] * dequant(q), rows in chunks of up to 8 (each output is its own chain: the chunking does not change a bit).
inline void gemm(const float* x, int M, int K, int N, const int8_t* q, const float* scale, float* y) {
  const int nb = nblocks(N);
  auto task = [&](long b) {
    const int8_t* qb = q + (size_t)b * K * 32; const float* sb = scale + (size_t)b * 32; const int n0 = (int)b * 32, nc = std::min(32, N - n0);
    for (int m0 = 0; m0 < M;) {
      const int r = std::min(8, M - m0); const float* xr = x + (size_t)m0 * K; float* yr = y + (size_t)m0 * N + n0;
      switch (r) {
        case 1: block<1>(xr, K, K, qb, sb, yr, N, nc); break; case 2: block<2>(xr, K, K, qb, sb, yr, N, nc); break; case 3: block<3>(xr, K, K, qb, sb, yr, N, nc); break; case 4: block<4>(xr, K, K, qb, sb, yr, N, nc); break;
        case 5: block<5>(xr, K, K, qb, sb, yr, N, nc); break; case 6: block<6>(xr, K, K, qb, sb, yr, N, nc); break; case 7: block<7>(xr, K, K, qb, sb, yr, N, nc); break; default: block<8>(xr, K, K, qb, sb, yr, N, nc); break;
      }
      m0 += r;
    }
  };
  if ((double)M * K * N >= 2e5) pool().parallel_for(nb, task); else for (long b = 0; b < nb; b++) task(b);
}

}  // namespace q8
}  // namespace swarm
