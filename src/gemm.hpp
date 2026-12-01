// fp32 GEMM  C[M,N] (+)= A[M,K] * B[K,N]  (row-major), AVX-512 kernels + thread pool.
//   M < 8  : "skinny" kernel (decode / small batches). Streams B once per 4 rows, columns split
//            over threads. Memory-bandwidth bound by nature.
//   M >= 8 : B is packed into 32-column panels, an 8x32 register-tiled micro-kernel (16 zmm
//            accumulators) runs over all rows; (panel, row-block) chunks are split over threads.
// NUMERICS CONTRACT: every C element is ONE sequential fma chain over k = 0..K-1 (starting from 0,
// or from the old C when accumulating), whatever the kernel, thread count or M. Hence results are
// bit-identical for any batching / threading, which is what lets the KV-cache path, the pipeline
// workers and the monolithic model agree exactly. Without AVX-512 a scalar fma fallback gives the
// same bits.
#pragma once
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstring>
#include <vector>
#include "parallel.hpp"
#if defined(__AVX512F__) && !defined(SWARM_FORCE_SCALAR)
#include <immintrin.h>
#define SWARM_AVX512 1
#endif

namespace swarm {

#ifdef SWARM_AVX512
namespace detail {

inline __mmask16 tail_mask(long rem) { return rem >= 16 ? (__mmask16)0xFFFF : rem > 0 ? (__mmask16)((1u << rem) - 1) : (__mmask16)0; }

// R rows x up to 64 columns, streaming B (no packing).
template <int R>
inline void skinny_block(const float* A, const float* B, float* C, size_t N, size_t K, bool acc, size_t j0, size_t w) {
  __mmask16 mk[4]; for (int v = 0; v < 4; v++) mk[v] = tail_mask((long)w - 16 * v);
  __m512 c[R][4];
  for (int r = 0; r < R; r++) for (int v = 0; v < 4; v++) c[r][v] = acc ? _mm512_maskz_loadu_ps(mk[v], C + r * N + j0 + 16 * v) : _mm512_setzero_ps();
  for (size_t k = 0; k < K; k++) {
    const float* b = B + k * N + j0;
    __m512 b0 = _mm512_maskz_loadu_ps(mk[0], b), b1 = _mm512_maskz_loadu_ps(mk[1], b + 16),
           b2 = _mm512_maskz_loadu_ps(mk[2], b + 32), b3 = _mm512_maskz_loadu_ps(mk[3], b + 48);
    for (int r = 0; r < R; r++) {
      __m512 a = _mm512_set1_ps(A[(size_t)r * K + k]);
      c[r][0] = _mm512_fmadd_ps(a, b0, c[r][0]); c[r][1] = _mm512_fmadd_ps(a, b1, c[r][1]);
      c[r][2] = _mm512_fmadd_ps(a, b2, c[r][2]); c[r][3] = _mm512_fmadd_ps(a, b3, c[r][3]);
    }
  }
  for (int r = 0; r < R; r++) for (int v = 0; v < 4; v++) _mm512_mask_storeu_ps(C + r * N + j0 + 16 * v, mk[v], c[r][v]);
}

// MR rows x 32 columns over a packed B panel Bp[klen][32].
template <int MR>
inline void micro_tile(const float* A, size_t K, const float* Bp, size_t klen, float* C, size_t N, bool acc, __mmask16 m0, __mmask16 m1) {
  __m512 c0[MR], c1[MR];
  for (int r = 0; r < MR; r++) { c0[r] = acc ? _mm512_maskz_loadu_ps(m0, C + r * N) : _mm512_setzero_ps(); c1[r] = acc ? _mm512_maskz_loadu_ps(m1, C + r * N + 16) : _mm512_setzero_ps(); }
  for (size_t k = 0; k < klen; k++) {
    __m512 b0 = _mm512_loadu_ps(Bp + 32 * k), b1 = _mm512_loadu_ps(Bp + 32 * k + 16);
    for (int r = 0; r < MR; r++) { __m512 a = _mm512_set1_ps(A[(size_t)r * K + k]); c0[r] = _mm512_fmadd_ps(a, b0, c0[r]); c1[r] = _mm512_fmadd_ps(a, b1, c1[r]); }
  }
  for (int r = 0; r < MR; r++) { _mm512_mask_storeu_ps(C + r * N, m0, c0[r]); _mm512_mask_storeu_ps(C + r * N + 16, m1, c1[r]); }
}

template <int R> inline void skinny_dispatch(int r, const float* A, const float* B, float* C, size_t N, size_t K, bool acc, size_t j0, size_t w) {
  if constexpr (R == 0) return; else if (r == R) skinny_block<R>(A, B, C, N, K, acc, j0, w); else skinny_dispatch<R - 1>(r, A, B, C, N, K, acc, j0, w);
}
template <int R> inline void tile_dispatch(int r, const float* A, size_t K, const float* Bp, size_t klen, float* C, size_t N, bool acc, __mmask16 m0, __mmask16 m1) {
  if constexpr (R == 0) return; else if (r == R) micro_tile<R>(A, K, Bp, klen, C, N, acc, m0, m1); else tile_dispatch<R - 1>(r, A, K, Bp, klen, C, N, acc, m0, m1);
}

inline void gemm_skinny(ThreadPool& tp, const float* A, const float* B, float* C, size_t M, size_t N, size_t K, bool acc) {
  size_t nb = (N + 63) / 64; int P = tp.size();
  size_t per = std::max<size_t>(1, nb / (size_t)(P * 2)), nchunks = (nb + per - 1) / per;
  auto work = [&](long ci) {
    size_t b0 = ci * per, b1 = std::min(nb, b0 + per);
    for (size_t b = b0; b < b1; b++) {
      size_t j0 = b * 64, w = std::min<size_t>(64, N - j0);
      for (size_t i = 0; i < M; i += 4) skinny_dispatch<4>((int)std::min<size_t>(4, M - i), A + i * K, B, C + i * N, N, K, acc, j0, w);
    }
  };
  if (2.0 * M * N * K < 3e6) { for (size_t c = 0; c < nchunks; c++) work(c); } else tp.parallel_for((long)nchunks, work);
}

inline void gemm_blocked(ThreadPool& tp, const float* A, const float* B, float* C, size_t M, size_t N, size_t K, bool acc) {
  constexpr size_t NR = 32, KB = 2048;
  size_t np = (N + NR - 1) / NR, P = tp.size();
  size_t rowsplit = std::clamp<size_t>((2 * P + np - 1) / np, 1, (M + 7) / 8);   // expose parallelism when N is narrow
  size_t rows_per = ((M + rowsplit - 1) / rowsplit + 7) / 8 * 8;
  auto work = [&](long ci) {
    size_t p = ci / rowsplit, rb = ci % rowsplit, r0 = rb * rows_per, r1 = std::min(M, r0 + rows_per);
    if (r0 >= r1) return;
    size_t j0 = p * NR, w = std::min(NR, N - j0);
    __mmask16 m0 = tail_mask((long)w), m1 = tail_mask((long)w - 16);
    thread_local std::vector<float> bp; bp.resize(std::min(K, KB) * NR);
    for (size_t k0 = 0; k0 < K; k0 += KB) {
      size_t klen = std::min(KB, K - k0);
      for (size_t k = 0; k < klen; k++) {  // pack B[k0.., j0..j0+32) contiguously, zero-padded
        const float* src = B + (k0 + k) * N + j0;
        _mm512_storeu_ps(&bp[k * NR], _mm512_maskz_loadu_ps(m0, src)); _mm512_storeu_ps(&bp[k * NR + 16], _mm512_maskz_loadu_ps(m1, src + 16));
      }
      bool a_ = acc || k0 > 0;
      for (size_t i = r0; i < r1; i += 8) tile_dispatch<8>((int)std::min<size_t>(8, r1 - i), A + i * K + k0, K, bp.data(), klen, C + i * N + j0, N, a_, m0, m1);
    }
  };
  long nchunks = (long)(np * rowsplit);
  if (2.0 * M * N * K < 3e6) { for (long c = 0; c < nchunks; c++) work(c); } else tp.parallel_for(nchunks, work);
}

}  // namespace detail
#endif

inline void sgemm_with(ThreadPool& tp, const float* A, const float* B, float* C, size_t M, size_t N, size_t K, bool accumulate = false) {
  if (M == 0 || N == 0) return;
  if (K == 0) { if (!accumulate) std::fill(C, C + M * N, 0.f); return; }
#ifdef SWARM_AVX512
  if (M < 8) detail::gemm_skinny(tp, A, B, C, M, N, K, accumulate); else detail::gemm_blocked(tp, A, B, C, M, N, K, accumulate);
#else
  (void)tp;
  for (size_t i = 0; i < M; i++) {
    float* c = C + i * N; if (!accumulate) std::fill(c, c + N, 0.f);
    for (size_t k = 0; k < K; k++) { float a = A[i * K + k]; const float* b = B + k * N; for (size_t j = 0; j < N; j++) c[j] = std::fma(a, b[j], c[j]); }
  }
#endif
}
inline void sgemm(const float* A, const float* B, float* C, size_t M, size_t N, size_t K, bool accumulate = false) {
  sgemm_with(pool(), A, B, C, M, N, K, accumulate);
}

inline void sgemm_ref(const float* A, const float* B, float* C, size_t M, size_t N, size_t K) {
  for (size_t i = 0; i < M; i++)
    for (size_t j = 0; j < N; j++) {
      double s = 0;
      for (size_t k = 0; k < K; k++) s += (double)A[i * K + k] * B[k * N + j];
      C[i * N + j] = (float)s;
    }
}

}  // namespace swarm
