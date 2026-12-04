// fp32 GEMM  C[M,N] (+)= A[M,K] * B[K,N]  (row-major), thread pool, vector kernels.
//   AVX-512 builds: hand-written kernels. M < 8: "skinny" kernel (decode / small batches), streams B once per 4 rows, columns split over threads (memory-bandwidth bound
//            by nature). M >= 8: B is packed into 32-column panels, an 8x32 register-tiled micro-kernel (16 zmm accumulators) runs over all rows; (panel, row-block) chunks
//            are split over threads.
//   Every other build (AVX2, NEON, SSE, anything): the same structure in portable C++ (a register tile of fm::fma over arrays the compiler turns into vector code for its own
//            target: 80% of the peak of an AVX2 core).
// NUMERICS CONTRACT: every C element is ONE sequential fma chain over k = 0..K-1 (starting from 0,
// or from the old C when accumulating), whatever the kernel, thread count or M. Hence results are
// bit-identical for any batching / threading, which is what lets the KV-cache path, the pipeline
// workers and the monolithic model agree exactly - and for any instruction set: the AVX-512 kernels, the portable ones and a reference loop give the same bits
// (on a machine without an FMA instruction, fm::fma computes the fused result in software: slower, the same bits). sgemm_ex() also takes A stored as [K,M] and/or B stored as [N,K]
// (what the backward pass needs): the operand is read / packed in place instead of being transposed first - same arithmetic, so same bits as transposing explicitly.
#pragma once
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstring>
#include <vector>
#include "fmath.hpp"
#include "parallel.hpp"
#if defined(__AVX512F__) && !defined(SWARM_FORCE_SCALAR)
#include <immintrin.h>
#define SWARM_AVX512 1
#elif defined(__aarch64__) && defined(__ARM_NEON) && !defined(SWARM_FORCE_SCALAR)
#include <arm_neon.h>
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

// MR rows x 32 columns over a packed B panel Bp[klen][32]. A element (r,k) is A[r*ld + k], or A[k*ld + r] when TA (A stored [K,M]).
template <int MR, bool TA>
inline void micro_tile(const float* A, size_t ld, const float* Bp, size_t klen, float* C, size_t N, bool acc, __mmask16 m0, __mmask16 m1) {
  __m512 c0[MR], c1[MR];
  for (int r = 0; r < MR; r++) { c0[r] = acc ? _mm512_maskz_loadu_ps(m0, C + r * N) : _mm512_setzero_ps(); c1[r] = acc ? _mm512_maskz_loadu_ps(m1, C + r * N + 16) : _mm512_setzero_ps(); }
  for (size_t k = 0; k < klen; k++) {
    __m512 b0 = _mm512_loadu_ps(Bp + 32 * k), b1 = _mm512_loadu_ps(Bp + 32 * k + 16);
    for (int r = 0; r < MR; r++) {
      __m512 a = _mm512_set1_ps(TA ? A[k * ld + r] : A[(size_t)r * ld + k]);
      c0[r] = _mm512_fmadd_ps(a, b0, c0[r]); c1[r] = _mm512_fmadd_ps(a, b1, c1[r]);
    }
  }
  for (int r = 0; r < MR; r++) { _mm512_mask_storeu_ps(C + r * N, m0, c0[r]); _mm512_mask_storeu_ps(C + r * N + 16, m1, c1[r]); }
}

// In-register transpose of a 16x16 float block held in 16 zmm registers: r[i] = row i on entry, column i on return.
inline void transpose16(__m512 r[16]) {
  __m512 t[16], u[16];
  for (int i = 0; i < 8; i++) { t[2 * i] = _mm512_unpacklo_ps(r[2 * i], r[2 * i + 1]); t[2 * i + 1] = _mm512_unpackhi_ps(r[2 * i], r[2 * i + 1]); }
  for (int i = 0; i < 4; i++) {                       // u[4i+c], lane L = column 4L+c of rows 4i..4i+3
    u[4 * i + 0] = _mm512_castpd_ps(_mm512_unpacklo_pd(_mm512_castps_pd(t[4 * i]), _mm512_castps_pd(t[4 * i + 2])));
    u[4 * i + 1] = _mm512_castpd_ps(_mm512_unpackhi_pd(_mm512_castps_pd(t[4 * i]), _mm512_castps_pd(t[4 * i + 2])));
    u[4 * i + 2] = _mm512_castpd_ps(_mm512_unpacklo_pd(_mm512_castps_pd(t[4 * i + 1]), _mm512_castps_pd(t[4 * i + 3])));
    u[4 * i + 3] = _mm512_castpd_ps(_mm512_unpackhi_pd(_mm512_castps_pd(t[4 * i + 1]), _mm512_castps_pd(t[4 * i + 3])));
  }
  for (int c = 0; c < 4; c++) {                       // 4x4 transpose of 128-bit lanes over u[c], u[4+c], u[8+c], u[12+c]
    __m512 s0 = _mm512_shuffle_f32x4(u[c], u[4 + c], 0x44), s1 = _mm512_shuffle_f32x4(u[c], u[4 + c], 0xEE);
    __m512 s2 = _mm512_shuffle_f32x4(u[8 + c], u[12 + c], 0x44), s3 = _mm512_shuffle_f32x4(u[8 + c], u[12 + c], 0xEE);
    r[0 + c] = _mm512_shuffle_f32x4(s0, s2, 0x88); r[4 + c] = _mm512_shuffle_f32x4(s0, s2, 0xDD);
    r[8 + c] = _mm512_shuffle_f32x4(s1, s3, 0x88); r[12 + c] = _mm512_shuffle_f32x4(s1, s3, 0xDD);
  }
}
// Pack the panel Bp[k][0..32) = Bt[j0 + c][k0 + k] (k < klen, c < w, zero beyond w) from B stored as [N,K].
inline void pack_bt(const float* Bt, size_t K, size_t j0, size_t w, size_t k0, size_t klen, float* bp) {
  for (size_t kk = 0; kk < klen; kk += 16) {
    const size_t kn = std::min<size_t>(16, klen - kk); const __mmask16 km = tail_mask((long)kn);
    for (int half = 0; half < 2; half++) {
      __m512 r[16];
      for (int c = 0; c < 16; c++) { const size_t col = (size_t)half * 16 + c; r[c] = col < w ? _mm512_maskz_loadu_ps(km, Bt + (j0 + col) * K + k0 + kk) : _mm512_setzero_ps(); }
      transpose16(r);
      for (size_t k = 0; k < kn; k++) _mm512_storeu_ps(bp + (kk + k) * 32 + half * 16, r[k]);
    }
  }
}

template <int R> inline void skinny_dispatch(int r, const float* A, const float* B, float* C, size_t N, size_t K, bool acc, size_t j0, size_t w) {
  if constexpr (R == 0) return; else if (r == R) skinny_block<R>(A, B, C, N, K, acc, j0, w); else skinny_dispatch<R - 1>(r, A, B, C, N, K, acc, j0, w);
}
template <int R, bool TA> inline void tile_dispatch(int r, const float* A, size_t ld, const float* Bp, size_t klen, float* C, size_t N, bool acc, __mmask16 m0, __mmask16 m1) {
  if constexpr (R == 0) return; else if (r == R) micro_tile<R, TA>(A, ld, Bp, klen, C, N, acc, m0, m1); else tile_dispatch<R - 1, TA>(r, A, ld, Bp, klen, C, N, acc, m0, m1);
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

// ta: A is stored [K,M]; tb: B is stored [N,K].
inline void gemm_blocked(ThreadPool& tp, const float* A, bool ta, const float* B, bool tb, float* C, size_t M, size_t N, size_t K, bool acc) {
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
      if (tb) pack_bt(B, K, j0, w, k0, klen, bp.data());
      else for (size_t k = 0; k < klen; k++) {  // pack B[k0.., j0..j0+32) contiguously, zero-padded
        const float* src = B + (k0 + k) * N + j0;
        _mm512_storeu_ps(&bp[k * NR], _mm512_maskz_loadu_ps(m0, src)); _mm512_storeu_ps(&bp[k * NR + 16], _mm512_maskz_loadu_ps(m1, src + 16));
      }
      bool a_ = acc || k0 > 0;
      for (size_t i = r0; i < r1; i += 8) {
        const int rows = (int)std::min<size_t>(8, r1 - i);
        if (ta) tile_dispatch<8, true>(rows, A + k0 * M + i, M, bp.data(), klen, C + i * N + j0, N, a_, m0, m1);
        else tile_dispatch<8, false>(rows, A + i * K + k0, K, bp.data(), klen, C + i * N + j0, N, a_, m0, m1);
      }
    }
  };
  long nchunks = (long)(np * rowsplit);
  if (2.0 * M * N * K < 3e6) { for (long c = 0; c < nchunks; c++) work(c); } else tp.parallel_for(nchunks, work);
}

}  // namespace detail
#endif
// ---- every other build (and, for tests, this one too): the same computation in portable C++ ----
namespace detail {
#if defined(__AVX2__) || defined(__aarch64__) || defined(__ARM_NEON)
constexpr int GMR = 4, GNR = 16;       // a 4 x 16 register tile: 8 ymm / 16 q accumulators
#else
constexpr int GMR = 2, GNR = 8;        // SSE: 16 xmm registers in all
#endif
constexpr size_t GKB = 1024;           // k block: a packed panel is GKB x GNR floats (64 KB)

// MR rows x GNR columns: C tile (+)= A(r,k) * B[k][0..GNR) for k < klen. A(r,k) = A[r * sr + k * sk]; B row k = B + k * ldb. nc <= GNR columns are real (the rest of a packed panel is zero).
template <int MR>
[[gnu::noinline]] inline void tile_g(const float* A, size_t sr, size_t sk, const float* B, size_t ldb, size_t klen, float* C, size_t ldc, bool acc, int nc) {
  float c[MR][GNR];
  if (acc) { for (int r = 0; r < MR; r++) for (int j = 0; j < GNR; j++) c[r][j] = j < nc ? C[r * ldc + j] : 0.f; }
  else { for (int r = 0; r < MR; r++) for (int j = 0; j < GNR; j++) c[r][j] = 0.f; }
  for (size_t k = 0; k < klen; k++) {
    const float* b = B + k * ldb;
    for (int r = 0; r < MR; r++) { const float a = A[r * sr + k * sk]; for (int j = 0; j < GNR; j++) c[r][j] = fm::fma(a, b[j], c[r][j]); }
  }
  for (int r = 0; r < MR; r++) for (int j = 0; j < nc; j++) C[r * ldc + j] = c[r][j];
}
#if defined(__aarch64__) && defined(__ARM_NEON) && !defined(SWARM_FORCE_SCALAR)
// ARM (NEON): the same tile with explicit registers. vfmaq_f32 is a fused multiply-add of the same single rounding as fm::fma, and every output element still gets ONE chain of fmas in ascending k,
// so the bits are those of the portable tile and of the x86 kernels (tests/test_kernels.cpp compares them). 4 x 16 floats = 16 accumulator registers, 4 for B, 1 for A.
template <int MR>
[[gnu::noinline]] inline void tile_neon(const float* A, size_t sr, size_t sk, const float* B, size_t ldb, size_t klen, float* C, size_t ldc, bool acc, int nc) {
  if (nc != GNR) { tile_g<MR>(A, sr, sk, B, ldb, klen, C, ldc, acc, nc); return; }   // a partial panel: the portable tile
  float32x4_t c[MR][4];
  for (int r = 0; r < MR; r++) for (int q = 0; q < 4; q++) c[r][q] = acc ? vld1q_f32(C + (size_t)r * ldc + 4 * q) : vdupq_n_f32(0.f);
  for (size_t k = 0; k < klen; k++) {
    const float* b = B + k * ldb; const float32x4_t b0 = vld1q_f32(b), b1 = vld1q_f32(b + 4), b2 = vld1q_f32(b + 8), b3 = vld1q_f32(b + 12);
    for (int r = 0; r < MR; r++) { const float32x4_t a = vdupq_n_f32(A[r * sr + k * sk]); c[r][0] = vfmaq_f32(c[r][0], b0, a); c[r][1] = vfmaq_f32(c[r][1], b1, a); c[r][2] = vfmaq_f32(c[r][2], b2, a); c[r][3] = vfmaq_f32(c[r][3], b3, a); }
  }
  for (int r = 0; r < MR; r++) for (int q = 0; q < 4; q++) vst1q_f32(C + (size_t)r * ldc + 4 * q, c[r][q]);
}
template <int MR> inline void tile_best(const float* A, size_t sr, size_t sk, const float* B, size_t ldb, size_t klen, float* C, size_t ldc, bool acc, int nc) { tile_neon<MR>(A, sr, sk, B, ldb, klen, C, ldc, acc, nc); }
#else
template <int MR> inline void tile_best(const float* A, size_t sr, size_t sk, const float* B, size_t ldb, size_t klen, float* C, size_t ldc, bool acc, int nc) { tile_g<MR>(A, sr, sk, B, ldb, klen, C, ldc, acc, nc); }
#endif
template <int MR> inline void tile_dispatch_g(int mr, const float* A, size_t sr, size_t sk, const float* B, size_t ldb, size_t klen, float* C, size_t ldc, bool acc, int nc) {
  if constexpr (MR == 0) return; else if (mr == MR) tile_best<MR>(A, sr, sk, B, ldb, klen, C, ldc, acc, nc); else tile_dispatch_g<MR - 1>(mr, A, sr, sk, B, ldb, klen, C, ldc, acc, nc);
}

// ta: A is stored [K,M]; tb: B is stored [N,K].
inline void gemm_generic(ThreadPool& tp, const float* A, bool ta, const float* B, bool tb, float* C, size_t M, size_t N, size_t K, bool acc) {
  constexpr size_t NR = GNR, MR = GMR;
  const size_t np = (N + NR - 1) / NR, P = (size_t)tp.size();
  const size_t rowsplit = std::clamp<size_t>((2 * P + np - 1) / np, 1, (M + MR - 1) / MR);   // expose parallelism when N is narrow
  const size_t rows_per = ((M + rowsplit - 1) / rowsplit + MR - 1) / MR * MR;
  auto work = [&](long ci) {
    const size_t p = (size_t)ci / rowsplit, rb = (size_t)ci % rowsplit, r0 = rb * rows_per, r1 = std::min(M, r0 + rows_per);
    if (r0 >= r1) return;
    const size_t j0 = p * NR, nc = std::min(NR, N - j0);
    thread_local std::vector<float> bp; bp.resize(std::min(K, GKB) * NR);
    for (size_t k0 = 0; k0 < K; k0 += GKB) {
      const size_t klen = std::min(GKB, K - k0);
      const float* panel; size_t ldb;
      if (!tb && nc == NR && M < 8) { panel = B + k0 * N + j0; ldb = N; }          // a few rows: B is read where it lies (packing would cost as much as the arithmetic)
      else {
        for (size_t k = 0; k < klen; k++) for (size_t j = 0; j < NR; j++) bp[k * NR + j] = j < nc ? (tb ? B[(j0 + j) * K + k0 + k] : B[(k0 + k) * N + j0 + j]) : 0.f;
        panel = bp.data(); ldb = NR;
      }
      const bool a_ = acc || k0 > 0;
      for (size_t i = r0; i < r1; i += MR) {
        const int mr = (int)std::min<size_t>(MR, r1 - i);
        if (ta) tile_dispatch_g<(int)MR>(mr, A + k0 * M + i, 1, M, panel, ldb, klen, C + i * N + j0, N, a_, (int)nc);
        else tile_dispatch_g<(int)MR>(mr, A + i * K + k0, K, 1, panel, ldb, klen, C + i * N + j0, N, a_, (int)nc);
      }
    }
  };
  const long nchunks = (long)(np * rowsplit);
  if (2.0 * M * N * K < 3e6) { for (long c = 0; c < nchunks; c++) work(c); } else tp.parallel_for(nchunks, work);
}
}  // namespace detail

// C[M,N] (+)= op(A) * op(B) with op = identity, or transpose when ta (A stored [K,M]) / tb (B stored [N,K]).
inline void sgemm_ex(ThreadPool& tp, const float* A, bool ta, const float* B, bool tb, float* C, size_t M, size_t N, size_t K, bool accumulate = false) {
  if (M == 0 || N == 0) return;
  if (K == 0) { if (!accumulate) std::fill(C, C + M * N, 0.f); return; }
#ifdef SWARM_AVX512
  if (M >= 8) { detail::gemm_blocked(tp, A, ta, B, tb, C, M, N, K, accumulate); return; }
  thread_local std::vector<float> abuf, bbuf;     // decode-sized M: lay the operands out plainly and use the streaming kernel
  if (ta) { abuf.resize(M * K); for (size_t k = 0; k < K; k++) for (size_t m = 0; m < M; m++) abuf[m * K + k] = A[k * M + m]; A = abuf.data(); }
  if (tb) { bbuf.resize(K * N); for (size_t n = 0; n < N; n++) for (size_t k = 0; k < K; k++) bbuf[k * N + n] = B[n * K + k]; B = bbuf.data(); }
  detail::gemm_skinny(tp, A, B, C, M, N, K, accumulate);
#else
  detail::gemm_generic(tp, A, ta, B, tb, C, M, N, K, accumulate);
#endif
}
inline void sgemm_with(ThreadPool& tp, const float* A, const float* B, float* C, size_t M, size_t N, size_t K, bool accumulate = false) { sgemm_ex(tp, A, false, B, false, C, M, N, K, accumulate); }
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
