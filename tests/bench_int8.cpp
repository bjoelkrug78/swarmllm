// Is weight-only int8 worth it for inference? (docs/DESIGN.md, "int8 serving".) Decoding reads every weight once per step, so it is limited by memory bandwidth; int8 weights are a quarter of the bytes.
// This measures one decode pass over a 12-block model (d = 768, ff = 2048: ~85M weights in the blocks; 340 MB as float32, 85 MB as int8 - more than any cache) for M = 1 sequence and for a batch of 8:
//   float32: the production sgemm.   int8: weights stored as signed bytes in blocks of 32 columns (k-major inside a block), one float scale per output column, activations stay float32:
//   y[n] = scale[n] * sum_k x[k] * q[k][n]  - ONE fma chain in ascending k per output, so (like everything here) the bits do not depend on the thread count.
// It also reports how far the int8 result is from the float32 one on random weights. Usage: bench_int8 [passes]   (threads: SWARM_THREADS)
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>
#include <immintrin.h>
#include "gemm.hpp"
#include "parallel.hpp"
using namespace swarm;
struct Mat { int K, N; std::vector<float> w; std::vector<int8_t> q; std::vector<float> scale; };   // q: [N/32 blocks][K][32]
static void quantize(Mat& m) {
  m.scale.assign(m.N, 0.f); m.q.assign((size_t)m.K * m.N, 0);
  for (int n = 0; n < m.N; n++) { float mx = 0; for (int k = 0; k < m.K; k++) mx = std::max(mx, std::fabs(m.w[(size_t)k * m.N + n])); m.scale[n] = mx / 127.f; }
  for (int k = 0; k < m.K; k++) for (int n = 0; n < m.N; n++) { const float s = m.scale[n]; const int v = s > 0 ? (int)std::lround(m.w[(size_t)k * m.N + n] / s) : 0; m.q[((size_t)(n / 32) * m.K + k) * 32 + n % 32] = (int8_t)v; }
}
template <int M> static void gemm_i8_block(const float* x, int K, const int8_t* q, const float* scale, float* y, int N, int n0) {   // 32 output columns
  __m512 a0[M], a1[M]; for (int m = 0; m < M; m++) { a0[m] = _mm512_setzero_ps(); a1[m] = _mm512_setzero_ps(); }
  for (int k = 0; k < K; k++) {
    const __m512 w0 = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128((const __m128i*)(q + (size_t)k * 32)))), w1 = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128((const __m128i*)(q + (size_t)k * 32 + 16))));
    for (int m = 0; m < M; m++) { const __m512 xb = _mm512_set1_ps(x[(size_t)m * K + k]); a0[m] = _mm512_fmadd_ps(xb, w0, a0[m]); a1[m] = _mm512_fmadd_ps(xb, w1, a1[m]); }
  }
  const __m512 s0 = _mm512_loadu_ps(scale + n0), s1 = _mm512_loadu_ps(scale + n0 + 16);
  for (int m = 0; m < M; m++) { _mm512_storeu_ps(y + (size_t)m * N + n0, _mm512_mul_ps(a0[m], s0)); _mm512_storeu_ps(y + (size_t)m * N + n0 + 16, _mm512_mul_ps(a1[m], s1)); }
}
static void gemm_i8(const float* x, int M, const Mat& m, float* y) {
  const int nb = m.N / 32; const int8_t* q = m.q.data();
  pool().parallel_for(nb, [&](long b) {
    const int8_t* qb = q + (size_t)b * m.K * 32;
    if (M == 1) gemm_i8_block<1>(x, m.K, qb, m.scale.data(), y, m.N, (int)b * 32); else gemm_i8_block<8>(x, m.K, qb, m.scale.data(), y, m.N, (int)b * 32);
  });
}
int main(int argc, char** argv) {
  const int passes = argc > 1 ? atoi(argv[1]) : 6, d = 768, ff = 2048, layers = 12; std::mt19937 g(1); std::normal_distribution<float> nd(0.f, 0.02f);
  std::vector<Mat> mats; for (int l = 0; l < layers; l++) for (auto [K, N] : {std::pair{d, 2304}, {d, d}, {d, ff}, {d, ff}, {ff, d}}) { Mat m; m.K = K; m.N = N; m.w.resize((size_t)K * N); for (auto& v : m.w) v = nd(g); quantize(m); mats.push_back(std::move(m)); }
  size_t fb = 0, ib = 0; for (auto& m : mats) { fb += m.w.size() * 4; ib += m.q.size() + m.scale.size() * 4; }
  printf("threads %d | weights: %.0f MB float32, %.0f MB int8 (%.1fx smaller) | %s\n", pool().size(), fb / 1e6, ib / 1e6, (double)fb / ib, "Intel Xeon Gold 6254 (AVX-512)");
  for (int M : {1, 8}) {
    std::vector<float> x((size_t)M * ff), yf((size_t)M * 2304), yi((size_t)M * 2304); for (auto& v : x) v = nd(g) * 20;
    auto run = [&](bool i8) { double best = 1e9; for (int p = 0; p < passes; p++) { auto t0 = std::chrono::steady_clock::now(); for (auto& m : mats) { if (i8) gemm_i8(x.data(), M, m, yi.data()); else sgemm(x.data(), m.w.data(), yf.data(), M, m.N, m.K); } best = std::min(best, std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count()); } return best; };
    run(false); run(true);   // warm up
    const double tf = run(false), ti = run(true);
    // error of one matrix
    const Mat& m0 = mats[2]; std::vector<float> a((size_t)M * m0.N), b((size_t)M * m0.N); sgemm(x.data(), m0.w.data(), a.data(), M, m0.N, m0.K); gemm_i8(x.data(), M, m0, b.data());
    double num = 0, den = 0; for (size_t i = 0; i < a.size(); i++) { num += (a[i] - b[i]) * (double)(a[i] - b[i]); den += (double)a[i] * a[i]; }
    printf("M=%d  float32 %7.2f ms/pass (%5.1f GB/s)   int8 %7.2f ms/pass (%5.1f GB/s)   speedup %.2fx   relative error of one matmul %.4f\n", M, tf * 1e3, fb / tf / 1e9, ti * 1e3, ib / ti / 1e9, tf / ti, std::sqrt(num / den));
  }
}
