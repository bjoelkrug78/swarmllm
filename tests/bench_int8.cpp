// Is weight-only int8 worth it for inference? (docs/DESIGN.md, "int8 serving".) Decoding reads every weight once per step, so it is limited by memory bandwidth; int8 weights are a quarter of the bytes.
// This measures one decode pass over a 12-block model (d = 768, ff = 2048: ~85M weights in the blocks; 340 MB as float32, 85 MB as int8 - more than any cache) for M = 1 sequence and for a batch of 8:
//   float32: the production sgemm.   int8: the production kernel of src/quant.hpp (AVX-512, NEON or portable): weights as signed bytes in blocks of 32 columns (k-major inside a block), one float scale per output column, activations float32:
//   y[n] = scale[n] * sum_k x[k] * q[k][n]  - ONE fma chain in ascending k per output, so (like everything here) the bits do not depend on the thread count.
// It also reports how far the int8 result is from the float32 one on random weights. Usage: bench_int8 [passes]   (threads: SWARM_THREADS)
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>
#include "gemm.hpp"
#include "parallel.hpp"
#include "quant.hpp"
using namespace swarm;
struct Mat { int K, N; std::vector<float> w; std::vector<int8_t> q; std::vector<float> scale; };   // q: [N/32 blocks][K][32] (src/quant.hpp)
static void quantize(Mat& m) { m.q.resize(q8::qbytes(m.K, m.N)); m.scale.resize(q8::sfloats(m.N)); q8::quantize(m.w.data(), m.K, m.N, m.q.data(), m.scale.data()); }
static void gemm_i8(const float* x, int M, const Mat& m, float* y) { q8::gemm(x, M, m.K, m.N, m.q.data(), m.scale.data(), y); }   // the production kernel: AVX-512, NEON or portable
static const char* kind() {
#if defined(__AVX512F__)
  return "AVX-512";
#elif defined(__aarch64__)
  return "ARM NEON";
#else
  return "portable code";
#endif
}
int main(int argc, char** argv) {
  const int passes = argc > 1 ? atoi(argv[1]) : 6, d = 768, ff = 2048, layers = 12; std::mt19937 g(1); std::normal_distribution<float> nd(0.f, 0.02f);
  std::vector<Mat> mats; for (int l = 0; l < layers; l++) for (auto [K, N] : {std::pair{d, 2304}, {d, d}, {d, ff}, {d, ff}, {ff, d}}) { Mat m; m.K = K; m.N = N; m.w.resize((size_t)K * N); for (auto& v : m.w) v = nd(g); quantize(m); mats.push_back(std::move(m)); }
  size_t fb = 0, ib = 0; for (auto& m : mats) { fb += m.w.size() * 4; ib += m.q.size() + m.scale.size() * 4; }
  printf("threads %d | weights: %.0f MB float32, %.0f MB int8 (%.1fx smaller) | %s\n", pool().size(), fb / 1e6, ib / 1e6, (double)fb / ib, kind());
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
