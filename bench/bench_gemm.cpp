#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <vector>
#include "gemm.hpp"

static double secs(std::chrono::steady_clock::time_point t0) { return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(); }

int main(int argc, char** argv) {
  for (int a = 1; a < argc; a++) {
    int th = atoi(argv[a]); swarm::ThreadPool tp(th);
    printf("threads=%d\n", th);
    for (size_t n : {512, 1024, 2048}) {
      std::vector<float> A(n * n, 1.f), B(n * n, 1.f), C(n * n);
      swarm::sgemm_with(tp, A.data(), B.data(), C.data(), n, n, n);
      auto t0 = std::chrono::steady_clock::now(); int it = 3;
      for (int i = 0; i < it; i++) swarm::sgemm_with(tp, A.data(), B.data(), C.data(), n, n, n);
      printf("  square n=%-5zu %7.1f GFLOP/s\n", n, 2.0 * n * n * n * it / secs(t0) / 1e9);
    }
    struct { size_t M, K, N; const char* what; } sh[] = {{128, 1024, 3072, "prefill  T=128 d=1024 qkv"}, {1, 1024, 4096, "decode   M=1   d=1024 ff-up"}, {1, 4096, 1024, "decode   M=1   ff-down"}, {128, 128, 384, "tiny     T=128 d=128  qkv"}};
    for (auto& s : sh) {
      std::vector<float> A(s.M * s.K, 1.f), B(s.K * s.N, 1.f), C(s.M * s.N);
      swarm::sgemm_with(tp, A.data(), B.data(), C.data(), s.M, s.N, s.K);
      auto t0 = std::chrono::steady_clock::now(); int it = 50;
      for (int i = 0; i < it; i++) swarm::sgemm_with(tp, A.data(), B.data(), C.data(), s.M, s.N, s.K);
      double t = secs(t0) / it;
      printf("  %-28s %7.1f GFLOP/s  %6.1f GB/s of B  %7.3f ms\n", s.what, 2.0 * s.M * s.N * s.K / t / 1e9, (double)s.K * s.N * 4 / t / 1e9, t * 1e3);
    }
  }
}
