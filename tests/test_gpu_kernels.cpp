// The GPU kernels (src/kernels/*.cl) against the CPU reference. There is no GPU in this test: the kernel TEXT is compiled as C++ with a few macros and run work-item by work-item - which checks
// the arithmetic contract (one fma chain per element, in k order) of the exact code a driver would compile. A machine with a GPU driver additionally runs it on the device (the GPU backend is not
// built yet; docs/DESIGN.md, "GPUs").
#include <array>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>
#include "fmath.hpp"
#include "gemm.hpp"
using namespace swarm;
// ---- OpenCL C -> C++ ----
#define __kernel
#define __global
typedef unsigned int uint;
static size_t g_id[2];
static size_t get_global_id(int d) { return g_id[d]; }
static float fma(float a, float b, float c) { return fm::fma(a, b, c); }
#include "kernels/sgemm.cl"
static void run_sgemm(const float* A, const float* B, float* C, uint M, uint N, uint K, uint ta, uint tb, uint acc) {
  for (size_t y = 0; y < M + 3; y++) for (size_t x = 0; x < N + 3; x++) { g_id[0] = x; g_id[1] = y; sgemm(A, B, C, M, N, K, ta, tb, acc); }   // (a launch is rounded up: the extra items must do nothing)
}
static int fails = 0, checks = 0;
#define CHECK(c, msg) do { checks++; if (!(c)) { fails++; printf("FAIL: %s\n", msg); } } while (0)
int main() {
  std::mt19937 rng(11); std::uniform_real_distribution<float> U(-2.f, 2.f);
  for (auto [M, N, K] : std::vector<std::array<size_t, 3>>{{1, 1, 1}, {1, 7, 5}, {8, 8, 8}, {13, 29, 64}, {32, 33, 100}, {5, 64, 1}}) {
    std::vector<float> A(M * K), At(K * M), B(K * N), Bt(N * K); for (auto& v : A) v = U(rng); for (auto& v : B) v = U(rng);
    for (size_t i = 0; i < M; i++) for (size_t k = 0; k < K; k++) At[k * M + i] = A[i * K + k];
    for (size_t k = 0; k < K; k++) for (size_t j = 0; j < N; j++) Bt[j * K + k] = B[k * N + j];
    for (int mode = 0; mode < 4; mode++) for (int acc = 0; acc < 2; acc++) {
      const bool ta = mode & 1, tb = mode & 2; std::vector<float> C0(M * N), Cg(M * N), Cc(M * N); for (auto& v : C0) v = U(rng);
      Cg = C0; Cc = C0; run_sgemm(ta ? At.data() : A.data(), tb ? Bt.data() : B.data(), Cg.data(), (uint)M, (uint)N, (uint)K, ta, tb, acc);
      sgemm_ex(pool(), A.data(), false, B.data(), false, Cc.data(), M, N, K, acc != 0);   // the CPU's kernels
      char msg[96]; snprintf(msg, sizeof msg, "M=%zu N=%zu K=%zu ta=%d tb=%d acc=%d: the GPU kernel's bits equal the CPU's", M, N, K, (int)ta, (int)tb, acc);
      CHECK(std::memcmp(Cg.data(), Cc.data(), Cg.size() * sizeof(float)) == 0, msg);
    }
  }
  printf("gpu kernels (as C++): %d checks, %d failed\n", checks, fails); if (fails == 0) puts("all gpu kernel tests passed"); return fails ? 1 : 0;
}
