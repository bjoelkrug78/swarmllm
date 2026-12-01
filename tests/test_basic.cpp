#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include "gemm.hpp"
#include "weight_store.hpp"

#define CHECK(c) do { if (!(c)) { printf("FAIL %s:%d %s\n", __FILE__, __LINE__, #c); return 1; } } while (0)

int main() {
  std::mt19937 g(1); std::uniform_real_distribution<float> d(-1, 1);
  swarm::ThreadPool p1(1), p5(5);
  // shapes: skinny (M<8), micro-kernel (M>=8), odd N/K, K > one K-block (2048), 1-row, accumulate
  struct S { size_t M, N, K; } shapes[] = {{1, 1, 1}, {1, 64, 17}, {1, 131, 259}, {3, 70, 100}, {7, 33, 5}, {8, 32, 8}, {9, 31, 33}, {67, 131, 259}, {16, 100, 3000}, {130, 384, 128}, {5, 4096, 1024}, {33, 17, 4100}};
  int nbad = 0;
  for (auto& s : shapes) {
    std::vector<float> A(s.M * s.K), B(s.K * s.N), R(s.M * s.N), C1(s.M * s.N), C5(s.M * s.N), C0(s.M * s.N, 7.f), Cr(s.M * s.N);
    for (auto& x : A) x = d(g); for (auto& x : B) x = d(g);
    swarm::sgemm_ref(A.data(), B.data(), R.data(), s.M, s.N, s.K);
    swarm::sgemm_with(p1, A.data(), B.data(), C1.data(), s.M, s.N, s.K);
    swarm::sgemm_with(p5, A.data(), B.data(), C5.data(), s.M, s.N, s.K);
    double tol = 1e-4 * std::sqrt((double)s.K);
    for (size_t i = 0; i < s.M * s.N; i++) if (std::fabs(C1[i] - R[i]) > tol) { printf("FAIL value %zux%zux%zu at %zu: %g vs %g\n", s.M, s.N, s.K, i, C1[i], R[i]); return 1; }
    CHECK(std::memcmp(C1.data(), C5.data(), C1.size() * 4) == 0);                   // thread count never changes the bits
    // accumulate=true on top of existing C
    std::vector<float> Ca = C0; swarm::sgemm_with(p5, A.data(), B.data(), Ca.data(), s.M, s.N, s.K, true);
    for (size_t i = 0; i < s.M * s.N; i++) if (std::fabs(Ca[i] - (7.f + R[i])) > tol + 1e-5) { printf("FAIL accumulate %zux%zux%zu\n", s.M, s.N, s.K); return 1; }
    // batching never changes the bits: each row computed alone (M=1) == the same row inside the big call
    for (size_t i = 0; i < s.M; i += (s.M > 9 ? 7 : 1)) {
      std::vector<float> row(s.N); swarm::sgemm_with(p1, &A[i * s.K], B.data(), row.data(), 1, s.N, s.K);
      if (std::memcmp(row.data(), &C1[i * s.N], s.N * 4) != 0) { printf("FAIL row-vs-batch bits %zux%zux%zu row %zu\n", s.M, s.N, s.K, i); nbad++; }
    }
  }
  CHECK(nbad == 0);
  puts("gemm: all shapes match reference; bits independent of threads and of batching");

  // WeightStore: create, write, reopen, evict, read back; and the in-memory load path
  const char* path = "/tmp/swarmllm_test.bin";
  swarm::WeightStore::create(path, {{"tok_emb", {100, 32}}, {"l0.wq", {32, 32}}});
  {
    swarm::WeightStore w; w.open(path);
    CHECK(w.numel("tok_emb") == 3200);
    for (size_t i = 0; i < 1024; i++) w.data("l0.wq")[i] = (float)i;
    w.evict("l0.wq");
  }
  {
    swarm::WeightStore w; w.open(path, false);
    w.prefetch("l0.wq");
    for (size_t i = 0; i < 1024; i++) CHECK(w.data("l0.wq")[i] == (float)i);
  }
  {
    swarm::WeightStore w; w.load(path);   // RAM-resident copy (what workers use for their RAM tier)
    CHECK(w.numel("l0.wq") == 1024);
    for (size_t i = 0; i < 1024; i++) CHECK(w.data("l0.wq")[i] == (float)i);
    CHECK(w.resident_bytes() >= 3200 * 4);
  }
  remove(path);
  puts("all tests passed");
}
