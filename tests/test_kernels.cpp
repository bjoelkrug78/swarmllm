// Kernel-level checks: vector GELU accuracy, attention backward (AVX-512 kernels vs the portable ones vs a double-precision reference),
// the transposed-operand GEMM, and the contract that the thread count never changes the bits: the same code is run inline (SerialScope) and
// on the pool and the results must be identical. And the contract that the INSTRUCTION SET does not either: the vector kernels and the portable ones (the code every machine
// without AVX-512 runs) give the same bits - the GEMM and the attention backward are computed both ways and compared exactly.
#include <cmath>
#include <cstdio>
#include <cstring>
#include <map>
#include <random>
#include <vector>
#include "model.hpp"

using namespace swarm;
#define CHECK(c, ...) do { if (!(c)) { printf("FAIL: "); printf(__VA_ARGS__); printf("\n"); return 1; } } while (0)

static bool same_bits(const std::vector<float>& a, const std::vector<float>& b) { return a.size() == b.size() && !std::memcmp(a.data(), b.data(), a.size() * 4); }

int main() {
  std::mt19937 g(1);
  // ---- GELU: accuracy against double precision, and independence from chunking / alignment / threading
  {
    std::uniform_real_distribution<float> U(-12.f, 12.f);
    const size_t n = 100003;                       // odd length (masked tail) and big enough to be split over the pool
    std::vector<float> x(n), y(n), dy(n, 1.f);
    for (auto& v : x) v = U(g);
    const float special[] = {0.f, 1e-8f, -1e-8f, 30.f, -30.f, 100.f, -100.f, 1e4f, -1e4f};
    for (size_t i = 0; i < sizeof special / sizeof *special; i++) x[i] = special[i];
    act::gelu_forward(x.data(), y.data(), n); act::gelu_backward(x.data(), dy.data(), n);
    double ef = 0, eg = 0;
    for (size_t i = 0; i < n; i++) {
      double xd = x[i], th = std::tanh(0.7978845608028654 * (xd + 0.044715 * xd * xd * xd));
      double ref = 0.5 * xd * (1 + th), gref = 0.5 * (1 + th) + 0.5 * xd * (1 - th * th) * 0.7978845608028654 * (1 + 3 * 0.044715 * xd * xd);
      ef = std::max(ef, std::fabs(y[i] - ref) / std::max(1.0, std::fabs(ref))); eg = std::max(eg, std::fabs(dy[i] - gref) / std::max(1.0, std::fabs(gref)));
    }
    CHECK(ef < 3e-6 && eg < 3e-6, "gelu error too large: fwd %.3g grad %.3g", ef, eg);
    std::vector<float> y2(n), dy2(n, 1.f);
    { SerialScope s; act::gelu_forward(x.data(), y2.data(), n); act::gelu_backward(x.data(), dy2.data(), n); }
    CHECK(same_bits(y, y2) && same_bits(dy, dy2), "gelu: pool and inline results differ");
    for (size_t off : {1u, 3u, 15u, 17u}) {          // a different start / length changes which lanes are masked, never the value
      std::vector<float> z(1000); act::gelu_forward(&x[off], z.data(), z.size());
      CHECK(!std::memcmp(z.data(), &y[off], z.size() * 4), "gelu: offset %zu changes bits", off);
    }
    float one; for (int i = 0; i < 40; i++) { act::gelu_forward(&x[i], &one, 1); CHECK(std::memcmp(&one, &y[i], 4) == 0, "gelu: n=1 differs at %d", i); }
    printf("gelu: max rel error fwd %.2g grad %.2g vs double; bits independent of chunking, alignment and threads\n", ef, eg);
  }
  // ---- GEMM with a transposed operand == the plain GEMM on the explicitly transposed matrix, bit for bit (any shape, pool or inline)
  {
    struct Sh { int M, N, K; };
    int cases = 0;
    for (Sh sh : {Sh{8, 32, 16}, Sh{13, 70, 33}, Sh{64, 48, 100}, Sh{256, 256, 256}, Sh{300, 129, 2100}, Sh{5, 40, 30}, Sh{1, 17, 9}, Sh{1024, 256, 256}, Sh{17, 33, 1}, Sh{9, 16, 17}})
      for (int ta = 0; ta < 2; ta++) for (int tb = 0; tb < 2; tb++) for (int acc = 0; acc < 2; acc++) {
        const int M = sh.M, N = sh.N, K = sh.K;
        std::vector<float> A((size_t)M * K), B((size_t)K * N), C0((size_t)M * N);
        for (auto& v : A) v = (float)((int)(g() % 2001) - 1000) / 256.f;
        for (auto& v : B) v = (float)((int)(g() % 2001) - 1000) / 256.f;
        for (auto& v : C0) v = (float)((int)(g() % 2001) - 1000) / 64.f;
        std::vector<float> As = A, Bs = B;                       // storage layouts the kernel is given
        if (ta) for (int m = 0; m < M; m++) for (int k = 0; k < K; k++) As[(size_t)k * M + m] = A[(size_t)m * K + k];
        if (tb) for (int k = 0; k < K; k++) for (int n = 0; n < N; n++) Bs[(size_t)n * K + k] = B[(size_t)k * N + n];
        std::vector<float> ref = C0, got = C0, got2 = C0, got3 = C0;
        sgemm(A.data(), B.data(), ref.data(), M, N, K, acc);
        detail::gemm_generic(pool(), As.data(), ta, Bs.data(), tb, got3.data(), M, N, K, acc);   // the portable kernel (what a machine without AVX-512 runs)
        CHECK(same_bits(ref, got3), "the portable GEMM M=%d N=%d K=%d ta=%d tb=%d acc=%d differs from the vector one", M, N, K, ta, tb, acc);
        sgemm_ex(pool(), As.data(), ta, Bs.data(), tb, got.data(), M, N, K, acc);
        { SerialScope s; sgemm_ex(pool(), As.data(), ta, Bs.data(), tb, got2.data(), M, N, K, acc); }
        CHECK(same_bits(ref, got), "sgemm_ex M=%d N=%d K=%d ta=%d tb=%d acc=%d differs from the plain GEMM", M, N, K, ta, tb, acc);
        CHECK(same_bits(got, got2), "sgemm_ex M=%d N=%d K=%d ta=%d tb=%d acc=%d: pool != inline", M, N, K, ta, tb, acc);
        cases++;
      }
    printf("gemm: %d shape/transpose/accumulate combinations (A^T, B^T, tails, K > 2048) identical to GEMM on explicitly transposed operands, and the portable kernel gives the same bits\n", cases);
  }
  // ---- attention backward
  struct AC { int T, H, hd, KH; };   // KH: key/value heads (grouped-query attention); 0: one per query head
  for (AC ac : {AC{96, 4, 16, 0}, AC{128, 8, 32, 0}, AC{70, 2, 64, 0}, AC{33, 3, 48, 0}, AC{50, 2, 96, 0}, AC{20, 2, 128, 0}, AC{40, 2, 12, 0},
                AC{96, 4, 16, 2}, AC{128, 8, 32, 2}, AC{70, 4, 64, 1}, AC{33, 6, 48, 3}, AC{50, 4, 96, 2}, AC{40, 4, 12, 2}, AC{30, 4, 16, 1}}) {
    const int T = ac.T, H = ac.H, hd = ac.hd, d = H * hd, KH = ac.KH > 0 ? ac.KH : H, G = H / KH, kvd = KH * hd, rs = d + 2 * kvd; const float sc = 1.f / std::sqrt((float)hd);
    std::normal_distribution<float> N(0.f, 1.f);
    std::vector<float> qkv((size_t)T * rs), dO((size_t)T * d), pr((size_t)H * T * T, 0.f), o((size_t)T * d, 0.f);
    for (auto& v : qkv) v = N(g);
    for (auto& v : dO) v = N(g);
    for (int h = 0; h < H; h++) for (int t = 0; t < T; t++)
      attend_row(&qkv[(size_t)t * rs + h * hd], &qkv[d + (h / G) * hd], rs, &qkv[d + kvd + (h / G) * hd], rs, t, hd, sc, &pr[((size_t)h * T + t) * T], &o[(size_t)t * d + h * hd]);
    // double-precision reference
    std::vector<double> rq((size_t)T * d, 0), rk((size_t)T * kvd, 0), rv((size_t)T * kvd, 0);
    for (int h = 0; h < H; h++) for (int t = 0; t < T; t++) {
      const float* p = &pr[((size_t)h * T + t) * T]; std::vector<double> dp(t + 1); double sdp = 0;
      for (int u = 0; u <= t; u++) { double s = 0; for (int j = 0; j < hd; j++) s += (double)dO[(size_t)t * d + h * hd + j] * qkv[(size_t)u * rs + d + kvd + (h / G) * hd + j]; dp[u] = s; sdp += p[u] * s; }
      for (int u = 0; u <= t; u++) {
        double ds = p[u] * (dp[u] - sdp) * sc;
        for (int j = 0; j < hd; j++) {
          rq[(size_t)t * d + h * hd + j] += ds * qkv[(size_t)u * rs + d + (h / G) * hd + j];
          rk[(size_t)u * kvd + (h / G) * hd + j] += ds * qkv[(size_t)t * rs + h * hd + j];
          rv[(size_t)u * kvd + (h / G) * hd + j] += (double)p[u] * dO[(size_t)t * d + h * hd + j];
        }
      }
    }
    auto run = [&](bool generic, bool inline_) {
      std::vector<float> dS((size_t)H * T * T), out((size_t)T * rs, 12345.f);   // output must be fully overwritten
      att::Args A{qkv.data(), pr.data(), dO.data(), dS.data(), out.data(), T, H, d, hd, sc, ac.KH};
      if (inline_) { SerialScope s; att::backward(A, generic); } else att::backward(A, generic);
      return out;
    };
    auto fast = run(false, false), fast_inl = run(false, true), gen = run(true, false);
    for (int pass = 0; pass < 2; pass++) {
      const auto& out = pass ? gen : fast; double worst = 0, scale = 1e-9;
      for (size_t i = 0; i < rq.size(); i++) scale = std::max(scale, std::fabs(rq[i])); for (size_t i = 0; i < rk.size(); i++) scale = std::max({scale, std::fabs(rk[i]), std::fabs(rv[i])});
      for (int t = 0; t < T; t++) {
        for (int j = 0; j < d; j++) worst = std::max(worst, std::fabs(out[(size_t)t * rs + j] - rq[(size_t)t * d + j]));
        for (int j = 0; j < kvd; j++) { worst = std::max(worst, std::fabs(out[(size_t)t * rs + d + j] - rk[(size_t)t * kvd + j])); worst = std::max(worst, std::fabs(out[(size_t)t * rs + d + kvd + j] - rv[(size_t)t * kvd + j])); }
      }
      CHECK(worst < 2e-5 * scale + 1e-6, "attention backward (%s) T=%d H=%d KH=%d hd=%d: error %.3g (scale %.3g)", pass ? "portable" : "fast", T, H, KH, hd, worst, scale);
    }
    CHECK(same_bits(fast, fast_inl), "attention backward T=%d H=%d hd=%d: pool != inline", T, H, hd);
    CHECK(same_bits(fast, gen), "attention backward T=%d H=%d hd=%d: the vector kernels and the portable kernels differ in the last bits", T, H, hd);
  }
  puts("attention backward: AVX-512 and portable kernels match a double-precision reference, and each other bit for bit; pool == inline (bit-exact)");
  // ---- whole model at sizes where every parallel path engages: loss and ALL gradients identical on the pool and inline
  {
    Config c; c.vocab = 64; c.d = 256; c.layers = 2; c.heads = 8; c.ctx = 256; c.ff = 1024;   // ctx*d = 65536: every pooled path (elementwise, rms, gelu, attention, gemm) engages
    std::map<std::string, std::vector<float>> store;
    for (auto& s : model_specs(c)) store[s.name].assign(spec_numel(s), 0.f);
    Model m(c, [&](const std::string& n) { return store[n].data(); });
    m.init_random(5, 0.1f);
    std::vector<int> seq(c.ctx + 1); for (auto& t : seq) t = (int)(g() % c.vocab);
    auto grads = [&](bool inl) {
      m.zero_grads(); float loss;
      if (inl) { SerialScope s; loss = m.fwd_bwd(seq.data(), c.ctx, 1.f); } else loss = m.fwd_bwd(seq.data(), c.ctx, 1.f);
      std::vector<float> all{loss}; for (auto& [n, q] : m.p) all.insert(all.end(), q.g.begin(), q.g.end());
      return all;
    };
    auto a = grads(false), b = grads(true), a2 = grads(false);
    CHECK(same_bits(a, b), "fwd_bwd: pool != inline");
    CHECK(same_bits(a, a2), "fwd_bwd: not repeatable (workspace reuse changes results)");
    printf("fwd_bwd at d=%d ff=%d ctx=%d: loss %.4f; loss and all %zu gradient values identical on the pool, inline, and on a repeat\n", c.d, c.ff, c.ctx, a[0], a.size() - 1);
  }
  puts("all kernel tests passed");
}
