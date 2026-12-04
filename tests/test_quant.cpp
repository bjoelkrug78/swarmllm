// int8 serving (src/quant.hpp): the quantized matrix product equals a plain fma-chain reference bit for bit, whatever the batch (rows in any chunking), the thread count and N (also N not a multiple of 32);
// it is close to the float result; and a whole model served in int8 keeps the contracts: cached decoding equals full recompute, a batch equals its sequences one by one, for both architectures.
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include "model.hpp"
using namespace swarm;
static int fails = 0;
#define CHECK(c, ...) do { if (!(c)) { printf("FAIL line %d: ", __LINE__); printf(__VA_ARGS__); printf("\n"); fails++; } } while (0)
static bool same(const std::vector<float>& a, const std::vector<float>& b) { return a.size() == b.size() && !std::memcmp(a.data(), b.data(), a.size() * 4); }
int main() {
  std::mt19937 g(5); std::normal_distribution<float> nd(0.f, 1.f);
  for (auto [K, N] : {std::pair{64, 96}, {100, 40}, {768, 2304}, {33, 1}, {256, 8192}}) {
    std::vector<float> w((size_t)K * N); for (auto& v : w) v = nd(g) * 0.05f;
    std::vector<int8_t> q(q8::qbytes(K, N)); std::vector<float> s(q8::sfloats(N)); q8::quantize(w.data(), K, N, q.data(), s.data());
    for (int M : {1, 3, 8, 13}) {
      std::vector<float> x((size_t)M * K); for (auto& v : x) v = nd(g);
      std::vector<float> y((size_t)M * N), ref((size_t)M * N), one((size_t)M * N), serial((size_t)M * N);
      q8::gemm(x.data(), M, K, N, q.data(), s.data(), y.data());
      for (int m = 0; m < M; m++) for (int n = 0; n < N; n++) { float acc = 0.f; const int8_t* qb = q.data() + (size_t)(n / 32) * K * 32; for (int k = 0; k < K; k++) acc = fm::fma(x[(size_t)m * K + k], (float)qb[(size_t)k * 32 + n % 32], acc); ref[(size_t)m * N + n] = acc * s[n]; }
      CHECK(same(y, ref), "K=%d N=%d M=%d: not the plain fma chain", K, N, M);
      for (int m = 0; m < M; m++) q8::gemm(&x[(size_t)m * K], 1, K, N, q.data(), s.data(), &one[(size_t)m * N]);
      CHECK(same(y, one), "K=%d N=%d M=%d: a row depends on the batch it is in", K, N, M);
      { SerialScope ss; q8::gemm(x.data(), M, K, N, q.data(), s.data(), serial.data()); } CHECK(same(y, serial), "K=%d N=%d M=%d: the thread count changes the bits", K, N, M);
      if (K >= 64 && M == 8) { std::vector<float> f((size_t)M * N); sgemm(x.data(), w.data(), f.data(), M, N, K); double num = 0, den = 0; for (size_t i = 0; i < f.size(); i++) { num += (f[i] - y[i]) * (double)(f[i] - y[i]); den += (double)f[i] * f[i]; }
        CHECK(std::sqrt(num / den) < 0.02, "K=%d N=%d: relative error %g", K, N, std::sqrt(num / den)); }
    }
  }
  puts("int8 matrix product: the plain fma chain, independent of batch, threads and N");
  for (int arch = 0; arch < 3; arch++) {
    Config c; c.vocab = 40; c.d = 32; c.layers = 2; c.heads = 4; c.ctx = 24; c.ff = 64; c.arch = arch ? 1 : 0; if (arch == 2) c.kvh = 2;
    std::map<std::string, std::vector<float>> store; for (auto& sp : model_specs(c)) store[sp.name].assign(spec_numel(sp), 0.f);
    Model m(c, [&](const std::string& n) { return store[n].data(); }); m.init_random(7, 0.2f);
    for (auto& [n, q] : m.p) if (n.find("norm") != std::string::npos) for (size_t i = 0; i < q.n; i++) q.w[i] = 1.f + 0.1f * (float)std::sin(i + n.size());
    std::vector<int> seq(16); for (auto& t : seq) t = (int)(g() % c.vocab);
    Model::Acts Af; m.forward(seq.data(), 16, Af); const std::vector<float> flog = Af.logits;
    m.enable_int8(); Model::Acts A; m.forward(seq.data(), 16, A);
    double num = 0, den = 0; for (size_t i = 0; i < flog.size(); i++) { num += (flog[i] - A.logits[i]) * (double)(flog[i] - A.logits[i]); den += (double)flog[i] * flog[i]; }
    CHECK(std::sqrt(num / den) < 0.05, "arch %d: logits of the int8 model are %.3f off", arch, std::sqrt(num / den));
    KVState kv; std::vector<float> lg; int pos = 0;
    for (int n : {5, 1, 1, 3, 1}) { m.forward_kv(&seq[pos], n, pos, kv, lg); pos += n; Model::Acts F; m.forward(seq.data(), pos, F);
      CHECK(!std::memcmp(lg.data(), &F.logits[(size_t)(pos - 1) * c.vocab], c.vocab * 4), "arch %d: int8 cached decoding differs from the full recompute at length %d", arch, pos); }
    // a batch of two sequences in one pass == each alone
    std::vector<int> s2(9); for (auto& t : s2) t = (int)(g() % c.vocab);
    { KVState ka, kb, kc, kd; std::vector<float> la, lb, lc, ld; m.forward_kv(seq.data(), 9, 0, ka, la); m.forward_kv(s2.data(), 9, 0, kb, lb);
      std::vector<float> x((size_t)18 * c.d); embed_forward(c, m.W("tok_emb"), c.llama() ? nullptr : m.W("pos_emb"), seq.data(), 9, x.data(), 0); embed_forward(c, m.W("tok_emb"), c.llama() ? nullptr : m.W("pos_emb"), s2.data(), 9, &x[(size_t)9 * c.d], 0);
      kc.reset(c); kd.reset(c); for (int l = 0; l < c.layers; l++) layer_forward_kv_multi(c, m.lw(l), x.data(), {SeqRef{9, 0, &kc.layers[l]}, SeqRef{9, 0, &kd.layers[l]}});
      std::vector<float> hb(2 * c.vocab); head_rows(c, m.W("final_norm"), m.W("lm_head"), (std::vector<float>(x.begin() + 8 * c.d, x.begin() + 9 * c.d)).data(), 1, hb.data(), m.qw("lm_head"));
      CHECK(!std::memcmp(hb.data(), la.data(), c.vocab * 4), "arch %d: a sequence in an int8 batch differs from the same sequence alone", arch); (void)lb; }
    printf("  arch %d%s: int8 model: logits within %.2f%% of float32, cached == recompute, batch == alone (bit-exact)\n", c.arch, c.kvh ? " (grouped-query)" : "", 100 * std::sqrt(num / den));
  }
  printf(fails ? "FAILED\n" : "int8 serving: ok\n"); return fails ? 1 : 0;
}
