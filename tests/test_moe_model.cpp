// The mixture of experts inside Model: an upcycled dense model gives the dense model's logits; the KV (serving) path gives the full forward's bits; the gradients are right (finite differences, with and
// without the load-balancing term); a few steps of training lower the loss.
#include <cmath>
#include <cstdio>
#include "../src/moe.hpp"
using namespace swarm;
static TensorMap make(const Config& c, uint64_t seed) { TensorMap st; for (auto& s : model_specs(c)) { st[s.name].assign(spec_numel(s), 0.f); init_tensor(c, s.name, st[s.name].data(), st[s.name].size(), seed, 0.08f); } return st; }
static std::vector<float> logits_full(const Config& c, TensorMap& st, const std::vector<int>& t) { Model m(c, [&](const std::string& n) { return st.at(n).data(); }); Model::Acts A; m.forward(t.data(), (int)t.size(), A); return std::vector<float>(A.logits.end() - c.vocab, A.logits.end()); }
static std::vector<float> logits_kv(const Config& c, TensorMap& st, const std::vector<int>& t) { Model m(c, [&](const std::string& n) { return st.at(n).data(); }); KVState kv; kv.reset(c); std::vector<float> lg; m.forward_kv(t.data(), (int)t.size(), 0, kv, lg); return lg; }
int main() {
  int fails = 0; auto check = [&](bool ok, const char* what, double v) { printf("  %-62s %s (%.3g)\n", what, ok ? "ok" : "FAIL", v); fails += !ok; };
  std::vector<int> toks; for (int i = 0; i < 12; i++) toks.push_back((i * 5 + 1) % 32);
  for (int arch : {0, 1}) {
    printf("arch %d\n", arch);
    Config dc; dc.vocab = 32; dc.d = 16; dc.layers = 2; dc.heads = 4; dc.ctx = 16; dc.ff = 24; dc.arch = arch; Config mc = dc; mc.experts = 4; mc.topk = 2;
    TensorMap dense = make(dc, 5), moe = make(mc, 6);
    for (auto& [n, v] : moe) if (dense.count(n)) v = dense.at(n);   // everything that exists in both
    for (int l = 0; l < dc.layers; l++) { TensorMap up = moe::upcycle_block(dc, l, mc.experts, dense, true, 0.f, 0.3f, 7); for (auto& [n, v] : up) moe[n] = v; }
    const auto a = logits_full(dc, dense, toks), b = logits_full(mc, moe, toks); double md = 0; for (size_t i = 0; i < a.size(); i++) md = std::max(md, (double)std::fabs(a[i] - b[i]));
    check(md < 1e-5, "upcycled model's logits equal the dense model's", md);
    const auto k = logits_kv(mc, moe, toks); bool same = k.size() == b.size() && memcmp(k.data(), b.data(), b.size() * 4) == 0; check(same, "KV path logits are bit-identical to the full forward", same ? 0 : 1);
    { // int8 serving: experts quantized too; the answer stays close, and the KV path stays bit-identical to the full forward
      TensorMap w = make(mc, 21); Model m(mc, [&](const std::string& n) { return w.at(n).data(); }); Model::Acts A; m.forward(toks.data(), (int)toks.size(), A); std::vector<float> f(A.logits.end() - mc.vocab, A.logits.end());
      m.enable_int8(); Model::Acts A2; m.forward(toks.data(), (int)toks.size(), A2); std::vector<float> q(A2.logits.end() - mc.vocab, A2.logits.end()); KVState kv; kv.reset(mc); std::vector<float> lk; m.forward_kv(toks.data(), (int)toks.size(), 0, kv, lk);
      double md = 0, mx = 0; for (int i = 0; i < mc.vocab; i++) { md = std::max(md, (double)std::fabs(f[i] - q[i])); mx = std::max(mx, (double)std::fabs(f[i])); }
      check(md < 0.05 * std::max(1.0, mx) && md > 0, "int8 experts: logits close to float32 (and not identical)", md); check(lk.size() == q.size() && memcmp(lk.data(), q.data(), q.size() * 4) == 0, "int8: KV path bit-identical to the full forward", 0); }
    // gradients: finite differences of the loss (+ the balancing term when asked)
    for (float aux : {0.f, 0.05f}) {
      g_moe_aux = aux; TensorMap w = make(mc, 11); Model m(mc, [&](const std::string& n) { return w.at(n).data(); }); std::vector<int> seq(toks.begin(), toks.begin() + 9);
      auto total = [&]() { Model::Acts A; m.forward(seq.data(), 8, A); double l = ce_loss_grad(A.logits.data(), seq.data() + 1, 8, mc.vocab, 0.f, nullptr) / 8;
        if (aux > 0) for (int li = 0; li < mc.layers; li++) { const MoeAct& ma = A.L[li].moe; const int E = mc.experts, R = 8; std::vector<double> P(E, 0.0), f(E, 0.0);
          for (int r = 0; r < R; r++) { double mx = -1e30, sum = 0; for (int e = 0; e < E; e++) mx = std::max(mx, (double)ma.logits[r * E + e]); for (int e = 0; e < E; e++) sum += std::exp(ma.logits[r * E + e] - mx); for (int e = 0; e < E; e++) P[e] += std::exp(ma.logits[r * E + e] - mx) / sum / R; }
          for (int e = 0; e < E; e++) f[e] = (double)ma.rows[e].size() / (R * mc.topk); double a2 = 0; for (int e = 0; e < E; e++) a2 += f[e] * P[e]; l += aux * E * a2; }
        return l; };
      m.zero_grads(); m.fwd_bwd(seq.data(), 8, 1.f);
      double worst = 0; int nchk = 0;
      for (const char* nm : {"l0.router", "l1.router", "l0.e1.w1", "l1.e2.w2", "l0.e3.w2", "l1.e0.w1", "l0.wqkv", "tok_emb"}) {
        auto& q = m.p.at(nm); for (int rep = 0; rep < 4; rep++) {
          const size_t i = (size_t)(rep * 37 + 3) % q.n; const float old = q.w[i], eps = 2e-3f; q.w[i] = old + eps; const double lp = total(); q.w[i] = old - eps; const double lm = total(); q.w[i] = old;
          const double fd = (lp - lm) / (2 * eps), an = q.g[i]; if (std::fabs(fd) < 1e-5 && std::fabs(an) < 1e-5) continue; nchk++; worst = std::max(worst, std::fabs(fd - an) / std::max(1e-3, std::max(std::fabs(fd), std::fabs(an)))); }
      }
      char buf[100]; snprintf(buf, sizeof buf, "gradients match finite differences (balancing weight %.2f, %d checked)", aux, nchk); check(nchk >= 6 && worst < 0.08, buf, worst);
    }
    { TensorMap w = make(mc, 11); Model m(mc, [&](const std::string& n) { return w.at(n).data(); }); std::vector<int> seq(toks.begin(), toks.begin() + 9); std::vector<float> g0;
      g_moe_aux = 0.f; m.zero_grads(); m.fwd_bwd(seq.data(), 8, 1.f); g0 = m.p.at("l0.router").g; g_moe_aux = 0.5f; m.zero_grads(); m.fwd_bwd(seq.data(), 8, 1.f);
      double dd = 0; for (size_t i = 0; i < g0.size(); i++) dd = std::max(dd, (double)std::fabs(g0[i] - m.p.at("l0.router").g[i])); check(dd > 1e-4, "the balancing term changes the router's gradient", dd); }
    g_moe_aux = 0.01f;
    { TensorMap w = make(mc, 13); Model m(mc, [&](const std::string& n) { return w.at(n).data(); }); std::vector<std::vector<int>> batch; for (int b = 0; b < 4; b++) { std::vector<int> s; for (int i = 0; i < 13; i++) s.push_back((i * (b + 2) + b) % 32); batch.push_back(s); }
      double first = 0, last = 0; for (int it = 0; it < 40; it++) { m.zero_grads(); const double l = m.fwd_bwd_groups(batch, 12, 1) / 4; if (!it) first = l; last = l; m.adam_step(3e-3f); }
      check(last < first - 0.3, "40 training steps lower the loss", first - last); }
  }
  printf(fails ? "FAIL\n" : "PASS\n"); return fails != 0;
}
