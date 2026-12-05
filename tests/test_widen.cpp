// A model widened by a factor k answers (nearly) like the old one: exactly in real numbers, to rounding in float32 without noise, a little off with noise. Both architectures, grouped-query attention too.
#include <cmath>
#include <cstdio>
#include <map>
#include "../src/widen.hpp"
using namespace swarm;
static void run(const Config& c, TensorMap& st, const std::vector<int>& toks, std::vector<float>& logits) {   // logits of the last position
  Model m(c, [&](const std::string& n) { return st.at(n).data(); }); KVState kv; kv.reset(c); m.forward_kv(toks.data(), (int)toks.size(), 0, kv, logits);
}
int main() {
  int fails = 0;
  struct Case { const char* name; int arch, kvh, experts; };
  for (Case cs : {Case{"arch 0", 0, 0, 0}, Case{"arch 1 (RoPE, SwiGLU)", 1, 0, 0}, Case{"arch 1 + GQA", 1, 2, 0}, Case{"arch 0 + 4 experts top-2", 0, 0, 4}, Case{"arch 1 + GQA + 4 experts top-2", 1, 2, 4}}) for (int k : {2, 4}) for (float noise : {0.f, 0.01f}) {
    Config c; c.vocab = 64; c.d = 32; c.layers = 2; c.heads = 4; c.ctx = 16; c.ff = 64; c.arch = cs.arch; c.kvh = cs.kvh; c.experts = cs.experts; c.topk = cs.experts ? 2 : 0;
    TensorMap st; for (auto& s : model_specs(c)) { st[s.name].assign(spec_numel(s), 0.f); init_tensor(c, s.name, st[s.name].data(), st[s.name].size(), 5); }
    for (auto& [n, v] : st) if (n.find("norm") != std::string::npos) for (size_t i = 0; i < v.size(); i++) v[i] = 1.f + 0.1f * (float)(i % 5);   // gains that are not all 1
    std::vector<int> toks; for (int i = 0; i < 12; i++) toks.push_back((i * 7 + 3) % c.vocab);
    std::vector<float> a, b; run(c, st, toks, a);
    const Config nc = widened_config(c, k); TensorMap ns = widen_tensors(c, k, st, true, noise); run(nc, ns, toks, b);
    double md = 0, mx = 0; for (size_t i = 0; i < a.size(); i++) { md = std::max(md, (double)std::fabs(a[i] - b[i])); mx = std::max(mx, (double)std::fabs(a[i])); }
    const double lim = noise == 0 ? 1e-4 : 0.2; const bool ok = a.size() == b.size() && md <= lim * std::max(1.0, mx);
    printf("%s x%d noise %.2f: max logit difference %.2e (logits up to %.2f) %s\n", cs.name, k, noise, md, mx, ok ? "ok" : "FAIL"); fails += !ok;
  }
  printf(fails ? "FAIL\n" : "PASS\n"); return fails != 0;
}
