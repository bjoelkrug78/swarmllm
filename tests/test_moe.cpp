// Upcycling: E copies of a dense MLP behind ANY router compute what the dense MLP computed (to rounding); with noise on the copies, nearly; the router really spreads the tokens; routing is deterministic.
#include <cstdio>
#include <set>
#include "../src/moe.hpp"
using namespace swarm;
int main() {
  int fails = 0;
  for (int arch : {0, 1}) for (int E : {4, 8}) for (int k : {1, 2}) for (float noise : {0.f, 0.01f}) {
    Config c; c.vocab = 32; c.d = 24; c.layers = 1; c.heads = 4; c.ctx = 8; c.ff = 40; c.arch = arch;
    TensorMap dense; for (const char* p : {"w1", "w3", "w2"}) { if (!arch && std::string(p) == "w3") continue; const std::string n = lname(0, p); dense[n].assign((size_t)c.d * c.ff, 0.f); init_tensor(c, n, dense[n].data(), dense[n].size(), 3, 0.1f); }
    TensorMap up = moe::upcycle_block(c, 0, E, dense, true, noise, 0.5f, 9);
    std::vector<moe::Expert> ex; for (int e = 0; e < E; e++) { const std::string b = "l0.e" + std::to_string(e) + "."; ex.push_back({up.at(b + "w1").data(), arch ? up.at(b + "w3").data() : nullptr, up.at(b + "w2").data()}); }
    uint64_t r = 12345; std::set<int> seen; double md = 0, mx = 0;
    for (int t = 0; t < 64; t++) {
      std::vector<float> x(c.d); for (auto& v : x) v = (float)((int64_t)(detail::widen_mix(r) % 2000) - 1000) / 500.f;
      std::vector<float> yd(c.d), ym(c.d); int ch[2];
      moe::mlp_row(c, x.data(), dense.at("l0.w1").data(), arch ? dense.at("l0.w3").data() : nullptr, dense.at("l0.w2").data(), yd.data());
      moe::mlp_row(c, E, k, x.data(), up.at("l0.router").data(), ex, ym.data(), ch); for (int j = 0; j < k; j++) seen.insert(ch[j]);
      for (int i = 0; i < c.d; i++) { md = std::max(md, (double)std::fabs(yd[i] - ym[i])); mx = std::max(mx, (double)std::fabs(yd[i])); }
    }
    const double lim = noise == 0 ? 1e-5 : 0.1; const bool ok = md <= lim * std::max(1.0, mx) && (int)seen.size() >= std::min(E, 2) + 1;
    printf("arch %d, %d experts, top-%d, noise %.2f: max difference %.2e (outputs up to %.2f), %zu different experts used %s\n", arch, E, k, noise, md, mx, seen.size(), ok ? "ok" : "FAIL"); fails += !ok;
  }
  { float lg[4] = {1, 1, 1, 1}; int idx[2]; float g[2]; moe::route(lg, 4, 2, idx, g); const bool ok = idx[0] == 0 && idx[1] == 1 && g[0] == 0.5f && g[1] == 0.5f; printf("ties go to the lower index with equal gates: %s\n", ok ? "ok" : "FAIL"); fails += !ok; }
  printf(fails ? "FAIL\n" : "PASS\n"); return fails != 0;
}
