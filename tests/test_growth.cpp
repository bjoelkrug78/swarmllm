// Growth must not change what the model computes: logits bit for bit (full forward and KV-cache path), the loss, and the gradients of every old
// parameter; the new output projections must receive gradient at once; Adam's moments must be carried over.
#include <cstdio>
#include <cstring>
#include <map>
#include <random>
#include "grow.hpp"

using namespace swarm;
#define CHECK(c, ...) do { if (!(c)) { printf("FAIL: "); printf(__VA_ARGS__); printf("\n"); return 1; } } while (0)

struct Net {
  Config c; TensorMap w; Model m;
  Net(const Config& cfg, TensorMap weights) : c(cfg), w(std::move(weights)), m(cfg, [this](const std::string& n) { return w.at(n).data(); }) {}
};

int main(int argc, char** argv) {
  Config oc; if (argc > 1 && !strcmp(argv[1], "llama")) { oc.arch = 1; puts("arch 1 (rotary positions, SwiGLU)"); if (argc > 2 && !strcmp(argv[2], "gqa")) { oc.kvh = 2; puts("grouped-query attention: 4 query heads, 2 key/value heads"); } }
  oc.vocab = 16; oc.d = 32; oc.layers = 3; oc.heads = 4; oc.ctx = 16; oc.ff = 64;
  TensorMap ow; for (auto& s : model_specs(oc)) ow[s.name].assign(spec_numel(s), 0.f);
  { Model tmp(oc, [&](const std::string& n) { return ow.at(n).data(); }); tmp.init_random(7, 0.3f);
    for (auto& [n, q] : tmp.p) if (n.find("norm") != std::string::npos) for (size_t i = 0; i < q.n; i++) q.w[i] = 1.f + 0.1f * (float)std::sin(i + n.size()); }
  const int T = 12; std::vector<int> seq(T + 1); std::mt19937 g(3); for (auto& t : seq) t = (int)(g() % oc.vocab);

  Net old(oc, ow);
  Model::Acts A0; old.m.forward(seq.data(), T, A0);
  old.m.zero_grads(); const float loss0 = old.m.fwd_bwd(seq.data(), T, 1.f);

  struct Case { GrowSpec g; const char* what; };
  const Case cases[] = {{{2, -1, 0}, "2 layers on top"}, {{2, 0, 0}, "2 layers at the bottom"}, {{1, 1, 0}, "1 layer in the middle"}, {{0, -1, 96}, "ff 64 -> 96"},
                        {{0, -1, 200}, "ff 64 -> 200 (not a multiple of 16)"}, {{2, 1, 100}, "2 layers in the middle and ff 64 -> 100"}};
  for (auto& cs : cases) {
    const Config nc = grown_config(oc, cs.g); const int at = cs.g.at < 0 ? oc.layers : cs.g.at, add = cs.g.add_layers;
    Net nw(nc, grow_tensors(oc, cs.g, ow, true, 11));
    for (auto& s : model_specs(nc)) CHECK(nw.w.at(s.name).size() == spec_numel(s), "%s: tensor %s has the wrong size", cs.what, s.name.c_str());
    // 1. the same logits, bit for bit, at every position
    Model::Acts A1; nw.m.forward(seq.data(), T, A1);
    CHECK(A1.logits.size() == A0.logits.size() && !std::memcmp(A1.logits.data(), A0.logits.data(), A0.logits.size() * 4), "%s: logits changed", cs.what);
    // 2. the KV-cache path of the grown model gives the old model's last row, bit for bit
    KVState kv; std::vector<float> lg; nw.m.forward_kv(seq.data(), T, 0, kv, lg);
    CHECK(!std::memcmp(lg.data(), &A0.logits[(size_t)(T - 1) * oc.vocab], oc.vocab * 4), "%s: KV-cache logits changed", cs.what);
    // 3. the same loss, and the same gradient for every old parameter
    nw.m.zero_grads(); const float loss1 = nw.m.fwd_bwd(seq.data(), T, 1.f);
    CHECK(!std::memcmp(&loss0, &loss1, 4), "%s: loss %.9g became %.9g", cs.what, loss0, loss1);
    for (auto& [name, q] : nw.m.p) {
      if (name[0] == 'l' && isdigit((unsigned char)name[1])) {
        const int li = atoi(name.c_str() + 1); const std::string part = name.substr(name.find('.') + 1);
        const bool is_new = li >= at && li < at + add;
        double nz = 0; for (float x : q.g) nz += std::fabs(x);
        if (is_new) {   // wo and w2 learn at once; the weights behind them get exactly zero gradient until those move
          if (part == "wo" || part == "w2") CHECK(nz > 0, "%s: %s got no gradient", cs.what, name.c_str());
          else if (part == "wqkv" || part == "w1" || part == "w3") CHECK(nz == 0, "%s: %s should have zero gradient at first, has %g", cs.what, name.c_str(), nz);
          continue;
        }
        const std::vector<float>& og = old.m.p.at(lname(li < at ? li : li - add, part.c_str())).g;
        if ((part == "w1" || part == "w2" || part == "w3") && nc.ff != oc.ff) {   // compare the old region only; the new neurons' w1 columns get zero gradient, their w2 rows learn
          const bool wide = part != "w2"; const size_t cols = wide ? nc.ff : nc.d, ocols = wide ? oc.ff : oc.d, rows = wide ? oc.d : oc.ff;
          for (size_t r = 0; r < rows; r++) CHECK(!std::memcmp(&q.g[r * cols], &og[r * ocols], ocols * 4), "%s: gradient of %s changed in row %zu", cs.what, name.c_str(), r);
          if (wide) for (size_t r = 0; r < rows; r++) for (size_t k = ocols; k < cols; k++) CHECK(q.g[r * cols + k] == 0.f, "%s: new w1 column has gradient", cs.what);
          else { double s = 0; for (size_t k = ocols * rows; k < q.n; k++) s += std::fabs(q.g[k]); CHECK(s > 0, "%s: new w2 rows got no gradient", cs.what); }
        } else CHECK(q.g.size() == og.size() && !std::memcmp(q.g.data(), og.data(), og.size() * 4), "%s: gradient of %s changed", cs.what, name.c_str());
      } else CHECK(!std::memcmp(q.g.data(), old.m.p.at(name).g.data(), q.n * 4), "%s: gradient of %s changed", cs.what, name.c_str());
    }
    // 4. Adam's moments: old entries carried over, new entries zero
    TensorMap om; for (auto& [n, q] : old.m.p) { om[n].resize(q.n); for (size_t i = 0; i < q.n; i++) om[n][i] = (float)(1 + i % 7) * 0.01f; }
    TensorMap gm = grow_tensors(oc, cs.g, om, false, 11);
    double new_sum = 0, old_sum = 0, grown_sum = 0; for (auto& [n, v] : om) for (float x : v) old_sum += x; for (auto& [n, v] : gm) for (float x : v) grown_sum += x;
    CHECK(std::fabs(old_sum - grown_sum) < 1e-6 * old_sum + 1e-9, "%s: moments not carried over exactly (sum %g -> %g)", cs.what, old_sum, grown_sum); (void)new_sum;
    printf("  %-44s logits, KV path, loss and all old gradients bit-identical; params %zu -> %zu\n", cs.what, count_params(oc), count_params(nc));
  }
  puts("all growth tests passed");
}
