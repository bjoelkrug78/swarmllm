// Growing a model whose experts are in GROUP SHARDS (Config::egroup): a new block in the middle, a wider MLP, a wider d. Depth and MLP width keep the logits bit for bit; width nearly. And what a worker
// computes shard by shard (grow_shard_tensors) is what the offline whole-model grow computes (grow_tensors).
#include <cmath>
#include <cstdio>
#include <cstring>
#include "../src/grow.hpp"
using namespace swarm;
static TensorMap make(const Config& c, uint64_t seed) { TensorMap st; for (auto& s : model_specs(c)) { st[s.name].assign(spec_numel(s), 0.f); init_tensor(c, s.name, st[s.name].data(), st[s.name].size(), seed, 0.1f); } return st; }
static std::vector<float> logits(const Config& c, TensorMap& st, const std::vector<int>& t) { Model m(c, [&](const std::string& n) { return st.at(n).data(); }); Model::Acts A; m.forward(t.data(), (int)t.size(), A); return A.logits; }
int main() {
  int fails = 0; std::vector<int> toks; for (int i = 0; i < 12; i++) toks.push_back((i * 5 + 1) % 32);
  struct Case { const char* name; int arch, kvh; };
  for (Case cs : {Case{"arch 0", 0, 0}, Case{"arch 1 + GQA", 1, 2}}) {
    Config oc; oc.vocab = 32; oc.d = 16; oc.layers = 2; oc.heads = 4; oc.ctx = 16; oc.ff = 24; oc.arch = cs.arch; oc.kvh = cs.kvh; oc.experts = 4; oc.topk = 2; oc.egroup = 2;
    TensorMap old = make(oc, 5); const auto base = logits(oc, old, toks);
    struct G { const char* what; GrowSpec g; bool exact; };
    GrowSpec a; a.add_layers = 1; a.at = 1; GrowSpec b; b.new_ff = 40; GrowSpec w; w.widen = 2;
    for (G t : {G{"a new block in the middle", a, true}, G{"a wider MLP (ff 24 -> 40)", b, true}, G{"a wider d (x2)", w, false}}) {
      const Config nc = grown_config(oc, t.g); TensorMap gw = grow_tensors(oc, t.g, old, true, 7);
      bool names = true; for (auto& s : model_specs(nc)) if (!gw.count(s.name) || gw.at(s.name).size() != spec_numel(s)) names = false;
      const auto lg = logits(nc, gw, toks); double md = 0; for (size_t i = 0; i < lg.size(); i++) md = std::max(md, (double)std::fabs(lg[i] - base[i]));
      const bool same = lg.size() == base.size() && (t.exact ? memcmp(lg.data(), base.data(), lg.size() * 4) == 0 : md < 0.05);
      bool shards_ok = true;   // the worker's way: one shard at a time (not for a new block: the master creates those shards)
      if (!t.g.add_layers) for (auto& sh : shard_names(nc)) { TensorMap os; for (auto& sp : shard_specs(oc, sh)) os[sp.name] = old.at(sp.name); if (shard_specs(oc, sh).empty()) continue;
        TensorMap gs = grow_shard_tensors(oc, nc, sh, os, true, 7); for (auto& [n, v] : gs) if (v.size() != gw.at(n).size() || memcmp(v.data(), gw.at(n).data(), v.size() * 4) != 0) shards_ok = false; }
      const bool ok = names && same && shards_ok; printf("%-14s %-28s every tensor present: %s, logits %s (max diff %.2e), per-shard grow equals whole-model grow: %s  %s\n", cs.name, t.what, names ? "yes" : "NO", t.exact ? (same ? "bit-identical" : "DIFFER") : (same ? "close" : "FAR"), md, t.g.add_layers ? "n/a" : shards_ok ? "yes" : "NO", ok ? "ok" : "FAIL"); fails += !ok;
    }
  }
  // experts inside the blocks move into group shards: the same function, bit for bit; per-shard conversion equals the whole-model one
  for (Case cs : {Case{"arch 0", 0, 0}, Case{"arch 1 + GQA", 1, 2}}) {
    Config oc; oc.vocab = 32; oc.d = 16; oc.layers = 2; oc.heads = 4; oc.ctx = 16; oc.ff = 24; oc.arch = cs.arch; oc.kvh = cs.kvh; oc.experts = 5; oc.topk = 2;
    TensorMap old = make(oc, 5); const auto base = logits(oc, old, toks); GrowSpec g; g.expert_group = 2; const Config nc = grown_config(oc, g); TensorMap gw = grow_tensors(oc, g, old, true, 7);
    const auto lg = logits(nc, gw, toks); const bool same = lg.size() == base.size() && memcmp(lg.data(), base.data(), lg.size() * 4) == 0;
    bool shards_ok = true; for (auto& sh : shard_names(nc)) { TensorMap os; const std::string src = shard_is_group(sh) ? "l" + std::to_string(atoi(sh.c_str() + 1)) : sh;   // a group's tensors come from its block's old shard
      for (auto& sp : shard_specs(oc, src)) os[sp.name] = old.at(sp.name); TensorMap gs = grow_shard_tensors(oc, nc, sh, os, true, 7); for (auto& [n, v] : gs) if (v.size() != gw.at(n).size() || memcmp(v.data(), gw.at(n).data(), v.size() * 4) != 0) shards_ok = false; }
    const bool ok = same && shards_ok && shard_names(nc).size() == 2 + 2 * (1 + nc.groups()); printf("%-14s experts into group shards (5 experts, groups of 2 -> %d groups): logits %s, per shard = whole model: %s  %s\n", cs.name, nc.groups(), same ? "bit-identical" : "DIFFER", shards_ok ? "yes" : "NO", ok ? "ok" : "FAIL"); fails += !ok;
  }
  printf(fails ? "FAIL\n" : "PASS\n"); return fails != 0;
}
