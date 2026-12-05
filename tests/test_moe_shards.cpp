// Experts in GROUP SHARDS (Config::egroup): a block run as a chain of hops - the block's shard (attention, router), then each group shard on "another node", the open record serialised between hops -
// must give the bits of the same model run in one process: the logits, the loss, and EVERY gradient. Forward and backward, both architectures, grouped-query attention, top-1 and top-2.
#include <cstdio>
#include <cstring>
#include "../src/moe.hpp"
using namespace swarm;
int main() {
  int fails = 0;
  struct Case { const char* name; int arch, kvh, E, K, G; };
  for (Case cs : {Case{"arch 0, 6 experts top-2, groups of 2", 0, 0, 6, 2, 2}, Case{"arch 1, 6 experts top-2, groups of 4 (uneven)", 1, 0, 6, 2, 4}, Case{"arch 1 + GQA, 4 experts top-1, groups of 1", 1, 2, 4, 1, 1}}) {
    Config c; c.vocab = 32; c.d = 16; c.layers = 2; c.heads = 4; c.ctx = 16; c.ff = 24; c.arch = cs.arch; c.kvh = cs.kvh; c.experts = cs.E; c.topk = cs.K; c.egroup = cs.G;
    TensorMap st; for (auto& s : model_specs(c)) { st[s.name].assign(spec_numel(s), 0.f); init_tensor(c, s.name, st[s.name].data(), st[s.name].size(), 5, 0.1f); }
    const int T = 10; std::vector<int> seq(T + 1); for (int i = 0; i <= T; i++) seq[i] = (i * 7 + 2) % c.vocab; const float scale = 0.5f;
    // ---- one process
    Model m(c, [&](const std::string& n) { return st.at(n).data(); }); Model::Acts A; m.forward(seq.data(), T, A); m.zero_grads(); const float loss1 = m.fwd_bwd(seq.data(), T, scale);
    // ---- the chain
    TensorMap gr; for (auto& s : model_specs(c)) gr[s.name].assign(spec_numel(s), 0.f);
    auto getf = [&](const std::string& n) { return (const float*)st.at(n).data(); }; auto getq = [](const std::string&) { return QW{}; }; auto getg = [&](const std::string& n) { return gr.at(n).data(); };
    const int d = c.d, K = c.topk, G = c.groups(); std::vector<float> x((size_t)T * d); embed_forward(c, st.at("tok_emb").data(), c.llama() ? nullptr : st.at("pos_emb").data(), seq.data(), T, x.data());
    std::vector<LayerAct> acts(c.layers); std::vector<std::vector<MoeAct>> gm(c.layers, std::vector<MoeAct>(G)); std::vector<std::vector<std::vector<float>>> gxn2(c.layers, std::vector<std::vector<float>>(G));
    for (int l = 0; l < c.layers; l++) {
      LayerW wf = layer_wq(c, l, getf, getq, true); layer_forward(c, wf, x.data(), T, acts[l], true);
      std::string rec((size_t)T * moe_fw(c) * 4, '\0'); std::vector<float> partial((size_t)T * d, 0.f); moe_pack(c, acts[l].x1.data(), acts[l].xn2.data(), partial.data(), acts[l].moe, T, (float*)rec.data());
      for (int g = 0; g < G; g++) {
        std::string wire = rec; /* the hop boundary: serialised */ LayerW wg = layer_wg(c, l, g, getf, getq);
        moe_group_forward(c, wg, g * c.egroup, std::min(c.experts, (g + 1) * c.egroup), (float*)wire.data(), T, gm[l][g], gxn2[l][g], g == G - 1, x.data()); rec = wire;
      }
    }
    { // fan-out serving: every group computes its experts' outputs from the record alone, the holder of the record adds them in expert order
      bool fan = true; std::vector<float> xf((size_t)T * d); embed_forward(c, st.at("tok_emb").data(), c.llama() ? nullptr : st.at("pos_emb").data(), seq.data(), T, xf.data());
      for (int l = 0; l < c.layers; l++) {
        LayerAct a; LayerW wf = layer_wq(c, l, getf, getq, true); layer_forward(c, wf, xf.data(), T, a, true);
        std::vector<float> rec((size_t)T * moe_fw(c)), zero((size_t)T * d, 0.f); moe_pack(c, a.x1.data(), a.xn2.data(), zero.data(), a.moe, T, rec.data());
        std::vector<std::vector<float>> ys(G); std::vector<MoePart> parts;
        for (int g = G - 1; g >= 0; g--) moe_group_ys(c, layer_wg(c, l, g, getf, getq), g * c.egroup, std::min(c.experts, (g + 1) * c.egroup), rec.data(), T, ys[g]);   // (any order: they do not depend on each other)
        for (int g = 0; g < G; g++) parts.push_back({g * c.egroup, std::min(c.experts, (g + 1) * c.egroup), ys[g].data()});
        moe_fanout_combine(c, rec.data(), T, parts, xf.data());
      }
      fan = A.xl.size() == xf.size() && memcmp(A.xl.data(), xf.data(), xf.size() * 4) == 0; printf("  fan-out serving (groups computed independently, combined in order): %s\n", fan ? "bit-identical to one process" : "DIFFERS"); fails += !fan;
    }
    bool same = A.xl.size() == x.size() && memcmp(A.xl.data(), x.data(), x.size() * 4) == 0;
    std::vector<float> dx((size_t)T * d); const float loss2 = head_loss_backward(c, st.at("final_norm").data(), st.at("lm_head").data(), gr.at("final_norm").data(), gr.at("lm_head").data(), x.data(), seq.data() + 1, T, scale, dx.data());
    for (int l = c.layers - 1; l >= 0; l--) {
      MoeBack b; moe_back_start(c, dx.data(), T, b);
      for (int g = G - 1; g >= 0; g--) {
        std::string wire((size_t)T * moe_bw(c) * 4, '\0'); moe_back_pack(c, b, T, (float*)wire.data()); MoeBack bb; moe_back_unpack(c, (const float*)wire.data(), T, bb);   // the hop boundary
        LayerW wg = layer_wg(c, l, g, getf, getq); LayerG gg = layer_gg(c, l, g, getg);
        moe_experts_backward(c, wg, gg, g * c.egroup, std::min(c.experts, (g + 1) * c.egroup), gm[l][g], bb, T); b = bb;
      }
      std::string wire((size_t)T * moe_bw(c) * 4, '\0'); moe_back_pack(c, b, T, (float*)wire.data()); MoeBack bf; moe_back_unpack(c, (const float*)wire.data(), T, bf);
      LayerW wf = layer_wq(c, l, getf, getq, true); LayerG gf = layer_g(c, l, getg, true); layer_backward(c, wf, gf, acts[l], dx.data(), T, scale, &bf);
    }
    embed_backward(c, gr.at("tok_emb").data(), c.llama() ? nullptr : gr.at("pos_emb").data(), seq.data(), dx.data(), T);
    int bad = 0; std::string first; for (auto& [n, v] : gr) if (memcmp(v.data(), m.p.at(n).g.data(), v.size() * 4) != 0) { if (!bad) first = n; bad++; }
    const bool ok = same && loss1 == loss2 && !bad; printf("%-48s forward bits %s, loss %s, gradients: %d of %zu tensors differ%s%s  %s\n", cs.name, same ? "equal" : "DIFFER", loss1 == loss2 ? "equal" : "DIFFERS", bad, gr.size(), bad ? " (first: " : "", bad ? first.c_str() : "", ok ? "ok" : "FAIL"); fails += !ok;
  }
  printf(fails ? "FAIL\n" : "PASS\n"); return fails != 0;
}
