// Finite-difference gradient check of the hand-written backward pass, plus a
// sharded-cluster round trip.
#include <cstdio>
#include <filesystem>
#include "cluster.hpp"
#include "server.hpp"

int main(int argc, char** argv) {
  swarm::Config c; if (argc > 1 && std::string(argv[1]) == "llama") { c.arch = 1; puts("arch 1 (rotary positions, SwiGLU)"); if (argc > 2 && std::string(argv[2]) == "gqa") { c.kvh = 1; puts("grouped-query attention: 2 query heads share 1 key/value head"); } }
  c.vocab = 16; c.d = 8; c.layers = 2; c.heads = 2; c.ctx = 8; c.ff = 16;
  std::map<std::string, std::vector<float>> store;
  for (auto& s : swarm::model_specs(c)) store[s.name].assign(swarm::spec_numel(s), 0.f);
  swarm::Model m(c, [&](const std::string& n) { return store[n].data(); });
  m.init_random(7, 0.3f);
  for (auto& [n, q] : m.p) if (n.find("norm") != std::string::npos) for (size_t i = 0; i < q.n; i++) q.w[i] = 1.f + 0.1f * (float)std::sin(i + n.size());
  int seq[9] = {3, 1, 4, 1, 5, 9, 2, 6, 5};
  m.zero_grads(); m.fwd_bwd(seq, 8, 1.f);
  int bad = 0, checked = 0; std::mt19937 g(1);
  for (auto& [name, q] : m.p) {
    for (int k = 0; k < 6; k++) {
      size_t i = g() % q.n; float eps = 2e-3f, w0 = q.w[i];
      q.w[i] = w0 + eps; float lp = m.fwd_bwd(seq, 8, 0.f);
      q.w[i] = w0 - eps; float lm = m.fwd_bwd(seq, 8, 0.f); q.w[i] = w0;
      float num = (lp - lm) / (2 * eps), ana = q.g[i];
      checked++;
      if (std::fabs(num - ana) > 3e-3f + 0.03f * std::fabs(num)) { bad++; printf("MISMATCH %s[%zu] numeric=%g analytic=%g\n", name.c_str(), i, num, ana); }
    }
  }
  printf("gradcheck: %d/%d ok\n", checked - bad, checked);
  if (bad) return 1;

  // the per-shard pipeline path (what a worker runs) must match the monolithic forward
  { swarm::Model::Acts A; m.forward(seq, 8, A);
    std::vector<float> x(8 * c.d); swarm::embed_forward(c, m.W("tok_emb"), (c.llama() ? nullptr : m.W("pos_emb")), seq, 8, x.data());
    for (int l = 0; l < c.layers; l++) {
      swarm::LayerW w = swarm::layer_w(c, l, [&](const std::string& n) { return m.W(n); });
      swarm::LayerAct a; swarm::layer_forward(c, w, x.data(), 8, a);
    }
    std::vector<float> lg(c.vocab); swarm::head_last(c, m.W("final_norm"), m.W("lm_head"), &x[7 * c.d], lg.data());
    for (int v = 0; v < c.vocab; v++) if (lg[v] != A.logits[7 * c.vocab + v]) { printf("FAIL pipeline logits differ at %d: %g vs %g\n", v, lg[v], A.logits[7 * c.vocab + v]); return 1; }
    puts("pipeline path == monolithic forward (bit-exact)"); }

  // KV cache: prefill + token-by-token decode must equal the full recompute bit for bit
  { std::vector<int> big = {3, 1, 4, 1, 5, 9, 2, 6};
    swarm::KVState kv; std::vector<float> lg; int pos = 0;
    for (int n : {3, 1, 1, 2, 1}) {              // 3-token prefill, then mixed decode chunks
      m.forward_kv(&big[pos], n, pos, kv, lg); pos += n;
      swarm::Model::Acts A; m.forward(big.data(), pos, A);
      for (int v = 0; v < c.vocab; v++) if (lg[v] != A.logits[(size_t)(pos - 1) * c.vocab + v]) { printf("FAIL kv logits differ at len %d tok %d\n", pos, v); return 1; }
    }
    // roll back (retry after failover): recomputing from an earlier position gives the same result
    m.forward_kv(&big[5], 3, 5, kv, lg); swarm::Model::Acts A; m.forward(big.data(), 8, A);
    for (int v = 0; v < c.vocab; v++) if (lg[v] != A.logits[(size_t)7 * c.vocab + v]) { puts("FAIL kv rollback"); return 1; }
    puts("kv cache == full recompute (bit-exact, incl. rollback)"); }
  // generate() with window rollover (ctx=8, 40 tokens) == naive recompute under the same window policy
  { std::vector<int> hist = {7, 3, 5}, hist2 = hist; std::mt19937_64 r1(5), r2(5);
    m.generate(hist, 40, 0.f, 0, r1, [&](int b) { hist.push_back(b); return true; });
    swarm::WindowState ws;
    for (int n = 0; n < 40; n++) {
      swarm::window_advance(ws, (int)hist2.size(), c.ctx); ws.have = (int)hist2.size() - ws.start;
      swarm::Model::Acts A; m.forward(&hist2[ws.start], ws.have, A);
      const float* lgp = &A.logits[(size_t)(ws.have - 1) * c.vocab];
      hist2.push_back((int)(std::max_element(lgp, lgp + c.vocab) - lgp));
    }
    if (hist != hist2) { puts("FAIL generate (KV, with rollover) != naive recompute"); return 1; }
    puts("generate with KV cache + window rollover == naive recompute"); }

  // continuous batching: several sessions through ONE pass of each layer == each session on its own, bit for bit
  { struct Item { const int* tok; int n, pos; swarm::KVState* kv; };
    auto batched = [&](std::vector<Item> items) {
      const int d = c.d; int total = 0; for (auto& it : items) total += it.n;
      std::vector<float> x((size_t)total * d); int row = 0;
      for (auto& it : items) { if (it.kv->layers.size() != (size_t)c.layers) it.kv->reset(c); swarm::embed_forward(c, m.W("tok_emb"), (c.llama() ? nullptr : m.W("pos_emb")), it.tok, it.n, &x[(size_t)row * d], it.pos); row += it.n; }
      for (int l = 0; l < c.layers; l++) {
        swarm::LayerW w = swarm::layer_w(c, l, [&](const std::string& n) { return m.W(n); });
        std::vector<swarm::SeqRef> refs; for (auto& it : items) refs.push_back({it.n, it.pos, &it.kv->layers[l]});
        swarm::layer_forward_kv_multi(c, w, x.data(), refs);
      }
      std::vector<float> last((size_t)items.size() * d), lg((size_t)items.size() * c.vocab); row = 0;
      for (size_t i = 0; i < items.size(); i++) { row += items[i].n; memcpy(&last[i * d], &x[(size_t)(row - 1) * d], d * sizeof(float)); }
      swarm::head_rows(c, m.W("final_norm"), m.W("lm_head"), last.data(), (int)items.size(), lg.data()); return lg;
    };
    int A[6] = {3, 1, 4, 1, 5, 9}, Bq[5] = {2, 6, 5, 3, 5}, Cq[2] = {8, 9};
    swarm::KVState ka, kb, kc, ra, rb, rc; std::vector<float> l1, l2, l3;
    auto same = [&](const std::vector<float>& lg, int idx, const std::vector<float>& ref, const char* what) { for (int v = 0; v < c.vocab; v++) if (lg[(size_t)idx * c.vocab + v] != ref[v]) { printf("FAIL batched != single (%s) tok %d\n", what, v); return false; } return true; };
    // step 1: three sessions prefill together (4, 3 and 2 rows)
    auto lg = batched({{A, 4, 0, &ka}, {Bq, 3, 0, &kb}, {Cq, 2, 0, &kc}});
    m.forward_kv(A, 4, 0, ra, l1); m.forward_kv(Bq, 3, 0, rb, l2); m.forward_kv(Cq, 2, 0, rc, l3);
    if (!same(lg, 0, l1, "prefill A") || !same(lg, 1, l2, "prefill B") || !same(lg, 2, l3, "prefill C")) return 1;
    // step 2: decode (1 row each) for A and B, while C is already done - different lengths in one batch
    lg = batched({{&A[4], 1, 4, &ka}, {&Bq[3], 1, 3, &kb}});
    m.forward_kv(&A[4], 1, 4, ra, l1); m.forward_kv(&Bq[3], 1, 3, rb, l2);
    if (!same(lg, 0, l1, "decode A") || !same(lg, 1, l2, "decode B")) return 1;
    // step 3: A decodes 1 row, B re-prefills (rolled back to 0) in the same batch
    lg = batched({{&A[5], 1, 5, &ka}, {Bq, 5, 0, &kb}});
    m.forward_kv(&A[5], 1, 5, ra, l1); m.forward_kv(Bq, 5, 0, rb, l2);
    if (!same(lg, 0, l1, "mixed decode") || !same(lg, 1, l2, "mixed re-prefill")) return 1;
    puts("batched forward == per-session forward (bit-exact: prefill / decode / mixed, different lengths)"); }

  // JSON output must always be valid UTF-8: strict sanitizer (overlong C0/C1, surrogates, > U+10FFFF, truncation)
  { auto S = [](const char* x, size_t n) { return swarm::sanitize_utf8(std::string(x, n)); };
    if (S("\xC1\xBF", 2) != "??" || S("\xED\xA0\x80", 3) != "???" || S("\xF4\x90\x80\x80", 4) != "????" || S("\xE2\x82", 2) != "??" ||
        S("a\xC3\xA9\xE2\x82\xAC\xF0\x9F\x98\x80z", 11) != std::string("a\xC3\xA9\xE2\x82\xAC\xF0\x9F\x98\x80z")) { puts("FAIL sanitize_utf8 cases"); return 1; }
    std::mt19937 rg(3); for (int it = 0; it < 20000; it++) {
      std::string x; int len = rg() % 12; for (int i = 0; i < len; i++) x += (char)(rg() % 4 == 0 ? rg() % 256 : 0x80 + rg() % 0x80);
      std::string y = swarm::sanitize_utf8(x);
      for (size_t i = 0; i < y.size();) { size_t n = swarm::utf8_seq_len(y, i); if (!n) { puts("FAIL sanitized output still invalid"); return 1; } i += n; }
    }
    puts("sanitize_utf8: strict (20000 fuzz cases valid)"); }

  // cluster: create 3 nodes, check every tensor is placed exactly once, reopen, status
  std::string root = "/tmp/synczero_cluster_test"; std::filesystem::remove_all(root);
  swarm::Cluster::create(root, c, 3);
  { swarm::Cluster cl; cl.open(root);   // (a scope: the files are mapped, and on Windows a directory with a mapped file cannot be removed)
  size_t sum = 0; for (auto& n : cl.nodes) sum += n->params;
  if (sum != swarm::count_params(c) || cl.nodes.size() != 3) { puts("FAIL cluster param count"); return 1; }
  swarm::Model m2(cl.cfg, cl.resolver()); m2.init_random(1);
  float l = m2.fwd_bwd(seq, 8, 0.f);
  if (!(l > 0 && l < 10)) { puts("FAIL cluster forward"); return 1; } }
  std::filesystem::remove_all(root);
  puts("all model tests passed");
}
