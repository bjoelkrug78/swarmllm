// Training over slow links, first look (docs/V0.6-PLAN.md, piece E): "islands". Each island - a group of nodes that train a full replica as the swarm does today - trains LOCALLY for H steps from the shared weights,
// then sends only the change of its weights (the pseudo-gradient); the shared weights take an OUTER step (Nesterov momentum) from the average of what arrived. Communication happens every H steps instead of every step.
// This is a single-process simulation: no network, islands of different speeds are played out in simulated time. It answers ONE question before any networking is written: at the same number of training tokens, how much worse
// (or better) is the held-out loss than ordinary synchronous training - for several H, and when the islands are of different speeds and their pseudo-gradients arrive late (stale)?
// Usage: islands_spike [steps=600] [islands=4]   (threads: SWARM_THREADS)
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <functional>
#include <map>
#include <queue>
#include "model.hpp"
#include "train.hpp"
using namespace swarm;
using Weights = std::map<std::string, std::vector<float>>;
struct Net {   // a model with its own storage and its own optimizer state
  Config c; Weights w; std::unique_ptr<Model> m;
  explicit Net(const Config& cfg) : c(cfg) { for (auto& s : model_specs(c)) w[s.name].assign(spec_numel(s), 0.f); m = std::make_unique<Model>(c, [this](const std::string& n) { return w.at(n).data(); }); }
  void load(const Weights& g) { for (auto& [n, v] : g) memcpy(w.at(n).data(), v.data(), v.size() * 4); }
};
static std::string corpus; static size_t ntr; static const int T = 32;
static double eval_loss(Net& n) { double s = 0; const int K = 64; std::vector<int> seq(T + 1); const size_t lo = ntr, hi = corpus.size() - T - 2;
  for (int i = 0; i < K; i++) { const size_t st = lo + (hi - lo) * i / (K - 1); for (int k = 0; k <= T; k++) seq[k] = (unsigned char)corpus[st + k]; s += n.m->fwd_bwd(seq.data(), T, 0.f); } return s / K; }
// one inner step of island `id`: its own data (a seed per island), its own AdamW state, the shared schedule
static void inner_step(Net& n, int id, int local_step, int total_local, int batch, float lr) {
  n.m->zero_grads(); const auto b = sample_batch(corpus, ntr, T, batch, 1000 + id, local_step); n.m->fwd_bwd_groups(b, T, 1); n.m->adam_step(lr_at(local_step + 1, total_local, lr));
}
struct Outer {   // Nesterov momentum SGD on the shared weights
  Weights v; float lr, mu;
  Outer(const Weights& g, float lr_, float mu_) : lr(lr_), mu(mu_) { for (auto& [n, x] : g) v[n].assign(x.size(), 0.f); }
  void step(Weights& g, const Weights& delta, float scale) { for (auto& [n, d] : delta) { auto& vv = v[n]; auto& gg = g[n]; for (size_t i = 0; i < d.size(); i++) { const float dd = d[i] * scale; vv[i] = mu * vv[i] + dd; gg[i] -= lr * (dd + mu * vv[i]); } } }
};
int main(int argc, char** argv) {
  const int S = argc > 1 ? atoi(argv[1]) : 600, N = argc > 2 ? atoi(argv[2]) : 4, B = 4; const float lr = 3e-3f;
  { std::string d; for (const char* f : {"src/model.hpp", "src/master.hpp", "src/worker.hpp", "src/net.hpp", "src/update.hpp", "src/dtrain.hpp"}) { std::ifstream in(f); d.append(std::istreambuf_iterator<char>(in), {}); } corpus = d; }
  if (corpus.size() < 100000) { fprintf(stderr, "run from the repository root (needs src/*.hpp as the text)\n"); return 2; }
  ntr = corpus.size() * 9 / 10; Config c; c.d = 64; c.layers = 3; c.heads = 4; c.ctx = T; c.ff = 256;
  Net init(c); init.m->init_random(7, 0.02f); const Weights g0 = init.w;
  printf("text: %zu bytes (%zu to train on), model %zu parameters, %d islands of batch %d, %d inner steps each = %d x %d x %d tokens in all; loss in nats per byte on text held out\n", corpus.size(), ntr, count_params(c), N, B, S, S, N * B, T);
  printf("%-52s %10s %14s\n", "run", "held-out", "exchanges");
  auto row = [&](const std::string& what, double loss, long ex) { printf("%-52s %10.4f %14ld\n", what.c_str(), loss, ex); fflush(stdout); };
  { Net n(c); n.load(g0); for (int s = 0; s < S; s++) { n.m->zero_grads(); const auto b = sample_batch(corpus, ntr, T, N * B, 1000, s); n.m->fwd_bwd_groups(b, T, 1); n.m->adam_step(lr_at(s + 1, S, lr)); }
    row("synchronous: one batch of " + std::to_string(N * B) + ", every step", eval_loss(n), (long)S * N); }   // (every step every island sends its gradient)
  // islands, in lock step: every island trains H steps, then the average pseudo-gradient is applied
  auto lockstep = [&](int H, float olr, float omu) {
    std::vector<std::unique_ptr<Net>> isl; for (int i = 0; i < N; i++) isl.push_back(std::make_unique<Net>(c)); Weights g = g0; Outer outer(g, olr, omu); const int R = S / H;
    for (int r = 0; r < R; r++) {
      Weights delta; for (auto& [n, x] : g) delta[n].assign(x.size(), 0.f);
      for (int i = 0; i < N; i++) { isl[i]->load(g); for (int k = 0; k < H; k++) inner_step(*isl[i], i, r * H + k, S, B, lr); for (auto& [n, x] : g) { auto& d = delta[n]; const auto& th = isl[i]->w.at(n); for (size_t j = 0; j < x.size(); j++) d[j] += (x[j] - th[j]) / N; } }
      outer.step(g, delta, 1.f);
    }
    Net e(c); e.load(g); char buf[120]; snprintf(buf, sizeof buf, "islands in step, H = %d, outer lr %.2f momentum %.2f", H, olr, omu); row(buf, eval_loss(e), (long)R * N);
  };
  if (argc > 3 && std::string(argv[3]) == "sweep") { for (auto [olr, omu] : std::vector<std::pair<float, float>>{{1.0f, 0.0f}, {0.5f, 0.0f}, {0.7f, 0.9f}, {0.3f, 0.9f}, {1.0f, 0.5f}, {0.2f, 0.95f}}) lockstep(25, olr, omu); lockstep(100, 1.0f, 0.0f); return 0; }
  if (argc > 3 && std::string(argv[3]) == "best") { lockstep(25, 1.0f, 0.5f); lockstep(100, 1.0f, 0.5f); return 0; }
  for (int H : {10, 25, 50, 100}) lockstep(H, 0.7f, 0.9f);
  // islands of different speeds, pseudo-gradients applied AS THEY ARRIVE (stale), speeds relative to the first
  for (double alpha : {0.0, 0.5}) {
    const int H = 25; std::vector<double> speed = {1, 1, 0.5, 0.25}; speed.resize(N, 1.0);
    std::vector<std::unique_ptr<Net>> isl; std::vector<Weights> start(N); std::vector<long> started_at(N, 0), local(N, 0); for (int i = 0; i < N; i++) { isl.push_back(std::make_unique<Net>(c)); isl[i]->load(g0); start[i] = g0; }
    Weights g = g0; Outer outer(g, 0.7f, 0.9f); long version = 0, tokens_steps = 0, arrivals = 0; double maxstale = 0, sumstale = 0;
    using Ev = std::pair<double, int>; std::priority_queue<Ev, std::vector<Ev>, std::greater<Ev>> q; for (int i = 0; i < N; i++) q.push({H / speed[i], i});
    while (tokens_steps < (long)S * N) {
      auto [t, i] = q.top(); q.pop();
      for (int k = 0; k < H; k++) inner_step(*isl[i], i, (int)local[i]++, S, B, lr); tokens_steps += H;
      const double stale = (double)(version - started_at[i]); maxstale = std::max(maxstale, stale); sumstale += stale; arrivals++;
      Weights delta; for (auto& [n, x] : start[i]) { auto& d = delta[n]; d.resize(x.size()); const auto& th = isl[i]->w.at(n); for (size_t j = 0; j < x.size(); j++) d[j] = x[j] - th[j]; }
      outer.step(g, delta, (float)(1.0 / N / std::pow(1.0 + stale, alpha))); version++;
      isl[i]->load(g); start[i] = g; started_at[i] = version; q.push({t + H / speed[i], i});
    }
    Net e(c); e.load(g); char buf[160]; snprintf(buf, sizeof buf, "islands of speed 1:1:.5:.25 arriving late, H = 25, stale^-%.1f", alpha);
    row(buf, eval_loss(e), arrivals); printf("%52s (staleness of an arrival: mean %.1f, largest %.0f outer steps)\n", "", sumstale / arrivals, maxstale);
  }
  return 0;
}
