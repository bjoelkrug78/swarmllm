// Islands (src/islands.hpp): the delta codecs; the coordinator's outer step and its weighting of stale arrivals, checked against the arithmetic by hand; who may talk to it; and the whole thing over real sockets: two
// islands train against a coordinator and the shared model gets better.
#include <atomic>
#include <cstdio>
#include <fstream>
#include <thread>
#include "islands.hpp"
using namespace swarm;
static int fails = 0, checks = 0;
#define CHECK(c) do { checks++; if (!(c)) { printf("FAIL line %d: %s\n", __LINE__, #c); fails++; } } while (0)
struct Mem { Config c; std::map<std::string, std::vector<float>> w; Mem(const Config& cfg) : c(cfg) { for (auto& s : model_specs(c)) w[s.name].assign(spec_numel(s), 0.f); } float* get(const std::string& n) { return w.at(n).data(); } };
static double loss_of(Mem& mem, const std::string& text, size_t from) {
  Model m(mem.c, [&](const std::string& n) { return mem.get(n); }); double s = 0; std::vector<int> seq(mem.c.ctx + 1); const int K = 24;
  for (int i = 0; i < K; i++) { const size_t st = from + (text.size() - from - mem.c.ctx - 2) * i / (K - 1); for (int k = 0; k <= mem.c.ctx; k++) seq[k] = (unsigned char)text[st + k]; s += m.fwd_bwd(seq.data(), mem.c.ctx, 0.f); } return s / K;
}
int main() {
  Config c; c.d = 32; c.layers = 2; c.heads = 2; c.ctx = 24; c.ff = 64;
  // 1) codecs
  { Mem a(c), b(c); std::mt19937 g(3); for (auto& [n, v] : a.w) for (auto& x : v) x = (float)((int)(g() % 2001) - 1000) / 500.f; for (auto& [n, v] : b.w) for (size_t i = 0; i < v.size(); i++) v[i] = a.w[n][i] * 0.9f;
    for (bool q8 : {false, true}) { const std::string d = islands::encode_delta(c, [&](const std::string& n) { return (const float*)a.get(n); }, [&](const std::string& n) { return (const float*)b.get(n); }, q8); islands::Tensors t; CHECK(islands::decode_delta(c, d, q8, t));
      double worst = 0, mx = 0; for (auto& [n, v] : t) for (size_t i = 0; i < v.size(); i++) { worst = std::max(worst, (double)std::fabs(v[i] - (a.w[n][i] - b.w[n][i]))); mx = std::max(mx, (double)std::fabs(a.w[n][i] - b.w[n][i])); }
      CHECK(q8 ? worst <= mx / 127.0 * 0.51 + 1e-6 : worst == 0); if (q8) CHECK(d.size() * 3 < islands::pack_weights(c, [&](const std::string& n) { return (const float*)a.get(n); }).size()); }
    CHECK(!islands::decode_delta(c, "short", false, *new islands::Tensors)); }
  // 2) the outer step by hand: N = 2 islands, outer lr 1, no momentum; staleness weight (1 + s)^-0.5
  { Mem g(c); for (auto& [n, v] : g.w) for (size_t i = 0; i < v.size(); i++) v[i] = 1.0f; Mem th(c); for (auto& [n, v] : th.w) for (size_t i = 0; i < v.size(); i++) v[i] = 0.5f;   // delta = 0.5 everywhere
    islands::Coordinator co(c, [&](const std::string& n) { return g.get(n); }, 2, 1.0f, 0.0f, 0.5f); co.allow_any = true; std::string out;
    const std::string r0 = co.handle("ISLAND HELLO a", "", "", out); CHECK(r0.rfind("OK 256 32 2 2 24 64 0", 0) == 0 || r0.rfind("OK 256", 0) == 0);
    const std::string pull = co.handle("ISLAND PULL", "", "", out); CHECK(pull == "OK 0"); CHECK(out.size() == islands::pack_weights(c, [&](const std::string& n) { return (const float*)g.get(n); }).size());
    const std::string d = islands::encode_delta(c, [&](const std::string& n) { return (const float*)g.get(n); }, [&](const std::string& n) { return (const float*)th.get(n); }, false);
    std::string r = co.handle("ISLAND PUSH 0 f32 100", d, "", out); CHECK(r.rfind("OK 1 0 ", 0) == 0); CHECK(std::fabs(g.get("l0.norm1")[0] - (1.0f - 0.5f * 0.5f)) < 1e-6);   // fresh: weight 1/2
    r = co.handle("ISLAND PUSH 0 f32 100", d, "", out); CHECK(r.rfind("OK 2 1 ", 0) == 0);   // one outer step happened since version 0: stale 1, weight 1/2 * 2^-0.5
    CHECK(std::fabs(g.get("l0.norm1")[0] - (0.75f - 0.5f * 0.5f * (float)std::pow(2.0, -0.5))) < 1e-5);
    CHECK(co.handle("ISLAND PUSH 7 f32 1", d, "", out).rfind("ERR unknown base", 0) == 0); CHECK(co.handle("ISLAND PUSH 0 f32 1", "xx", "", out).rfind("ERR the pseudo-gradient", 0) == 0);
    CHECK(co.version() == 2 && co.arrivals() == 2 && co.tokens() == 200);
    islands::Coordinator locked(c, [&](const std::string& n) { return g.get(n); }, 2, 1.0f, 0.0f, 0.0f); CHECK(locked.handle("ISLAND PULL", "", "", out).rfind("ERR not allowed", 0) == 0);   // nobody is allowed by default
    const std::string key(64, 'a'); locked.allow.insert(key); CHECK(locked.handle("ISLAND PULL", "", key, out) == "OK 0"); CHECK(locked.handle("ISLAND PULL", "", std::string(64, 'b'), out).rfind("ERR not allowed", 0) == 0); }
  // 3) over sockets: two islands, a coordinator, the shared model gets better
  { std::string text; for (const char* f : {"src/model.hpp", "src/master.hpp", "src/net.hpp"}) { std::ifstream in(f); text.append(std::istreambuf_iterator<char>(in), {}); }
    if (text.size() < 50000) { printf("run from the repository root\n"); return 2; }
    { std::ofstream("/tmp/islands_text.txt") << text; }
    Mem g(c); { Model m(c, [&](const std::string& n) { return g.get(n); }); m.init_random(5, 0.02f); }
    const double before = loss_of(g, text, text.size() * 9 / 10);
    islands::Coordinator co(c, [&](const std::string& n) { return g.get(n); }, 2, 1.0f, 0.5f, 0.5f); co.allow_any = true;
    const int ls = net::listen_on("127.0.0.1", 0), port = net::bound_port(ls); std::atomic<bool> stop{false}; std::thread srv([&] { islands::run_server(co, ls, stop); });
    std::vector<std::thread> th; std::atomic<int> rounds{0}; for (int i = 0; i < 2; i++) th.emplace_back([&, i] { islands::IslandOpts o; o.port = port; o.id = "island" + std::to_string(i); o.data = "/tmp/islands_text.txt"; o.local_steps = 15; o.rounds = 4; o.batch = 4; o.delay_ms = i * 30; o.q8 = i == 0; rounds += islands::run_island(o); });
    for (auto& t : th) t.join(); stop = true; srv.join(); sock::close(ls);
    const double after = loss_of(g, text, text.size() * 9 / 10); printf("  held-out loss %.3f -> %.3f after %ld arrivals (%.0f tokens)\n", before, after, co.arrivals(), co.tokens());
    CHECK(rounds == 8); CHECK(co.arrivals() == 8 && co.version() == 8); CHECK(after < before - 0.3); }
  printf("islands: %d checks, %d failed\n", checks, fails); return fails ? 1 : 0;
}
