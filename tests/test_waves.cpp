// The waves of a staged rollout (src/master.hpp, grant_update): the first node goes alone, every node that has proved itself lets one more in (1, 1, 2, 4, ...), capped at a share of the swarm; always-on nodes go
// first; a rollback anywhere pauses everything; the leader's own node goes last. Nothing here uses the network: a leader is built with synthetic nodes and asked who may install.
#include <sstream>
#include <fstream>
#include <iostream>
#include <mutex>
#include <thread>
#include <atomic>
#include <condition_variable>
#include <functional>
#include <future>
#include <filesystem>
#include <map>
#include <set>
#include <unordered_map>
#include <deque>
#include <memory>
#include <algorithm>
#define private public
#include "../src/master.hpp"
#undef private
using namespace swarm;
static int fails = 0, checks = 0;
#define CHECK(c, ...) do { checks++; if (!(c)) { fails++; printf("FAIL line %d: ", __LINE__); printf(__VA_ARGS__); printf("\n"); } } while (0)

static Master* make(int n, int always_on) {
  const std::string d = "/tmp/synczero_test_waves"; std::filesystem::remove_all(d); std::filesystem::create_directories(d);
  Config c; c.d = 32; c.layers = 1; c.heads = 2; c.ctx = 16; c.ff = 64; Master::create(d, c, 2, 1);
  Master* m = new Master(d); m->started_ = Master::now() - 1000; m->upd_since_ = Master::now() - 1000;
  m->upd_.version = "2.0.0"; m->upd_.platform = "linux-x86_64"; m->upd_.numerics = "portable-1"; m->upd_.sha512 = "x"; m->numerics_ = "portable-1";
  for (int i = 0; i < n; i++) { Master::Node& x = m->nodes["n" + std::to_string(i)]; x.name = "n" + std::to_string(i); x.ver = "1.0.0"; x.staged = true; x.last = Master::now() + 1e6; x.always_on = i < always_on; }
  return m;
}
static std::vector<std::string> ask_all(Master& m) { std::vector<std::string> g; for (auto& [nm, n] : m.nodes) if (m.grant_update(nm)) g.push_back(nm); return g; }
static void install(Master& m, const std::string& nm, bool confirmed) { auto& n = m.nodes[nm]; n.ver = "2.0.0"; n.probation = !confirmed; }
int main() {
  setenv("SYNCZERO_UPDATE_WAVE_FRAC", "1.0", 1);   // (no cap in the first checks)
  {
    Master* m = make(20, 0);
    auto g = ask_all(*m); CHECK(g.size() == 1, "the first wave is one node, got %zu", g.size());
    install(*m, g[0], false);                       // it installed and is on probation: nobody else yet
    CHECK(ask_all(*m).empty(), "nobody goes while the first node is on probation");
    m->nodes[g[0]].probation = false;               // confirmed
    g = ask_all(*m); CHECK(g.size() == 1, "one confirmed lets one more in, got %zu", g.size());
    install(*m, g[0], false); CHECK(ask_all(*m).empty(), "...and the wave of one waits for its probation");
    m->nodes[g[0]].probation = false;               // two confirmed
    g = ask_all(*m); CHECK(g.size() == 2, "two confirmed: a wave of two, got %zu", g.size());
    for (auto& x : g) install(*m, x, true);         // (confirmed at once)
    g = ask_all(*m); CHECK(g.size() == 4, "four confirmed: a wave of four, got %zu", g.size());
    for (auto& x : g) install(*m, x, true);
    g = ask_all(*m); CHECK(g.size() == 8, "eight confirmed: a wave of eight (the 8 that are left of 20: 1+1+2+4+8 = 16, 4 remain), got %zu", g.size() == 8 ? 8 : g.size());
    delete m;
  }
  {   // the cap: 10% of 20 nodes = 2
    setenv("SYNCZERO_UPDATE_WAVE_FRAC", "0.10", 1); Master* m = make(20, 0);
    for (int round = 0; round < 6; round++) { auto g = ask_all(*m); CHECK(g.size() <= 2, "a wave never exceeds 10%% of 20 nodes: got %zu", g.size()); for (auto& x : g) install(*m, x, true); }
    int done = 0; for (auto& [nm, n] : m->nodes) if (n.ver == "2.0.0") done++; CHECK(done >= 10 && done <= 12, "with waves of at most 2, six rounds install 1+1+2+2+2+2 = 10 nodes: %d", done);
    delete m;
  }
  {   // always-on first
    setenv("SYNCZERO_UPDATE_WAVE_FRAC", "1.0", 1); Master* m = make(10, 2);   // n0, n1 are always-on
    auto g = ask_all(*m); CHECK(g.size() == 1 && m->nodes[g[0]].always_on, "the first node is an always-on one: %s", g.empty() ? "none" : g[0].c_str());
    install(*m, g[0], true); g = ask_all(*m); CHECK(g.size() == 1 && m->nodes[g[0]].always_on, "so is the second");
    install(*m, g[0], true); g = ask_all(*m); CHECK(g.size() >= 1, "then the volunteers follow");
    delete m;
  }
  {   // a rollback pauses everybody
    Master* m = make(10, 0); auto g = ask_all(*m); install(*m, g[0], true); m->nodes[g[0]].ver = "1.0.0"; m->nodes[g[0]].rejected = true;
    CHECK(ask_all(*m).empty(), "after a rollback nobody installs"); delete m;
  }
  {   // the leader's node goes last
    Master* m = make(4, 0); m->host_node_ = "n0"; std::vector<std::string> order;
    for (int i = 0; i < 20 && order.size() < 4; i++) { auto g = ask_all(*m); for (auto& x : g) { order.push_back(x); install(*m, x, true); } }
    CHECK(order.size() == 4 && order.back() == "n0", "the leader's own node is the last one: %s", order.empty() ? "-" : order.back().c_str());
    delete m;
  }
  std::filesystem::remove_all("/tmp/synczero_test_waves"); printf("waves: %d checks, %d failed\n", checks, fails); return fails ? 1 : 0;
}
