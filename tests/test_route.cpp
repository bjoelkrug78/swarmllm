// The route planner (src/route.hpp) with made-up swarms: the cheapest cut of the row of shards into runs, by round trips, hops and load - and the cases where the first (greedy) planner was wrong.
#include <chrono>
#include <cmath>
#include <cstdio>
#include <map>
#include <random>
#include "../src/route.hpp"
using namespace swarm::route;
static int fails = 0, checks = 0;
#define CHECK(c) do { checks++; if (!(c)) { printf("FAIL line %d: %s\n", __LINE__, #c); fails++; } } while (0)
static NodeInfo node(const std::string& n, size_t shards, std::initializer_list<std::pair<size_t, size_t>> runs, double load = 0) { NodeInfo i; i.name = n; i.holds.assign(shards, 0); i.load = load; for (auto& [a, b] : runs) for (size_t s = a; s < b; s++) i.holds[s] = 1; return i; }
static std::string show(const std::vector<Hop>& h) { std::string r; for (auto& x : h) r += x.node + "[" + std::to_string(x.from) + "," + std::to_string(x.to) + ") "; return r; }

int main() {
  std::map<std::pair<std::string, std::string>, double> rt; auto set = [&](const std::string& a, const std::string& b, double ms) { rt[{a, b}] = ms; rt[{b, a}] = ms; };
  auto fn = [&](const std::string& a, const std::string& b) { auto it = rt.find({a, b}); return it == rt.end() ? -1.0 : it->second; };
  std::vector<Hop> r; size_t miss = 99;
  { // a far node holds everything; two near nodes hold halves: the two near ones are cheaper (the greedy planner took the longest run)
    Problem p; p.shards = 4; p.start = "L"; p.nodes = {node("A", 4, {{0, 4}}), node("B", 4, {{0, 2}}), node("C", 4, {{2, 4}})}; p.rtt = fn;
    p.unknown_rtt = 100; set("L", "A", 100); set("L", "B", 1); set("L", "C", 1); set("B", "C", 1); set("A", "B", 100); set("A", "C", 100);
    CHECK(plan(p, r, miss) && r.size() == 2 && r[0].node == "B" && r[1].node == "C" && r[0].from == 0 && r[0].to == 2 && r[1].to == 4); }
  { // nobody measured: one hop beats two
    rt.clear(); Problem p; p.shards = 4; p.start = "L"; p.nodes = {node("B", 4, {{0, 2}}), node("A", 4, {{0, 4}}), node("C", 4, {{2, 4}})}; p.rtt = fn;
    CHECK(plan(p, r, miss) && r.size() == 1 && r[0].node == "A"); }
  { // the same, but the one-hop node is far and the others near: two hops are cheaper
    rt.clear(); Problem p; p.shards = 4; p.start = "L"; p.nodes = {node("A", 4, {{0, 4}}), node("B", 4, {{0, 2}}), node("C", 4, {{2, 4}})}; p.rtt = fn;
    set("L", "A", 30); set("L", "B", 2); set("L", "C", 2); set("B", "C", 2); p.unknown_rtt = 30; CHECK(plan(p, r, miss) && r.size() == 2 && r[0].node == "B" && r[1].node == "C"); }   // (A-B and A-C were never measured: they count as the largest known, so no detour through A)
  { // the way back counts: both hold everything, the first is near the start but ... equal; the nearer to the leader wins
    rt.clear(); Problem p; p.shards = 3; p.start = "L"; p.nodes = {node("far", 3, {{0, 3}}), node("near", 3, {{0, 3}})}; p.rtt = fn; set("L", "far", 40); set("L", "near", 0.3);
    CHECK(plan(p, r, miss) && r.size() == 1 && r[0].node == "near"); }
  { // load decides between equal routes
    rt.clear(); Problem p; p.shards = 3; p.start = "L"; p.nodes = {node("busy", 3, {{0, 3}}, 0.5), node("idle", 3, {{0, 3}}, 0)}; p.rtt = fn;
    CHECK(plan(p, r, miss) && r.size() == 1 && r[0].node == "idle"); }
  { // a shard nobody holds: false, and where
    Problem p; p.shards = 5; p.start = "L"; p.nodes = {node("A", 5, {{0, 2}}), node("B", 5, {{3, 5}})}; p.rtt = fn; CHECK(!plan(p, r, miss) && miss == 2); }
  { // no start node (a leader that runs no node): only the hops count
    rt.clear(); Problem p; p.shards = 4; p.start = ""; p.nodes = {node("A", 4, {{0, 2}}), node("B", 4, {{2, 4}}), node("C", 4, {{1, 4}}), node("D", 4, {{0, 1}})}; p.rtt = fn;
    CHECK(plan(p, r, miss) && !r.empty() && r.front().from == 0 && r.back().to == 4); for (size_t i = 1; i < r.size(); i++) CHECK(r[i].from == r[i - 1].to); }
  { // an overlap that forces the cut in the middle of a node's run
    rt.clear(); Problem p; p.shards = 5; p.start = "L"; p.nodes = {node("A", 5, {{0, 3}}), node("B", 5, {{2, 5}})}; p.rtt = fn; set("L", "A", 1); set("L", "B", 1); set("A", "B", 1);
    CHECK(plan(p, r, miss) && r.size() == 2 && r[0].node == "A" && r[1].node == "B" && r[0].to == r[1].from); }
  { // a big swarm: 3000 nodes, each holding a few shards of a row of 60, random distances: fast, and a valid cover
    std::mt19937 g(7); Problem p; p.shards = 60; p.start = "L"; for (int i = 0; i < 3000; i++) { size_t a = g() % 58; p.nodes.push_back(node("n" + std::to_string(i), 60, {{a, a + 1 + g() % 3}, {g() % 60, 0}})); }
    for (size_t s = 0; s < 60; s++) p.nodes.push_back(node("c" + std::to_string(s), 60, {{s, s + 1}}));   // (so that every shard is held)
    std::map<std::string, double> pos; for (auto& n : p.nodes) pos[n.name] = (double)(g() % 200); pos["L"] = 0;
    p.rtt = [&](const std::string& a, const std::string& b) { return 0.5 + std::fabs(pos[a] - pos[b]); };
    const auto t0 = std::chrono::steady_clock::now(); const bool ok = plan(p, r, miss); const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    CHECK(ok && !r.empty() && r.front().from == 0 && r.back().to == 60); for (size_t i = 1; i < r.size(); i++) CHECK(r[i].from == r[i - 1].to); CHECK(ms < 500); printf("3000 nodes, 60 shards: %zu hops in %.1f ms\n", r.size(), ms); }
  if (fails) { printf("%d of %d route checks FAILED\n", fails, checks); return 1; }
  printf("route: %d checks passed (the cheapest cut, fewer hops when nothing is measured, load as tie-break, a missing shard, a big swarm)\nall route tests passed\n", checks); return 0;
}
