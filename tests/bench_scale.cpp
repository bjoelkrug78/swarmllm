// How does the leader's work grow with the size of the swarm? (docs/DESIGN.md, "Scale-out control plane".) A leader is built with synthetic state - N nodes that each hold their share of C corpus chunks (R copies of each) and of
// the model's shards, all alive and all consistent - and the work it does for them is timed: one repair pass (what it does every few seconds), the JSON of the status (what a dashboard asks for), and the heartbeat of one node
// (what it does N times a second). Nothing is sent over the network: with a consistent swarm a pass has nothing to repair. Usage: bench_scale N C [R] (prints one line).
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
#include <chrono>
#include <cstdio>
using namespace swarm;
static double secs(std::chrono::steady_clock::time_point t0) { return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(); }
int main(int argc, char** argv) {
  const int N = argc > 1 ? atoi(argv[1]) : 100, C = argc > 2 ? atoi(argv[2]) : 10000, R = argc > 3 ? atoi(argv[3]) : 2;
  const std::string dir = "/tmp/synczero_bench_master"; std::filesystem::remove_all(dir); std::filesystem::create_directories(dir);
  Config c; c.d = 64; c.layers = 8; c.heads = 4; c.ctx = 32; c.ff = 256; Master::create(dir, c, R, 1);
  Master m(dir); const double now = Master::now();
  for (auto& s : shard_names(m.cfg)) { m.sh[s].created = true; m.sh[s].version = 1; }
  for (int i = 0; i < N; i++) { Master::Node n; n.name = "n" + std::to_string(i); n.host = "10.0." + std::to_string(i / 250) + "." + std::to_string(i % 250); n.port = 7100; n.last = now; n.quota = 100ull << 30; n.elig = true; n.was_alive = true; n.avail = 1;
    for (auto& s : shard_names(m.cfg)) if ((size_t)(i % 3) == (std::hash<std::string>()(s) % 3)) n.shards[s] = 1;   // (a third of the nodes hold each shard)
    m.nodes[n.name] = n; }
  for (int k = 0; k < C; k++) { data::Shard d; d.name = data::shard_name(k); d.size = 4 << 20; d.hash = std::string(32, 'a'); m.data_.push_back(d); m.data_size_[d.name] = d.size; }
  for (int k = 0; k < C; k++) for (int r = 0; r < R; r++) m.nd_set(m.nodes["n" + std::to_string((size_t)(k * 7 + r * 131) % (size_t)N)], m.data_[(size_t)k].name, 4 << 20);
  m.next_data_ = C;
  auto t0 = std::chrono::steady_clock::now(); m.pass(); const double tp = secs(t0);
  t0 = std::chrono::steady_clock::now(); m.pass(); const double tp2 = secs(t0);
  t0 = std::chrono::steady_clock::now(); std::string js; js = m.status().dump(); const double ts = secs(t0);
  if (getenv("BENCH_KEYS")) { Json st = m.status(); if (st.t == Json::Obj) for (auto& kv : st.o) printf("  /status key %-14s %9.1f KB\n", kv.first.c_str(), kv.second.dump().size() / 1e3); }
  printf("N=%d nodes, C=%d chunks x %d copies: repair pass %.3f s (second: %.3f s), status JSON %.3f s (%.1f MB)\n", N, C, R, tp, tp2, ts, js.size() / 1e6);
  std::filesystem::remove_all(dir); return 0;
}
