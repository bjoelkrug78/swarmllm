// Automatic corpus cooling (src/master.hpp, auto_cool_tick): the decision is a function of numbers - the corpus must fill more than the threshold of the swarm's disk quota; the group shape follows the number of live nodes
// (every block of a group on another node); and data_cool, asked with a limit, makes at most that many groups and leaves the newest chunks alone (it is given a leader without a network: the check is on what it plans).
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
int main() {
  CHECK(!Master::cooling_wanted(50, 100, 0.6) && Master::cooling_wanted(61, 100, 0.6) && !Master::cooling_wanted(1, 0, 0.6), "the threshold: disks 50%% / 61%% full, no quota");
  int k = 0, m = 0;
  CHECK(!Master::cool_shape(5, k, m), "5 nodes: too few for any group"); CHECK(Master::cool_shape(6, k, m) && k == 4 && m == 2, "6 nodes: 4 + 2"); CHECK(Master::cool_shape(8, k, m) && k == 6 && m == 2, "8 nodes: 6 + 2");
  CHECK(Master::cool_shape(14, k, m) && k == 10 && m == 4, "14 nodes: 10 + 4"); CHECK(Master::cool_shape(1000, k, m) && k + m <= 14, "a big swarm still uses groups of 14");
  unsetenv("SYNCZERO_COOL_ABOVE"); CHECK(Master::cool_above() == 0.6, "default threshold 0.6"); setenv("SYNCZERO_COOL_ABOVE", "0.8", 1); CHECK(Master::cool_above() == 0.8, "threshold from the environment"); unsetenv("SYNCZERO_COOL_ABOVE");
  // data_cool with a limit: 40 chunks on 6 live nodes, groups of 4 + 2; asked for at most 3 groups with the newest 20% kept out. The coders do not exist (no network): every DENCODE fails, which is counted - what counts is how many were TRIED.
  const std::string d = "/tmp/synczero_test_cooling"; std::filesystem::remove_all(d); std::filesystem::create_directories(d);
  Config c; c.d = 32; c.layers = 1; c.heads = 2; c.ctx = 16; c.ff = 64; Master::create(d, c, 2, 1); Master m0(d);
  for (int i = 0; i < 6; i++) { Master::Node& n = m0.nodes["n" + std::to_string(i)]; n.name = "n" + std::to_string(i); n.host = "127.0.0.1"; n.port = 1; n.last = Master::now() + 1e6; }
  for (int i = 0; i < 40; i++) { data::Shard s; s.name = data::shard_name(i); s.size = 1000; s.hash = std::string(32, 'a'); m0.data_.push_back(s); m0.data_size_[s.name] = 1000; for (auto& [nm, n] : m0.nodes) m0.nd_set(n, s.name, 1000); }
  int code = 0; Json r = m0.data_cool(4, 2, code, 3, 0.2);
  CHECK(code == 200 && (int)r.get("failed").num(0) == 3 && (int)r.get("groups").num(0) == 0, "three groups were tried (and failed: no network): %s", r.dump().c_str());
  code = 0; r = m0.data_cool(4, 2, code, 0, 0.2); CHECK((int)r.get("failed").num(0) == 8, "with the newest 20%% kept out 32 chunks are 8 groups of 4: %s", r.dump().c_str());
  code = 0; r = m0.data_cool(4, 2, code, 0, 0.0); CHECK((int)r.get("failed").num(0) == 10, "without the limit all 40 chunks are 10 groups: %s", r.dump().c_str());
  m0.nodes["n0"].always_on = true; code = 0; r = m0.data_cool(4, 2, code); CHECK(code == 409, "an always-on node: refused (it keeps a copy of everything)");
  std::filesystem::remove_all(d); printf("cooling: %d checks, %d failed\n", checks, fails); return fails ? 1 : 0;
}
