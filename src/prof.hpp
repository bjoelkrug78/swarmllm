// Optional stopwatch for finding hot spots. Build with -DSWARM_PROF (e.g. cmake -S . -B build-prof -DCMAKE_CXX_FLAGS=-DSWARM_PROF) and
// call swarm::prof::report() at the end of a run. Without the flag every call below compiles to nothing.
//   prof::Lap lap;  ... work ...  lap("stage a");  ... work ...  lap("stage b");   // each call books the time since the previous one
#pragma once
#ifdef SWARM_PROF
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <map>
#include <mutex>
#include <string>
#include <vector>
namespace swarm::prof {
struct Acc { std::atomic<long long> ns{0}, calls{0}; };
inline std::map<std::string, Acc>& table() { static std::map<std::string, Acc> t; return t; }
inline Acc& acc(const char* name) { static std::mutex mu; std::lock_guard<std::mutex> lk(mu); return table()[name]; }
struct Lap {
  std::chrono::steady_clock::time_point t = std::chrono::steady_clock::now();
  void operator()(const char* name) {
    auto n = std::chrono::steady_clock::now(); Acc& a = acc(name);
    a.ns += std::chrono::duration_cast<std::chrono::nanoseconds>(n - t).count(); a.calls++; t = n;
  }
};
inline void report() {
  std::vector<std::pair<std::string, const Acc*>> rows; long long total = 0;
  for (auto& [k, a] : table()) { rows.push_back({k, &a}); total += a.ns; }
  std::sort(rows.begin(), rows.end(), [](auto& x, auto& y) { return x.second->ns > y.second->ns; });
  fprintf(stderr, "---- profile (sum of the timed stages = %.2f s) ----\n", total / 1e9);
  for (auto& [k, a] : rows) fprintf(stderr, "%-24s %9.1f ms  %5.1f%%  %8lld calls  %8.3f ms/call\n", k.c_str(), a->ns / 1e6, 100.0 * a->ns / std::max(1LL, total), a->calls.load(), a->ns / 1e6 / std::max(1LL, a->calls.load()));
}
}  // namespace swarm::prof
#else
namespace swarm::prof {
struct Lap { void operator()(const char*) {} };
inline void report() {}
}  // namespace swarm::prof
#endif
