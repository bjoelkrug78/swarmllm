// How many copies does a piece of data need, given how reliable the nodes are that hold it? (docs/DESIGN.md, "Surviving churn".) Volunteers disappear every day: R = 2 copies on nodes that are
// there 60% of the time leave the data unreachable for 16% of the time, on nodes that are there 99% of the time for 0.01%. The master measures how much of the recent time every node was there
// (a moving average, `Node::avail`, 1.0 for a node that has just arrived) and adds copies - up to `max_extra` beyond the configured R - until the chance that at least one copy is reachable
// reaches the target; it drops a surplus copy only when the rest still reaches it. Pure functions: tests/test_avail.cpp.
#pragma once
#include <algorithm>
#include <vector>

namespace swarm::avail {

constexpr double kTarget = 0.99;   // the chance that at least one copy is reachable
constexpr int kMaxExtra = 3;       // never more than R + 3 copies for availability's sake

// The chance that at least one of the copies is reachable (the nodes are independent; no node counts for more than 0.999, one that has never been away is not infallible).
inline double reachable(const std::vector<double>& a) { double miss = 1; for (double x : a) miss *= 1.0 - std::min(0.999, std::max(0.0, x)); return 1.0 - miss; }

// How many copies this piece should have, given the availability of the nodes that hold a current copy now: R if they are enough, else one more than there are (the next round asks again), at most R + kMaxExtra.
inline int copies_wanted(int r, const std::vector<double>& have, double target = kTarget, int max_extra = kMaxExtra) {
  if ((int)have.size() < r) return r;
  if (reachable(have) >= target || (int)have.size() >= r + max_extra) return std::max(r, (int)have.size() > r + max_extra ? (int)have.size() : r);
  return (int)have.size() + 1;
}
// May the copy at index `drop` be removed? Only if the piece keeps R copies and the others still reach the target (or there are more than R + kMaxExtra copies).
inline bool may_drop(int r, const std::vector<double>& have, size_t drop, double target = kTarget, int max_extra = kMaxExtra) {
  if ((int)have.size() <= r || drop >= have.size()) return false;
  if ((int)have.size() > r + max_extra) return true;
  std::vector<double> rest; for (size_t i = 0; i < have.size(); i++) if (i != drop) rest.push_back(have[i]);
  return reachable(rest) >= target;
}

}  // namespace swarm::avail
