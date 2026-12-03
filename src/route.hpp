// The route of a request through the pipeline (docs/DESIGN.md, "Over the internet": latency-aware planning). The model is a row of shards (emb, l0, l1, ..., head); a node can take a run of them one after
// the other without a network hop in between. A route cuts the row into runs and gives each run to a node that holds it. The request starts at the leader's node and comes back to it, so the cost of
// a route is the sum of the round trips of the hops (leader -> first node -> ... -> last node -> leader), plus a small price for every hop (the work of one more request) and for the load of the nodes
// that are used. This finds the route of the SMALLEST such cost exactly (dynamic programming over the boundaries of the row: only nodes that hold a shard are candidates for it, so it stays small
// however many nodes the swarm has), where the first version chose hop by hop. Pure data in, pure data out: tests/test_route.cpp tests it with made-up swarms.
#pragma once
#include <algorithm>
#include <functional>
#include <limits>
#include <string>
#include <vector>

namespace swarm::route {

struct NodeInfo {
  std::string name;
  std::vector<char> holds;   // holds[i]: this node can serve shard i of the row
  double load = 0;           // what using this node costs besides the network, in ms-equivalents (the master turns sessions and requests in flight into it)
};
struct Problem {
  size_t shards = 0;                       // the length of the row
  std::string start;                       // the leader's node: where the request comes from and returns to ("" if unknown)
  std::vector<NodeInfo> nodes;
  std::function<double(const std::string&, const std::string&)> rtt;   // round trip in ms between two nodes; negative if nobody has measured it
  double hop_cost = 0.3;                   // ms for one more hop, whatever the distance: fewer hops win when the distances are equal or unknown
  double unknown_rtt = 0.5;                // ms assumed for a pair that has not been measured: the caller passes the LARGEST round trip it knows, so that a path nobody has measured never looks better than one that was (0.5 if nothing is measured at all)
};
struct Hop { std::string node; size_t from = 0, to = 0; };   // shards [from, to) of the row

// Fills `out` with the cheapest route and returns true; false if some shard is held by nobody (`first_missing` is the first such position).
inline bool plan(const Problem& p, std::vector<Hop>& out, size_t& first_missing) {
  out.clear(); first_missing = 0; const size_t P = p.shards, N = p.nodes.size(); const double inf = std::numeric_limits<double>::infinity();
  if (P == 0) return true;
  auto dist = [&](const std::string& a, const std::string& b) { if (a == b) return 0.0; const double r = p.rtt ? p.rtt(a, b) : -1.0; return r >= 0 ? r : p.unknown_rtt; };
  std::vector<std::vector<size_t>> holders(P);   // for each shard, the nodes (indices) that hold it
  for (size_t i = 0; i < N; i++) for (size_t s = 0; s < P && s < p.nodes[i].holds.size(); s++) if (p.nodes[i].holds[s]) holders[s].push_back(i);
  for (size_t s = 0; s < P; s++) if (holders[s].empty()) { first_missing = s; return false; }
  struct State { double cost = std::numeric_limits<double>::infinity(); size_t prev_pos = 0; int prev_node = -1; };   // prev_node -1: the start
  std::vector<std::vector<State>> best(P + 1, std::vector<State>(N));
  struct Start { double cost = 0; } start;
  // boundary 0: the request is at the start node. Boundary b > 0: some node has just finished a run that ends at b.
  for (size_t pos = 0; pos < P; pos++) {
    // the states that are alive at this boundary
    std::vector<int> prevs; if (pos == 0) prevs.push_back(-1); else for (size_t j = 0; j < N; j++) if (best[pos][j].cost < inf) prevs.push_back((int)j);
    for (int pv : prevs) {
      const double base = pv < 0 ? start.cost : best[pos][(size_t)pv].cost; const std::string& from = pv < 0 ? p.start : p.nodes[(size_t)pv].name;
      for (size_t n : holders[pos]) {
        const NodeInfo& nd = p.nodes[n]; const double enter = base + (from.empty() ? 0.0 : dist(from, nd.name)) + p.hop_cost + nd.load;
        for (size_t len = 1; pos + len <= P && (pos + len - 1) < nd.holds.size() && nd.holds[pos + len - 1]; len++) {
          State& st = best[pos + len][n];
          if (enter < st.cost - 1e-12) { st.cost = enter; st.prev_pos = pos; st.prev_node = pv; }
        }
      }
    }
  }
  double total = inf; int last = -1;
  for (size_t n = 0; n < N; n++) if (best[P][n].cost < inf) { const double c = best[P][n].cost + (p.start.empty() ? 0.0 : dist(p.nodes[n].name, p.start)); if (c < total - 1e-12) { total = c; last = (int)n; } }
  if (last < 0) { first_missing = 0; return false; }
  size_t pos = P; int node = last;
  while (node >= 0 && pos > 0) { const State& st = best[pos][(size_t)node]; out.push_back({p.nodes[(size_t)node].name, st.prev_pos, pos}); pos = st.prev_pos; node = st.prev_node; }
  std::reverse(out.begin(), out.end()); return true;
}

}  // namespace swarm::route
