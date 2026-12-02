// Distributed trainer (`swarmllm dtrain`): runs optimizer steps over the worker pipeline.
//
// One step: the trainer samples the batch (a pure function of seed and step), pushes it forward through the hops, the last hop
// computes loss and starts backward, the earlier hops recompute their activations and run backward (gradients accumulate on the
// node that owns each shard), the per-tensor gradient norms are summed here (in tensor-name order, exactly like single-process
// training), then each shard's primary STAGES the AdamW update on itself and on all replicas, and after everybody has it the update
// is COMMITTED. If anything fails before the commit, the step is aborted everywhere and redone from scratch on a re-planned route;
// the weights never change before the commit, so a redo reproduces the same step bit for bit.
#pragma once
#include <chrono>
#include <condition_variable>
#include <exception>
#include <mutex>
#include <climits>
#include <cstring>
#include <fstream>
#include <functional>
#include <iterator>
#include <map>
#include <set>
#include <thread>
#include "json.hpp"
#include "net.hpp"
#include "shards.hpp"
#include "train.hpp"

namespace swarm {

struct DTrainOpts {
  std::string master = "127.0.0.1:7080", data;
  int steps = 100, batch = 8, retries = 6, log_every = 1, stop_after = 0;   // stop_after: pause after this step (the schedule still covers `steps`); run again to continue
  float lr = 3e-3f, wd = 0.1f, clip = 1.f, b1 = 0.9f, b2 = 0.95f; uint64_t seed = 42;
  int dp = 1;   // data parallelism: the batch is cut into this many groups of sequences, each computed over its OWN replicas of every shard (needs replication >= dp); their gradients are added in group order
  int microbatches = 1;   // the batch is cut into this many groups of sequences that flow through the hops one behind the other (0 = one per hop); the result does not depend on it
  bool chain = true;   // the workers hand activations to each other (TCHAIN); false: every activation goes through this process (the relay)
  bool ram = true; int snapshot_every = 100;   // keep the working state in the workers' RAM (no per-step disk writes), snapshot to disk every N steps; false: every step goes to disk
};

class DistTrainer {
 public:
  explicit DistTrainer(DTrainOpts o) : o_(std::move(o)) {}

  int run() {
    std::ifstream f(o_.data, std::ios::binary); std::string data((std::istreambuf_iterator<char>(f)), {});
    Json st = status(); read_config(st);
    const int T = cfg_.ctx;
    if ((int)data.size() < 4 * (T + 1)) { fprintf(stderr, "need --data with at least %d bytes\n", 4 * (T + 1)); return 1; }
    const size_t ntr = data.size() - data.size() / 20;
    long done = 0; std::string err;
    if (o_.ram) sync_with_snapshots();   // after a reboot or a partial loss: go back to the newest snapshot every shard has
    if (!find_start(done, err)) { fprintf(stderr, "cannot start: %s\n", err.c_str()); return 1; }   // resumes where the shards' AdamW state says training stopped
    st = status(); Plan p0; if (!plan(st, p0, err)) { fprintf(stderr, "cannot plan a route: %s\n", err.c_str()); return 1; }
    printf("distributed training on %zu hops: %zu bytes of data, %zu parameters, batch %d x ctx %d, steps %ld..%d\n", p0.hops.size(), data.size(), count_params(cfg_), o_.batch, T, done + 1, o_.steps);
    const int last = (o_.stop_after > 0 && o_.stop_after < o_.steps) ? o_.stop_after : o_.steps;
    if (done >= last) { printf("nothing to do: the model is already at step %ld\n", done); return 0; }
    // With the working state in the workers' RAM the disk copies are not touched while training runs, so the model stays in service: the master serves
    // it at a published version (the one this run starts from, then every snapshot). Otherwise the model changes on disk with every step: out of service.
    hold_ = (o_.ram && set_training(true)) ? Hold::Serving : Hold::None;
    struct Resume { DistTrainer* t; ~Resume() { t->release(); } } resume{this};
    if (o_.ram) {
      ram_ = enter_ram_mode();
      if (ram_) printf("working state kept in the workers' RAM, snapshot to disk every %d steps and at the end%s\n", o_.snapshot_every, hold_ == Hold::Serving ? "; the model stays in service (served at its last snapshot)" : "");
      else fprintf(stderr, "note: a worker cannot keep the training state in RAM (no tmpfs, or not enough RAM): committing every step to disk instead\n");
    }
    if (hold_ == Hold::Serving && !ram_) { set_training(false); hold_ = Hold::None; }
    if (hold_ == Hold::None) { set_maintenance(true); hold_ = Hold::Maintenance; }
    auto t0 = std::chrono::steady_clock::now(); long cur = done; snap_every_ = o_.snapshot_every; long next_snap = snap_every_ > 0 ? (done / snap_every_ + 1) * snap_every_ : 0;   // snapshots sit on multiples of the interval, also after a resume
    try {
      for (int step = (int)done + 1; step <= last; step++) {
        float gn = 0; double loss = run_step(step, data, ntr, gn); cur = step;
        double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        report(step, loss, gn, lr_at(step, o_.steps, o_.lr), (double)(step - done) * o_.batch * T / secs, step < last);
        if (step % o_.log_every == 0 || step == (int)done + 1 || step == last) {
          printf("step %5d  loss %.3f  gnorm %.2f  lr %.5f  %.0f tok/s\n", step, loss, gn, lr_at(step, o_.steps, o_.lr), (double)(step - done) * o_.batch * T / secs); fflush(stdout);
        }
        if (ram_ && o_.snapshot_every > 0 && step >= next_snap && step != last) { snapshot(step); next_snap = (step / snap_every_ + 1) * snap_every_; }
      }
    } catch (FatalStep& e) { fprintf(stderr, "training stopped: %s\n", e.what()); return 1; }   // a torn commit: leave the RAM state exactly as it is, the next run completes it
    catch (std::exception& e) {
      fprintf(stderr, "training stopped: %s\n(the model is consistent at the last committed step; run the same command again to resume)\n", e.what());
      try { finish_ram(cur); } catch (std::exception& e2) { fprintf(stderr, "(the training state stays in the workers' RAM: %s)\n", e2.what()); }
      return 1;
    }
    try { finish_ram(cur); } catch (std::exception& e2) { fprintf(stderr, "(could not finish cleanly: %s; the state stays in the workers' RAM, run the same command again)\n", e2.what()); return 1; }
    printf("trainer network traffic: %llu bytes sent, %llu bytes received (%s)\n", (unsigned long long)net::rpc_tx.load(), (unsigned long long)net::rpc_rx.load(), o_.chain ? "workers pass the activations on themselves" : "every activation goes through the trainer");
    return 0;
  }

 private:
  DTrainOpts o_; Config cfg_; std::map<std::string, long> ver_; std::map<std::string, double> bad_until_;
  struct Addr { std::string node, host; int port = 0; };
  struct Hop { Addr a; std::vector<std::string> shards; };
  struct Plan { std::vector<Hop> hops; std::vector<std::vector<Hop>> groups; std::map<std::string, std::vector<Addr>> replicas; std::vector<Addr> nodes; };   // hops: the first group's route (it also holds the total gradient); groups: the routes of the other data-parallel groups
  struct StepFailure : std::runtime_error { std::string node; StepFailure(const std::string& n, const std::string& m) : std::runtime_error(n + ": " + m), node(n) {} };
  struct FatalStep : std::runtime_error { using std::runtime_error::runtime_error; };
  static double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

  // Every command carries the term of the leader this trainer started under ("@term"): a worker that follows a NEWER leader refuses it, so a trainer that
  // outlived a failover stops instead of working against a stale view of the swarm (a new run resumes from the shards' own state).
  long term_ = 0;
  net::Reply rpc_t(const std::string& host, int port, const std::string& line, const std::string* payload = nullptr, int connect_ms = 1000, int io_ms = 20000) {
    return net::rpc(host, port, "@" + std::to_string(term_) + " " + line, payload, connect_ms, io_ms);
  }
  Json status() { Json j = Json::parse(net::http_call(o_.master, "GET", "/status")); term_ = (long)j.get("master").get("term").num((double)term_); return j; }
  void report(int step, double loss, float gnorm, float lr, double tok_s, bool active) {   // progress for `ctl status` and the dashboard (best effort)
    char b[320]; snprintf(b, sizeof b, "{\"active\":%s,\"step\":%d,\"steps\":%d,\"loss\":%.6g,\"gnorm\":%.6g,\"lr\":%.6g,\"tok_s\":%.1f}", active ? "true" : "false", step, o_.steps, loss, (double)gnorm, (double)lr, tok_s);
    try { net::http_call(o_.master, "POST", "/admin/train", b); } catch (...) {}
  }
  void set_maintenance(bool on) {
    try { Json r = Json::parse(net::http_call(o_.master, "POST", "/admin/maintenance", on ? "{\"on\":true}" : "{\"on\":false}"));
      if (!r.get("ok").b) fprintf(stderr, "master: %s\n", r.get("message").s.c_str()); }
    catch (std::exception& e) { fprintf(stderr, "maintenance %s failed: %s\n", on ? "on" : "off", e.what()); }
  }
  // Training mode of the master: the model stays in service and is served at published versions. false = the master refused (or is an older one):
  // the caller falls back to maintenance mode.
  bool set_training(bool on) {
    try { Json r = Json::parse(net::http_call(o_.master, "POST", "/admin/training", on ? "{\"on\":true}" : "{\"on\":false}"));
      if (!r.get("ok").b) { fprintf(stderr, "master: %s%s\n", r.get("message").s.c_str(), on ? " (the model is out of service during this run)" : ""); return false; }
      return true; }
    catch (std::exception& e) { if (!on) fprintf(stderr, "training mode off failed: %s\n", e.what()); return false; }
  }
  enum class Hold { None, Serving, Maintenance }; Hold hold_ = Hold::None;
  void release() {   // give the model back to the master's normal mode (once)
    const Hold h = hold_; hold_ = Hold::None;
    if (h == Hold::Serving) set_training(false); else if (h == Hold::Maintenance) set_maintenance(false);
  }
  void read_config(const Json& st) { const Json& c = st.get("config"); cfg_.vocab = (int)c.get("vocab").num(); cfg_.d = (int)c.get("d").num(); cfg_.layers = (int)c.get("layers").num(); cfg_.heads = (int)c.get("heads").num(); cfg_.ctx = (int)c.get("ctx").num(); cfg_.ff = (int)c.get("ff").num(); }
  std::string cfgs() const { return std::to_string(cfg_.vocab) + " " + std::to_string(cfg_.d) + " " + std::to_string(cfg_.layers) + " " + std::to_string(cfg_.heads) + " " + std::to_string(cfg_.ctx) + " " + std::to_string(cfg_.ff); }
  std::string specs(const Hop& h) const { std::string r; for (auto& s : h.shards) r += (r.empty() ? "" : ",") + s + "@" + std::to_string(ver_.at(s)); return r; }
  static unsigned bits(float f) { unsigned u; memcpy(&u, &f, 4); return u; }

  // The TRUE version of every shard on every node, asked from the workers themselves (the master's view is a heartbeat old, and
  // training changes every version many times a second). A node that does not answer is not used.
  std::map<std::string, std::map<std::string, long>> actual_versions(const std::vector<Addr>& nodes) {
    std::map<std::string, std::map<std::string, long>> r;
    for (auto& a : nodes) { auto x = rpc_t(a.host, a.port, "TVER", nullptr, 1000, 10000); if (!x.ok) continue; auto& m = r[a.node]; std::istringstream ls(x.payload); std::string sh; long v; while (ls >> sh >> v) m[sh] = v; }
    return r;
  }
  // Route over live nodes that hold the CURRENT version of each shard (consecutive shards on one node = one hop), skipping recently
  // failed nodes. Replicas that fell behind are re-synced from a current holder first, so redundancy is real during training.
  bool plan(const Json& st, Plan& p, std::string& err) {
    std::map<std::string, Addr> alive;
    for (auto& n : st.get("nodes").a) if (n.get("state").s == "alive") { std::string ad = n.get("address").s; auto c = ad.rfind(':'); alive[n.get("name").s] = Addr{n.get("name").s, ad.substr(0, c), atoi(ad.c_str() + c + 1)}; }
    std::vector<Addr> all; for (auto& [n, a] : alive) all.push_back(a);
    auto actual = actual_versions(all); auto order = shard_names(cfg_);
    for (auto& sh : order) { long mx = -1; for (auto& [n, m] : actual) { auto it = m.find(sh); if (it != m.end()) mx = std::max(mx, it->second); } if (mx < 0) { err = "no live node holds shard '" + sh + "'"; return false; } ver_[sh] = mx; }
    long v0 = ver_[order[0]]; for (auto& sh : order) if (ver_[sh] != v0) { err = "shards are at different versions (" + sh + " is at " + std::to_string(ver_[sh]) + ", " + order[0] + " at " + std::to_string(v0) + ")"; return false; }
    auto usable = [&](const std::string& nd) { auto b = bad_until_.find(nd); return b == bad_until_.end() || b->second < now(); };
    std::map<std::string, std::set<std::string>> cand;
    for (auto& [nd, m] : actual) for (auto& [sh, v] : m) if (v == ver_[sh] && usable(nd)) cand[sh].insert(nd);
    for (auto& [nd, m] : actual) for (auto& [sh, v] : m) {   // heal: a replica behind the current version fetches it from a current holder
      if (v >= ver_[sh] || !usable(nd) || cand[sh].empty()) continue;
      const Addr& src = alive[*cand[sh].begin()];
      auto r = rpc_t(alive[nd].host, alive[nd].port, "FETCH " + sh + " " + src.host + " " + std::to_string(src.port), nullptr, 2000, 120000);
      if (r.ok) cand[sh].insert(nd);
    }
    p = Plan();
    auto build = [&](std::map<std::string, std::set<std::string>>& cd, std::vector<Hop>& hops) -> bool {   // consecutive shards on one node = one hop
      size_t pos = 0;
      while (pos < order.size()) {
        std::string best; size_t best_run = 0;
        for (auto& nd : cd[order[pos]]) { size_t run = 0; while (pos + run < order.size() && cd[order[pos + run]].count(nd)) run++; if (run > best_run) { best_run = run; best = nd; } }
        if (best.empty()) { err = "no usable node holds the current version of shard '" + order[pos] + "'"; return false; }
        Hop h; h.a = alive[best]; h.shards.assign(order.begin() + pos, order.begin() + pos + best_run); hops.push_back(h); pos += best_run;
      }
      return true;
    };
    if (!build(cand, p.hops)) return false;
    std::map<std::string, std::set<std::string>> used; for (auto& h : p.hops) for (auto& s : h.shards) used[s].insert(h.a.node);
    for (int g = 1; g < o_.dp; g++) {   // data parallelism: every further group gets replicas the earlier groups do not use for that shard
      auto cd = cand; for (auto& [sh, nodes] : used) for (auto& nd : nodes) cd[sh].erase(nd);
      std::vector<Hop> hops; std::string why;
      if (!build(cd, hops)) { err = "--dp " + std::to_string(o_.dp) + " needs " + std::to_string(o_.dp) + " current replicas of every shard on live nodes (replication >= " + std::to_string(o_.dp) + "): " + err; return false; }
      for (auto& h : hops) for (auto& s : h.shards) used[s].insert(h.a.node);
      p.groups.push_back(hops);
    }
    for (auto& h : p.hops) for (auto& s : h.shards) for (auto& nd : cand[s]) if (nd != h.a.node) p.replicas[s].push_back(alive[nd]);
    for (auto& [n, m] : actual) p.nodes.push_back(alive[n]);
    return true;
  }
  // Run the jobs concurrently (they are independent calls to different workers); the first exception is rethrown once all have finished.
  static void par(std::vector<std::function<void()>>& jobs) {
    if (jobs.size() == 1) { jobs[0](); return; }
    std::vector<std::thread> th; std::exception_ptr first; std::mutex mu;
    for (auto& j : jobs) th.emplace_back([&] { try { j(); } catch (...) { std::lock_guard<std::mutex> lk(mu); if (!first) first = std::current_exception(); } });
    for (auto& t : th) t.join();
    if (first) std::rethrow_exception(first);
  }
  net::Reply call(const Addr& a, const std::string& line, const std::string* payload = nullptr, int io_ms = 600000) {
    auto r = rpc_t(a.host, a.port, line, payload, 2000, io_ms);
    if (!r.ok && r.line.find("stale-term") != std::string::npos) throw FatalStep("the swarm has a newer leader (" + r.line.substr(0, 60) + "): run the same command again, training resumes from the shards' state");
    if (!r.ok) {
      std::string node = a.node;   // a chained step names the worker that failed ("ERR @node: reason"), however deep in the chain it was
      if (r.line.rfind("ERR @", 0) == 0) { const size_t c = r.line.find(':', 5); if (c != std::string::npos) node = r.line.substr(5, c - 5); }
      throw StepFailure(node, r.line.substr(0, 300));
    }
    return r;
  }
  long rid_ = 0;   // the attempt number of the step in progress: chains of an aborted attempt are refused by the workers
  // Where did training stop? Every shard's AdamW state records its step. If a previous run died while committing, some shards are one
  // step ahead of the others: finish that commit if the staged updates still exist, otherwise refuse (never train on a torn model).
  bool find_start(long& done, std::string& err) {
    for (int round = 0; round < 2; round++) {
      Json st = status(); Plan p; if (!plan(st, p, err)) return false;
      long tmin = LONG_MAX, tmax = -1;
      for (auto& hop : p.hops) for (auto& sh : hop.shards) {
        auto r = rpc_t(hop.a.host, hop.a.port, "TINFO " + sh, nullptr, 2000, 20000); long v = 0, t = -1; if (r.ok) sscanf(r.line.c_str(), "OK %ld %ld", &v, &t);
        t = std::max(0L, t); tmin = std::min(tmin, t); tmax = std::max(tmax, t);
      }
      if (tmin == tmax) { done = tmax; return true; }
      if (round == 1) break;
      fprintf(stderr, "a previous run was interrupted while committing (shards are at optimizer steps %ld..%ld): completing the commit of step %ld\n", tmin, tmax, tmax);
      std::string all; for (auto& sh : shard_names(cfg_)) all += (all.empty() ? "" : ",") + sh;
      for (auto& a : p.nodes) rpc_t(a.host, a.port, "TCOMMIT " + std::to_string(tmax) + " " + all, nullptr, 2000, 120000);
      std::this_thread::sleep_for(std::chrono::milliseconds(2500));
    }
    err = "shards are at different optimizer steps and the staged update is gone; restore a consistent model (re-push a saved one) first";
    return false;
  }

  // ---- RAM-resident working state (the workers' side: TRAMON / TSNAP / TSNAPGC / TSNAPS / TRESTORE; docs/DESIGN.md, "Write endurance") ----------------
  bool ram_ = false;
  std::vector<Addr> alive_nodes() {
    Json st = status(); std::vector<Addr> v;
    for (auto& n : st.get("nodes").a) if (n.get("state").s == "alive") { std::string ad = n.get("address").s; auto c = ad.rfind(':'); v.push_back(Addr{n.get("name").s, ad.substr(0, c), atoi(ad.c_str() + c + 1)}); }
    return v;
  }
  std::vector<net::Reply> ask_all(const std::vector<Addr>& nodes, const std::string& line, int io_ms = 600000) {   // the same request to every node, in parallel
    std::vector<net::Reply> r(nodes.size()); std::vector<std::thread> th;
    for (size_t i = 0; i < nodes.size(); i++) th.emplace_back([&, i] { r[i] = rpc_t(nodes[i].host, nodes[i].port, line, nullptr, 2000, io_ms); });
    for (auto& t : th) t.join();
    return r;
  }
  std::string all_shards() const { std::string a; for (auto& s : shard_names(cfg_)) a += (a.empty() ? "" : ",") + s; return a; }
  // Every node moves the shards it holds into RAM. All or nothing: if any node cannot, none does and the run commits every step to disk.
  bool enter_ram_mode() {
    auto nodes = alive_nodes(); auto rs = ask_all(nodes, "TRAMON " + all_shards()); bool ok = true;
    for (auto& r : rs) { if (!r.ok) { ok = false; continue; } std::istringstream ls(r.payload); std::string s, m; while (ls >> s >> m) if (m == "disk") ok = false; }
    if (!ok) ask_all(nodes, "TRESTORE -1");
    return ok;
  }
  int snap_every_ = 0;   // the snapshot interval in force: it doubles (up to 8x) while a worker's write budget is used up, and relaxes again afterwards
  bool snapshot(long step, bool fin = false) {   // every node writes its RAM-resident shards to disk as a set; only when all have, the older sets are deleted
    auto nodes = alive_nodes(); auto rs = ask_all(nodes, "TSNAP " + std::to_string(step) + (fin ? " final" : ""));
    for (auto& r : rs) if (!r.ok) {
      const bool budget = r.line.find("write budget") != std::string::npos;
      if (budget) { snap_every_ = std::min(snap_every_ * 2, o_.snapshot_every * 8); fprintf(stderr, "a worker's disk write budget is used up (%s): snapshots every %d steps for now\n", r.line.substr(0, 150).c_str(), snap_every_); }
      else fprintf(stderr, "warning: the snapshot at step %ld failed (%s): the previous one stays valid\n", step, r.line.c_str());
      for (auto& q : rs) if (q.ok) {}   // the nodes that did write keep their set; the older ones are only deleted after a complete snapshot
      return false;
    }
    snap_every_ = std::max(o_.snapshot_every, snap_every_ / 2);
    // While the model is served from the snapshots the one before this stays too: sessions that began on it finish there, and the master moves to the new
    // one only once every shard has it. (Otherwise only the newest set is kept: a set is a full copy of weights and optimizer state.)
    ask_all(nodes, "TSNAPGC " + std::to_string(hold_ == Hold::Serving && last_snap_ >= 0 ? last_snap_ : step) + " " + std::to_string(hold_ == Hold::Serving ? kServeGraceS : 0)); last_snap_ = step; return true;
  }
  long last_snap_ = -1;   // the newest complete snapshot of this run
  static constexpr int kServeGraceS = 30;   // while the model is served from snapshots, a set stays at least this long (the master's view of a worker is a heartbeat old)
  void finish_ram(long step) {   // training ended with a consistent model at `step`: make it durable and go back to ordinary files
    if (!ram_) return;
    if (!snapshot(step, true)) { fprintf(stderr, "the final snapshot failed: the training state stays in the workers' RAM; run the same command again to continue or to retry\n"); return; }
    auto nodes = alive_nodes(); ask_all(nodes, "TRESTORE " + std::to_string(step)); ram_ = false;   // the disk copies are now the final model
    release();                                                                                         // the master goes back to serving them (sessions on the last snapshot carry on: it is the same version)
    ask_all(nodes, "TSNAPGC 4611686018427387904");                                                     // and only now the snapshot sets can go
  }
  long common_snapshot(const std::vector<Addr>& nodes) {   // the newest step for which every shard has a complete set on some node, or -1
    std::map<std::string, std::set<long>> have;
    for (auto& r : ask_all(nodes, "TSNAPS", 60000)) if (r.ok) { std::istringstream ls(r.payload); std::string s; long st, v; while (ls >> s >> st >> v) have[s].insert(st); }
    long best = -1; if (have.empty() || have.size() < shard_names(cfg_).size()) return -1;
    for (long st : have.begin()->second) { bool all = true; for (auto& sh : shard_names(cfg_)) if (!have[sh].count(st)) { all = false; break; } if (all) best = std::max(best, st); }
    return best;
  }
  // After a reboot the RAM state is gone and the disk holds the last snapshot; after a partial loss the survivors are ahead of the rebooted. If some shard has
  // no copy at the newest step, or the disk is behind the snapshots, go back to the newest snapshot every shard has (training then replays the same steps).
  void sync_with_snapshots() {
    auto nodes = alive_nodes(); const long snap = common_snapshot(nodes); if (snap < 0) return;
    std::map<std::string, long> best; for (auto& sh : shard_names(cfg_)) best[sh] = -1;
    for (auto& a : nodes) {
      auto x = rpc_t(a.host, a.port, "TVER", nullptr, 1000, 10000); if (!x.ok) continue;
      std::istringstream ls(x.payload); std::string sh; long v; while (ls >> sh >> v) {
        auto r = rpc_t(a.host, a.port, "TINFO " + sh, nullptr, 2000, 20000); long vv = 0, t = -1; if (r.ok) sscanf(r.line.c_str(), "OK %ld %ld", &vv, &t);
        if (best.count(sh)) best[sh] = std::max(best[sh], std::max(0L, t));
      }
    }
    long lo = LONG_MAX, hi = -1; for (auto& [sh, t] : best) { lo = std::min(lo, t); hi = std::max(hi, t); }
    if (lo >= 0 && hi - lo <= 1 && hi >= snap) return;   // the live state is complete, consistent and not older than the snapshots (a one-step gap is a torn commit: find_start completes it)
    fprintf(stderr, "restoring the snapshot at step %ld (the live shards are at steps %ld..%ld)\n", snap, lo, hi);
    set_maintenance(true);   // the live copies are replaced under the served model: out of service for the moment, so no answer mixes the two versions
    ask_all(nodes, "TRESTORE " + std::to_string(snap));
    set_maintenance(false);
  }
  void abort_nodes(const std::vector<Addr>& nodes) {   // TABORT to every node at once (a node that does not answer is skipped)
    std::vector<std::thread> th; for (auto& a : nodes) th.emplace_back([&, a] { rpc_t(a.host, a.port, "TABORT", nullptr, 1000, 15000); });
    for (auto& t : th) t.join();
  }
  void abort_all(const Json* st) {
    try { Json s = st ? *st : status(); for (auto& n : s.get("nodes").a) if (n.get("state").s == "alive") { std::string ad = n.get("address").s; auto c = ad.rfind(':'); rpc_t(ad.substr(0, c), atoi(ad.c_str() + c + 1), "TABORT", nullptr, 1000, 10000); } } catch (...) {}
  }

  double run_step(int step, const std::string& data, size_t ntr, float& gnorm) {
    for (int attempt = 0;; attempt++) {
      try { return try_step(step, data, ntr, gnorm); }
      catch (FatalStep&) { throw; }
      catch (std::exception& e) {
        if (auto* sf = dynamic_cast<StepFailure*>(&e)) bad_until_[sf->node] = now() + 15;
        fprintf(stderr, "step %d attempt %d failed: %s\n", step, attempt + 1, e.what());
        abort_all(nullptr);
        if (attempt >= o_.retries) throw std::runtime_error(std::string("giving up on step ") + std::to_string(step) + ": " + e.what());
        std::this_thread::sleep_for(std::chrono::milliseconds(2500));   // let heartbeats settle, then re-plan
      }
    }
  }

  double try_step(int step, const std::string& data, size_t ntr, float& gnorm_out) {
    Json st = status();
    Plan P; std::string err; if (!plan(st, P, err)) throw std::runtime_error("cannot plan a route: " + err);
    const bool timing = getenv("SWARM_TIMING") != nullptr; double t_mark = now(); std::string tline;
    auto lap = [&](const char* what) { const double t = now(); if (timing) { char b[64]; snprintf(b, sizeof b, " %s %.0f ms", what, (t - t_mark) * 1e3); tline += b; } t_mark = t; };
    const long rid = ++rid_;
    { std::vector<std::function<void()>> jobs; for (auto& a : P.nodes) jobs.push_back([&, a] { call(a, "TZERO " + std::to_string(rid), nullptr, 30000); }); par(jobs); }   // clean slate: no gradients, no staged updates anywhere
    lap("zero");
    const int T = cfg_.ctx, B = o_.batch; const size_t rows = (size_t)B * T;
    auto batch = sample_batch(data, ntr, T, B, o_.seed, step);
    std::string tokens(rows * 4, '\0'), targets(rows * 4, '\0');
    for (int b = 0; b < B; b++) for (int t = 0; t < T; t++) { int32_t x = batch[b][t], y = batch[b][t + 1]; memcpy(&tokens[((size_t)b * T + t) * 4], &x, 4); memcpy(&targets[((size_t)b * T + t) * 4], &y, 4); }
    // MICRO-BATCH PIPELINE. The batch is cut into M contiguous groups of sequences. Forward passes are stateless (the backward hop recomputes from its stored
    // input), so they run concurrently, which keeps every hop busy; but gradients ACCUMULATE on a worker in the order its backward calls arrive, and single-process
    // training accumulates sequence by sequence in order. So each hop's backward calls go through a turnstile: micro-batch m may enter hop h only after m-1 has left
    // it. Every worker therefore sums its gradients in exactly the single-process order, and the result is bit-identical for any M.
    // DATA PARALLELISM: with G groups the sequences are cut into G contiguous ranges; each group runs its own pipeline over its OWN replicas of every shard, so its
    // gradients are separate (each accumulates from zero over its own sequences in order). Afterwards the other groups' gradients are added to the first group's, in
    // group order (TGRADGET / TGRADADD): the canonical order that `train --dp-groups G` computes on one machine. G = 1 is the plain pipeline.
    const int G = 1 + (int)P.groups.size(); std::vector<const std::vector<Hop>*> routes{&P.hops}; for (auto& g : P.groups) routes.push_back(&g);
    std::vector<float> seq_loss(B, 0.f); const float scale = 1.f / B;   // the scale is per sequence of the WHOLE batch
    std::mutex tmu; std::condition_variable tcv; bool failed = false; std::exception_ptr first;
    std::vector<std::vector<int>> through(G), fthrough(G);   // per group and hop: how many micro-batches have left the hop in the backward / the forward direction
    auto turn = [&](int g, size_t h, int m) { std::unique_lock<std::mutex> lk(tmu); tcv.wait(lk, [&] { return failed || through[g][h] == m; }); if (failed) throw std::runtime_error("another micro-batch failed"); };
    auto left = [&](int g, size_t h) { { std::lock_guard<std::mutex> lk(tmu); through[g][h]++; } tcv.notify_all(); };
    // Forward passes enter each hop in order too: a hop's cores are busy with one micro-batch at a time, so letting all of them in at once would only slow each down
    // and keep them in lockstep. One behind the other, hop h works on micro-batch m while hop h+1 works on m-1: that is the overlap.
    auto fturn = [&](int g, size_t h, int m) { std::unique_lock<std::mutex> lk(tmu); tcv.wait(lk, [&] { return failed || fthrough[g][h] == m; }); if (failed) throw std::runtime_error("another micro-batch failed"); };
    auto fleft = [&](int g, size_t h) { { std::lock_guard<std::mutex> lk(tmu); fthrough[g][h]++; } tcv.notify_all(); };
    std::vector<std::thread> th;
    for (int g = 0; g < G; g++) {
      const std::vector<Hop>& hops = *routes[g]; const size_t Hg = hops.size(); through[g].assign(Hg, 0); fthrough[g].assign(Hg, 0);
      const int g0 = B * g / G, g1 = B * (g + 1) / G, n = g1 - g0;
      const int M = std::max(1, std::min(o_.microbatches > 0 ? o_.microbatches : (int)Hg, n));   // micro-batches of this group
      std::vector<int> lo(M + 1); for (int m = 0; m <= M; m++) lo[m] = g0 + (int)((long)n * m / M);
      auto run_micro = [&, g, Hg](int m, std::vector<int> lo_) {
        try {
          const int Bm = lo_[m + 1] - lo_[m]; const std::string shape = " " + std::to_string(Bm) + " " + std::to_string(T);
          std::vector<std::string> hin(Hg); hin[0] = tokens.substr((size_t)lo_[m] * T * 4, (size_t)Bm * T * 4);
          for (size_t h = 0; h + 1 < Hg; h++) { fturn(g, h, m); hin[h + 1] = call((*routes[g])[h].a, "TFWD " + cfgs() + " " + specs((*routes[g])[h]) + shape, &hin[h]).payload; fleft(g, h); }
          turn(g, Hg - 1, m);   // last hop: head, loss and the first part of backward
          std::string pl = hin[Hg - 1] + targets.substr((size_t)lo_[m] * T * 4, (size_t)Bm * T * 4);
          auto r = call((*routes[g])[Hg - 1].a, "TSTEP " + cfgs() + " " + specs((*routes[g])[Hg - 1]) + shape + " " + std::to_string(bits(scale)), &pl);
          if (r.payload.size() < (size_t)Bm * 4) throw std::runtime_error("short reply from the last hop");
          for (int i = 0; i < Bm; i++) memcpy(&seq_loss[lo_[m] + i], &r.payload[(size_t)i * 4], 4);
          std::string dy = r.payload.substr((size_t)Bm * 4); left(g, Hg - 1);
          for (size_t h = Hg - 1; h-- > 0;) { turn(g, h, m); std::string pb = hin[h] + dy; dy = call((*routes[g])[h].a, "TBWD " + cfgs() + " " + specs((*routes[g])[h]) + shape, &pb).payload; left(g, h); }
        } catch (...) { { std::lock_guard<std::mutex> lk(tmu); if (!failed) { failed = true; first = std::current_exception(); } } tcv.notify_all(); }
      };
      // CHAINED: the whole micro-batch (forward through every hop and back) is ONE call to the first hop, which passes the activations on itself (Worker::chain_hop).
      // The trainer sends the tokens and targets and gets the losses back; the turnstiles that order the micro-batches live on the workers.
      auto run_chain = [&, g, Hg](int m, std::vector<int> lo_) {
        try {
          const int Bm = lo_[m + 1] - lo_[m]; const auto& hs = *routes[g];
          std::string rest; for (size_t h = 1; h < Hg; h++) rest += (rest.empty() ? "" : ";") + hs[h].a.node + "|" + hs[h].a.host + "|" + std::to_string(hs[h].a.port) + "|" + specs(hs[h]);
          if (rest.empty()) rest = "-";
          std::string pl = tokens.substr((size_t)lo_[m] * T * 4, (size_t)Bm * T * 4) + targets.substr((size_t)lo_[m] * T * 4, (size_t)Bm * T * 4);
          auto r = call(hs[0].a, "TCHAIN " + cfgs() + " " + std::to_string(rid) + " " + std::to_string(g) + " 0 " + std::to_string(m) + " " + std::to_string(Bm) + " " + std::to_string(T) + " " + std::to_string(bits(scale)) + " " + specs(hs[0]) + " " + rest, &pl);
          if (r.payload.size() != (size_t)Bm * 4) throw std::runtime_error("bad reply from the first hop");
          for (int i = 0; i < Bm; i++) memcpy(&seq_loss[lo_[m] + i], &r.payload[(size_t)i * 4], 4);
        } catch (...) {
          bool mine = false; { std::lock_guard<std::mutex> lk(tmu); if (!failed) { failed = true; first = std::current_exception(); mine = true; } } tcv.notify_all();
          // The ordering of the micro-batches lives on the workers: a chain that waits there for the one that just failed would wait forever, and this thread's call
          // would never return. Declare the attempt dead everywhere; the waiting chains give up and every thread can finish.
          if (mine) abort_nodes(P.nodes);
        }
      };
      for (int m = 0; m < M; m++) { if (o_.chain) th.emplace_back(run_chain, m, lo); else th.emplace_back(run_micro, m, lo); }
    }
    for (auto& t : th) t.join();
    if (first) std::rethrow_exception(first);
    if (G > 1) {   // the total gradient: group 0 + group 1 + ... in this order, per shard (different shards are independent, so they go at the same time)
      std::vector<std::function<void()>> jobs;
      for (auto& hop0 : P.hops) for (auto& sh : hop0.shards) {
        std::vector<Addr> src; for (int g = 1; g < G; g++) for (auto& hop : *routes[g]) for (auto& s2 : hop.shards) if (s2 == sh) src.push_back(hop.a);
        jobs.push_back([&, a0 = hop0.a, sh, src] { for (auto& a : src) { auto got = call(a, "TGRADGET " + sh, nullptr, 600000); call(a0, "TGRADADD " + sh, &got.payload, 600000); } });
      }
      par(jobs);
    }
    double loss = 0; for (int b = 0; b < B; b++) loss += seq_loss[b];   // summed in sequence order, as single-process training does
    lap("fwd+bwd");
    // global gradient norm: per-tensor sums of squares, added up in tensor-name order (as single-process training does)
    std::map<std::string, double> sq;
    { std::mutex sm; std::vector<std::function<void()>> jobs;
      for (auto& hop : P.hops) jobs.push_back([&, a = hop.a] { std::istringstream ls(call(a, "TNORM", nullptr, 30000).payload); std::string name, grad_hash; double v; std::lock_guard<std::mutex> lk(sm); while (ls >> name >> v >> grad_hash) sq[name] = v; });   // (the hash column fingerprints the gradient: handy when hunting a divergence)
      par(jobs); }
    lap("norm");
    double total = 0; for (auto& kv : sq) total += kv.second;
    float gnorm; float cs = grad_clip_scale(total, o_.clip, gnorm);
    // stage the update on every primary (which also sends it to the replicas) ...
    const float lr = lr_at(step, o_.steps, o_.lr);
    std::string all; { std::vector<std::function<void()>> jobs; std::mutex wm;
      for (auto& hop : P.hops) for (auto& sh : hop.shards) {
        all += (all.empty() ? "" : ",") + sh;
        std::string reps; for (auto& a : P.replicas[sh]) reps += " " + a.host + ":" + std::to_string(a.port);
        const std::string line = "TSTAGE " + cfgs() + " " + sh + "@" + std::to_string(ver_.at(sh)) + " " + std::to_string(step) + " " + std::to_string(bits(lr)) + " " + std::to_string(bits(o_.wd)) + " " + std::to_string(bits(o_.b1)) + " " + std::to_string(bits(o_.b2)) + " " + std::to_string(bits(cs)) + reps;
        jobs.push_back([&, a = hop.a, sh, line] { auto rs = call(a, line, nullptr, 600000);   // the primaries of different shards work at the same time
          if (!rs.payload.empty()) { std::lock_guard<std::mutex> lk(wm); fprintf(stderr, "warning: shard %s: replica(s) did not take the staged update (they will be repaired): %s\n", sh.c_str(), rs.payload.c_str()); } });
      }
      par(jobs); }
    lap("stage");
    // ... then commit everywhere. From here the step is final: every shard must be committed on at least one node.
    std::map<std::string, int> committed;
    { std::mutex cm; std::vector<std::function<void()>> jobs;
      for (auto& a : P.nodes) jobs.push_back([&, a] { auto rc = rpc_t(a.host, a.port, "TCOMMIT " + std::to_string(step) + " " + all, nullptr, 2000, 120000); if (rc.ok) { std::istringstream ls(rc.payload); std::string s; std::lock_guard<std::mutex> lk(cm); while (ls >> s) committed[s]++; } });
      par(jobs); }
    lap("commit"); if (timing) fprintf(stderr, "step %d:%s\n", step, tline.c_str());
    for (auto& hop : P.hops) for (auto& sh : hop.shards) if (!committed[sh]) throw FatalStep("commit incomplete: no node committed shard " + sh + " for step " + std::to_string(step) + " - restore from a checkpoint");
    gnorm_out = gnorm; return loss / B;
  }
};

}  // namespace swarm
