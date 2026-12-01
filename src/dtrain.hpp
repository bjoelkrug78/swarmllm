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
#include <climits>
#include <cstring>
#include <fstream>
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
    set_maintenance(true);   // the model changes with every step: keep it out of service
    struct Resume { DistTrainer* t; ~Resume() { t->set_maintenance(false); } } resume{this};
    if (o_.ram) {
      ram_ = enter_ram_mode();
      if (ram_) printf("working state kept in the workers' RAM, snapshot to disk every %d steps and at the end\n", o_.snapshot_every);
      else fprintf(stderr, "note: a worker cannot keep the training state in RAM (no tmpfs, or not enough RAM): committing every step to disk instead\n");
    }
    auto t0 = std::chrono::steady_clock::now(); long cur = done;
    try {
      for (int step = (int)done + 1; step <= last; step++) {
        float gn = 0; double loss = run_step(step, data, ntr, gn); cur = step;
        double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        report(step, loss, gn, lr_at(step, o_.steps, o_.lr), (double)(step - done) * o_.batch * T / secs, step < last);
        if (step % o_.log_every == 0 || step == (int)done + 1 || step == last) {
          printf("step %5d  loss %.3f  gnorm %.2f  lr %.5f  %.0f tok/s\n", step, loss, gn, lr_at(step, o_.steps, o_.lr), (double)(step - done) * o_.batch * T / secs); fflush(stdout);
        }
        if (ram_ && o_.snapshot_every > 0 && step % o_.snapshot_every == 0 && step != last) snapshot(step);
      }
    } catch (FatalStep& e) { fprintf(stderr, "training stopped: %s\n", e.what()); return 1; }   // a torn commit: leave the RAM state exactly as it is, the next run completes it
    catch (std::exception& e) { fprintf(stderr, "training stopped: %s\n(the model is consistent at the last committed step; run the same command again to resume)\n", e.what()); finish_ram(cur); return 1; }
    finish_ram(cur);
    return 0;
  }

 private:
  DTrainOpts o_; Config cfg_; std::map<std::string, long> ver_; std::map<std::string, double> bad_until_;
  struct Addr { std::string node, host; int port = 0; };
  struct Hop { Addr a; std::vector<std::string> shards; };
  struct Plan { std::vector<Hop> hops; std::map<std::string, std::vector<Addr>> replicas; std::vector<Addr> nodes; };
  struct StepFailure : std::runtime_error { std::string node; StepFailure(const std::string& n, const std::string& m) : std::runtime_error(n + ": " + m), node(n) {} };
  struct FatalStep : std::runtime_error { using std::runtime_error::runtime_error; };
  static double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

  Json status() { return Json::parse(net::http_call(o_.master, "GET", "/status")); }
  void report(int step, double loss, float gnorm, float lr, double tok_s, bool active) {   // progress for `ctl status` and the dashboard (best effort)
    char b[320]; snprintf(b, sizeof b, "{\"active\":%s,\"step\":%d,\"steps\":%d,\"loss\":%.6g,\"gnorm\":%.6g,\"lr\":%.6g,\"tok_s\":%.1f}", active ? "true" : "false", step, o_.steps, loss, (double)gnorm, (double)lr, tok_s);
    try { net::http_call(o_.master, "POST", "/admin/train", b); } catch (...) {}
  }
  void set_maintenance(bool on) {
    try { Json r = Json::parse(net::http_call(o_.master, "POST", "/admin/maintenance", on ? "{\"on\":true}" : "{\"on\":false}"));
      if (!r.get("ok").b) fprintf(stderr, "master: %s\n", r.get("message").s.c_str()); }
    catch (std::exception& e) { fprintf(stderr, "maintenance %s failed: %s\n", on ? "on" : "off", e.what()); }
  }
  void read_config(const Json& st) { const Json& c = st.get("config"); cfg_.vocab = (int)c.get("vocab").num(); cfg_.d = (int)c.get("d").num(); cfg_.layers = (int)c.get("layers").num(); cfg_.heads = (int)c.get("heads").num(); cfg_.ctx = (int)c.get("ctx").num(); cfg_.ff = (int)c.get("ff").num(); }
  std::string cfgs() const { return std::to_string(cfg_.vocab) + " " + std::to_string(cfg_.d) + " " + std::to_string(cfg_.layers) + " " + std::to_string(cfg_.heads) + " " + std::to_string(cfg_.ctx) + " " + std::to_string(cfg_.ff); }
  std::string specs(const Hop& h) const { std::string r; for (auto& s : h.shards) r += (r.empty() ? "" : ",") + s + "@" + std::to_string(ver_.at(s)); return r; }
  static unsigned bits(float f) { unsigned u; memcpy(&u, &f, 4); return u; }

  // The TRUE version of every shard on every node, asked from the workers themselves (the master's view is a heartbeat old, and
  // training changes every version many times a second). A node that does not answer is not used.
  std::map<std::string, std::map<std::string, long>> actual_versions(const std::vector<Addr>& nodes) {
    std::map<std::string, std::map<std::string, long>> r;
    for (auto& a : nodes) { auto x = net::rpc(a.host, a.port, "TVER", nullptr, 1000, 10000); if (!x.ok) continue; auto& m = r[a.node]; std::istringstream ls(x.payload); std::string sh; long v; while (ls >> sh >> v) m[sh] = v; }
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
      auto r = net::rpc(alive[nd].host, alive[nd].port, "FETCH " + sh + " " + src.host + " " + std::to_string(src.port), nullptr, 2000, 120000);
      if (r.ok) cand[sh].insert(nd);
    }
    size_t pos = 0; p = Plan();
    while (pos < order.size()) {
      std::string best; size_t best_run = 0;
      for (auto& nd : cand[order[pos]]) { size_t run = 0; while (pos + run < order.size() && cand[order[pos + run]].count(nd)) run++; if (run > best_run) { best_run = run; best = nd; } }
      if (best.empty()) { err = "no usable node holds the current version of shard '" + order[pos] + "'"; return false; }
      Hop h; h.a = alive[best]; h.shards.assign(order.begin() + pos, order.begin() + pos + best_run); p.hops.push_back(h); pos += best_run;
    }
    for (auto& h : p.hops) for (auto& s : h.shards) for (auto& nd : cand[s]) if (nd != h.a.node) p.replicas[s].push_back(alive[nd]);
    for (auto& [n, m] : actual) p.nodes.push_back(alive[n]);
    return true;
  }
  net::Reply call(const Addr& a, const std::string& line, const std::string* payload = nullptr, int io_ms = 600000) {
    auto r = net::rpc(a.host, a.port, line, payload, 2000, io_ms);
    if (!r.ok) throw StepFailure(a.node, r.line.substr(0, 300));
    return r;
  }
  // Where did training stop? Every shard's AdamW state records its step. If a previous run died while committing, some shards are one
  // step ahead of the others: finish that commit if the staged updates still exist, otherwise refuse (never train on a torn model).
  bool find_start(long& done, std::string& err) {
    for (int round = 0; round < 2; round++) {
      Json st = status(); Plan p; if (!plan(st, p, err)) return false;
      long tmin = LONG_MAX, tmax = -1;
      for (auto& hop : p.hops) for (auto& sh : hop.shards) {
        auto r = net::rpc(hop.a.host, hop.a.port, "TINFO " + sh, nullptr, 2000, 20000); long v = 0, t = -1; if (r.ok) sscanf(r.line.c_str(), "OK %ld %ld", &v, &t);
        t = std::max(0L, t); tmin = std::min(tmin, t); tmax = std::max(tmax, t);
      }
      if (tmin == tmax) { done = tmax; return true; }
      if (round == 1) break;
      fprintf(stderr, "a previous run was interrupted while committing (shards are at optimizer steps %ld..%ld): completing the commit of step %ld\n", tmin, tmax, tmax);
      std::string all; for (auto& sh : shard_names(cfg_)) all += (all.empty() ? "" : ",") + sh;
      for (auto& a : p.nodes) net::rpc(a.host, a.port, "TCOMMIT " + std::to_string(tmax) + " " + all, nullptr, 2000, 120000);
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
    for (size_t i = 0; i < nodes.size(); i++) th.emplace_back([&, i] { r[i] = net::rpc(nodes[i].host, nodes[i].port, line, nullptr, 2000, io_ms); });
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
  bool snapshot(long step) {   // every node writes its RAM-resident shards to disk as a set; only when all have, the older sets are deleted
    auto nodes = alive_nodes(); auto rs = ask_all(nodes, "TSNAP " + std::to_string(step));
    for (auto& r : rs) if (!r.ok) { fprintf(stderr, "warning: the snapshot at step %ld failed (%s): the previous one stays valid\n", step, r.line.c_str()); return false; }
    ask_all(nodes, "TSNAPGC " + std::to_string(step)); return true;
  }
  void finish_ram(long step) {   // training ended with a consistent model at `step`: make it durable and go back to ordinary files
    if (!ram_) return;
    if (!snapshot(step)) { fprintf(stderr, "the final snapshot failed: the training state stays in the workers' RAM; run the same command again to continue or to retry\n"); return; }
    auto nodes = alive_nodes(); ask_all(nodes, "TRESTORE " + std::to_string(step)); ask_all(nodes, "TSNAPGC 4611686018427387904"); ram_ = false;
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
      auto x = net::rpc(a.host, a.port, "TVER", nullptr, 1000, 10000); if (!x.ok) continue;
      std::istringstream ls(x.payload); std::string sh; long v; while (ls >> sh >> v) {
        auto r = net::rpc(a.host, a.port, "TINFO " + sh, nullptr, 2000, 20000); long vv = 0, t = -1; if (r.ok) sscanf(r.line.c_str(), "OK %ld %ld", &vv, &t);
        if (best.count(sh)) best[sh] = std::max(best[sh], std::max(0L, t));
      }
    }
    long lo = LONG_MAX, hi = -1; for (auto& [sh, t] : best) { lo = std::min(lo, t); hi = std::max(hi, t); }
    if (lo >= 0 && hi - lo <= 1 && hi >= snap) return;   // the live state is complete, consistent and not older than the snapshots (a one-step gap is a torn commit: find_start completes it)
    fprintf(stderr, "restoring the snapshot at step %ld (the live shards are at steps %ld..%ld)\n", snap, lo, hi);
    ask_all(nodes, "TRESTORE " + std::to_string(snap));
  }
  void abort_all(const Json* st) {
    try { Json s = st ? *st : status(); for (auto& n : s.get("nodes").a) if (n.get("state").s == "alive") { std::string ad = n.get("address").s; auto c = ad.rfind(':'); net::rpc(ad.substr(0, c), atoi(ad.c_str() + c + 1), "TABORT", nullptr, 1000, 10000); } } catch (...) {}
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
    for (auto& a : P.nodes) call(a, "TZERO", nullptr, 30000);   // clean slate: no gradients, no staged updates anywhere
    const int T = cfg_.ctx, B = o_.batch; const size_t rows = (size_t)B * T, H = P.hops.size();
    auto batch = sample_batch(data, ntr, T, B, o_.seed, step);
    std::string tokens(rows * 4, '\0'), targets(rows * 4, '\0');
    for (int b = 0; b < B; b++) for (int t = 0; t < T; t++) { int32_t x = batch[b][t], y = batch[b][t + 1]; memcpy(&tokens[((size_t)b * T + t) * 4], &x, 4); memcpy(&targets[((size_t)b * T + t) * 4], &y, 4); }
    const std::string shape = " " + std::to_string(B) + " " + std::to_string(T);
    // forward through every hop but the last, keeping each hop's input (the backward hop recomputes from it)
    std::vector<std::string> hin(H); hin[0] = tokens;
    for (size_t h = 0; h + 1 < H; h++) hin[h + 1] = call(P.hops[h].a, "TFWD " + cfgs() + " " + specs(P.hops[h]) + shape, &hin[h]).payload;
    // last hop: head, loss and the first part of backward
    std::string pl = hin[H - 1] + targets; float scale = 1.f / B;
    auto r = call(P.hops[H - 1].a, "TSTEP " + cfgs() + " " + specs(P.hops[H - 1]) + shape + " " + std::to_string(bits(scale)), &pl);
    if (r.payload.size() < (size_t)B * 4) throw std::runtime_error("short reply from the last hop");
    double loss = 0; for (int b = 0; b < B; b++) { float l; memcpy(&l, &r.payload[(size_t)b * 4], 4); loss += l; }
    std::string dy = r.payload.substr((size_t)B * 4);
    for (size_t h = H - 1; h-- > 0;) { std::string pb = hin[h] + dy; dy = call(P.hops[h].a, "TBWD " + cfgs() + " " + specs(P.hops[h]) + shape, &pb).payload; }
    // global gradient norm: per-tensor sums of squares, added up in tensor-name order (as single-process training does)
    std::map<std::string, double> sq;
    for (auto& hop : P.hops) { std::istringstream ls(call(hop.a, "TNORM", nullptr, 30000).payload); std::string name, grad_hash; double v; while (ls >> name >> v >> grad_hash) sq[name] = v; }   // (the hash column fingerprints the gradient: handy when hunting a divergence)
    double total = 0; for (auto& kv : sq) total += kv.second;
    float gnorm; float cs = grad_clip_scale(total, o_.clip, gnorm);
    // stage the update on every primary (which also sends it to the replicas) ...
    const float lr = lr_at(step, o_.steps, o_.lr);
    std::string all;
    for (auto& hop : P.hops) for (auto& sh : hop.shards) {
      std::string reps; for (auto& a : P.replicas[sh]) reps += " " + a.host + ":" + std::to_string(a.port);
      auto rs = call(hop.a, "TSTAGE " + cfgs() + " " + sh + "@" + std::to_string(ver_.at(sh)) + " " + std::to_string(step) + " " + std::to_string(bits(lr)) + " " + std::to_string(bits(o_.wd)) + " " + std::to_string(bits(o_.b1)) + " " + std::to_string(bits(o_.b2)) + " " + std::to_string(bits(cs)) + reps, nullptr, 600000);
      if (!rs.payload.empty()) fprintf(stderr, "warning: shard %s: replica(s) did not take the staged update (they will be repaired): %s\n", sh.c_str(), rs.payload.c_str());
      all += (all.empty() ? "" : ",") + sh;
    }
    // ... then commit everywhere. From here the step is final: every shard must be committed on at least one node.
    std::map<std::string, int> committed;
    for (auto& a : P.nodes) { auto rc = net::rpc(a.host, a.port, "TCOMMIT " + std::to_string(step) + " " + all, nullptr, 2000, 120000); if (rc.ok) { std::istringstream ls(rc.payload); std::string s; while (ls >> s) committed[s]++; } }
    for (auto& hop : P.hops) for (auto& sh : hop.shards) if (!committed[sh]) throw FatalStep("commit incomplete: no node committed shard " + sh + " for step " + std::to_string(step) + " - restore from a checkpoint");
    gnorm_out = gnorm; return loss / B;
  }
};

}  // namespace swarm
