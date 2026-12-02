// Fair use: a token budget per node (docs/DESIGN.md, "Fair use").
//
// Anyone who connects a node may use the model, and HOW MUCH follows from how much the node gives. The swarm's capacity K (tokens per second it could serve if all its compute
// served) is divided into three parts, and the parts never add up to more than K:
//     a share f_train of K is RESERVED FOR TRAINING (the tax every contributor pays into the shared model),
//     of the rest, the serving capacity  C = (1 - f_train) * K,  a share g is the GUEST POOL (anonymous users and the first minutes of a new node),
//     and what is left is divided among the nodes in proportion to what each contributes: weight = threads * measured speed * availability * a ramp-up for new nodes.
// A node's entitlement r_i (tokens per second) is the refill rate of its token bucket; the bucket holds `burst_s` seconds of it. A request is charged
//     cost = generated tokens + prompt_cost * prompt tokens        (a token is a byte here; reading a prompt is parallel and cheap, so it costs a fraction),
// reserved up front from max_tokens and refunded when the generation ends early.
// The share is a GUARANTEE, not a wall (work-conserving): while the swarm has idle capacity a node may spend beyond its bucket (it goes into debt, which its refill pays off
// before it may borrow again); when the swarm is busy, a node with an empty bucket gets 429 with Retry-After - the answer clients like Claude Code already back off on.
// The owner and the machine's own operator on a dedicated master are not limited by a bucket (they still count towards the load).
#pragma once
#include <algorithm>
#include <cmath>
#include <map>
#include <mutex>
#include <sstream>
#include <string>
#include <vector>

namespace swarm {

struct BudgetPolicy {
  double capacity = 0;         // K: tokens per second the whole swarm could serve; 0 = estimated (the best of a compute-based guess and the throughput seen so far)
  double train_reserve = 0.25; // f_train: the share of all compute kept for training
  double guest_reserve = 0.10; // g: the share of the serving capacity for anonymous users and new nodes' first minutes
  double burst_s = 120;        // a bucket holds this many seconds of its rate
  double ramp_s = 3600;        // a new node's weight grows from a quarter to its full value over this time
  double prompt_cost = 0.25;   // a prompt token costs this fraction of a generated token
  std::string line() const { std::ostringstream o; o << capacity << ' ' << train_reserve << ' ' << guest_reserve << ' ' << burst_s << ' ' << ramp_s << ' ' << prompt_cost; return o.str(); }
  bool parse(const std::string& s) { std::istringstream i(s); return (bool)(i >> capacity >> train_reserve >> guest_reserve >> burst_s >> ramp_s >> prompt_cost); }
  void clamp() {
    capacity = std::max(0.0, capacity); train_reserve = std::min(0.9, std::max(0.0, train_reserve)); guest_reserve = std::min(0.9, std::max(0.0, guest_reserve));
    burst_s = std::max(1.0, burst_s); ramp_s = std::max(0.0, ramp_s); prompt_cost = std::min(1.0, std::max(0.0, prompt_cost));
  }
};

struct NodeFacts {   // what the leader knows about a node
  std::string id; double threads = 1, bench = 1 /* GFLOP/s of one thread */, avail = 1 /* 0..1: how much of the recent time it was there */, age_s = 1e9 /* since it joined */;
};

struct Rates {
  double total = 0;            // K (tokens/s)
  bool estimated = true;       // false: set by the owner
  double serve = 0;            // C = (1 - f_train) * K
  double pub = 0;              // the guest pool
  std::map<std::string, double> node;   // r_i
  std::map<std::string, double> weight;
  double sum() const { double s = pub; for (auto& kv : node) s += kv.second; return s; }   // <= serve, always
};

// Policy + the nodes that are alive -> capacity and entitlements. `params`: the model's parameter count (it sets what a token costs); `observed_peak`: the best
// serving throughput measured so far (tokens/s).
inline Rates compute_rates(const BudgetPolicy& p, const std::vector<NodeFacts>& nodes, double params, double observed_peak) {
  Rates r; double boot = 0, wsum = 0;
  for (auto& n : nodes) {
    const double speed = std::max(0.1, n.bench), threads = std::max(1.0, n.threads);
    const double per_thread = std::min(200.0, std::max(0.5, 1e9 * speed * 0.05 / (2.0 * std::max(1.0, params))));   // tokens/s one thread can contribute: ~5% of its peak flops over 2 flops per parameter
    boot += threads * per_thread;
    const double ramp = 0.25 + 0.75 * (p.ramp_s <= 0 ? 1.0 : std::min(1.0, n.age_s / p.ramp_s));
    const double w = threads * speed * std::min(1.0, std::max(0.05, n.avail)) * ramp;
    r.weight[n.id] = w; wsum += w;
  }
  r.estimated = p.capacity <= 0;
  r.total = p.capacity > 0 ? p.capacity : std::max(boot, observed_peak / std::max(0.1, 1.0 - p.train_reserve));
  if (nodes.empty()) { r.total = p.capacity > 0 ? p.capacity : 0; r.serve = r.total * (1 - p.train_reserve); r.pub = r.serve * p.guest_reserve; return r; }
  r.serve = r.total * (1.0 - p.train_reserve);
  r.pub = r.serve * p.guest_reserve;
  const double pool = r.serve - r.pub;
  for (auto& n : nodes) r.node[n.id] = wsum > 0 ? pool * r.weight[n.id] / wsum : 0.0;
  return r;
}

enum class Who { Node, Anonymous, Unlimited };
struct Decision { bool ok = true; double retry_after = 0; std::string why; double remaining = 0, rate = 0; };

class Ledger {
 public:
  struct Bucket { double tokens = 0, rate = 0, cap = 0, last = 0; long admitted = 0, rejected = 0; double spent = 0; bool init = false; };

  // New entitlements (once a second or so): buckets keep their content, clamped to their new capacity; a node seen for the first time starts full.
  void set_rates(const Rates& r, const BudgetPolicy& p, double now) {
    std::lock_guard<std::mutex> lk(mu_); serve_ = r.serve; burst_ = p.burst_s; pub_rate_ = r.pub;
    for (auto& kv : r.node) set(nodes_[kv.first], kv.second, p.burst_s, now);
    set(pub_, r.pub, p.burst_s, now);
    for (auto& kv : ips_) set(kv.second, r.pub / 4, p.burst_s, now);   // each anonymous address may use a quarter of the guest pool
  }
  // May this request run? `cost` is reserved (refunded by settle()).
  Decision admit(Who who, const std::string& id, double cost, double now) {
    std::lock_guard<std::mutex> lk(mu_); decay(now);
    Decision d; const bool busy = serve_ > 0 && load_rate() >= 0.8 * serve_;   // contended: what has been admitted recently is close to what the swarm can serve
    if (who == Who::Unlimited) { load_ += cost; return d; }
    Bucket* a = nullptr; Bucket* b = nullptr;
    if (who == Who::Node) { auto it = nodes_.find(id); if (it == nodes_.end()) { Bucket& nb = nodes_[id]; set(nb, 0, burst_, now); a = &nb; } else a = &it->second; }
    else { Bucket& ib = ips_[id]; if (!ib.init) set(ib, pub_rate_ / 4, burst_, now); a = &ib; b = &pub_; }
    refill(*a, now); if (b) refill(*b, now);
    auto allowed = [&](Bucket& k) { return k.tokens >= cost || (!busy && k.tokens - cost >= -4 * std::max(k.cap, cost)); };   // within the bucket, or borrowing while the swarm is idle (bounded debt)
    if (allowed(*a) && (!b || allowed(*b))) {
      a->tokens -= cost; a->admitted++; a->spent += cost; if (b) { b->tokens -= cost; b->admitted++; b->spent += cost; }
      load_ += cost; d.remaining = a->tokens; d.rate = a->rate; return d;
    }
    Bucket& w = (a->tokens < cost) ? *a : *b;   // the one that is short
    w.rejected++; if (b && &w != b) b->rejected += 0;
    d.ok = false; d.rate = w.rate; d.remaining = std::max(0.0, w.tokens);
    d.retry_after = w.rate > 0 ? std::min(3600.0, std::ceil((cost - w.tokens) / w.rate)) : 3600.0;
    d.why = who == Who::Node ? "this node's token budget is used up and the swarm is busy" : "the shared allowance for anonymous use is used up and the swarm is busy";
    return d;
  }
  // The generation ended having produced `actual` of the `reserved` cost: give the rest back.
  void settle(Who who, const std::string& id, double reserved, double actual, double now) {
    std::lock_guard<std::mutex> lk(mu_); decay(now); const double back = std::max(0.0, reserved - actual); load_ -= back; if (load_ < 0) load_ = 0;
    if (who == Who::Unlimited || back <= 0) return;
    auto give = [&](Bucket& k) { k.tokens = std::min(k.cap, k.tokens + back); k.spent -= back; };
    if (who == Who::Node) { auto it = nodes_.find(id); if (it != nodes_.end()) give(it->second); }
    else { auto it = ips_.find(id); if (it != ips_.end()) give(it->second); give(pub_); }
  }
  double load_rate() const { return load_ / kTau; }                      // tokens/s admitted recently (decayed over ~10 s)
  double load_rate_now(double now) { std::lock_guard<std::mutex> lk(mu_); decay(now); return load_ / kTau; }
  double load_ratio() { std::lock_guard<std::mutex> lk(mu_); return serve_ > 0 ? load_rate() / serve_ : 0; }
  // For /status.
  std::map<std::string, Bucket> snapshot(Bucket* pub_out, double now) {
    std::lock_guard<std::mutex> lk(mu_); for (auto& kv : nodes_) refill(kv.second, now); refill(pub_, now); if (pub_out) *pub_out = pub_; return nodes_;
  }
  void forget_idle_ips(double now) { std::lock_guard<std::mutex> lk(mu_); for (auto it = ips_.begin(); it != ips_.end();) it = (now - it->second.last > 3600 && it->second.tokens >= it->second.cap) ? ips_.erase(it) : std::next(it); }

 private:
  static constexpr double kTau = 10.0;
  std::mutex mu_; std::map<std::string, Bucket> nodes_, ips_; Bucket pub_; double serve_ = 0, burst_ = 120, pub_rate_ = 0, load_ = 0, load_t_ = 0;
  void decay(double now) { if (load_t_ > 0 && now > load_t_) load_ *= std::exp(-(now - load_t_) / kTau); load_t_ = now; }
  static void set(Bucket& b, double rate, double burst, double now) {
    b.rate = rate; b.cap = rate * burst; if (!b.init) { b.tokens = b.cap; b.last = now; b.init = true; } else if (b.tokens > b.cap) b.tokens = b.cap;
  }
  static void refill(Bucket& b, double now) { if (now > b.last) { b.tokens = std::min(b.cap, b.tokens + b.rate * (now - b.last)); b.last = now; } }
};

}  // namespace swarm
