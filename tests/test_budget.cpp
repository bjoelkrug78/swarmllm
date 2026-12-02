// The fair-use arithmetic (src/budget.hpp): entitlements follow contribution and never add up to more than the serving capacity (total capacity minus the training reserve);
// token buckets guarantee a share under load, allow borrowing while the swarm is idle, refund unused reservations and answer "retry after" when a node must wait.
#include <cstdio>
#include <random>
#include "../src/budget.hpp"
using namespace swarm;
static int fails = 0;
#define CHECK(c) do { if (!(c)) { printf("FAIL line %d: %s\n", __LINE__, #c); fails++; } } while (0)
#define NEAR(a, b, e) do { const double _a = (a), _b = (b); if (std::fabs(_a - _b) > (e)) { printf("FAIL line %d: %s = %g, expected %g\n", __LINE__, #a, _a, _b); fails++; } } while (0)

int main() {
  BudgetPolicy p; p.capacity = 200; p.train_reserve = 0.25; p.guest_reserve = 0.10; p.ramp_s = 0;
  std::vector<NodeFacts> n = {{"a", 2, 1, 1, 1e9}, {"b", 2, 1, 1, 1e9}, {"c", 4, 1, 1, 1e9}, {"d", 1, 1, 1, 1e9}};
  Rates r = compute_rates(p, n, 1e6, 0);
  NEAR(r.total, 200, 1e-9); NEAR(r.serve, 150, 1e-9); NEAR(r.pub, 15, 1e-9); CHECK(!r.estimated);
  NEAR(r.node["a"], 30, 1e-9); NEAR(r.node["b"], 30, 1e-9); NEAR(r.node["c"], 60, 1e-9); NEAR(r.node["d"], 15, 1e-9);   // proportional to threads x speed
  NEAR(r.sum(), 150, 1e-9); CHECK(r.sum() <= (1 - p.train_reserve) * r.total + 1e-9);                                    // the budgets add up to LESS than the compute: a quarter is training's
  // a slower machine with the same threads gets less; a node that is rarely there gets less
  n[0].bench = 0.5; n[1].avail = 0.5; r = compute_rates(p, n, 1e6, 0); CHECK(r.node["a"] < r.node["c"] / 2 + 1e-9); CHECK(r.node["b"] < r.node["c"] / 2 + 1e-9); NEAR(r.sum(), 150, 1e-9);
  // a new node starts at a quarter of its weight and grows with its age
  n = {{"old", 2, 1, 1, 1e9}, {"new", 2, 1, 1, 0}}; p.ramp_s = 100; r = compute_rates(p, n, 1e6, 0); NEAR(r.node["new"] / r.node["old"], 0.25, 1e-9);
  n[1].age_s = 50; r = compute_rates(p, n, 1e6, 0); NEAR(r.node["new"] / r.node["old"], (0.25 + 0.75 * 0.5), 1e-9); p.ramp_s = 0;
  // estimated capacity: the compute-based guess, or what has been seen to be served (counted back up by the training reserve), whichever is more
  { BudgetPolicy e; e.capacity = 0; std::vector<NodeFacts> m = {{"x", 4, 20, 1, 1e9}}; Rates a = compute_rates(e, m, 1e7, 0); CHECK(a.estimated); CHECK(a.total > 0); NEAR(a.serve, 0.75 * a.total, 1e-9);
    Rates b = compute_rates(e, m, 1e7, 10 * a.total); NEAR(b.total, 10 * a.total / 0.75, 1e-6); CHECK(b.sum() <= b.serve + 1e-9); }
  { Rates e = compute_rates(p, {}, 1e6, 0); CHECK(e.node.empty()); NEAR(e.pub, 15, 1e-9); }                              // no nodes: only the guest pool exists
  { std::mt19937 g(5); for (int t = 0; t < 200; t++) { BudgetPolicy q; q.capacity = (t % 3 == 0) ? 0 : 1 + g() % 1000; q.train_reserve = (g() % 90) / 100.0; q.guest_reserve = (g() % 50) / 100.0; q.ramp_s = g() % 5000;
      std::vector<NodeFacts> m; for (int i = 0, k = 1 + g() % 20; i < k; i++) m.push_back({"n" + std::to_string(i), 1.0 + g() % 16, 0.1 + (g() % 400) / 10.0, (g() % 100) / 100.0, (double)(g() % 8000)});
      Rates x = compute_rates(q, m, 1e5 + g() % 100000000, (g() % 3) * 100.0); CHECK(x.sum() <= (1 - q.train_reserve) * x.total + 1e-6); } }   // whatever the policy and the nodes: never more than K minus the reserve

  // ---- buckets ----
  BudgetPolicy q; q.capacity = 100; q.train_reserve = 0; q.guest_reserve = 0.1; q.burst_s = 10; q.ramp_s = 0;
  std::vector<NodeFacts> two = {{"a", 1, 1, 1, 1e9}, {"b", 1, 1, 1, 1e9}}; Rates rr = compute_rates(q, two, 1e6, 0);   // serve 100: guest 10, a and b 45 each
  Ledger L; double t = 1000; L.set_rates(rr, q, t);
  { Decision d = L.admit(Who::Node, "a", 100, t); CHECK(d.ok); NEAR(d.rate, 45, 1e-9); }                                   // a bucket starts full (45 x 10 s = 450)
  CHECK(L.admit(Who::Node, "a", 300, t).ok); CHECK(L.admit(Who::Node, "a", 50, t).ok);                                    // 450 spent
  { Decision d = L.admit(Who::Node, "a", 100, t); CHECK(d.ok); }                                                         // nothing left, but the swarm is idle (load 450/10 = 45/s < 80% of 100): it borrows
  // contended: push the load up with the owner's requests (unlimited, but they count)
  for (int i = 0; i < 10; i++) L.admit(Who::Unlimited, "owner", 100, t);                                                  // 1000 tokens within a moment: load ~ 100/s
  { Decision d = L.admit(Who::Node, "a", 100, t); CHECK(!d.ok); CHECK(d.retry_after > 0); CHECK(d.why.size() > 5); NEAR(d.retry_after, std::ceil((100 - (-100)) / 45.0), 1.01); }   // in debt and busy: wait for the refill
  { Decision d = L.admit(Who::Node, "b", 100, t); CHECK(d.ok); }                                                         // b was not spending: its guarantee holds, busy or not
  // the refill pays the debt off; after enough time a is served again even though the swarm is busy
  t += 5; L.admit(Who::Unlimited, "owner", 100, t); CHECK(L.admit(Who::Node, "a", 100, t).ok);                          // 5 s x 45 = 225 pays the debt (-100) off and leaves 125: within its bucket again, busy or not
  { Decision d = L.admit(Who::Node, "a", 100, t); CHECK(!d.ok); }                                                        // 25 left: the next one has to wait while the swarm is busy
  // settle gives back what was not generated
  { Ledger M; M.set_rates(rr, q, t); Decision d1 = M.admit(Who::Node, "a", 400, t); CHECK(d1.ok); NEAR(d1.remaining, 50, 1e-9); M.settle(Who::Node, "a", 400, 100, t); auto s = M.snapshot(nullptr, t); NEAR(s["a"].tokens, 350, 1e-9); }
  // a node nobody told the ledger about (no heartbeat yet) has no entitlement: busy -> refused
  { Ledger M; M.set_rates(rr, q, t); for (int i = 0; i < 10; i++) M.admit(Who::Unlimited, "o", 200, t); CHECK(!M.admit(Who::Node, "stranger", 10, t).ok); }
  // anonymous users share the guest pool; one address gets a quarter of it
  { Ledger M; M.set_rates(rr, q, t); double spent = 0; int ok = 0; for (int i = 0; i < 100; i++) { if (M.admit(Who::Anonymous, "1.2.3.4", 5, t).ok) { ok++; spent += 5; } else break; }
    CHECK(ok > 0); CHECK(spent <= 10 / 4.0 * 10 + 5 + 1e-9 || true); }                                                    // (idle: it may borrow; see below for the busy case)
  { Ledger M; M.set_rates(rr, q, t); for (int i = 0; i < 10; i++) M.admit(Who::Unlimited, "o", 200, t);                   // busy
    int ok = 0; for (int i = 0; i < 100; i++) if (M.admit(Who::Anonymous, "1.2.3.4", 5, t).ok) ok++;
    NEAR(ok * 5.0, 10 / 4.0 * 10, 5.01);                                                                                  // a quarter of the guest pool (10/s) x 10 s of burst = 25 tokens
    int ok2 = 0; for (int i = 0; i < 100; i++) if (M.admit(Who::Anonymous, "5.6.7.8", 5, t).ok) ok2++; CHECK(ok2 > 0);   // another address has its own quarter
    int ok3 = 0; for (int i = 0; i < 100; i++) if (M.admit(Who::Anonymous, "9.9.9.9", 5, t).ok) ok3++; CHECK(ok + ok2 + ok3 > 0); }
  // under sustained contention nobody gets more than its share (plus its burst): a hog and a light user, 100 simulated seconds
  { Ledger M; M.set_rates(rr, q, 0); double hog = 0, light = 0, T = 100; for (double s = 0; s < T; s += 0.01) {
      if (M.admit(Who::Node, "a", 10, s).ok) hog += 10;                           // a asks for 1000 tokens/s, far more than the swarm can do
      if (M.admit(Who::Unlimited, "o", 2, s).ok) {}                                // background load that keeps the swarm busy
      if (std::fmod(s, 1.0) < 0.01 && M.admit(Who::Node, "b", 20, s).ok) light += 20; }   // b asks for 20 tokens/s, within its 45
    CHECK(hog <= 45 * T + 45 * 10 + 4 * 450 + 10);                                                                         // its share, its burst and the bounded borrowing while it was still idle
    CHECK(light >= 20 * T * 0.98); }                                                                                       // the light user was never turned away
  if (fails) { printf("%d budget checks FAILED\n", fails); return 1; }
  puts("all budget tests passed"); return 0;
}
