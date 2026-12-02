// RAM tier for shard weights. All shards live on disk (under the disk quota); this cache keeps a
// subset resident in RAM under an explicit byte budget. A miss reads the WHOLE shard file from disk
// into owned memory (and drops the kernel page-cache copy, so RAM use is exactly what we account
// and a miss really costs a disk read).
//
// Eviction policy matters here: generating a token scans every shard in a fixed cyclic order
// (emb, l0, l1, ..., head). With LRU that is the worst case - once the working set exceeds the
// budget EVERY access misses. Policy "scan" instead evicts the resident shard whose next use is
// farthest away in the cycle (Belady for cyclic scans): the budget pins most of the working set and
// only the remainder streams. A look-ahead prefetch thread overlaps the next shard's disk read with
// the current shard's compute.
#pragma once
#include <sys/stat.h>
#include <chrono>
#include <condition_variable>
#include <deque>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <thread>
#include "weight_store.hpp"

namespace swarm {

class ShardCache {
 public:
  enum class Policy { Scan, Lru };
  struct Stats { long hits = 0, misses = 0, prefetch_loads = 0, evictions = 0; size_t read_bytes = 0; double read_s = 0, stall_s = 0; };

  class Lease {  // pins a shard in RAM while alive
   public:
    std::shared_ptr<WeightStore> ws;
    Lease() = default;
    Lease(ShardCache* c, std::string n, std::shared_ptr<WeightStore> w) : ws(std::move(w)), c_(c), n_(std::move(n)) {}
    Lease(Lease&& o) noexcept : ws(std::move(o.ws)), c_(o.c_), n_(std::move(o.n_)) { o.c_ = nullptr; }
    Lease& operator=(Lease&& o) noexcept { release(); ws = std::move(o.ws); c_ = o.c_; n_ = std::move(o.n_); o.c_ = nullptr; return *this; }
    Lease(const Lease&) = delete;
    ~Lease() { release(); }
    void release() { if (c_) { ShardCache* c = c_; c_ = nullptr; ws.reset(); c->unpin(n_); } }
    explicit operator bool() const { return (bool)ws; }
   private:
    ShardCache* c_ = nullptr; std::string n_;
  };

  ShardCache(std::function<std::string(const std::string&)> path_of, std::function<size_t()> capacity, Policy pol, bool prefetch_on)
      : path_of_(std::move(path_of)), cap_fn_(std::move(capacity)), pol_(pol), prefetch_on_(prefetch_on) {
    if (prefetch_on_) pth_ = std::thread([this] { prefetch_loop(); });
  }
  ~ShardCache() { { std::lock_guard<std::mutex> lk(mu_); stop_ = true; } pcv_.notify_all(); cv_.notify_all(); if (pth_.joinable()) pth_.join(); }

  // Pinned, resident shard; loads it from disk on a miss (blocking). On failure returns an empty lease.
  Lease acquire(const std::string& shard, int ring, std::string& err) { return acquire_impl(shard, ring, err, false); }
  // Best-effort asynchronous load (no pin, never waits for room).
  void prefetch(const std::string& shard, int ring) {
    if (!prefetch_on_) return;
    { std::lock_guard<std::mutex> lk(mu_);
      auto it = e_.find(shard); if (it != e_.end() && (it->second.ws || it->second.loading)) return;
      for (auto& p : pq_) if (p.first == shard) return;
      pq_.emplace_back(shard, ring); }
    pcv_.notify_one();
  }
  void invalidate(const std::string& shard) {  // the file on disk was replaced or removed
    std::lock_guard<std::mutex> lk(mu_); auto it = e_.find(shard); if (it == e_.end()) return;
    if (it->second.pins == 0 && !it->second.loading) { resident_ -= it->second.bytes; e_.erase(it); cv_.notify_all(); }
    else it->second.stale = true;
  }
  void invalidate_family(const std::string& shard) {   // the keys "shard", "shard#t" (training state) and "shard@E" (a published epoch)
    std::vector<std::string> keys;
    { std::lock_guard<std::mutex> lk(mu_); for (auto& [k, e] : e_) if (k == shard || k == shard + "#t" || k.rfind(shard + "@", 0) == 0) keys.push_back(k); }
    for (auto& k : keys) invalidate(k);
  }
  size_t resident_bytes() { std::lock_guard<std::mutex> lk(mu_); return resident_; }
  size_t capacity() const { return cap_fn_(); }   // dynamic: the RAM quota minus what KV caches currently use
  // The capacity just shrank (KV caches grew): evict unpinned shards until we fit again. false if pinned shards prevent it.
  bool shrink_to_fit() { std::lock_guard<std::mutex> lk(mu_); return make_room(0, last_, last_ring_); }
  Stats stats() { std::lock_guard<std::mutex> lk(mu_); return st_; }

 private:
  struct Entry { std::shared_ptr<WeightStore> ws; size_t bytes = 0; uint64_t tick = 0; int pins = 0; bool loading = false, stale = false; };
  std::function<std::string(const std::string&)> path_of_; std::function<size_t()> cap_fn_; Policy pol_; bool prefetch_on_; std::string last_; int last_ring_ = 2;
  std::mutex mu_; std::condition_variable cv_; std::map<std::string, Entry> e_; size_t resident_ = 0; uint64_t clock_ = 0; Stats st_;
  std::deque<std::pair<std::string, int>> pq_; std::condition_variable pcv_; bool stop_ = false; std::thread pth_;

  static size_t align(size_t x) { return (x + 4095) & ~size_t(4095); }
  static int ring_index(const std::string& s, int ring) { return s == "emb" ? 0 : s == "head" ? ring - 1 : atoi(s.c_str() + 1) + 1; }

  void unpin(const std::string& n) {
    std::lock_guard<std::mutex> lk(mu_); auto it = e_.find(n); if (it == e_.end()) return;
    if (--it->second.pins <= 0 && it->second.stale) { resident_ -= it->second.bytes; e_.erase(it); }
    cv_.notify_all();
  }
  // Evict unpinned shards until `need` more bytes fit. Returns false if everything left is pinned.
  bool make_room(size_t need, const std::string& incoming, int ring) {
    while (resident_ + need > cap_fn_()) {
      auto victim = e_.end(); long best = -1; uint64_t best_tick = 0; int in_idx = ring_index(incoming, ring);
      for (auto it = e_.begin(); it != e_.end(); ++it) {
        auto& en = it->second; if (!en.ws || en.pins > 0 || en.loading || it->first == incoming) continue;
        long score = pol_ == Policy::Lru ? 0 : ((ring_index(it->first, ring) - in_idx) % ring + ring) % ring;   // cyclic distance until its next use
        bool better = victim == e_.end() || (pol_ == Policy::Lru ? en.tick < best_tick : (score > best || (score == best && en.tick < best_tick)));
        if (better) { victim = it; best = score; best_tick = en.tick; }
      }
      if (victim == e_.end()) return false;
      resident_ -= victim->second.bytes; e_.erase(victim); st_.evictions++;
    }
    return true;
  }

  Lease acquire_impl(const std::string& shard, int ring, std::string& err, bool prefetching) {
    using clk = std::chrono::steady_clock;
    std::unique_lock<std::mutex> lk(mu_); auto t_in = clk::now(); auto deadline = t_in + std::chrono::seconds(30); bool stalled = false;
    for (;;) {
      if (stop_) { err = "shutting down"; return {}; }
      auto it = e_.find(shard);
      if (it != e_.end() && it->second.loading) { if (prefetching) return {}; stalled = true; if (cv_.wait_until(lk, deadline) == std::cv_status::timeout) { err = "timeout waiting for shard load"; return {}; } continue; }
      if (it != e_.end() && it->second.ws && it->second.stale) {
        if (it->second.pins == 0) { resident_ -= it->second.bytes; e_.erase(it); continue; }
        if (cv_.wait_until(lk, deadline) == std::cv_status::timeout) { err = "timeout: shard replaced while in use"; return {}; } continue;
      }
      if (it != e_.end() && it->second.ws) {  // hit
        if (prefetching) return {};
        auto& en = it->second; en.pins++; en.tick = ++clock_; st_.hits++; last_ = shard; last_ring_ = ring;
        if (stalled) st_.stall_s += std::chrono::duration<double>(clk::now() - t_in).count();
        return Lease(this, shard, en.ws);
      }
      struct stat sb; if (stat(path_of_(shard).c_str(), &sb) != 0) { err = "no such shard " + shard; return {}; }
      size_t need = align(sb.st_size);
      if (need > cap_fn_()) { err = "shard " + shard + " (" + std::to_string(need >> 20) + " MiB) does not fit the RAM budget (" + std::to_string(cap_fn_() >> 20) + " MiB)"; return {}; }
      if (!make_room(need, shard, ring)) {
        if (prefetching) return {};   // everything else is pinned: skip, never block a prefetch
        stalled = true; if (cv_.wait_until(lk, deadline) == std::cv_status::timeout) { err = "RAM budget exhausted: all resident shards are in use"; return {}; } continue;
      }
      Entry& en = e_[shard]; en = Entry{}; en.loading = true; en.bytes = need; resident_ += need;
      if (prefetching) st_.prefetch_loads++; else st_.misses++;
      lk.unlock();
      auto t0 = clk::now(); std::shared_ptr<WeightStore> ws; std::string lerr;
      try { ws = std::make_shared<WeightStore>(); ws->load(path_of_(shard)); } catch (std::exception& ex) { lerr = ex.what(); ws.reset(); }
      double dt = std::chrono::duration<double>(clk::now() - t0).count();
      lk.lock();
      Entry& en2 = e_[shard];
      if (!ws) { resident_ -= need; e_.erase(shard); cv_.notify_all(); err = "load failed: " + lerr; return {}; }
      if (en2.stale) { resident_ -= need; e_.erase(shard); cv_.notify_all(); continue; }   // file replaced while loading: read the new one
      en2.ws = ws; en2.loading = false; en2.tick = ++clock_; st_.read_bytes += need; st_.read_s += dt;
      cv_.notify_all();
      if (prefetching) return {};
      en2.pins = 1; last_ = shard; last_ring_ = ring;
      st_.stall_s += std::chrono::duration<double>(clk::now() - t_in).count();
      return Lease(this, shard, ws);
    }
  }
  void prefetch_loop() {
    for (;;) {
      std::pair<std::string, int> job;
      { std::unique_lock<std::mutex> lk(mu_); pcv_.wait(lk, [&] { return stop_ || !pq_.empty(); }); if (stop_) return; job = pq_.front(); pq_.pop_front(); }
      std::string err; acquire_impl(job.first, job.second, err, true);
    }
  }
};

}  // namespace swarm
