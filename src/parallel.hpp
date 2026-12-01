// Persistent thread pool shared by the whole process (one pool, not one OpenMP team per request
// thread). parallel_for(n, fn) runs fn(0..n-1) on the pool; the caller participates, so a pool of
// size N uses N threads in total. Helpers sleep on a condition variable when idle (no spinning).
#pragma once
#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <cstdlib>
#include <deque>
#include <functional>
#include <memory>
#include <mutex>
#include <thread>
#include <vector>

namespace swarm {

// While a SerialScope is alive on a thread, parallel_for calls made from that thread run inline, in order. Tests use it to compare
// "this code on one thread" with "the same code on the pool" bit for bit (the pool itself is fixed at startup).
struct SerialScope {
  static int& depth() { thread_local int d = 0; return d; }
  SerialScope() { depth()++; }
  ~SerialScope() { depth()--; }
};

class ThreadPool {
  struct Job { const std::function<void(long)>* fn; long n; std::atomic<long> next{0}, done{0}; };
  int n_; std::vector<std::thread> th_; std::mutex mu_; std::condition_variable cv_;
  std::deque<std::shared_ptr<Job>> q_; bool stop_ = false;

  static void run(Job& j) {
    for (;;) { long i = j.next.fetch_add(1); if (i >= j.n) break; (*j.fn)(i); j.done.fetch_add(1, std::memory_order_release); }
  }
  void loop() {
    for (;;) {
      std::shared_ptr<Job> j;
      { std::unique_lock<std::mutex> lk(mu_);
        cv_.wait(lk, [&] { return stop_ || !q_.empty(); });
        if (stop_) return;
        j = q_.front();
        if (j->next.load() >= j->n) { if (!q_.empty() && q_.front() == j) q_.pop_front(); continue; } }
      run(*j);
    }
  }

 public:
  explicit ThreadPool(int n) : n_(std::max(1, n)) { for (int i = 1; i < n_; i++) th_.emplace_back([this] { loop(); }); }
  ThreadPool(const ThreadPool&) = delete;
  ~ThreadPool() { { std::lock_guard<std::mutex> lk(mu_); stop_ = true; } cv_.notify_all(); for (auto& t : th_) t.join(); }
  int size() const { return n_; }

  void parallel_for(long n, const std::function<void(long)>& fn) {
    if (n <= 0) return;
    if (n == 1 || n_ == 1 || SerialScope::depth() > 0) { for (long i = 0; i < n; i++) fn(i); return; }
    auto job = std::make_shared<Job>(); job->fn = &fn; job->n = n;
    { std::lock_guard<std::mutex> lk(mu_); q_.push_back(job); }
    cv_.notify_all();
    run(*job);
    while (job->done.load(std::memory_order_acquire) < n) std::this_thread::yield();
  }
};

inline int& configured_threads() { static int n = 0; return n; }
inline void set_threads(int n) { configured_threads() = n; }  // call once at startup, before any compute
inline int resolve_threads() {
  if (configured_threads() > 0) return configured_threads();
  if (const char* e = getenv("SWARM_THREADS")) if (atoi(e) > 0) return atoi(e);
  return (int)std::max(1u, std::min(8u, std::thread::hardware_concurrency()));
}
inline ThreadPool& pool() { static ThreadPool p(resolve_threads()); return p; }

// f(lo, hi) for consecutive blocks [lo, hi) of [0, n), `chunk` items each; over the pool when `parallel`. The blocks depend only on n and
// chunk (never on the number of threads), so anything computed per block gives the same result for every thread count.
template <class F> inline void for_blocks(size_t n, size_t chunk, bool parallel, F&& f) {
  const long nb = (long)((n + chunk - 1) / chunk);
  auto one = [&](long b) { f((size_t)b * chunk, std::min(n, ((size_t)b + 1) * chunk)); };
  if (parallel && nb > 1) pool().parallel_for(nb, one); else for (long b = 0; b < nb; b++) one(b);
}

}  // namespace swarm
