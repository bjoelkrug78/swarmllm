// Pieces shared by single-process training (`swarmllm train`) and the distributed trainer (`swarmllm dtrain`), so both
// walk the same data in the same order with the same learning-rate schedule.
#pragma once
#include <algorithm>
#include <cmath>
#include <random>
#include <string>
#include <vector>

namespace swarm {

// Linear warm-up over 50 steps, then cosine decay to 10% of lr0.
// One compiled copy (noinline): under -ffast-math two inlined copies can round differently in the last bit, and a learning rate
// that differs by one bit makes single-process and distributed training drift apart.
[[gnu::noinline]] inline float lr_at(int step, int steps, float lr0) {
  return lr0 * std::min(1.f, step / 50.f) * (0.1f + 0.9f * 0.5f * (1 + std::cos(3.14159265f * step / steps)));
}

// The B training windows (T+1 bytes each) of optimizer step `step`, drawn from data[0, ntr). A pure function of
// (seed, step): a run can be resumed at any step, and a failed step can be redone, with exactly the same data.
inline std::vector<std::vector<int>> sample_batch(const std::string& data, size_t ntr, int T, int B, uint64_t seed, int step) {
  std::mt19937_64 rng(seed * 1000003ull + (uint64_t)step);
  std::vector<std::vector<int>> batch(B, std::vector<int>(T + 1));
  for (int b = 0; b < B; b++) { size_t st = rng() % (ntr - T - 1); for (int i = 0; i <= T; i++) batch[b][i] = (unsigned char)data[st + i]; }
  return batch;
}

}  // namespace swarm
