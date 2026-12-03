// Pieces shared by single-process training (`synczero train`) and the distributed trainer (`synczero dtrain`), so both
// walk the same data in the same order with the same learning-rate schedule.
#pragma once
#include <algorithm>
#include <cmath>
#include <algorithm>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <random>
#include <string>
#include <vector>
#include "bpe.hpp"
#include "fmath.hpp"

namespace swarm {

// Linear warm-up over 50 steps, then cosine decay to 10% of lr0.
// A learning rate that differs by one bit makes single-process and distributed training drift apart, so it is computed with fmath.hpp's cosine (not libm's: that one
// differs between machines) and kept in one compiled copy.
[[gnu::noinline]] inline float lr_at(int step, int steps, float lr0) {
  if (steps <= 0) return lr0 * std::min(1.f, step / 50.f);   // open-ended: a warm-up, then constant (a run that has no end cannot decay towards one)
  return lr0 * std::min(1.f, step / 50.f) * (0.1f + 0.9f * 0.5f * (1 + fm::cos_pos(3.14159265f * step / steps)));
}

// A corpus is a file, or a directory of files (every regular file in it, in name order, one newline between them). New files can be added to the directory while
// a standing trainer runs; corpus_signature() tells cheaply whether anything changed.
inline std::vector<std::string> corpus_files(const std::string& path) {
  std::vector<std::string> v; std::error_code ec;
  if (std::filesystem::is_directory(path, ec)) { for (auto& e : std::filesystem::directory_iterator(path, ec)) if (e.is_regular_file(ec) && e.path().filename().string()[0] != '.') v.push_back(e.path().generic_string()); std::sort(v.begin(), v.end()); }   // (hidden files - .source.json, the provenance of what is in the directory - are not text)
  else v.push_back(path);
  return v;
}
inline std::string load_corpus(const std::string& path) {
  std::string data; bool first = true;
  for (auto& f : corpus_files(path)) {
    std::ifstream in(f, std::ios::binary); if (!in) continue;
    if (!first) data += '\n';
    data.append(std::istreambuf_iterator<char>(in), {}); first = false;
  }
  return data;
}
inline std::string corpus_signature(const std::string& path) {
  std::string sig; std::error_code ec;
  for (auto& f : corpus_files(path)) { sig += f + ":" + std::to_string((long long)std::filesystem::file_size(f, ec)) + ":" + std::to_string((long long)std::filesystem::last_write_time(f, ec).time_since_epoch().count()) + ";"; }
  return sig;
}

// The B training windows (T+1 bytes each) of optimizer step `step`, drawn from data[0, ntr). A pure function of
// (seed, step): a run can be resumed at any step, and a failed step can be redone, with exactly the same data.
// Where the B windows of a step start (offsets into the corpus). Split from the reading so that a corpus that is not in this process's memory - the swarm's data shards -
// is sampled in exactly the same places.
// `span` is how many bytes of the corpus a window needs (T+1 for a byte-level model; bpe::span_bytes(T) for a model with a tokenizer): the starts are drawn so that the whole span lies inside ntr.
// `first` is the smallest start (1 for a model with a tokenizer: the byte before a window's start is part of its span).
inline std::vector<size_t> sample_starts_span(size_t ntr, size_t span, int B, uint64_t seed, int step, size_t first = 0) {
  std::mt19937_64 rng(seed * 1000003ull + (uint64_t)step);
  const size_t room = ntr > span + first + 1 ? ntr - span - first - 1 : 1;
  std::vector<size_t> st(B); for (int b = 0; b < B; b++) st[b] = first + rng() % room;
  return st;
}
inline std::vector<size_t> sample_starts(size_t ntr, int T, int B, uint64_t seed, int step) { return sample_starts_span(ntr, (size_t)T + 1, B, seed, step); }
// The same for a model with a tokenizer: each window is T+1 tokens of the text from that offset on (bpe::window_tokens: found from the bytes [start-1, start-1+span), the same wherever it is computed).
inline std::vector<std::vector<int>> sample_batch_tokens(const bpe::Tokenizer& tk, const std::string& data, size_t ntr, int T, int B, uint64_t seed, int step) {
  const size_t S = (size_t)bpe::span_bytes(T); const auto st = sample_starts_span(ntr, S, B, seed, step, 1);   // (a start is at least 1: the span begins one byte earlier)
  std::vector<std::vector<int>> batch(B);
  for (int b = 0; b < B; b++) bpe::window_tokens(tk, std::string_view(data).substr(st[b] - 1, S), true, (size_t)T + 1, batch[b]);
  return batch;
}
inline std::vector<std::vector<int>> sample_batch(const std::string& data, size_t ntr, int T, int B, uint64_t seed, int step) {
  const auto st = sample_starts(ntr, T, B, seed, step);
  std::vector<std::vector<int>> batch(B, std::vector<int>(T + 1));
  for (int b = 0; b < B; b++) for (int i = 0; i <= T; i++) batch[b][i] = (unsigned char)data[st[b] + i];
  return batch;
}

}  // namespace swarm
