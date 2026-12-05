// Which arithmetic does this build do? (docs/DESIGN.md, "Releases and portable numerics")
//
// The project's promise is that every node of a swarm computes the SAME BITS: replicas of a shard stay identical, and distributed training equals single-process training.
// That holds for ANY machine and ANY build, because the arithmetic does not depend on them (src/fmath.hpp: IEEE + - * / sqrt and fma, nothing from libm, one order for every
// sum; tests/portable_demo.sh trains the same weights with AVX-512, AVX2, SSE and scalar code, with clang and with GCC). What a build CAN still get wrong is the build itself: a
// compiler flag that fuses or reassociates, a platform whose floating point is not IEEE. So every node RUNS A SELF-TEST at startup - a few thousand function values and a small
// model trained for three steps - and compares its hash with the reference's. A build that passes is of class "portable-N"; one that does not is "portable-N!<hash>", and
// refuses to take part in a swarm. The class is a VERSION: a release that changes the arithmetic (so that weights evolve differently) takes the next number, and a swarm belongs
// to one version - every node says its class with its heartbeat, the leader refuses a node of another.
#pragma once
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <string>
#include <vector>
#include "model.hpp"

#ifndef SYNCZERO_VERSION
#define SYNCZERO_VERSION "dev"
#endif

namespace swarm {

constexpr const char* kNumericsVersion = "portable-1";
// the self-test's hash on the reference build; every build of this version must reproduce it (tests/portable_demo.sh checks seven of them). Change it ONLY together with kNumericsVersion.
constexpr uint64_t kNumericsFingerprint = 0x7060ff500bfe52c6ull;

// The self-test: ~20 ms. Function values, then two tiny models (a head size of 16: the vector kernels; of 12: the portable ones) trained three steps in two data-parallel groups,
// then sampled with a key-value cache - every kind of arithmetic the swarm does.
inline uint64_t numerics_fingerprint() {
  SerialScope serial;
  uint64_t h = 14695981039346656037ull;
  auto mix = [&](uint32_t v) { for (int i = 0; i < 4; i++) { h ^= (v >> (8 * i)) & 0xFFu; h *= 1099511628211ull; } };
  auto mixf = [&](float f) { mix(fm::f2u(f)); };
  std::mt19937_64 r(2024);
  for (int i = 0; i < 3000; i++) {
    const float x = (float)((int64_t)(r() % 4000001ull) - 2000000) / 20000.f, y = (float)(r() % 100000007ull + 1) * 1e-4f;
    mixf(fm::exp(x)); mixf(fm::tanh(x * 0.3f)); mixf(fm::log(y)); mixf(fm::cos_pos(std::fabs(x) * 0.03f));
    mixf(act::gelu1(x * 0.2f)); mixf(act::gelu_grad1(x * 0.2f)); mixf(fm::fma(x, y, -x));
  }
  for (int hd : {16, 12}) {
    Config c; c.vocab = 40; c.heads = 2; c.d = 2 * hd; c.layers = 2; c.ctx = 24; c.ff = hd == 16 ? 48 : 36;
    std::map<std::string, std::vector<float>> store; for (auto& s : model_specs(c)) store[s.name].assign(spec_numel(s), 0.f);
    Model m(c, [&](const std::string& n) { return store[n].data(); }); m.init_random(3, 0.1f);
    std::vector<std::vector<int>> batch(4, std::vector<int>(c.ctx + 1)); for (auto& s : batch) for (auto& t : s) t = (int)(r() % (uint64_t)c.vocab);
    for (int step = 0; step < 3; step++) { m.zero_grads(); const double loss = m.fwd_bwd_groups(batch, c.ctx, 2); const float gn = m.adam_step(1e-2f); mixf((float)loss); mixf(gn); }
    for (auto& [n, q] : m.p) for (size_t i = 0; i < q.n; i++) mixf(q.w[i]);
    std::mt19937_64 rg(9); m.generate({1, 2, 3}, 12, 0.8f, 8, rg, [&](int b) { mix((uint32_t)b); return true; });
  }
  return h;
}

// The same for the Llama-style blocks (arch 1): SwiGLU's silu, the rotary tables, and models of head size 16 and 12 trained and sampled. A separate hash, so that the one above - and with it
// every swarm of the original architecture - is untouched by the addition of arch 1.
constexpr uint64_t kNumericsFingerprintLlama = 0xbe8162ee2cdf8a4aull;
inline uint64_t numerics_fingerprint_llama() {
  SerialScope serial;
  uint64_t h = 14695981039346656037ull;
  auto mix = [&](uint32_t v) { for (int i = 0; i < 4; i++) { h ^= (v >> (8 * i)) & 0xFFu; h *= 1099511628211ull; } };
  auto mixf = [&](float f) { mix(fm::f2u(f)); };
  std::mt19937_64 r(2025);
  for (int i = 0; i < 2000; i++) { const float x = (float)((int64_t)(r() % 4000001ull) - 2000000) / 100000.f; mixf(silu1(x)); mixf(silu_grad1(x)); }
  for (int hd : {16, 12, 64}) { const RopeTable& t = rope_table(hd, 100); for (size_t i = 0; i < t.cs.size(); i += 7) { mixf(t.cs[i]); mixf(t.sn[i]); } }
  { // the int8 serving kernel (src/quant.hpp): quantize a matrix, multiply a few rows
    for (auto [K, N] : {std::pair{40, 70}, {33, 32}}) {
      std::vector<float> w((size_t)K * N), x((size_t)3 * K); for (auto& v : w) v = (float)((int64_t)(r() % 2001) - 1000) / 5000.f; for (auto& v : x) v = (float)((int64_t)(r() % 2001) - 1000) / 700.f;
      std::vector<int8_t> q(q8::qbytes(K, N)); std::vector<float> sc(q8::sfloats(N)), y((size_t)3 * N); q8::quantize(w.data(), K, N, q.data(), sc.data(), 127.f); q8::gemm(x.data(), 3, K, N, q.data(), sc.data(), y.data());
      for (int8_t b : q) mix((uint32_t)(uint8_t)b); for (float v : sc) mixf(v); for (float v : y) mixf(v);
    }
    Config c; c.vocab = 40; c.heads = 4; c.kvh = 2; c.d = 64; c.layers = 2; c.ctx = 24; c.ff = 48; c.arch = 1;   // a whole small model served in int8: logits of a prefill and a generation
    std::map<std::string, std::vector<float>> store; for (auto& s : model_specs(c)) store[s.name].assign(spec_numel(s), 0.f);
    Model m(c, [&](const std::string& n) { return store[n].data(); }); m.init_random(3, 0.1f); m.enable_int8(127.f);
    std::vector<int> seq(c.ctx); for (auto& t : seq) t = (int)(r() % (uint64_t)c.vocab); Model::Acts A; m.forward(seq.data(), c.ctx, A); for (size_t i = 0; i < A.logits.size(); i += 5) mixf(A.logits[i]);
    std::mt19937_64 rg(4); m.generate({1, 2, 3}, 10, 0.8f, 8, rg, [&](int b) { mix((uint32_t)b); return true; });
  }
  for (int shape = 0; shape < 3; shape++) {   // head sizes 16 and 12; and 16 with grouped-query attention (4 query heads, 2 key/value heads)
    const int hd = shape == 1 ? 12 : 16;
    Config c; c.vocab = 40; c.heads = shape == 2 ? 4 : 2; c.kvh = shape == 2 ? 2 : 0; c.d = c.heads * hd; c.layers = 2; c.ctx = 24; c.ff = hd == 16 ? 48 : 36; c.arch = 1;
    std::map<std::string, std::vector<float>> store; for (auto& s : model_specs(c)) store[s.name].assign(spec_numel(s), 0.f);
    Model m(c, [&](const std::string& n) { return store[n].data(); }); m.init_random(3, 0.1f);
    std::vector<std::vector<int>> batch(4, std::vector<int>(c.ctx + 1)); for (auto& s : batch) for (auto& t : s) t = (int)(r() % (uint64_t)c.vocab);
    for (int step = 0; step < 3; step++) { m.zero_grads(); const double loss = m.fwd_bwd_groups(batch, c.ctx, 2); const float gn = m.adam_step(1e-2f); mixf((float)loss); mixf(gn); }
    for (auto& [n, q] : m.p) for (size_t i = 0; i < q.n; i++) mixf(q.w[i]);
    std::mt19937_64 rg(9); m.generate({1, 2, 3}, 12, 0.8f, 8, rg, [&](int b) { mix((uint32_t)b); return true; });
  }
  return h;
}

// The same for the mixture of experts (v0.7): the router's choice and gates on many logit rows (ties included), and two small expert models (arch 0 with 4 experts top-2; arch 1 with grouped-query attention,
// 3 experts top-1) trained for a few steps in two data-parallel groups, with the balancing term, and sampled. Separate again, so that the hashes above stay as they are.
constexpr uint64_t kNumericsFingerprintMoe = 0x94715455fd8472deull;
inline uint64_t numerics_fingerprint_moe() {
  SerialScope serial;
  uint64_t h = 14695981039346656037ull;
  auto mix = [&](uint32_t v) { for (int i = 0; i < 4; i++) { h ^= (v >> (8 * i)) & 0xFFu; h *= 1099511628211ull; } };
  auto mixf = [&](float f) { mix(fm::f2u(f)); };
  std::mt19937_64 r(2026);
  for (int i = 0; i < 400; i++) { float lg[8]; for (auto& v : lg) v = (float)((int64_t)(r() % 41) - 20) / 7.f; if (i % 5 == 0) lg[3] = lg[5]; int idx[3]; float g[3]; moe_route(lg, 8, 3, idx, g); for (int j = 0; j < 3; j++) { mix((uint32_t)idx[j]); mixf(g[j]); } }
  for (int shape = 0; shape < 2; shape++) {
    Config c; c.vocab = 40; c.heads = 4; c.d = 64; c.layers = 2; c.ctx = 24; c.ff = 48; c.arch = shape; c.kvh = shape ? 2 : 0; c.experts = shape ? 3 : 4; c.topk = shape ? 1 : 2;
    std::map<std::string, std::vector<float>> store; for (auto& s : model_specs(c)) store[s.name].assign(spec_numel(s), 0.f);
    Model m(c, [&](const std::string& n) { return store[n].data(); }); m.init_random(3, 0.1f);
    std::vector<std::vector<int>> batch(4, std::vector<int>(c.ctx + 1)); for (auto& s : batch) for (auto& t : s) t = (int)(r() % (uint64_t)c.vocab);
    for (int step = 0; step < 3; step++) { m.zero_grads(); const double loss = m.fwd_bwd_groups(batch, c.ctx, 2); const float gn = m.adam_step(1e-2f); mixf((float)loss); mixf(gn); }
    for (auto& [n, q] : m.p) for (size_t i = 0; i < q.n; i++) mixf(q.w[i]);
    std::mt19937_64 rg(9); m.generate({1, 2, 3}, 12, 0.8f, 8, rg, [&](int b) { mix((uint32_t)b); return true; });
  }
  return h;
}

// "portable-1" for a build that computes the reference arithmetic, "portable-1!<hash>" for one that does not. (Computed once; SYNCZERO_NUMERICS_CLASS pretends, for tests.)
inline const std::string& numerics_class() {
  static const std::string c = [] {
    if (const char* e = getenv("SYNCZERO_NUMERICS_CLASS")) if (*e) return std::string(e);
    const uint64_t fp = numerics_fingerprint(), fl = numerics_fingerprint_llama(), fm_ = numerics_fingerprint_moe();
    if (fp == kNumericsFingerprint && fl == kNumericsFingerprintLlama && fm_ == kNumericsFingerprintMoe) return std::string(kNumericsVersion);
    if (fp == kNumericsFingerprint && fl == kNumericsFingerprintLlama) { char b[32]; snprintf(b, sizeof b, "moe-%016llx", (unsigned long long)fm_); return std::string(kNumericsVersion) + "!" + b; }
    if (fp == kNumericsFingerprint) { char b[32]; snprintf(b, sizeof b, "llama-%016llx", (unsigned long long)fl); return std::string(kNumericsVersion) + "!" + b; }
    char b[32]; snprintf(b, sizeof b, "%016llx", (unsigned long long)fp); return std::string(kNumericsVersion) + "!" + b;
  }();
  return c;
}
inline bool numerics_verified() { return numerics_class().find('!') == std::string::npos; }

// What this build is made of (for `synczero version`; it does not matter for the arithmetic).
inline std::string numerics_build() {
  std::string c;
#if defined(__clang__)
  c = "clang " + std::to_string(__clang_major__);
#elif defined(__GNUC__)
  c = "gcc " + std::to_string(__GNUC__);
#else
  c = "cc";
#endif
#if defined(__x86_64__) || defined(_M_X64)
  c += ", x86-64";
#  if defined(__AVX512F__)
  c += " with AVX-512";
#  elif defined(__AVX2__)
  c += " with AVX2";
#  elif defined(__AVX__)
  c += " with AVX";
#  elif defined(__SSE4_2__)
  c += " with SSE4.2";
#  else
  c += " (SSE2 only)";
#  endif
#elif defined(__aarch64__) || defined(_M_ARM64)
  c += ", arm64";
#else
  c += ", other CPU";
#endif
#ifdef SWARM_HW_FMA
  c += ", fma instruction";
#else
  c += ", software fma";
#endif
#if defined(SWARM_FORCE_SCALAR)
  c += ", vector kernels off";
#endif
  return c;
}

}  // namespace swarm
