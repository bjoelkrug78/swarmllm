// Checkpoint for single-process training: weights, Adam moments and the step in ONE file that is replaced atomically (write a temp file,
// fsync, rename), so a crash at any moment leaves the old or the new checkpoint, never a mixture. Weights live in memory-mapped shard files
// that the OS may write back at any time, so after a crash they cannot be trusted to be at a single step - resuming uses this file instead.
// Batches are a pure function of (seed, step), so a resumed run continues exactly like an uninterrupted one (tests/resume_demo.sh).
// Layout: "SWCKPT01" | u32 step | u32 adam_t | u32 n_tensors | per tensor: u32 name_len, name, u64 n, w[n], m[n], v[n] | u64 FNV-1a of all before.
#pragma once
#include "os.hpp"
#include <unistd.h>

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>
#include "model.hpp"

namespace swarm {

inline uint64_t fnv_update(uint64_t h, const void* p, size_t n) { const unsigned char* b = (const unsigned char*)p; for (size_t i = 0; i < n; i++) { h ^= b[i]; h *= 1099511628211ull; } return h; }

// Returns an error message, empty on success.
inline std::string ckpt_save(const std::string& path, Model& m, int step) {
  const std::string tmp = path + ".tmp";
  FILE* f = fopen(tmp.c_str(), "wb"); if (!f) return "cannot create " + tmp;
  uint64_t h = 1469598103934665603ull; bool ok = true;
  auto put = [&](const void* p, size_t n) { if (n) { ok = ok && fwrite(p, 1, n, f) == n; h = fnv_update(h, p, n); } };
  put("SWCKPT01", 8);
  uint32_t u = (uint32_t)step; put(&u, 4); u = (uint32_t)m.adam_t; put(&u, 4); u = (uint32_t)m.p.size(); put(&u, 4);
  const std::vector<float> zeros;
  for (auto& [name, q] : m.p) {
    u = (uint32_t)name.size(); put(&u, 4); put(name.data(), name.size()); uint64_t n = q.n; put(&n, 8);
    put(q.w, n * 4);
    if (q.m.size() == n) { put(q.m.data(), n * 4); put(q.v.data(), n * 4); }
    else { std::vector<float> z(n, 0.f); put(z.data(), n * 4); put(z.data(), n * 4); }   // before the first optimizer step
  }
  ok = ok && fwrite(&h, 1, 8, f) == 8;
  ok = ok && fflush(f) == 0 && os::sync_fd(fileno(f)) == 0;
  ok = (fclose(f) == 0) && ok;
  if (!ok) { remove(tmp.c_str()); return "write failed (disk full?) for " + tmp; }
  if (rename(tmp.c_str(), path.c_str()) != 0) return "cannot rename " + tmp;
  return "";
}

// Loads into the model. Returns the step the checkpoint was taken at, or -1 if there is no checkpoint file; throws on a damaged or
// mismatching one (never silently starts from scratch when a checkpoint exists but cannot be used).
inline int ckpt_load(const std::string& path, Model& m) {
  FILE* f = fopen(path.c_str(), "rb"); if (!f) return -1;
  std::vector<char> b; { char buf[1 << 16]; size_t r; while ((r = fread(buf, 1, sizeof buf, f)) > 0) b.insert(b.end(), buf, buf + r); } fclose(f);
  if (b.size() < 28 || memcmp(b.data(), "SWCKPT01", 8) != 0) throw std::runtime_error("checkpoint " + path + " is not a synczero checkpoint");
  uint64_t want; memcpy(&want, &b[b.size() - 8], 8);
  if (fnv_update(1469598103934665603ull, b.data(), b.size() - 8) != want) throw std::runtime_error("checkpoint " + path + " is damaged (checksum)");
  size_t o = 8; auto need = [&](size_t n) { if (o + n > b.size() - 8) throw std::runtime_error("checkpoint " + path + " is truncated"); };
  auto rd32 = [&] { need(4); uint32_t v; memcpy(&v, &b[o], 4); o += 4; return v; };
  const uint32_t step = rd32(), adam_t = rd32(), nt = rd32();
  if (nt != m.p.size()) throw std::runtime_error("checkpoint has " + std::to_string(nt) + " tensors, the model has " + std::to_string(m.p.size()));
  for (auto& [name, q] : m.p) {
    uint32_t len = rd32(); need(len); std::string nm(&b[o], len); o += len;
    need(8); uint64_t n; memcpy(&n, &b[o], 8); o += 8;
    if (nm != name) throw std::runtime_error("checkpoint does not match the model: expected tensor " + name + ", found " + nm);
    if (n != q.n) throw std::runtime_error("checkpoint does not match the model: tensor " + name + " has " + std::to_string(n) + " values there, " + std::to_string(q.n) + " in the model (different model size?)");
    need(n * 12);
    memcpy(q.w, &b[o], n * 4); o += n * 4;
    q.m.assign((const float*)&b[o], (const float*)&b[o] + n); o += n * 4;
    q.v.assign((const float*)&b[o], (const float*)&b[o] + n); o += n * 4;
  }
  m.adam_t = (int)adam_t;
  return (int)step;
}

}  // namespace swarm
