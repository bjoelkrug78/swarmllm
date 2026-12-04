// The corpus in the swarm (docs/DESIGN.md, "The corpus lives in the swarm"): what `synczero data add` stores, the leader lists and the workers serve.
//
// The corpus is a sequence of bytes cut into DATA SHARDS: immutable chunks named d000000, d000001 ... The leader's manifest fixes their order, sizes and content hashes; the
// corpus is their concatenation. A training window is a range of that sequence: it lies in one shard or crosses a boundary. A trainer with no corpus of its own describes the
// windows of a step (shard, offset, length, who holds the shard) and the FIRST HOP of the pipeline fetches the bytes itself from the holders: the data never passes through
// the trainer, and the trainer does not need the corpus on its disk.
#pragma once
#include <algorithm>
#include <functional>
#include <sstream>
#include <string>
#include <vector>
#include "crypto.hpp"
#include "net.hpp"

namespace swarm::data {

inline std::string content_hash(const std::string& bytes) { return crypto::sha512_hex(bytes).substr(0, 32); }   // 128 bits of SHA-512: enough to tell a damaged or substituted chunk
inline std::string shard_name(long id) { char b[24]; snprintf(b, sizeof b, "d%06ld", id); return b; }
inline bool valid_name(const std::string& s) {   // names become file names on workers: nothing but d and digits
  if (s.size() < 7 || s.size() > 20 || s[0] != 'd') return false;
  for (size_t i = 1; i < s.size(); i++) if (!isdigit((unsigned char)s[i])) return false;
  return true;
}

// The inventory of a node's chunks, in one number: the SUM of a hash of every (name, size) pair, modulo 2^64 - so it can be kept up to date by adding and subtracting one chunk at a time, and a node and the leader that
// agree on it agree on the whole list (docs/DESIGN.md, "Scale-out control plane"). The heartbeat carries this number; the whole list only travels when the two differ.
inline uint64_t inv_hash(const std::string& name, size_t size) {
  uint64_t h = 1469598103934665603ull; for (char c : name) { h ^= (uint8_t)c; h *= 1099511628211ull; } h ^= 0xff; h *= 1099511628211ull;
  for (int i = 0; i < 8; i++) { h ^= (uint8_t)(size >> (8 * i)); h *= 1099511628211ull; } h ^= h >> 29; h *= 0xbf58476d1ce4e5b9ull; h ^= h >> 32; return h;
}
constexpr uint64_t kInvMask = (1ull << 62) - 1;   // (what travels as a number in the heartbeat's text)
struct Shard { std::string name; size_t size = 0; std::string hash; };
struct Segment { std::string shard; size_t off = 0, len = 0; std::vector<std::string> holders; };   // holders: "host:port" of workers that have the shard

// The corpus as a list of shards: where each one starts, how long the whole is.
struct Layout {
  std::vector<Shard> shards; std::vector<size_t> begin; size_t total = 0;
  void set(std::vector<Shard> v) { shards = std::move(v); begin.clear(); total = 0; for (auto& s : shards) { begin.push_back(total); total += s.size; } }
  // [start, start + len) as pieces within shards (a window that crosses a boundary has several); empty if it does not lie inside the corpus
  std::vector<Segment> cut(size_t start, size_t len) const {
    std::vector<Segment> out; if (len == 0 || start + len > total) return out;
    size_t i = (size_t)(std::upper_bound(begin.begin(), begin.end(), start) - begin.begin()); if (i == 0) return out; i--;
    while (len > 0 && i < shards.size()) { const size_t local = start - begin[i], n = std::min(len, shards[i].size - local); out.push_back({shards[i].name, local, n, {}}); start += n; len -= n; i++; }
    return out;
  }
};

// One window as a line of text for a worker: segments separated by spaces, each  name/offset/length/host:port,host:port
inline std::string encode_window(const std::vector<Segment>& segs) {
  std::string l;
  for (auto& s : segs) { if (!l.empty()) l += ' '; l += s.shard + "/" + std::to_string(s.off) + "/" + std::to_string(s.len) + "/"; for (size_t i = 0; i < s.holders.size(); i++) l += (i ? "," : "") + s.holders[i]; }
  return l;
}
inline bool decode_window(const std::string& line, std::vector<Segment>& segs) {
  segs.clear(); std::istringstream is(line); std::string tok;
  while (is >> tok) {
    Segment s; std::string f[4]; size_t a = 0;
    for (int i = 0; i < 4; i++) { const size_t b = i < 3 ? tok.find('/', a) : std::string::npos; if (i < 3 && b == std::string::npos) return false; f[i] = tok.substr(a, b == std::string::npos ? std::string::npos : b - a); a = b == std::string::npos ? tok.size() : b + 1; }
    if (!valid_name(f[0])) return false;
    s.shard = f[0]; s.off = strtoull(f[1].c_str(), nullptr, 10); s.len = strtoull(f[2].c_str(), nullptr, 10);
    std::istringstream hs(f[3]); std::string h; while (std::getline(hs, h, ',')) if (!h.empty()) s.holders.push_back(h);
    if (s.len == 0 || s.len > (1u << 24)) return false;
    segs.push_back(std::move(s));
  }
  return !segs.empty();
}

// Reads from the disk of the node that runs the code (a worker that holds the shard needs no network): true if it had the bytes.
using LocalRead = std::function<bool(const std::string& shard, size_t off, size_t len, std::string& out)>;
// The bytes of one segment: from the local disk if this node has the shard, else from the holders in turn.
inline bool fetch_segment(const Segment& s, const LocalRead& local, std::string& out, std::string& err) {
  if (local && local(s.shard, s.off, s.len, out) && out.size() == s.len) return true;
  for (auto& h : s.holders) {
    const size_t c = h.rfind(':'); if (c == std::string::npos) continue;
    auto r = net::rpc(h.substr(0, c), atoi(h.c_str() + c + 1), "DGET " + s.shard + " " + std::to_string(s.off) + " " + std::to_string(s.len), nullptr, 1000, 20000);
    if (r.ok && r.payload.size() == s.len) { out = std::move(r.payload); return true; }
    err = "data shard " + s.shard + " from " + h + ": " + r.line.substr(0, 80);
  }
  if (err.empty()) err = "data shard " + s.shard + " has no holder";
  return false;
}
// One window: all its segments, in order.
inline bool fetch_window(const std::string& line, const LocalRead& local, std::string& bytes, std::string& err) {
  std::vector<Segment> segs; if (!decode_window(line, segs)) { err = "bad data window '" + line.substr(0, 60) + "'"; return false; }
  bytes.clear(); for (auto& s : segs) { std::string part; if (!fetch_segment(s, local, part, err)) return false; bytes += part; }
  return true;
}

}  // namespace swarm::data
