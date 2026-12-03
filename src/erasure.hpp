// Erasure coding: K blocks of data become K + M blocks (the K data blocks unchanged - "systematic" - and M parity blocks) so that ANY K of the K + M blocks give the data back. Stored on K + M
// different nodes this survives the loss of any M of them with (K + M) / K times the disk, where plain copies need M + 1 times: 10 + 4 blocks survive four lost nodes for 1.4x, four lost
// nodes with copies cost 5x. Reed-Solomon over GF(2^8) with a Cauchy matrix (every square piece of it is invertible, so every set of K blocks decodes); K + M <= 256. Pure functions on
// byte strings: no network, no files (docs/DESIGN.md, "Surviving churn"; tests/test_erasure.cpp).
#pragma once
#include <array>
#include <cstdint>
#include <cstring>
#include <string>
#include <utility>
#include <vector>

namespace swarm::erasure {

struct Field {   // GF(2^8) with the polynomial x^8 + x^4 + x^3 + x^2 + 1 (0x11d)
  std::array<uint8_t, 512> exp{}; std::array<uint8_t, 256> log{};
  Field() { int x = 1; for (int i = 0; i < 255; i++) { exp[i] = (uint8_t)x; log[(size_t)x] = (uint8_t)i; x <<= 1; if (x & 0x100) x ^= 0x11d; } for (int i = 255; i < 512; i++) exp[i] = exp[i - 255]; }
  uint8_t mul(uint8_t a, uint8_t b) const { return (a && b) ? exp[(size_t)log[a] + log[b]] : 0; }
  uint8_t inv(uint8_t a) const { return exp[255 - log[a]]; }   // (a != 0)
};
inline const Field& gf() { static const Field f; return f; }

// dst ^= c * src, byte by byte (c in GF(256))
inline void mul_add(uint8_t* dst, const uint8_t* src, size_t n, uint8_t c) {
  if (c == 0) return; const Field& f = gf();
  if (c == 1) { for (size_t i = 0; i < n; i++) dst[i] ^= src[i]; return; }
  std::array<uint8_t, 256> t; for (int v = 0; v < 256; v++) t[(size_t)v] = f.mul((uint8_t)v, c);
  for (size_t i = 0; i < n; i++) dst[i] ^= t[src[i]];
}
// The Cauchy matrix: parity block j = sum over data blocks i of coef(j, i) * data_i, coef(j, i) = 1 / (x_j + y_i) with x_j = j and y_i = M + i (all different, so x_j + y_i is never 0).
inline uint8_t coef(int m_total, int j, int i) { return gf().inv((uint8_t)(j ^ (m_total + i))); }

// data: K blocks of the SAME length; parity: gets M blocks of that length. false if the parameters are not valid.
inline bool encode(int k, int m, const std::vector<std::string>& data, std::vector<std::string>& parity) {
  parity.clear(); if (k < 1 || m < 0 || k + m > 256 || (int)data.size() != k) return false;
  const size_t n = data[0].size(); for (auto& d : data) if (d.size() != n) return false;
  parity.assign((size_t)m, std::string(n, '\0'));
  for (int j = 0; j < m; j++) for (int i = 0; i < k; i++) mul_add((uint8_t*)&parity[(size_t)j][0], (const uint8_t*)data[(size_t)i].data(), n, coef(m, j, i));
  return true;
}
// have: (index, block) pairs, index 0..K-1 a data block, K..K+M-1 the parity block index - K; at least K different ones, all of one length. out: the K data blocks. false if there are too few
// blocks or they do not fit.
inline bool decode(int k, int m, const std::vector<std::pair<int, std::string>>& have, std::vector<std::string>& out) {
  out.clear(); if (k < 1 || m < 0 || k + m > 256) return false;
  std::vector<const std::pair<int, std::string>*> use; std::vector<char> seen((size_t)(k + m), 0);
  for (auto& h : have) { if (h.first < 0 || h.first >= k + m || seen[(size_t)h.first]) continue; seen[(size_t)h.first] = 1; use.push_back(&h); if ((int)use.size() == k) break; }
  if ((int)use.size() < k) return false;
  const size_t n = use[0]->second.size(); for (auto* u : use) if (u->second.size() != n) return false;
  const Field& f = gf();
  // The K x K matrix that maps the data to the blocks we have: a data block is a row of the identity, a parity block a row of the Cauchy matrix. Invert it (Gauss-Jordan) and apply it.
  std::vector<std::vector<uint8_t>> a((size_t)k, std::vector<uint8_t>((size_t)(2 * k), 0));
  for (int r = 0; r < k; r++) { const int idx = use[(size_t)r]->first; if (idx < k) a[(size_t)r][(size_t)idx] = 1; else for (int i = 0; i < k; i++) a[(size_t)r][(size_t)i] = coef(m, idx - k, i); a[(size_t)r][(size_t)(k + r)] = 1; }
  for (int c = 0; c < k; c++) {
    int p = -1; for (int r = c; r < k; r++) if (a[(size_t)r][(size_t)c]) { p = r; break; } if (p < 0) return false;   // (cannot happen with a Cauchy matrix)
    std::swap(a[(size_t)p], a[(size_t)c]); const uint8_t iv = f.inv(a[(size_t)c][(size_t)c]); for (auto& v : a[(size_t)c]) v = f.mul(v, iv);
    for (int r = 0; r < k; r++) if (r != c && a[(size_t)r][(size_t)c]) { const uint8_t g = a[(size_t)r][(size_t)c]; for (int x = 0; x < 2 * k; x++) a[(size_t)r][(size_t)x] ^= f.mul(g, a[(size_t)c][(size_t)x]); }
  }
  out.assign((size_t)k, std::string(n, '\0'));
  for (int i = 0; i < k; i++) for (int r = 0; r < k; r++) mul_add((uint8_t*)&out[(size_t)i][0], (const uint8_t*)use[(size_t)r]->second.data(), n, a[(size_t)i][(size_t)(k + r)]);
  return true;
}
// Splits a byte string into K blocks of equal length (the last one padded with zeros; the caller keeps the real length), and the other way round.
inline std::vector<std::string> split(const std::string& s, int k) {
  const size_t n = (s.size() + (size_t)k - 1) / (size_t)k; std::vector<std::string> b((size_t)k, std::string(std::max<size_t>(n, 1), '\0'));
  for (size_t i = 0; i < s.size(); i++) b[i / n][i % n] = s[i]; return b;
}
inline std::string join(const std::vector<std::string>& blocks, size_t length) { std::string s; for (auto& b : blocks) s += b; s.resize(length); return s; }

}  // namespace swarm::erasure
