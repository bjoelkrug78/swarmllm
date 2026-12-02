// SHA-512 and Ed25519 (RFC 8032), written from scratch like everything else here: the swarm's privileges (the owner's credential) and node identities rest on them.
// The field arithmetic follows the compact TweetNaCl design (16 limbs of 16 bits): small and easy to check, a few milliseconds per signature - fine for a credential that is
// checked once per request or per lease, not per token. Verified against RFC 8032 test vectors and, bit for bit, against a pure-Python reference (tests/crypto_demo.sh).
// Not constant-time hardened beyond what the ladder gives; this is a prototype.
#pragma once
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace swarm::crypto {

inline void random_bytes(uint8_t* p, size_t n) {
  FILE* f = fopen("/dev/urandom", "rb"); size_t got = f ? fread(p, 1, n, f) : 0; if (f) fclose(f);
  if (got != n) { fprintf(stderr, "cannot read /dev/urandom\n"); abort(); }
}
inline std::string hex(const uint8_t* p, size_t n) { static const char* d = "0123456789abcdef"; std::string s(2 * n, '0'); for (size_t i = 0; i < n; i++) { s[2 * i] = d[p[i] >> 4]; s[2 * i + 1] = d[p[i] & 15]; } return s; }
inline bool unhex(const std::string& s, uint8_t* out, size_t n) {   // exactly n bytes of hex (either case)
  if (s.size() != 2 * n) return false;
  auto v = [](char c) { return c >= '0' && c <= '9' ? c - '0' : c >= 'a' && c <= 'f' ? c - 'a' + 10 : c >= 'A' && c <= 'F' ? c - 'A' + 10 : -1; };
  for (size_t i = 0; i < n; i++) { int a = v(s[2 * i]), b = v(s[2 * i + 1]); if (a < 0 || b < 0) return false; out[i] = (uint8_t)(a * 16 + b); }
  return true;
}

// ---- SHA-512 ----------------------------------------------------------------------------------------------------------------------------------------------------
namespace detail {
inline const uint64_t* sha_k() {
  static const uint64_t K[80] = {
    0x428a2f98d728ae22ULL, 0x7137449123ef65cdULL, 0xb5c0fbcfec4d3b2fULL, 0xe9b5dba58189dbbcULL,
    0x3956c25bf348b538ULL, 0x59f111f1b605d019ULL, 0x923f82a4af194f9bULL, 0xab1c5ed5da6d8118ULL,
    0xd807aa98a3030242ULL, 0x12835b0145706fbeULL, 0x243185be4ee4b28cULL, 0x550c7dc3d5ffb4e2ULL,
    0x72be5d74f27b896fULL, 0x80deb1fe3b1696b1ULL, 0x9bdc06a725c71235ULL, 0xc19bf174cf692694ULL,
    0xe49b69c19ef14ad2ULL, 0xefbe4786384f25e3ULL, 0x0fc19dc68b8cd5b5ULL, 0x240ca1cc77ac9c65ULL,
    0x2de92c6f592b0275ULL, 0x4a7484aa6ea6e483ULL, 0x5cb0a9dcbd41fbd4ULL, 0x76f988da831153b5ULL,
    0x983e5152ee66dfabULL, 0xa831c66d2db43210ULL, 0xb00327c898fb213fULL, 0xbf597fc7beef0ee4ULL,
    0xc6e00bf33da88fc2ULL, 0xd5a79147930aa725ULL, 0x06ca6351e003826fULL, 0x142929670a0e6e70ULL,
    0x27b70a8546d22ffcULL, 0x2e1b21385c26c926ULL, 0x4d2c6dfc5ac42aedULL, 0x53380d139d95b3dfULL,
    0x650a73548baf63deULL, 0x766a0abb3c77b2a8ULL, 0x81c2c92e47edaee6ULL, 0x92722c851482353bULL,
    0xa2bfe8a14cf10364ULL, 0xa81a664bbc423001ULL, 0xc24b8b70d0f89791ULL, 0xc76c51a30654be30ULL,
    0xd192e819d6ef5218ULL, 0xd69906245565a910ULL, 0xf40e35855771202aULL, 0x106aa07032bbd1b8ULL,
    0x19a4c116b8d2d0c8ULL, 0x1e376c085141ab53ULL, 0x2748774cdf8eeb99ULL, 0x34b0bcb5e19b48a8ULL,
    0x391c0cb3c5c95a63ULL, 0x4ed8aa4ae3418acbULL, 0x5b9cca4f7763e373ULL, 0x682e6ff3d6b2b8a3ULL,
    0x748f82ee5defb2fcULL, 0x78a5636f43172f60ULL, 0x84c87814a1f0ab72ULL, 0x8cc702081a6439ecULL,
    0x90befffa23631e28ULL, 0xa4506cebde82bde9ULL, 0xbef9a3f7b2c67915ULL, 0xc67178f2e372532bULL,
    0xca273eceea26619cULL, 0xd186b8c721c0c207ULL, 0xeada7dd6cde0eb1eULL, 0xf57d4f7fee6ed178ULL,
    0x06f067aa72176fbaULL, 0x0a637dc5a2c898a6ULL, 0x113f9804bef90daeULL, 0x1b710b35131c471bULL,
    0x28db77f523047d84ULL, 0x32caab7b40c72493ULL, 0x3c9ebe0a15c9bebcULL, 0x431d67c49c100d4cULL,
    0x4cc5d4becb3e42b6ULL, 0x597f299cfc657e2aULL, 0x5fcb6fab3ad6faecULL, 0x6c44198c4a475817ULL};
  return K;
}
inline uint64_t rotr(uint64_t x, int n) { return (x >> n) | (x << (64 - n)); }
inline void sha_block(uint64_t h[8], const uint8_t* p) {
  const uint64_t* K = sha_k(); uint64_t w[80];
  for (int i = 0; i < 16; i++) { uint64_t v = 0; for (int j = 0; j < 8; j++) v = (v << 8) | p[8 * i + j]; w[i] = v; }
  for (int i = 16; i < 80; i++) {
    const uint64_t s0 = rotr(w[i - 15], 1) ^ rotr(w[i - 15], 8) ^ (w[i - 15] >> 7), s1 = rotr(w[i - 2], 19) ^ rotr(w[i - 2], 61) ^ (w[i - 2] >> 6);
    w[i] = w[i - 16] + s0 + w[i - 7] + s1;
  }
  uint64_t a = h[0], b = h[1], c = h[2], d = h[3], e = h[4], f = h[5], g = h[6], hh = h[7];
  for (int i = 0; i < 80; i++) {
    const uint64_t S1 = rotr(e, 14) ^ rotr(e, 18) ^ rotr(e, 41), ch = (e & f) ^ (~e & g), t1 = hh + S1 + ch + K[i] + w[i];
    const uint64_t S0 = rotr(a, 28) ^ rotr(a, 34) ^ rotr(a, 39), mj = (a & b) ^ (a & c) ^ (b & c), t2 = S0 + mj;
    hh = g; g = f; f = e; e = d + t1; d = c; c = b; b = a; a = t1 + t2;
  }
  h[0] += a; h[1] += b; h[2] += c; h[3] += d; h[4] += e; h[5] += f; h[6] += g; h[7] += hh;
}
}  // namespace detail

inline void sha512(const uint8_t* m, size_t n, uint8_t out[64]) {
  uint64_t h[8] = {0x6a09e667f3bcc908ULL,0xbb67ae8584caa73bULL,0x3c6ef372fe94f82bULL,0xa54ff53a5f1d36f1ULL,0x510e527fade682d1ULL,0x9b05688c2b3e6c1fULL,0x1f83d9abfb41bd6bULL,0x5be0cd19137e2179ULL};
  size_t i = 0; for (; i + 128 <= n; i += 128) detail::sha_block(h, m + i);
  uint8_t tail[256] = {0}; const size_t rem = n - i; if (rem) memcpy(tail, m + i, rem); tail[rem] = 0x80;
  const size_t tl = rem < 112 ? 128 : 256; const uint64_t bits = (uint64_t)n * 8;
  for (int j = 0; j < 8; j++) tail[tl - 1 - j] = (uint8_t)(bits >> (8 * j));   // (the high 64 bits of the 128-bit length stay 0)
  detail::sha_block(h, tail); if (tl == 256) detail::sha_block(h, tail + 128);
  for (int k = 0; k < 8; k++) for (int j = 0; j < 8; j++) out[8 * k + j] = (uint8_t)(h[k] >> (56 - 8 * j));
}
inline std::string sha512_hex(const std::string& s) { uint8_t d[64]; sha512((const uint8_t*)s.data(), s.size(), d); return hex(d, 64); }

// ---- Ed25519 ------------------------------------------------------------------------------------------------------------------------------------------------------
namespace detail {
typedef int64_t gf[16];
static const gf gf0 = {0}, gf1 = {1};
static const gf kD = {30883, 4953, 19914, 30187, 55467, 16705, 2637, 112, 59544, 30585, 16505, 36039, 65139, 11119, 27886, 20995};
static const gf kD2 = {61785, 9906, 39828, 60374, 45398, 33411, 5274, 224, 53552, 61171, 33010, 6542, 64743, 22239, 55772, 9222};
static const gf kX = {54554, 36645, 11616, 51542, 42930, 38181, 51040, 26924, 56412, 64982, 57905, 49316, 21502, 52590, 14035, 8553};
static const gf kY = {26200, 26214, 26214, 26214, 26214, 26214, 26214, 26214, 26214, 26214, 26214, 26214, 26214, 26214, 26214, 26214};
static const gf kI = {41136, 18958, 6951, 50414, 58488, 44335, 6150, 12099, 55207, 15867, 153, 11085, 57099, 20417, 9344, 11139};
static const uint64_t kL[32] = {237, 211, 245, 92, 26, 99, 18, 88, 214, 156, 247, 162, 222, 249, 222, 20, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 16};

inline void set25519(gf r, const gf a) { for (int i = 0; i < 16; i++) r[i] = a[i]; }
inline void car25519(gf o) {
  for (int i = 0; i < 16; i++) {
    o[i] += (1LL << 16); const int64_t c = o[i] >> 16;
    o[(i + 1) * (i < 15)] += c - 1 + 37 * (c - 1) * (i == 15);
    o[i] -= c << 16;
  }
}
inline void sel25519(gf p, gf q, int b) { const int64_t c = ~(int64_t)(b - 1); for (int i = 0; i < 16; i++) { const int64_t t = c & (p[i] ^ q[i]); p[i] ^= t; q[i] ^= t; } }
inline void pack25519(uint8_t* o, const gf n) {
  gf m, t; for (int i = 0; i < 16; i++) t[i] = n[i];
  car25519(t); car25519(t); car25519(t);
  for (int j = 0; j < 2; j++) {
    m[0] = t[0] - 0xffed;
    for (int i = 1; i < 15; i++) { m[i] = t[i] - 0xffff - ((m[i - 1] >> 16) & 1); m[i - 1] &= 0xffff; }
    m[15] = t[15] - 0x7fff - ((m[14] >> 16) & 1);
    const int b = (int)((m[15] >> 16) & 1); m[14] &= 0xffff;
    sel25519(t, m, 1 - b);
  }
  for (int i = 0; i < 16; i++) { o[2 * i] = (uint8_t)(t[i] & 0xff); o[2 * i + 1] = (uint8_t)(t[i] >> 8); }
}
inline int neq25519(const gf a, const gf b) { uint8_t c[32], d[32]; pack25519(c, a); pack25519(d, b); return memcmp(c, d, 32) != 0; }
inline uint8_t par25519(const gf a) { uint8_t d[32]; pack25519(d, a); return d[0] & 1; }
inline void unpack25519(gf o, const uint8_t* n) { for (int i = 0; i < 16; i++) o[i] = n[2 * i] + ((int64_t)n[2 * i + 1] << 8); o[15] &= 0x7fff; }
inline void A(gf o, const gf a, const gf b) { for (int i = 0; i < 16; i++) o[i] = a[i] + b[i]; }
inline void Z(gf o, const gf a, const gf b) { for (int i = 0; i < 16; i++) o[i] = a[i] - b[i]; }
inline void M(gf o, const gf a, const gf b) {
  int64_t t[31]; for (int i = 0; i < 31; i++) t[i] = 0;
  for (int i = 0; i < 16; i++) for (int j = 0; j < 16; j++) t[i + j] += a[i] * b[j];
  for (int i = 0; i < 15; i++) t[i] += 38 * t[i + 16];
  for (int i = 0; i < 16; i++) o[i] = t[i];
  car25519(o); car25519(o);
}
inline void S(gf o, const gf a) { M(o, a, a); }
inline void inv25519(gf o, const gf i) { gf c; for (int a = 0; a < 16; a++) c[a] = i[a]; for (int a = 253; a >= 0; a--) { S(c, c); if (a != 2 && a != 4) M(c, c, i); } for (int a = 0; a < 16; a++) o[a] = c[a]; }
inline void pow2523(gf o, const gf i) { gf c; for (int a = 0; a < 16; a++) c[a] = i[a]; for (int a = 250; a >= 0; a--) { S(c, c); if (a != 1) M(c, c, i); } for (int a = 0; a < 16; a++) o[a] = c[a]; }

inline void add(gf p[4], gf q[4]) {
  gf a, b, c, d, t, e, f, g, h;
  Z(a, p[1], p[0]); Z(t, q[1], q[0]); M(a, a, t);
  A(b, p[0], p[1]); A(t, q[0], q[1]); M(b, b, t);
  M(c, p[3], q[3]); M(c, c, kD2);
  M(d, p[2], q[2]); A(d, d, d);
  Z(e, b, a); Z(f, d, c); A(g, d, c); A(h, b, a);
  M(p[0], e, f); M(p[1], h, g); M(p[2], g, f); M(p[3], e, h);
}
inline void cswap(gf p[4], gf q[4], uint8_t b) { for (int i = 0; i < 4; i++) sel25519(p[i], q[i], b); }
inline void pack(uint8_t* r, gf p[4]) { gf tx, ty, zi; inv25519(zi, p[2]); M(tx, p[0], zi); M(ty, p[1], zi); pack25519(r, ty); r[31] ^= (uint8_t)(par25519(tx) << 7); }
inline void scalarmult(gf p[4], gf q[4], const uint8_t* s) {
  set25519(p[0], gf0); set25519(p[1], gf1); set25519(p[2], gf1); set25519(p[3], gf0);
  for (int i = 255; i >= 0; --i) { const uint8_t b = (s[i / 8] >> (i & 7)) & 1; cswap(p, q, b); add(q, p); add(p, p); cswap(p, q, b); }
}
inline void scalarbase(gf p[4], const uint8_t* s) { gf q[4]; set25519(q[0], kX); set25519(q[1], kY); set25519(q[2], gf1); M(q[3], kX, kY); scalarmult(p, q, s); }

inline void modL(uint8_t* r, int64_t x[64]) {
  int64_t carry; int64_t i, j;
  for (i = 63; i >= 32; --i) {
    carry = 0;
    for (j = i - 32; j < i - 12; ++j) { x[j] += carry - 16 * x[i] * (int64_t)kL[j - (i - 32)]; carry = (x[j] + 128) >> 8; x[j] -= carry << 8; }
    x[j] += carry; x[i] = 0;
  }
  carry = 0;
  for (j = 0; j < 32; j++) { x[j] += carry - (x[31] >> 4) * (int64_t)kL[j]; carry = x[j] >> 8; x[j] &= 255; }
  for (j = 0; j < 32; j++) x[j] -= carry * (int64_t)kL[j];
  for (i = 0; i < 32; i++) { x[i + 1] += x[i] >> 8; r[i] = (uint8_t)(x[i] & 255); }
}
inline void reduce(uint8_t* r) { int64_t x[64]; for (int i = 0; i < 64; i++) x[i] = (uint64_t)r[i]; for (int i = 0; i < 64; i++) r[i] = 0; modL(r, x); }
inline int unpackneg(gf r[4], const uint8_t p[32]) {
  gf t, chk, num, den, den2, den4, den6;
  set25519(r[2], gf1); unpack25519(r[1], p);
  S(num, r[1]); M(den, num, kD); Z(num, num, r[2]); A(den, r[2], den);
  S(den2, den); S(den4, den2); M(den6, den4, den2); M(t, den6, num); M(t, t, den);
  pow2523(t, t); M(t, t, num); M(t, t, den); M(t, t, den); M(r[0], t, den);
  S(chk, r[0]); M(chk, chk, den); if (neq25519(chk, num)) M(r[0], r[0], kI);
  S(chk, r[0]); M(chk, chk, den); if (neq25519(chk, num)) return -1;
  if (par25519(r[0]) == (p[31] >> 7)) Z(r[0], gf0, r[0]);
  M(r[3], r[0], r[1]);
  return 0;
}
}  // namespace detail

// The 32-byte public key of a 32-byte seed (the private key).
inline void ed25519_pubkey(const uint8_t seed[32], uint8_t pk[32]) {
  uint8_t d[64]; detail::gf p[4]; sha512(seed, 32, d); d[0] &= 248; d[31] &= 127; d[31] |= 64;
  detail::scalarbase(p, d); detail::pack(pk, p);
}
inline void ed25519_sign(const uint8_t seed[32], const uint8_t pk[32], const uint8_t* m, size_t n, uint8_t sig[64]) {
  uint8_t d[64], h[64], r[64]; int64_t x[64]; detail::gf p[4];
  sha512(seed, 32, d); d[0] &= 248; d[31] &= 127; d[31] |= 64;
  std::vector<uint8_t> buf(32 + n); memcpy(buf.data(), d + 32, 32); if (n) memcpy(buf.data() + 32, m, n);
  sha512(buf.data(), buf.size(), r); detail::reduce(r);
  detail::scalarbase(p, r); detail::pack(sig, p);
  buf.assign(64 + n, 0); memcpy(buf.data(), sig, 32); memcpy(buf.data() + 32, pk, 32); if (n) memcpy(buf.data() + 64, m, n);
  sha512(buf.data(), buf.size(), h); detail::reduce(h);
  for (int i = 0; i < 64; i++) x[i] = 0;
  for (int i = 0; i < 32; i++) x[i] = (uint64_t)r[i];
  for (int i = 0; i < 32; i++) for (int j = 0; j < 32; j++) x[i + j] += (int64_t)h[i] * (int64_t)d[j];
  detail::modL(sig + 32, x);
}
inline bool ed25519_verify(const uint8_t pk[32], const uint8_t* m, size_t n, const uint8_t sig[64]) {
  uint8_t t[32], h[64]; detail::gf p[4], q[4];
  for (int i = 31; i >= 0; i--) { if (sig[32 + i] < (uint8_t)detail::kL[i]) break; if (sig[32 + i] > (uint8_t)detail::kL[i]) return false; if (i == 0) return false; }   // s must be < L (no malleable signatures)
  if (detail::unpackneg(q, pk)) return false;
  std::vector<uint8_t> buf(64 + n); memcpy(buf.data(), sig, 32); memcpy(buf.data() + 32, pk, 32); if (n) memcpy(buf.data() + 64, m, n);
  sha512(buf.data(), buf.size(), h); detail::reduce(h);
  detail::scalarmult(p, q, h); detail::scalarbase(q, sig + 32); detail::add(p, q); detail::pack(t, p);
  return memcmp(sig, t, 32) == 0;
}

struct KeyPair {
  uint8_t seed[32] = {0}, pk[32] = {0};
  static KeyPair generate() { KeyPair k; random_bytes(k.seed, 32); ed25519_pubkey(k.seed, k.pk); return k; }
  static KeyPair from_seed(const uint8_t s[32]) { KeyPair k; memcpy(k.seed, s, 32); ed25519_pubkey(k.seed, k.pk); return k; }
  std::string pk_hex() const { return hex(pk, 32); }
  std::string sign_hex(const std::string& msg) const { uint8_t sg[64]; ed25519_sign(seed, pk, (const uint8_t*)msg.data(), msg.size(), sg); return hex(sg, 64); }
};
inline bool verify_hex(const std::string& pk_hex, const std::string& msg, const std::string& sig_hex) {
  uint8_t pk[32], sg[64]; if (!unhex(pk_hex, pk, 32) || !unhex(sig_hex, sg, 64)) return false;
  return ed25519_verify(pk, (const uint8_t*)msg.data(), msg.size(), sg);
}

}  // namespace swarm::crypto
