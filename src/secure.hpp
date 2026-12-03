// The secure channel (docs/DESIGN.md, "Over the internet"): everything two nodes say to each other is encrypted and authenticated by their keys, so that a relay, a router or an eavesdropper on the
// way sees only ciphertext and nobody can pretend to be a node. Written from the RFCs and the Noise specification with nothing but the standard library and crypto.hpp (SHA-512, Ed25519), like the rest of
// the project, and checked against an independent implementation in Python (tests/secure_ref.py) and the published test vectors (tests/test_secure.cpp).
//   X25519            RFC 7748   the Diffie-Hellman function on Curve25519
//   ChaCha20-Poly1305 RFC 8439   authenticated encryption (a record: ciphertext + a 16-byte tag)
//   HMAC-SHA512, HKDF            RFC 2104 / RFC 5869 over SHA-512
//   Noise_XX_25519_ChaChaPoly_SHA512   the handshake (noiseprotocol.org, revision 34): both sides prove who they are, no side has to know the other's key beforehand
// This file holds the primitives and the handshake; the node's connections use them through net.hpp.
#pragma once
#include <cstdint>
#include <cstring>
#include <mutex>
#include <string>
#include <unordered_set>
#include <vector>
#include "crypto.hpp"

namespace swarm {
namespace secure {

using crypto::detail::gf;
inline uint32_t load32(const uint8_t* p) { return (uint32_t)p[0] | (uint32_t)p[1] << 8 | (uint32_t)p[2] << 16 | (uint32_t)p[3] << 24; }
inline uint64_t load64(const uint8_t* p) { return (uint64_t)load32(p) | (uint64_t)load32(p + 4) << 32; }
inline void store32(uint8_t* p, uint32_t v) { p[0] = (uint8_t)v; p[1] = (uint8_t)(v >> 8); p[2] = (uint8_t)(v >> 16); p[3] = (uint8_t)(v >> 24); }
inline void store64(uint8_t* p, uint64_t v) { store32(p, (uint32_t)v); store32(p + 4, (uint32_t)(v >> 32)); }

// ---- X25519 (RFC 7748, the Montgomery ladder on the field arithmetic of crypto.hpp) ----
inline void x25519_ref(uint8_t out[32], const uint8_t scalar[32], const uint8_t point[32]) {   // the compact one (16 limbs of 16 bits, from crypto.hpp's field): slow, kept to check the fast one against
  using namespace crypto::detail;
  uint8_t z[32]; memcpy(z, scalar, 32); z[31] = (uint8_t)((z[31] & 127) | 64); z[0] &= 248;   // clamp
  static const gf k121665 = {0xDB41, 1};
  gf x, a, b, c, d, e, f; unpack25519(x, point);
  for (int i = 0; i < 16; i++) { b[i] = x[i]; d[i] = a[i] = c[i] = 0; }
  a[0] = d[0] = 1;
  for (int i = 254; i >= 0; --i) {
    const int r = (z[i >> 3] >> (i & 7)) & 1;
    sel25519(a, b, r); sel25519(c, d, r);
    A(e, a, c); Z(a, a, c); A(c, b, d); Z(b, b, d);
    S(d, e); S(f, a); M(a, c, a); M(c, b, e);
    A(e, a, c); Z(a, a, c); S(b, a); Z(c, d, f);
    M(a, c, k121665); A(a, a, d); M(c, c, a); M(a, d, f);
    M(d, b, x); S(b, e); sel25519(a, b, r); sel25519(c, d, r);
  }
  gf zi; inv25519(zi, c); M(a, a, zi); pack25519(out, a);
}
// The fast one: field elements of 5 limbs of 51 bits, products in 128 bits (the layout of curve25519-donna-c64): about 20 times faster, the same function (tests/test_secure.cpp compares them on random and special inputs).
namespace fe51 {
typedef unsigned __int128 u128;
struct fe { uint64_t v[5]; };
constexpr uint64_t M51 = (1ULL << 51) - 1;
inline void from_bytes(fe& h, const uint8_t s[32]) {   // 255 bits (the top bit of the 256 is ignored, RFC 7748)
  h.v[0] = load64(s) & M51; h.v[1] = (load64(s + 6) >> 3) & M51; h.v[2] = (load64(s + 12) >> 6) & M51; h.v[3] = (load64(s + 19) >> 1) & M51; h.v[4] = (load64(s + 24) >> 12) & M51;
}
inline void carry(fe& h) { uint64_t c; c = h.v[0] >> 51; h.v[0] &= M51; h.v[1] += c; c = h.v[1] >> 51; h.v[1] &= M51; h.v[2] += c; c = h.v[2] >> 51; h.v[2] &= M51; h.v[3] += c; c = h.v[3] >> 51; h.v[3] &= M51; h.v[4] += c; c = h.v[4] >> 51; h.v[4] &= M51; h.v[0] += c * 19; }
inline void to_bytes(uint8_t s[32], fe h) {   // the canonical value, in [0, p)
  carry(h); carry(h);
  uint64_t q = (h.v[0] + 19) >> 51; q = (h.v[1] + q) >> 51; q = (h.v[2] + q) >> 51; q = (h.v[3] + q) >> 51; q = (h.v[4] + q) >> 51;   // q = 1 if h >= p
  h.v[0] += 19 * q; uint64_t c = h.v[0] >> 51; h.v[0] &= M51; h.v[1] += c; c = h.v[1] >> 51; h.v[1] &= M51; h.v[2] += c; c = h.v[2] >> 51; h.v[2] &= M51; h.v[3] += c; c = h.v[3] >> 51; h.v[3] &= M51; h.v[4] += c; h.v[4] &= M51;
  store64(s, h.v[0] | (h.v[1] << 51)); store64(s + 8, (h.v[1] >> 13) | (h.v[2] << 38)); store64(s + 16, (h.v[2] >> 26) | (h.v[3] << 25)); store64(s + 24, (h.v[3] >> 39) | (h.v[4] << 12));
}
inline void add(fe& r, const fe& a, const fe& b) { for (int i = 0; i < 5; i++) r.v[i] = a.v[i] + b.v[i]; }
inline void sub(fe& r, const fe& a, const fe& b) { r.v[0] = a.v[0] + 0x1FFFFFFFFFFFB4ULL - b.v[0]; for (int i = 1; i < 5; i++) r.v[i] = a.v[i] + 0x1FFFFFFFFFFFFCULL - b.v[i]; }   // + 4p: no limb goes negative
inline void mul(fe& r, const fe& a, const fe& b) {
  const uint64_t a0 = a.v[0], a1 = a.v[1], a2 = a.v[2], a3 = a.v[3], a4 = a.v[4], b0 = b.v[0], b1 = b.v[1], b2 = b.v[2], b3 = b.v[3], b4 = b.v[4], b1_19 = 19 * b1, b2_19 = 19 * b2, b3_19 = 19 * b3, b4_19 = 19 * b4;
  u128 t0 = (u128)a0 * b0 + (u128)a1 * b4_19 + (u128)a2 * b3_19 + (u128)a3 * b2_19 + (u128)a4 * b1_19;
  u128 t1 = (u128)a0 * b1 + (u128)a1 * b0 + (u128)a2 * b4_19 + (u128)a3 * b3_19 + (u128)a4 * b2_19;
  u128 t2 = (u128)a0 * b2 + (u128)a1 * b1 + (u128)a2 * b0 + (u128)a3 * b4_19 + (u128)a4 * b3_19;
  u128 t3 = (u128)a0 * b3 + (u128)a1 * b2 + (u128)a2 * b1 + (u128)a3 * b0 + (u128)a4 * b4_19;
  u128 t4 = (u128)a0 * b4 + (u128)a1 * b3 + (u128)a2 * b2 + (u128)a3 * b1 + (u128)a4 * b0;
  uint64_t c = (uint64_t)(t0 >> 51); uint64_t r0 = (uint64_t)t0 & M51; t1 += c; c = (uint64_t)(t1 >> 51); const uint64_t r1 = (uint64_t)t1 & M51; t2 += c; c = (uint64_t)(t2 >> 51); const uint64_t r2 = (uint64_t)t2 & M51;
  t3 += c; c = (uint64_t)(t3 >> 51); const uint64_t r3 = (uint64_t)t3 & M51; t4 += c; c = (uint64_t)(t4 >> 51); const uint64_t r4 = (uint64_t)t4 & M51;
  r0 += c * 19; c = r0 >> 51; r0 &= M51; r.v[0] = r0; r.v[1] = r1 + c; r.v[2] = r2; r.v[3] = r3; r.v[4] = r4;
}
inline void sq(fe& r, const fe& a) { mul(r, a, a); }
inline void mul_small(fe& r, const fe& a, uint64_t k) { uint64_t c = 0; for (int i = 0; i < 5; i++) { const u128 t = (u128)a.v[i] * k + c; r.v[i] = (uint64_t)t & M51; c = (uint64_t)(t >> 51); } r.v[0] += c * 19; c = r.v[0] >> 51; r.v[0] &= M51; r.v[1] += c; }
inline void cswap(uint64_t swap, fe& a, fe& b) { const uint64_t m = 0 - swap; for (int i = 0; i < 5; i++) { const uint64_t t = m & (a.v[i] ^ b.v[i]); a.v[i] ^= t; b.v[i] ^= t; } }
inline void invert(fe& out, const fe& z) {   // z^(p-2), the addition chain of ref10
  fe t0, t1, t2, t3; sq(t0, z); sq(t1, t0); sq(t1, t1); mul(t1, z, t1); mul(t0, t0, t1); sq(t2, t0); mul(t1, t1, t2);
  sq(t2, t1); for (int i = 1; i < 5; i++) sq(t2, t2); mul(t1, t2, t1);
  sq(t2, t1); for (int i = 1; i < 10; i++) sq(t2, t2); mul(t2, t2, t1);
  sq(t3, t2); for (int i = 1; i < 20; i++) sq(t3, t3); mul(t2, t3, t2);
  sq(t2, t2); for (int i = 1; i < 10; i++) sq(t2, t2); mul(t1, t2, t1);
  sq(t2, t1); for (int i = 1; i < 50; i++) sq(t2, t2); mul(t2, t2, t1);
  sq(t3, t2); for (int i = 1; i < 100; i++) sq(t3, t3); mul(t2, t3, t2);
  sq(t2, t2); for (int i = 1; i < 50; i++) sq(t2, t2); mul(t1, t2, t1);
  sq(t1, t1); for (int i = 1; i < 5; i++) sq(t1, t1); mul(out, t1, t0);
}
}  // namespace fe51
inline void x25519(uint8_t out[32], const uint8_t scalar[32], const uint8_t point[32]) {   // RFC 7748, section 5
  using namespace fe51;
  uint8_t k[32]; memcpy(k, scalar, 32); k[0] &= 248; k[31] &= 127; k[31] |= 64;
  fe x1, x2 = {{1, 0, 0, 0, 0}}, z2 = {{0, 0, 0, 0, 0}}, x3, z3 = {{1, 0, 0, 0, 0}}, A, AA, B, BB, E, C, D, DA, CB, t; from_bytes(x1, point); x3 = x1; uint64_t swap = 0;
  for (int i = 254; i >= 0; i--) {
    const uint64_t kt = (k[i >> 3] >> (i & 7)) & 1; swap ^= kt; cswap(swap, x2, x3); cswap(swap, z2, z3); swap = kt;
    add(A, x2, z2); sq(AA, A); sub(B, x2, z2); sq(BB, B); sub(E, AA, BB);
    add(C, x3, z3); sub(D, x3, z3); mul(DA, D, A); mul(CB, C, B);
    add(t, DA, CB); sq(x3, t); sub(t, DA, CB); sq(t, t); mul(z3, x1, t);
    mul(x2, AA, BB); mul_small(t, E, 121665); add(t, AA, t); mul(z2, E, t);
  }
  cswap(swap, x2, x3); cswap(swap, z2, z3); invert(t, z2); mul(x2, x2, t); to_bytes(out, x2);
}
inline void x25519_base(uint8_t out[32], const uint8_t scalar[32]) { uint8_t nine[32] = {9}; x25519(out, scalar, nine); }

// ---- ChaCha20 (RFC 8439, section 2) ----
inline void chacha20_block(const uint8_t key[32], uint32_t counter, const uint8_t nonce[12], uint8_t out[64]) {
  uint32_t s[16] = {0x61707865, 0x3320646e, 0x79622d32, 0x6b206574}, x[16];
  for (int i = 0; i < 8; i++) s[4 + i] = load32(key + 4 * i);
  s[12] = counter; for (int i = 0; i < 3; i++) s[13 + i] = load32(nonce + 4 * i);
  memcpy(x, s, sizeof x);
  auto rotl = [](uint32_t v, int n) { return (v << n) | (v >> (32 - n)); };
  auto qr = [&](int a, int b, int c, int d) { x[a] += x[b]; x[d] = rotl(x[d] ^ x[a], 16); x[c] += x[d]; x[b] = rotl(x[b] ^ x[c], 12); x[a] += x[b]; x[d] = rotl(x[d] ^ x[a], 8); x[c] += x[d]; x[b] = rotl(x[b] ^ x[c], 7); };
  for (int i = 0; i < 10; i++) { qr(0, 4, 8, 12); qr(1, 5, 9, 13); qr(2, 6, 10, 14); qr(3, 7, 11, 15); qr(0, 5, 10, 15); qr(1, 6, 11, 12); qr(2, 7, 8, 13); qr(3, 4, 9, 14); }
  for (int i = 0; i < 16; i++) store32(out + 4 * i, x[i] + s[i]);
}
inline void chacha20_xor(const uint8_t key[32], uint32_t counter, const uint8_t nonce[12], const uint8_t* in, size_t n, uint8_t* out) {
  uint8_t blk[64];
  for (size_t o = 0; o < n; o += 64, counter++) { chacha20_block(key, counter, nonce, blk); const size_t m = n - o < 64 ? n - o : 64; for (size_t i = 0; i < m; i++) out[o + i] = in[o + i] ^ blk[i]; }
}

// ---- Poly1305 (RFC 8439, section 2.5; 64-bit limbs of 44, 44 and 42 bits) ----
inline void poly1305(const uint8_t key[32], const uint8_t* m, size_t n, uint8_t tag[16]) {
  typedef unsigned __int128 u128;
  const uint64_t M44 = 0xfffffffffffULL, M42 = 0x3ffffffffffULL;
  const uint64_t t0 = load64(key), t1 = load64(key + 8);
  const uint64_t r0 = t0 & 0xffc0fffffffULL, r1 = ((t0 >> 44) | (t1 << 20)) & 0xfffffc0ffffULL, r2 = (t1 >> 24) & 0x00ffffffc0fULL;
  const uint64_t s1 = r1 * 20, s2 = r2 * 20; uint64_t h0 = 0, h1 = 0, h2 = 0;
  for (size_t o = 0; o < n; o += 16) {
    uint8_t blk[16] = {0}; const size_t len = n - o < 16 ? n - o : 16; memcpy(blk, m + o, len); uint64_t hibit = 1ULL << 40;
    if (len < 16) { blk[len] = 1; hibit = 0; }                                    // a short last block is padded with a 1 bit (and no extra bit above)
    const uint64_t a = load64(blk), b = load64(blk + 8);
    h0 += a & M44; h1 += ((a >> 44) | (b << 20)) & M44; h2 += ((b >> 24) & M42) | hibit;
    const u128 d0 = (u128)h0 * r0 + (u128)h1 * s2 + (u128)h2 * s1, d1 = (u128)h0 * r1 + (u128)h1 * r0 + (u128)h2 * s2, d2 = (u128)h0 * r2 + (u128)h1 * r1 + (u128)h2 * r0;
    u128 d = d0; uint64_t c = (uint64_t)(d >> 44); h0 = (uint64_t)d & M44;
    d = d1 + c; c = (uint64_t)(d >> 44); h1 = (uint64_t)d & M44;
    d = d2 + c; c = (uint64_t)(d >> 42); h2 = (uint64_t)d & M42;
    h0 += c * 5; c = h0 >> 44; h0 &= M44; h1 += c;
  }
  uint64_t c = h1 >> 44; h1 &= M44; h2 += c; c = h2 >> 42; h2 &= M42; h0 += c * 5; c = h0 >> 44; h0 &= M44; h1 += c; c = h1 >> 44; h1 &= M44; h2 += c; c = h2 >> 42; h2 &= M42; h0 += c * 5; c = h0 >> 44; h0 &= M44; h1 += c;
  uint64_t g0 = h0 + 5; c = g0 >> 44; g0 &= M44; uint64_t g1 = h1 + c; c = g1 >> 44; g1 &= M44; const uint64_t g2 = h2 + c - (1ULL << 42);   // h - (2^130 - 5): if it does not borrow, h >= p and g is the result
  uint64_t mask = (g2 >> 63) - 1; g0 &= mask; g1 &= mask; uint64_t g2m = g2 & mask; mask = ~mask;
  h0 = (h0 & mask) | g0; h1 = (h1 & mask) | g1; h2 = (h2 & mask) | g2m;
  const uint64_t lo = h0 | (h1 << 44), hi = (h1 >> 20) | (h2 << 24);
  u128 f = (u128)lo + load64(key + 16); const uint64_t o0 = (uint64_t)f; f = (u128)hi + load64(key + 24) + (uint64_t)(f >> 64); const uint64_t o1 = (uint64_t)f;
  store64(tag, o0); store64(tag + 8, o1);
}

// ---- ChaCha20-Poly1305 as an AEAD (RFC 8439, section 2.8): out = ciphertext (n bytes) + a 16-byte tag ----
inline void aead_seal(const uint8_t key[32], const uint8_t nonce[12], const uint8_t* ad, size_t adn, const uint8_t* pt, size_t n, uint8_t* out) {
  uint8_t otk[64]; chacha20_block(key, 0, nonce, otk);
  chacha20_xor(key, 1, nonce, pt, n, out);
  std::vector<uint8_t> mac; auto pad = [&](const uint8_t* p, size_t len) { mac.insert(mac.end(), p, p + len); while (mac.size() % 16) mac.push_back(0); };
  pad(ad, adn); pad(out, n); uint8_t lens[16]; store64(lens, adn); store64(lens + 8, n); mac.insert(mac.end(), lens, lens + 16);
  poly1305(otk, mac.data(), mac.size(), out + n);
}
// ct = ciphertext + tag (n + 16 bytes); false (and nothing written) if the tag is wrong
inline bool aead_open(const uint8_t key[32], const uint8_t nonce[12], const uint8_t* ad, size_t adn, const uint8_t* ct, size_t n, uint8_t* out) {
  if (n < 16) return false; const size_t m = n - 16;
  uint8_t otk[64], tag[16]; chacha20_block(key, 0, nonce, otk);
  std::vector<uint8_t> mac; auto pad = [&](const uint8_t* p, size_t len) { mac.insert(mac.end(), p, p + len); while (mac.size() % 16) mac.push_back(0); };
  pad(ad, adn); pad(ct, m); uint8_t lens[16]; store64(lens, adn); store64(lens + 8, m); mac.insert(mac.end(), lens, lens + 16);
  poly1305(otk, mac.data(), mac.size(), tag);
  uint8_t diff = 0; for (int i = 0; i < 16; i++) diff |= (uint8_t)(tag[i] ^ ct[m + i]);     // (constant time)
  if (diff) return false;
  chacha20_xor(key, 1, nonce, ct, m, out); return true;
}

// ---- HMAC-SHA512 and HKDF (the Noise form: one to three outputs of 64 bytes) ----
inline void hmac_sha512(const uint8_t* key, size_t kn, const uint8_t* m, size_t n, uint8_t out[64]) {
  uint8_t k[128] = {0}; if (kn > 128) crypto::sha512(key, kn, k); else memcpy(k, key, kn);
  std::vector<uint8_t> in(128 + n), outer(128 + 64); for (int i = 0; i < 128; i++) { in[i] = k[i] ^ 0x36; outer[i] = k[i] ^ 0x5c; }
  if (n) memcpy(in.data() + 128, m, n); crypto::sha512(in.data(), in.size(), outer.data() + 128); crypto::sha512(outer.data(), outer.size(), out);
}
inline void hkdf2(const uint8_t ck[64], const uint8_t* ikm, size_t n, uint8_t o1[64], uint8_t o2[64]) {
  uint8_t tk[64]; hmac_sha512(ck, 64, ikm, n, tk);
  uint8_t b = 1; hmac_sha512(tk, 64, &b, 1, o1);
  uint8_t in[65]; memcpy(in, o1, 64); in[64] = 2; hmac_sha512(tk, 64, in, 65, o2);
}

// ---- Noise_XX_25519_ChaChaPoly_SHA512 (the handshake; names as in the specification) ----
//   -> e
//   <- e, ee, s, es   + a payload that proves the responder's identity
//   -> s, se          + a payload that proves the initiator's identity
// `s` is a node's X25519 static key; the payloads carry the node's Ed25519 identity (its public key and a signature over the handshake hash h): the identity vouches for the static key, and the
// signature covers both ephemeral keys, so it cannot be replayed in another handshake. After the handshake the two sides hold two keys, one for each direction.
// What a node proves about itself: its X25519 static key (xs, xpub) is vouched for by its Ed25519 identity (seed, pk) with a CERTIFICATE - a signature over the static public key, made ONCE when the identity is
// made. Whoever holds the static private key can do the Diffie-Hellman of the handshake, so the handshake proves that the other end is the owner of the certified static key; a peer's certificate is verified
// once and remembered, so the signatures (a millisecond or two each) are off the path of a new connection.
struct StaticIdentity {
  uint8_t xs[32], xpub[32], seed[32], pk[32], cert[64];
  StaticIdentity() { memset(xs, 0, 32); memset(xpub, 0, 32); memset(seed, 0, 32); memset(pk, 0, 32); memset(cert, 0, 64); }
  StaticIdentity(const uint8_t xs_[32], const uint8_t seed_[32], const uint8_t pk_[32]) { memcpy(xs, xs_, 32); memcpy(seed, seed_, 32); memcpy(pk, pk_, 32); x25519_base(xpub, xs); const std::string m = cert_message(xpub); crypto::ed25519_sign(seed, pk, (const uint8_t*)m.data(), m.size(), cert); }
  static std::string cert_message(const uint8_t xpub[32]) { return std::string("swarmllm-id-v2") + std::string((const char*)xpub, 32); }
};
inline bool cert_ok(const uint8_t pk[32], const uint8_t xpub[32], const uint8_t cert[64]) {
  static std::mutex mu; static std::unordered_set<std::string> verified;
  std::string key((const char*)pk, 32); key.append((const char*)xpub, 32); key.append((const char*)cert, 64);
  { std::lock_guard<std::mutex> lk(mu); if (verified.count(key)) return true; }
  const std::string m = StaticIdentity::cert_message(xpub); if (!crypto::ed25519_verify(pk, (const uint8_t*)m.data(), m.size(), cert)) return false;
  std::lock_guard<std::mutex> lk(mu); if (verified.size() > 4096) verified.clear(); verified.insert(key); return true;
}

struct Symmetric {
  uint8_t ck[64], h[64], k[32]; bool has_k = false; uint64_t n = 0;
  void init(const std::string& name) {
    memset(h, 0, 64); if (name.size() <= 64) memcpy(h, name.data(), name.size()); else crypto::sha512((const uint8_t*)name.data(), name.size(), h);
    memcpy(ck, h, 64); has_k = false; n = 0; mix_hash(nullptr, 0);   // (the empty prologue)
  }
  void mix_hash(const uint8_t* d, size_t len) { std::vector<uint8_t> in(64 + len); memcpy(in.data(), h, 64); if (len) memcpy(in.data() + 64, d, len); crypto::sha512(in.data(), in.size(), h); }
  void mix_key(const uint8_t* ikm, size_t len) { uint8_t o1[64], o2[64]; hkdf2(ck, ikm, len, o1, o2); memcpy(ck, o1, 64); memcpy(k, o2, 32); has_k = true; n = 0; }
  static void nonce(uint64_t counter, uint8_t out[12]) { memset(out, 0, 4); store64(out + 4, counter); }
  std::vector<uint8_t> encrypt_and_hash(const uint8_t* pt, size_t len) {
    std::vector<uint8_t> ct;
    if (!has_k) ct.assign(pt, pt + len); else { ct.resize(len + 16); uint8_t nc[12]; nonce(n++, nc); aead_seal(k, nc, h, 64, pt, len, ct.data()); }
    mix_hash(ct.data(), ct.size()); return ct;
  }
  bool decrypt_and_hash(const uint8_t* ct, size_t len, std::vector<uint8_t>& pt) {
    if (!has_k) pt.assign(ct, ct + len);
    else { if (len < 16) return false; pt.resize(len - 16); uint8_t nc[12]; nonce(n, nc); if (!aead_open(k, nc, h, 64, ct, len, pt.data())) return false; n++; }
    mix_hash(ct, len); return true;
  }
};

// The two directions of a finished handshake: records of  [2 bytes: length of what follows][ciphertext + 16-byte tag], the length authenticated too. A record holds up to 65,000 bytes.
struct Transport {
  uint8_t send_key[32], recv_key[32]; uint64_t send_n = 0, recv_n = 0; uint8_t hash[64];   // hash: the handshake hash, the same on both sides (a name for this session)
  static constexpr size_t kMaxPlain = 65000;
  std::string seal(const uint8_t* p, size_t n) {   // n <= kMaxPlain
    std::string rec(2 + n + 16, '\0'); const uint16_t L = (uint16_t)(n + 16); rec[0] = (char)(L >> 8); rec[1] = (char)(L & 255);
    uint8_t nc[12]; Symmetric::nonce(send_n++, nc); aead_seal(send_key, nc, (const uint8_t*)rec.data(), 2, p, n, (uint8_t*)&rec[2]); return rec;
  }
  bool open(const uint8_t* len2, const uint8_t* body, size_t n, std::string& out) {   // body = ciphertext + tag (n bytes), len2 = its two length bytes
    if (n < 16) return false; out.resize(n - 16); uint8_t nc[12]; Symmetric::nonce(recv_n, nc);
    if (!aead_open(recv_key, nc, len2, 2, body, n, (uint8_t*)&out[0])) return false; recv_n++; return true;
  }
};

class Handshake {
 public:
  // me: this node's static identity. fixed_e: a fixed ephemeral key (tests only).
  Handshake(bool initiator, const StaticIdentity& me, const uint8_t* fixed_e = nullptr) : init_(initiator), me_(me) {
    if (fixed_e) memcpy(e_, fixed_e, 32); else crypto::random_bytes(e_, 32);
    x25519_base(epub_, e_); sym_.init("Noise_XX_25519_ChaChaPoly_SHA512");
  }
  // initiator: -> e
  std::string write1() { sym_.mix_hash(epub_, 32); std::string m((const char*)epub_, 32); auto p = sym_.encrypt_and_hash(nullptr, 0); m.append((const char*)p.data(), p.size()); return m; }
  // responder: reads -> e
  bool read1(const std::string& m) { if (m.size() != 32) return false; memcpy(re_, m.data(), 32); sym_.mix_hash(re_, 32); std::vector<uint8_t> p; return sym_.decrypt_and_hash((const uint8_t*)m.data() + 32, 0, p); }
  // responder: <- e, ee, s, es + identity
  std::string write2() {
    sym_.mix_hash(epub_, 32); std::string m((const char*)epub_, 32);
    dh_mix(e_, re_);                                                                  // ee
    auto cs = sym_.encrypt_and_hash(me_.xpub, 32); m.append((const char*)cs.data(), cs.size());
    dh_mix(me_.xs, re_);                                                              // es
    const std::string pl = identity_payload(); auto cp = sym_.encrypt_and_hash((const uint8_t*)pl.data(), pl.size()); m.append((const char*)cp.data(), cp.size()); return m;
  }
  // initiator: reads <- e, ee, s, es + identity (the responder's identity is then in peer_pk())
  bool read2(const std::string& m) {
    if (m.size() != 32 + 48 + 96 + 16) return false; memcpy(re_, m.data(), 32); sym_.mix_hash(re_, 32);
    dh_mix(e_, re_);                                                                  // ee
    std::vector<uint8_t> rs; if (!sym_.decrypt_and_hash((const uint8_t*)m.data() + 32, 48, rs)) return false; memcpy(rs_, rs.data(), 32);
    dh_mix(e_, rs_);                                                                  // es (the initiator's ephemeral with the responder's static)
    return read_identity((const uint8_t*)m.data() + 80, 112);
  }
  // initiator: -> s, se + identity
  std::string write3() {
    std::string m; auto cs = sym_.encrypt_and_hash(me_.xpub, 32); m.append((const char*)cs.data(), cs.size());
    dh_mix(me_.xs, re_);                                                              // se
    const std::string pl = identity_payload(); auto cp = sym_.encrypt_and_hash((const uint8_t*)pl.data(), pl.size()); m.append((const char*)cp.data(), cp.size()); return m;
  }
  // responder: reads -> s, se + identity
  bool read3(const std::string& m) {
    if (m.size() != 48 + 96 + 16) return false;
    std::vector<uint8_t> rs; if (!sym_.decrypt_and_hash((const uint8_t*)m.data(), 48, rs)) return false; memcpy(rs_, rs.data(), 32);
    dh_mix(e_, rs_);                                                                  // se (the responder's ephemeral with the initiator's static)
    return read_identity((const uint8_t*)m.data() + 48, 112);
  }
  const uint8_t* peer_pk() const { return peer_pk_; }          // the peer's Ed25519 identity, once the read that carries it succeeded
  Transport finish() {
    uint8_t k1[64], k2[64]; hkdf2(sym_.ck, nullptr, 0, k1, k2); Transport t; memcpy(t.hash, sym_.h, 64);
    memcpy(init_ ? t.send_key : t.recv_key, k1, 32); memcpy(init_ ? t.recv_key : t.send_key, k2, 32); return t;
  }
 private:
  bool init_; const StaticIdentity& me_; uint8_t e_[32], epub_[32], re_[32], rs_[32], peer_pk_[32]; Symmetric sym_;
  void dh_mix(const uint8_t priv[32], const uint8_t pub[32]) { uint8_t o[32]; x25519(o, priv, pub); sym_.mix_key(o, 32); }
  std::string identity_payload() const { std::string pl((const char*)me_.pk, 32); pl.append((const char*)me_.cert, 64); return pl; }   // the identity key and the certificate of the static key
  bool read_identity(const uint8_t* ct, size_t len) {   // the payload as it came (96 bytes + 16 of tag): the peer's identity and its certificate for the static key it has just used
    std::vector<uint8_t> pl; if (!sym_.decrypt_and_hash(ct, len, pl) || pl.size() != 96) return false;
    if (!cert_ok(pl.data(), rs_, pl.data() + 32)) return false;
    memcpy(peer_pk_, pl.data(), 32); return true;
  }
};

}  // namespace secure
}  // namespace swarm
