#!/usr/bin/env python3
"""An independent implementation (pure Python, slow, written from the RFCs and the Noise specification) of what src/secure.hpp does, to check it against:
X25519 (RFC 7748), ChaCha20 / Poly1305 / the AEAD (RFC 8439), HMAC-SHA512 and HKDF, and the handshake Noise_XX_25519_ChaChaPoly_SHA512 with fixed keys.
    secure_ref.py gen SEED > checks.txt      random inputs and the outputs of every function, one per line; `build/test_secure --check checks.txt` must find the C++ code agrees
(Python 3.6+, standard library only; the Ed25519 signatures of the handshake come from tests/ed25519_ref.py.)"""
import hashlib
import hmac
import os
import random
import struct
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ed25519_ref as ed

P = 2**255 - 19


def x25519(k, u):
    k = bytearray(k); k[0] &= 248; k[31] = (k[31] & 127) | 64
    kk = int.from_bytes(bytes(k), "little"); uu = int.from_bytes(u, "little") & ((1 << 255) - 1)
    x1, x2, z2, x3, z3, swap = uu, 1, 0, uu, 1, 0
    for t in reversed(range(255)):
        kt = (kk >> t) & 1
        swap ^= kt
        if swap: x2, x3, z2, z3 = x3, x2, z3, z2
        swap = kt
        a = (x2 + z2) % P; aa = a * a % P; b = (x2 - z2) % P; bb = b * b % P; e = (aa - bb) % P
        c = (x3 + z3) % P; d = (x3 - z3) % P; da = d * a % P; cb = c * b % P
        x3 = pow(da + cb, 2, P); z3 = x1 * pow(da - cb, 2, P) % P
        x2 = aa * bb % P; z2 = e * (aa + 121665 * e) % P
    if swap: x2, x3, z2, z3 = x3, x2, z3, z2
    return (x2 * pow(z2, P - 2, P) % P).to_bytes(32, "little")


def rotl(v, n): return ((v << n) & 0xffffffff) | (v >> (32 - n))


def chacha_block(key, counter, nonce):
    s = [0x61707865, 0x3320646e, 0x79622d32, 0x6b206574] + list(struct.unpack("<8I", key)) + [counter] + list(struct.unpack("<3I", nonce))
    x = list(s)
    def qr(a, b, c, d):
        x[a] = (x[a] + x[b]) & 0xffffffff; x[d] = rotl(x[d] ^ x[a], 16); x[c] = (x[c] + x[d]) & 0xffffffff; x[b] = rotl(x[b] ^ x[c], 12)
        x[a] = (x[a] + x[b]) & 0xffffffff; x[d] = rotl(x[d] ^ x[a], 8); x[c] = (x[c] + x[d]) & 0xffffffff; x[b] = rotl(x[b] ^ x[c], 7)
    for _ in range(10):
        qr(0, 4, 8, 12); qr(1, 5, 9, 13); qr(2, 6, 10, 14); qr(3, 7, 11, 15); qr(0, 5, 10, 15); qr(1, 6, 11, 12); qr(2, 7, 8, 13); qr(3, 4, 9, 14)
    return struct.pack("<16I", *[(x[i] + s[i]) & 0xffffffff for i in range(16)])


def chacha_xor(key, counter, nonce, data):
    out = bytearray()
    for i in range(0, len(data), 64):
        blk = chacha_block(key, counter + i // 64, nonce)
        out += bytes(a ^ b for a, b in zip(data[i:i + 64], blk))
    return bytes(out)


def poly1305(key, msg):
    r = int.from_bytes(key[:16], "little") & 0x0ffffffc0ffffffc0ffffffc0fffffff; s = int.from_bytes(key[16:], "little"); acc = 0; p = (1 << 130) - 5
    for i in range(0, len(msg), 16):
        acc = (acc + int.from_bytes(msg[i:i + 16] + b"\x01", "little")) * r % p
    return ((acc + s) % (1 << 128)).to_bytes(16, "little")


def pad16(b): return b + b"\0" * (-len(b) % 16)


def aead_seal(key, nonce, ad, pt):
    otk = chacha_block(key, 0, nonce)[:32]; ct = chacha_xor(key, 1, nonce, pt)
    return ct + poly1305(otk, pad16(ad) + pad16(ct) + struct.pack("<QQ", len(ad), len(ct)))


def hmac512(k, m): return hmac.new(k, m, hashlib.sha512).digest()


def hkdf2(ck, ikm):
    tk = hmac512(ck, ikm); o1 = hmac512(tk, b"\x01"); o2 = hmac512(tk, o1 + b"\x02"); return o1, o2


class Sym:
    def __init__(self, name):
        self.h = name.ljust(64, b"\0") if len(name) <= 64 else hashlib.sha512(name).digest(); self.ck = self.h; self.k = None; self.n = 0; self.mix_hash(b"")
    def mix_hash(self, d): self.h = hashlib.sha512(self.h + d).digest()
    def mix_key(self, ikm): self.ck, t = hkdf2(self.ck, ikm); self.k = t[:32]; self.n = 0
    def enc(self, pt):
        if self.k is None: ct = pt
        else: ct = aead_seal(self.k, b"\0\0\0\0" + struct.pack("<Q", self.n), self.h, pt); self.n += 1
        self.mix_hash(ct); return ct


def cert(seed, xpub): return ed.sign(seed, b"swarmllm-id-v2" + xpub)   # the identity vouches for the X25519 static key (once per process, not per handshake)


def noise_xx_full(i_s, i_e, i_seed, r_s, r_e, r_seed):
    name = b"Noise_XX_25519_ChaChaPoly_SHA512"; base = (9).to_bytes(32, "little"); pub = lambda k: x25519(k, base)
    S = Sym(name)   # one symmetric state is enough: after every message both sides hold the same h, ck and key, so the transcript can be computed once
    ie, re_, is_, rs = pub(i_e), pub(r_e), pub(i_s), pub(r_s); i_pk, r_pk = ed.secret_to_public(i_seed), ed.secret_to_public(r_seed)
    S.mix_hash(ie); m1 = ie + S.enc(b"")                                                    # -> e
    S.mix_hash(re_); S.mix_key(x25519(r_e, ie))                                             # <- e, ee
    cs = S.enc(rs); S.mix_key(x25519(r_s, ie))                                              # s, es
    m2 = re_ + cs + S.enc(r_pk + cert(r_seed, rs))                                          # the payload: the identity key and its certificate of the static key
    ci = S.enc(is_); S.mix_key(x25519(i_s, re_))                                            # -> s, se
    m3 = ci + S.enc(i_pk + cert(i_seed, is_))
    k1, k2 = hkdf2(S.ck, b"")
    return m1, m2, m3, S.h, k1[:32], k2[:32]


def hx(b): return b.hex()


def gen(seed):
    rnd = random.Random(seed); rb = lambda n: bytes(rnd.getrandbits(8) for _ in range(n)); out = []
    for _ in range(6): k, u = rb(32), rb(32); out.append("x25519 %s %s %s" % (hx(k), hx(u), hx(x25519(k, u))))
    # the edges of the function: u that are zero, one, near p (not reduced), with the top bit set (ignored), of small order; scalars that are all zero / all one / with the bits the clamping sets or clears
    special = [0, 1, 2, 9, P - 1, P, P + 1, P + 9, (1 << 255) - 1, (1 << 255) + 9, (1 << 256) - 1]
    us = [v.to_bytes(32, "little") for v in special] + [bytes.fromhex("e0eb7a7c3b41b8ae1656e3faf19fc46ada098deb9c32b1fd866205165f49b800"), bytes.fromhex("5f9c95bca3508c24b1d0b1559c83ef5b04445cc4581c8e86d8224eddd09f1157")]
    scalars = [bytes(32), b"\xff" * 32, b"\x01" + bytes(31), bytes(31) + b"\x80", bytes(31) + b"\x40"]
    for u in us:
        for k in scalars[:2] + [rb(32)]: out.append("x25519 %s %s %s" % (hx(k), hx(u), hx(x25519(k, u))))
    for k in scalars[2:]:
        for u in [bytes([9]) + bytes(31), rb(32)]: out.append("x25519 %s %s %s" % (hx(k), hx(u), hx(x25519(k, u))))
    for _ in range(4): k, n, c = rb(32), rb(12), rnd.randrange(0, 1 << 20); out.append("chacha %s %d %s %s" % (hx(k), c, hx(n), hx(chacha_block(k, c, n))))
    for ln in [0, 1, 15, 16, 17, 31, 32, 33, 63, 64, 65, 100, 255, 1000]:
        k, m = rb(32), rb(ln); out.append("poly %s %s %s" % (hx(k), hx(m) or "-", hx(poly1305(k, m))))
    for ln, al in [(0, 0), (1, 0), (16, 5), (63, 12), (64, 0), (65, 33), (200, 16), (1000, 7), (4096, 64)]:
        k, n, ad, pt = rb(32), rb(12), rb(al), rb(ln); out.append("aead %s %s %s %s %s" % (hx(k), hx(n), hx(ad) or "-", hx(pt) or "-", hx(aead_seal(k, n, ad, pt))))
    for kl, ml in [(0, 0), (20, 8), (64, 100), (128, 3), (131, 200), (200, 1000)]:
        k, m = rb(kl), rb(ml); out.append("hmac %s %s %s" % (hx(k) or "-", hx(m) or "-", hx(hmac512(k, m))))
    for _ in range(3):
        ck, ikm = rb(64), rb(32); o1, o2 = hkdf2(ck, ikm); out.append("hkdf %s %s %s %s" % (hx(ck), hx(ikm), hx(o1), hx(o2)))
    for _ in range(3):
        a = [rb(32) for _ in range(6)]; m1, m2, m3, h, k1, k2 = noise_xx_full(*a)
        out.append("noise %s %s %s %s %s %s %s %s %s %s %s" % (hx(a[0]), hx(a[1]), hx(a[2]), hx(a[3]), hx(a[4]), hx(a[5]), hx(m1), hx(m2), hx(m3), hx(h), hx(k1 + k2)))
    return "\n".join(out) + "\n"


if __name__ == "__main__":
    if sys.argv[1] == "gen":
        sys.stdout.write(gen(int(sys.argv[2]) if len(sys.argv) > 2 else 1))
