#!/usr/bin/env python3
# Ed25519 as in RFC 8032 section 6 (pure Python, slow, for cross-checking src/crypto.hpp: the two must agree bit for bit).
#   ed25519_ref.py pub SEEDHEX | sign SEEDHEX MSGFILE | verify PUBHEX SIGHEX MSGFILE | sha512 FILE
import hashlib, sys
p = 2**255 - 19
def sha512(s): return hashlib.sha512(s).digest()
def modp_inv(x): return pow(x, p - 2, p)
d = -121665 * modp_inv(121666) % p
q = 2**252 + 27742317777372353535851937790883648493
modp_sqrt_m1 = pow(2, (p - 1) // 4, p)
def sha512_modq(s): return int.from_bytes(sha512(s), "little") % q
def point_add(P, Q):
    A, B = (P[1] - P[0]) * (Q[1] - Q[0]) % p, (P[1] + P[0]) * (Q[1] + Q[0]) % p
    C, D = 2 * P[3] * Q[3] * d % p, 2 * P[2] * Q[2] % p
    E, F, G, H = B - A, D - C, D + C, B + A
    return (E * F % p, G * H % p, F * G % p, E * H % p)
def point_mul(s, P):
    Q = (0, 1, 1, 0)
    while s > 0:
        if s & 1: Q = point_add(Q, P)
        P = point_add(P, P)
        s >>= 1
    return Q
def point_equal(P, Q):
    return (P[0] * Q[2] - Q[0] * P[2]) % p == 0 and (P[1] * Q[2] - Q[1] * P[2]) % p == 0
def recover_x(y, sign):
    if y >= p: return None
    x2 = (y * y - 1) * modp_inv(d * y * y + 1) % p
    if x2 == 0: return None if sign else 0
    x = pow(x2, (p + 3) // 8, p)
    if (x * x - x2) % p != 0: x = x * modp_sqrt_m1 % p
    if (x * x - x2) % p != 0: return None
    if (x & 1) != sign: x = p - x
    return x
g_y = 4 * modp_inv(5) % p
g_x = recover_x(g_y, 0)
G = (g_x, g_y, 1, g_x * g_y % p)
def point_compress(P):
    zinv = modp_inv(P[2]); x = P[0] * zinv % p; y = P[1] * zinv % p
    return int.to_bytes(y | ((x & 1) << 255), 32, "little")
def point_decompress(s):
    y = int.from_bytes(s, "little"); sign = y >> 255; y &= (1 << 255) - 1
    x = recover_x(y, sign)
    return None if x is None else (x, y, 1, x * y % p)
def secret_expand(secret):
    h = sha512(secret); a = int.from_bytes(h[:32], "little"); a &= (1 << 254) - 8; a |= (1 << 254)
    return a, h[32:]
def secret_to_public(secret): return point_compress(point_mul(secret_expand(secret)[0], G))
def sign(secret, msg):
    a, prefix = secret_expand(secret); A = point_compress(point_mul(a, G))
    r = sha512_modq(prefix + msg); Rs = point_compress(point_mul(r, G))
    h = sha512_modq(Rs + A + msg); s = (r + h * a) % q
    return Rs + int.to_bytes(s, 32, "little")
def verify(public, msg, signature):
    A = point_decompress(public)
    if not A: return False
    Rs = signature[:32]; R = point_decompress(Rs)
    if not R: return False
    s = int.from_bytes(signature[32:], "little")
    if s >= q: return False
    h = sha512_modq(Rs + public + msg)
    return point_equal(point_mul(s, G), point_add(R, point_mul(h, A)))
if __name__ == "__main__":
    c = sys.argv[1]
    if c == "pub": print(secret_to_public(bytes.fromhex(sys.argv[2])).hex())
    elif c == "sign": print(sign(bytes.fromhex(sys.argv[2]), open(sys.argv[3], "rb").read()).hex())
    elif c == "verify": print("1" if verify(bytes.fromhex(sys.argv[2]), open(sys.argv[4], "rb").read(), bytes.fromhex(sys.argv[3])) else "0")
    elif c == "sha512": print(sha512(open(sys.argv[2], "rb").read()).hex())
