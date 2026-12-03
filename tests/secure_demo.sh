#!/bin/bash
# The secure channel (src/secure.hpp) against an independent implementation (tests/secure_ref.py, pure Python, written from RFC 7748, RFC 8439 and the Noise specification): for several random seeds
# the two compute X25519, ChaCha20, Poly1305, the AEAD, HMAC-SHA512, HKDF and three whole Noise XX handshakes (with fixed keys: every message, the handshake hash, the transport keys) - they must agree
# on every byte. test_secure itself holds the published RFC vectors, the handshake in memory, tampering, replay and impersonation. No swarm.
HERE=$(cd "$(dirname "$0")/.." && pwd); D=${D:-/tmp/swarm_secure}; fail=0
ok() { echo "  $1"; }; bad() { echo "  FAIL: $1"; fail=1; }
rm -rf "$D"; mkdir -p "$D"; cd "$D"
TS=${TS:-$HERE/build/test_secure}; [ -x "$TS" ] || { clang++ -std=c++20 -O2 -fno-fast-math -ffp-contract=off -I"$HERE/src" "$HERE/tests/test_secure.cpp" -o test_secure && TS=./test_secure; }
OUT=$($TS 2>&1); echo "$OUT" | grep -q "all secure tests passed" && ok "$(echo "$OUT" | head -1)" || bad "test_secure: $OUT"
for seed in 1 2 3 4 5 6; do python3 "$HERE/tests/secure_ref.py" gen $seed > checks_$seed.txt; OUT=$($TS --check checks_$seed.txt 2>&1); echo "$OUT" | grep -q " 0 failed" && ok "seed $seed: $(echo "$OUT" | cut -c1-100)" || bad "seed $seed: $OUT"; done
[ $fail = 0 ] && echo "PASS: the secure channel agrees with an independent implementation" || { echo "FAIL"; exit 1; }
