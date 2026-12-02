#!/bin/bash
# The crypto that the swarm's privileges rest on (src/crypto.hpp: SHA-512, Ed25519), checked against references: the unit test (FIPS / RFC 8032 vectors), then, bit for
# bit, against Python's hashlib (SHA-512, at every padding boundary) and a pure-Python RFC 8032 implementation (tests/ed25519_ref.py) on random keys and messages:
# the same public keys, the same signatures, each side accepts what the other signed and rejects every tampered message, signature or key.
HERE=$(cd "$(dirname "$0")/.." && pwd); T=${T:-$HERE/build/swarmllm}; D=${D:-/tmp/swarm_crypto}; REF="python3 -I $HERE/tests/ed25519_ref.py"
fail=0; ok() { echo "  $1"; }; bad() { echo "  FAIL: $1"; fail=1; }
rm -rf "$D"; mkdir -p "$D"
"$HERE/build/test_crypto" | tail -2 | sed 's/^/  /'; [ ${PIPESTATUS[0]} = 0 ] && ok "unit test (FIPS 180-4 / RFC 8032 vectors, tampering, key mix-ups)" || bad "unit test"
n=0; for len in 0 1 3 55 56 57 111 112 113 127 128 129 239 240 255 256 257 1000 100000; do
  head -c $len /dev/urandom > $D/m.bin; [ "$($T crypto sha512 $D/m.bin)" = "$($REF sha512 $D/m.bin)" ] || { bad "SHA-512 differs for $len bytes"; n=1; }
done; [ $n = 0 ] && ok "SHA-512 equals hashlib for 19 message lengths around every padding boundary"
n=0; for i in $(seq 1 12); do
  seed=$(head -c 32 /dev/urandom | xxd -p -c 64); head -c $((RANDOM % 300)) /dev/urandom > $D/m.bin
  pa=$($T crypto pub $seed); pb=$($REF pub $seed); [ "$pa" = "$pb" ] || { bad "public keys differ for seed $seed"; n=1; continue; }
  sa=$($T crypto sign $seed $D/m.bin); sb=$($REF sign $seed $D/m.bin); [ "$sa" = "$sb" ] || { bad "signatures differ for seed $seed"; n=1; continue; }
  [ "$($T crypto verify $pa $sb $D/m.bin)" = 1 ] && [ "$($REF verify $pa $sa $D/m.bin)" = 1 ] || { bad "a signature was not accepted by the other side"; n=1; }
  bad_sig=$(echo $sa | sed 's/^\(.\{10\}\)./\1X/'); bad_sig=${bad_sig/X/0}; [ "$bad_sig" = "$sa" ] && bad_sig=${sa/#??????????/ffffffffff}
  [ "$($T crypto verify $pa $bad_sig $D/m.bin)" = 0 ] && [ "$($REF verify $pa $bad_sig $D/m.bin)" = 0 ] || { bad "a tampered signature was accepted"; n=1; }
  printf 'x' >> $D/m.bin; [ "$($T crypto verify $pa $sa $D/m.bin)" = 0 ] && [ "$($REF verify $pa $sa $D/m.bin)" = 0 ] || { bad "a tampered message was accepted"; n=1; }
  other=$($REF pub $(head -c 32 /dev/urandom | xxd -p -c 64)); [ "$($T crypto verify $other $sa $D/m.bin)" = 0 ] || { bad "another key's check accepted it"; n=1; }
done; [ $n = 0 ] && ok "12 random keys and messages: identical public keys and signatures in C++ and Python, accepted by both, every tampering rejected"
[ $fail = 0 ] && echo "PASS: the crypto agrees with its references" || { echo "FAIL"; exit 1; }
