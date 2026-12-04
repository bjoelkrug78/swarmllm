#!/bin/bash
# Growing a model must not change what it computes, and a grown training run must continue where the old one was: train 8 steps, grow the model AND its
# checkpoint (2 new blocks in the middle, a wider MLP), then (a) the grown model samples exactly the same text, (b) the grown run resumes at step 9 and
# its loss there is bit-for-bit the loss the old model has at step 9 (same data, same weights), (c) it keeps training smoothly, (d) the source is untouched.
HERE=$(cd "$(dirname "$0")/.." && pwd); T=${T:-$HERE/build/synczero}; D=${D:-/tmp/swarm_growth}
DIMS="--d 64 --heads 4 --layers 3 --ctx 64"; COMMON="--steps 14 --batch 4 --lr 3e-3 --seed 9 --log-every 1"; fail=0
rm -rf "$D"; mkdir -p "$D"; ok() { echo "  $1"; }; bad() { echo "  FAIL: $1"; fail=1; }
cat "$HERE"/src/*.hpp > "$D/corpus.txt"
loss() { grep -E "^step +$2 " "$1" | awk '{print $4}'; }
$T init "$D/small" --nodes 2 $DIMS ${ARCH:+--arch $ARCH} ${KVH:+--kv-heads $KVH} --seed 1 > /dev/null
$T train "$D/small" --data "$D/corpus.txt" $COMMON --ckpt "$D/ck_small" --ckpt-every 4 --stop-after 8 > "$D/train1.log" 2>&1 || bad "first training run failed"
SRC_BEFORE=$($T sum "$D/small" | cut -d' ' -f1)
cp -r "$D/small" "$D/small_ref"; cp -r "$D/ck_small" "$D/ck_ref"

$T grow "$D/small" "$D/big" --add-layers 2 --at 1 --ff 384 --ckpt "$D/ck_small" --out-ckpt "$D/ck_big" > "$D/grow.log" 2>&1 && ok "$(head -1 "$D/grow.log" | sed 's/^grown model in [^:]*: //')" || { bad "grow failed: $(tail -1 "$D/grow.log")"; }
[ "$($T sum "$D/small" | cut -d' ' -f1)" = "$SRC_BEFORE" ] && ok "the source model is untouched" || bad "the source model changed"

A=$($T sample "$D/small" --prompt "static " --n 80 --temp 0 | head -1); B=$($T sample "$D/big" --prompt "static " --n 80 --temp 0 | head -1)
[ -n "$A" ] && [ "$A" = "$B" ] && ok "the grown model generates exactly the same 80 bytes (greedy)" || bad "generation differs after growth"

$T train "$D/small_ref" --data "$D/corpus.txt" $COMMON --ckpt "$D/ck_ref" --ckpt-every 4 > "$D/ref.log" 2>&1
$T train "$D/big" --data "$D/corpus.txt" $COMMON --ckpt "$D/ck_big" --ckpt-every 4 > "$D/big.log" 2>&1
grep -q "resumed from the checkpoint at step 8" "$D/big.log" && ok "the grown run resumed from the grown checkpoint at step 8" || bad "grown run did not resume at step 8"
R9=$(loss "$D/ref.log" 9); B9=$(loss "$D/big.log" 9)
[ -n "$R9" ] && [ "$R9" = "$B9" ] && ok "loss at step 9: old model $R9, grown model $B9 (identical)" || bad "loss at step 9 differs: old '$R9', grown '$B9'"
R14=$(loss "$D/ref.log" 14); B14=$(loss "$D/big.log" 14)
python3 -I - "$R9" "$R14" "$B14" <<'PY' && ok "the grown model keeps training smoothly: step 14 loss $B14 (old model: $R14)" || bad "grown training is not smooth: step 14 loss $B14 vs $R14"
import sys
r9, r14, b14 = map(float, sys.argv[1:4]); sys.exit(0 if abs(b14 - r14) < 0.15 and b14 < r9 + 0.05 else 1)
PY
# refusals
$T grow "$D/small" "$D/big" --add-layers 1 > "$D/again.log" 2>&1 && bad "grow overwrote an existing model" || ok "growing into an existing directory is refused"
$T grow "$D/small" "$D/smaller" --ff 128 > "$D/shrink.log" 2>&1 && bad "a model was 'grown' to a smaller MLP" || ok "a smaller MLP is refused ($(grep -m1 error "$D/shrink.log" | cut -c1-60))"
[ $fail = 0 ] && echo "PASS: growth keeps the function and the training run" || { echo "FAIL"; exit 1; }
