#!/bin/bash
# A training run that is interrupted (a crash) and resumed from its checkpoint must end with EXACTLY the weights of an uninterrupted run, and a
# damaged or mismatching checkpoint must be refused instead of silently starting over.
HERE=$(cd "$(dirname "$0")/.." && pwd); T=${T:-$HERE/build/synczero}; D=${D:-/tmp/swarm_resume}
DIMS="--d 64 --heads 4 --layers 2 --ctx 64"; STEPS=12; COMMON="--steps $STEPS --batch 4 --lr 3e-3 --seed 9 --log-every 1"
rm -rf "$D"; mkdir -p "$D"; fail=0
awk 'BEGIN { srand(3); for (i = 0; i < 3000; i++) { printf "%d ", i; for (j = 0; j < 8; j++) printf "%c", 97 + int(rand() * 26); print "" } }' > "$D/data.txt"
fp() { $T sum "$1" | cut -d' ' -f1; }
ok() { echo "  $1"; }; bad() { echo "  FAIL: $1"; fail=1; }

$T init "$D/ref" --nodes 1 $DIMS --seed 1 > /dev/null
$T train "$D/ref" --data "$D/data.txt" $COMMON > "$D/ref.log" 2>&1 || bad "reference run failed"
REF=$(fp "$D/ref"); echo "reference (uninterrupted, $STEPS steps): $REF"

$T init "$D/run" --nodes 1 $DIMS --seed 1 > /dev/null
# checkpoint at step 5 and 10; "crash" after step 8, so the weights on disk (step 8) are NOT the checkpoint's (step 5)
$T train "$D/run" --data "$D/data.txt" $COMMON --ckpt "$D/ck" --ckpt-every 5 --stop-after 8 > "$D/run1.log" 2>&1 || bad "first part failed"
[ -f "$D/ck/ckpt.bin" ] || bad "no checkpoint was written"
MID=$(fp "$D/run"); [ "$MID" != "$REF" ] && ok "interrupted after step 8: weights $MID (not final)" || bad "the interrupted run already equals the final weights?"
$T train "$D/run" --data "$D/data.txt" $COMMON --ckpt "$D/ck" --ckpt-every 5 > "$D/run2.log" 2>&1 || bad "resumed run failed"
grep -q "resumed from the checkpoint at step 5" "$D/run2.log" && ok "resumed from the checkpoint at step 5" || bad "did not resume from step 5 (see $D/run2.log)"
GOT=$(fp "$D/run")
[ "$GOT" = "$REF" ] && ok "resumed run ends with IDENTICAL weights ($GOT)" || bad "resumed run ended with different weights ($GOT vs $REF)"
# the loss lines of steps 6..12 must match the uninterrupted run exactly
diff <(grep -E "^step +([6-9]|1[0-2]) " "$D/ref.log" | awk '{print $2,$4,$6,$8}') <(grep -E "^step +([6-9]|1[0-2]) " "$D/run2.log" | awk '{print $2,$4,$6,$8}') > /dev/null \
  && ok "loss / gradient norm / learning rate of steps 6-12 identical to the uninterrupted run" || bad "step lines differ after resume"

# damaged checkpoint: flip one byte in the middle -> must refuse
cp -r "$D/ck" "$D/ck_bad"; printf '\xff' | dd of="$D/ck_bad/ckpt.bin" bs=1 seek=5000 conv=notrunc 2> /dev/null
$T init "$D/run_bad" --nodes 1 $DIMS --seed 1 > /dev/null
if $T train "$D/run_bad" --data "$D/data.txt" $COMMON --ckpt "$D/ck_bad" > "$D/bad.log" 2>&1; then bad "a damaged checkpoint was accepted"; else grep -q "damaged" "$D/bad.log" && ok "a damaged checkpoint is refused ($(grep -m1 error "$D/bad.log"))" || bad "refused, but without saying why: $(tail -1 "$D/bad.log")"; fi
# checkpoint of a different model: must refuse
$T init "$D/run_other" --nodes 1 --d 32 --heads 4 --layers 2 --ctx 64 --seed 1 > /dev/null
if $T train "$D/run_other" --data "$D/data.txt" $COMMON --ckpt "$D/ck" > "$D/other.log" 2>&1; then bad "a checkpoint of another model was accepted"; else ok "a checkpoint of another model is refused ($(grep -m1 error "$D/other.log"))"; fi
[ $fail = 0 ] && echo "PASS: resume is exact" || { echo "FAIL"; exit 1; }
