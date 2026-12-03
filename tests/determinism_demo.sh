#!/bin/bash
# Training must give the same weights whatever the number of threads. The model is sized so that EVERY pooled code path engages
# (ctx*d = 65536). Also guards against the silent failures that look like a pass: a crash (weights stay untouched) or a run that
# did not finish.
HERE=$(cd "$(dirname "$0")/.." && pwd); T=${T:-$HERE/build/synczero}; D=${D:-/tmp/swarm_determinism}
DIMS="--d 256 --heads 8 --layers 2 --ctx 256 --ff 1024"; STEPS=3; BATCH=4
rm -rf "$D"; mkdir -p "$D"
awk 'BEGIN { srand(7); for (i = 0; i < 6000; i++) { printf "%d ", i; for (j = 0; j < 8; j++) printf "%c", 97 + int(rand() * 26); print "" } }' > "$D/data.txt"
fp() { $T sum "$1" | cut -d' ' -f1; }
$T init "$D/init" --nodes 1 $DIMS --seed 1 > /dev/null; INIT=$(fp "$D/init"); echo "initial weights: $INIT"
fail=0; ref=""
for th in 1 3 16; do
  $T init "$D/t$th" --nodes 1 $DIMS --seed 1 > /dev/null
  if ! $T train "$D/t$th" --data "$D/data.txt" --steps $STEPS --batch $BATCH --lr 3e-3 --seed 5 --log-every 1 --threads $th > "$D/t$th.log" 2>&1; then
    echo "  threads=$th: training FAILED (exit code $?), see $D/t$th.log"; fail=1; continue; fi
  if ! grep -qE "^step +$STEPS +loss" "$D/t$th.log"; then echo "  threads=$th: training did not reach step $STEPS, see $D/t$th.log"; fail=1; continue; fi
  got=$(fp "$D/t$th")
  if [ "$got" = "$INIT" ]; then echo "  threads=$th: weights were not updated"; fail=1; continue; fi
  loss=$(grep -E "^step +$STEPS +loss" "$D/t$th.log" | awk '{print $4}')
  if [ -z "$ref" ]; then ref=$got; echo "  threads=$th: fingerprint $got (loss after $STEPS steps $loss)"
  elif [ "$got" = "$ref" ]; then echo "  threads=$th: IDENTICAL to threads=1 ($got)"
  else echo "  threads=$th: DIFFERENT from threads=1 ($got vs $ref)"; fail=1; fi
done
[ $fail = 0 ] && echo "PASS: the number of threads does not change the trained weights" || { echo "FAIL"; exit 1; }
