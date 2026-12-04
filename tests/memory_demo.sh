#!/bin/bash
# What a node keeps in RAM and on disk (docs/DESIGN.md, "Space"). A swarm of three nodes with a model whose weights dominate everything else (d=384, 6 layers: 10.9M parameters,
# 14 MB of weights on each node), trained for a few steps with the working state in RAM. Checked, per node:
#   - while training, the process never holds more than 8 x its own weights (a step's gradients, activations and the update being staged: it used to be 13 x, because the update was
#     built as serialised copies and the allocator kept everything it had freed)
#   - ten seconds after the run (three here) the process is back to what it was before the run, plus a few MB: freed memory goes back to the operating system
#   - what is left on disk is exactly the weights and the two Adam moments - 3 x the weights - and nothing is left in /dev/shm: no snapshot set, no staged file
export SYNCZERO_BEACON_PORT=${SYNCZERO_BEACON_PORT:-47321}   # a private beacon port: never mix with a real swarm on this network
export SYNCZERO_NO_INT8=1                                      # (this demo measures what TRAINING leaves in memory and on disk: the int8 serving copies, which nodes make on purpose, would count as files - tests/int8_demo.sh checks those)
export SYNCZERO_TRIM_IDLE_S=3                                 # free memory goes back after 3 s of quiet here (10 s by default)
HERE=$(cd "$(dirname "$0")/.." && pwd); T=${T:-$HERE/build/synczero}; D=${D:-/tmp/swarm_memory}; NP=(); fail=0
ok() { echo "  $1"; }; bad() { echo "  FAIL: $1"; fail=1; }
rm -rf "$D"; mkdir -p "$D"
cleanup() { kill ${NP[@]} 2>/dev/null; sleep 0.3; for p in $(pgrep -f "[s]ynczero master --dir $D.*--child"); do kill -9 $p 2>/dev/null; done; for d in /dev/shm/synczero-*; do case "$(head -1 "$d/owner" 2>/dev/null)" in "$D"/*) rm -rf "$d";; esac; done; }
trap cleanup EXIT
mb() { awk -v b=$1 'BEGIN { printf "%.1f", b / 1048576 }'; }
rss() { awk '/^VmRSS/ {print $2 * 1024}' /proc/$1/status; }; hwm() { awk '/^VmHWM/ {print $2 * 1024}' /proc/$1/status; }
node() { $T node --dir $D/n$1 --disk 2G --ram 1G --threads 4 "${@:2}" > $D/n$1.log 2>&1 & NP[$1]=$!; }
DIMS="--d 384 --heads 6 --layers 6 --ctx 256 --ff 1536"

echo "== a swarm of three nodes with a 10.9M-parameter model (random weights are fine: the memory does not depend on what the numbers are)"
node 1 --new $DIMS --replication 2; node 2; node 3
for i in $(seq 1 90); do [ "$($T ctl health 2>/dev/null)" = green ] && break; sleep 1; done
[ "$($T ctl health)" = green ] && ok "green with 3 nodes" || { bad "not green"; exit 1; }
export SYNCZERO_OWNER_KEY=$D/n1/owner.key
for i in 1 2 3; do W[$i]=$(cat $D/n$i/shards/*.bin | wc -c); R0[$i]=$(rss ${NP[$i]}); done
ok "weights per node: $(mb ${W[1]}) / $(mb ${W[2]}) MB; resident memory of the processes before training: $(mb ${R0[1]}) / $(mb ${R0[2]}) / $(mb ${R0[3]}) MB"

echo; echo "== 24 steps of distributed training (batch 8 x 256 bytes), working state in RAM, a snapshot every 8 steps"
$T dtrain --data $HERE/models/demo/corpus.txt --steps 24 --batch 8 --lr 1e-4 --log-every 12 --snapshot-every 8 > $D/dtrain.log 2>&1; RC=$?
[ $RC = 0 ] && ok "the run finished: $(grep -E '^step +24' $D/dtrain.log | cut -c1-60)" || { bad "dtrain failed: $(tail -2 $D/dtrain.log | tr '\n' ' ' | cut -c1-200)"; exit 1; }
for i in 1 2 3; do
  P=${NP[$i]}; PEAK=$(hwm $P); LIMIT=$((8 * W[i]))
  [ $PEAK -le $LIMIT ] && ok "node $i: peak resident memory $(mb $PEAK) MB = $(awk -v a=$PEAK -v b=${W[$i]} 'BEGIN { printf "%.1f", a / b }') x its weights (limit 8 x = $(mb $LIMIT) MB)" || bad "node $i: peak resident memory $(mb $PEAK) MB is more than 8 x its weights ($(mb $LIMIT) MB)"
done

echo; echo "== after the run: memory goes back, nothing but weights and moments stays on disk"
sleep 9
for i in 1 2 3; do
  P=${NP[$i]}; NOW=$(rss $P); LIMIT=$((R0[i] + 15 * 1048576))
  [ $NOW -le $LIMIT ] && ok "node $i: idle again: $(mb $NOW) MB resident (before the run: $(mb ${R0[$i]}) MB)" || bad "node $i: still holds $(mb $NOW) MB after the run (before: $(mb ${R0[$i]}) MB)"
  DISK=$(cat $D/n$i/shards/* 2>/dev/null | wc -c); FILES=$(ls $D/n$i/shards | grep -v -e '\.bin$' -e '\.opt$' -e '\.ver$' | tr '\n' ' ')
  [ -z "$FILES" ] && python3 -I -c "import sys; sys.exit(0 if abs($DISK / ${W[$i]} - 3.0) < 0.05 else 1)" && ok "node $i: on disk $(mb $DISK) MB = 3.00 x its weights (weights + both moments), no snapshot sets or staged files" || bad "node $i: disk $(mb $DISK) MB = $(awk -v a=$DISK -v b=${W[$i]} 'BEGIN { printf "%.2f", a / b }') x the weights; other files: $FILES"
done
SHM=0; for d in /dev/shm/synczero-*; do case "$(head -1 "$d/owner" 2>/dev/null)" in "$D"/*) SHM=$((SHM + $(du -sb $d | cut -f1)));; esac; done
[ $SHM -lt 1048576 ] && ok "nothing is left in /dev/shm" || bad "$(mb $SHM) MB left in /dev/shm"
[ $fail = 0 ] && echo "PASS: a node gives its memory back and keeps only what it needs" || { echo "FAIL"; exit 1; }
