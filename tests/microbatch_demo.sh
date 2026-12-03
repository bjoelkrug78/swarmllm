#!/bin/bash
# Micro-batch pipelining: the batch is cut into groups of sequences that flow through the hops one behind the other, so more than one worker computes at a time.
# The result must not depend on the number of groups: weights bit-identical for 1, 2 and 4 micro-batches and to single-process training. Then the speed on a
# model large enough for computing to dominate the cost of a call (all workers share this one machine, so the gain is limited by its cores).
export SYNCZERO_BEACON=off
HERE=$(cd "$(dirname "$0")/.." && pwd); T=${T:-$HERE/build/synczero}; D=${D:-/tmp/swarm_microbatch}; M=127.0.0.1:${SYNCZERO_HTTP_PORT:-7080}
fail=0; PIDS=""; ok() { echo "  $1"; }; bad() { echo "  FAIL: $1"; fail=1; }
wipe_ram() { for d in /dev/shm/synczero-*; do case "$(head -1 "$d/owner" 2>/dev/null)" in "$D"/*) rm -rf "$d";; esac; done; }
rm -rf "$D"; mkdir -p "$D"; wipe_ram; trap 'kill $PIDS 2>/dev/null; wipe_ram' EXIT
cat "$HERE"/src/*.hpp > "$D/corpus.txt"; fp() { $T sum "$1" | cut -d' ' -f1; }
cluster() {  # name dims...  : 4 workers, R=2
  local n=$1; shift; kill $PIDS 2>/dev/null; sleep 1.2; PIDS=""; wipe_ram
  $T cluster-init --dir $D/$n/master "$@" --replication 2 --seed 1 > /dev/null   ; export SYNCZERO_OWNER_KEY=$D/$n/master/owner.key   # the swarm has an owner: dtrain, push, ctl grow ... sign with this key
  $T master --dir $D/$n/master --port ${SYNCZERO_CTL_PORT:-7000} --http ${SYNCZERO_HTTP_PORT:-7080} > $D/$n.master.log 2>&1 & PIDS="$PIDS $!"; sleep 0.4
  for i in 1 2 3 4; do $T worker --name w0$i --dir $D/$n/w0$i --port $((7100+i)) --master 127.0.0.1:${SYNCZERO_CTL_PORT:-7000} --threads 4 > $D/$n.w0$i.log 2>&1 & PIDS="$PIDS $!"; done
  for i in $(seq 1 40); do [ "$($T ctl $M health 2>/dev/null)" = green ] && return 0; sleep 1; done; return 1
}
run() {  # name microbatches steps batch : trains, prints "fingerprint tok/s"
  $T dtrain --master $M --data $D/corpus.txt --steps $3 --batch $4 --lr 3e-3 --log-every 1 --microbatches $2 > $D/$1.log 2>&1 || { echo "FAILED $(tail -1 $D/$1.log)"; return; }
  rm -rf $D/$1.pulled; $T pull $D/$1.pulled --master $M > /dev/null 2>&1; echo "$(fp $D/$1.pulled) $(grep -E '^step' $D/$1.log | tail -1 | awk '{print $(NF-1)}')"
}

echo "== correctness: small model, 40 steps, batch 8"
S="--d 64 --heads 4 --layers 3 --ctx 32"
$T init $D/ref --nodes 1 $S --seed 1 > /dev/null; $T train $D/ref --data $D/corpus.txt --steps 40 --batch 8 --lr 3e-3 --log-every 100 > /dev/null 2>&1; REF=$(fp $D/ref); echo "  single-process: $REF"
for mb in 1 2 4; do cluster c$mb $S || { bad "cluster did not start"; continue; }; r=($(run c$mb $mb 40 8)); [ "${r[0]}" = "$REF" ] && ok "$mb micro-batch(es): weights IDENTICAL to single-process training (${r[0]})" || bad "$mb micro-batch(es): ${r[0]} differs from $REF"; done

echo; echo "== speed: d=256, 6 layers, ctx 64, batch 16 (4.9M parameters), 6 steps (a step also has a fixed update phase; the larger the batch, the more the overlap shows)"
B="--d 256 --heads 8 --layers 6 --ctx 64 --ff 1024"
$T init $D/refb --nodes 1 $B --seed 1 > /dev/null; $T train $D/refb --data $D/corpus.txt --steps 6 --batch 16 --lr 3e-3 --log-every 100 --threads 8 > /dev/null 2>&1; REFB=$(fp $D/refb)
# Run-to-run noise on a shared machine is about +-10%, and chained steps (workers hand activations to each other) took away the relay overhead that pipelining used to hide, so
# one run of each is not a measurement: interleave one micro-batch and 4 micro-batches three times each (a drift of the machine hits both) and compare the MEDIANS (a single lucky or unlucky run, which the best-of-3 of an earlier version
# mistook for the speed, cannot decide it).
declare -A BEST; BEST[1]=0; BEST[4]=0; ALL1=""; ALL4=""
for rep in 1 2 3; do for mb in 1 4; do
  cluster b$mb$rep $B || { bad "cluster did not start"; continue; }; r=($(run b$mb$rep $mb 6 16))
  [ "${r[0]}" = "$REFB" ] || bad "$mb micro-batch(es): weights differ (${r[0]} vs $REFB)"
  [ "${r[1]:-0}" -gt "${BEST[$mb]}" ] 2>/dev/null && BEST[$mb]=${r[1]}; [ $mb = 1 ] && ALL1="$ALL1 ${r[1]}" || ALL4="$ALL4 ${r[1]}"
done; done
ok "1 micro-batch: $ALL1 tok/s;  4 micro-batches: $ALL4 tok/s  (every run's weights identical to single-process)"
cluster b8 $B && { r=($(run b8 8 6 16)); [ "${r[0]}" = "$REFB" ] && ok "8 micro-batches: ${r[1]} tok/s, weights identical too" || bad "8 micro-batches: weights differ"; }
RATIO=$(python3 -I - "$ALL1" "$ALL4" <<'PY'
import sys
def med(s): v = sorted(float(x) for x in s.split()); return v[len(v) // 2]
a, b = med(sys.argv[1]), med(sys.argv[2]); print("%.2f" % (b / a if a else 0))
PY
)
python3 -I -c "import sys; sys.exit(0 if float('${RATIO:-0}') > 1.04 else 1)" && ok "pipelining is faster: the median of 3 runs with 4 micro-batches is ${RATIO}x the median of 3 with one" || bad "no speed-up from pipelining (median ratio ${RATIO}: one micro-batch$ALL1 tok/s, 4 micro-batches$ALL4 tok/s)"
[ $fail = 0 ] && echo "PASS: micro-batch pipelining changes the speed, not the result" || { echo "FAIL"; exit 1; }
