#!/bin/bash
# Data parallelism across replicas: with --dp 2 the batch is cut into 2 groups of sequences, each computed over its OWN replicas of every shard, and the group
# gradients are added in group order. That order is canonical (single-process `train --dp-groups 2` computes it), so the distributed result must be bit-identical to it.
# (It is a different sum order than plain training, so its weights differ from --dp 1 in the last bits: both are exact, they are different computations.)
export SYNCZERO_BEACON=off
HERE=$(cd "$(dirname "$0")/.." && pwd); T=${T:-$HERE/build/synczero}; D=${D:-/tmp/swarm_dp}; M=127.0.0.1:${SYNCZERO_HTTP_PORT:-7080}
fail=0; PIDS=""; ok() { echo "  $1"; }; bad() { echo "  FAIL: $1"; fail=1; }
wipe_ram() { for d in /dev/shm/synczero-*; do case "$(head -1 "$d/owner" 2>/dev/null)" in "$D"/*) rm -rf "$d";; esac; done; }
rm -rf "$D"; mkdir -p "$D"; wipe_ram; trap 'kill $PIDS 2>/dev/null; wipe_ram' EXIT
cat "$HERE"/src/*.hpp > "$D/corpus.txt"; fp() { $T sum "$1" | cut -d' ' -f1; }
cluster() {  # name replication dims... : NW workers (default 4)
  local n=$1 r=$2; shift 2; kill $PIDS 2>/dev/null; sleep 1.2; PIDS=""; wipe_ram
  $T cluster-init --dir $D/$n/master "$@" --replication $r --seed 1 > /dev/null   ; export SYNCZERO_OWNER_KEY=$D/$n/master/owner.key   # the swarm has an owner: dtrain, push, ctl grow ... sign with this key
  $T master --dir $D/$n/master --port ${SYNCZERO_CTL_PORT:-7000} --http ${SYNCZERO_HTTP_PORT:-7080} > $D/$n.master.log 2>&1 & PIDS="$PIDS $!"; sleep 0.4
  for i in $(seq 1 ${NW:-4}); do $T worker --name w0$i --dir $D/$n/w0$i --port $((7100+i)) --master 127.0.0.1:${SYNCZERO_CTL_PORT:-7000} --threads 4 > $D/$n.w0$i.log 2>&1 & PIDS="$PIDS $!"; done
  for i in $(seq 1 40); do [ "$($T ctl $M health 2>/dev/null)" = green ] && return 0; sleep 1; done; return 1
}
run() {  # name steps batch extra... : prints "fingerprint tok/s"
  local n=$1 steps=$2 b=$3; shift 3
  $T dtrain --master $M --data $D/corpus.txt --steps $steps --batch $b --lr 3e-3 --log-every 1 "$@" > $D/$n.log 2>&1 || { echo "FAILED $(tail -1 $D/$n.log | cut -c1-120)"; return; }
  rm -rf $D/$n.pulled; $T pull $D/$n.pulled --master $M > /dev/null 2>&1; echo "$(fp $D/$n.pulled) $(grep -E '^step' $D/$n.log | tail -1 | awk '{print $(NF-1)}')"
}

echo "== correctness: small model, batch 8, 40 steps"
S="--d 64 --heads 4 --layers 3 --ctx 32"
for g in 1 2; do $T init $D/ref$g --nodes 1 $S --seed 1 > /dev/null; $T train $D/ref$g --data $D/corpus.txt --steps 40 --batch 8 --lr 3e-3 --log-every 100 --dp-groups $g > /dev/null 2>&1; eval "REF$g=$(fp $D/ref$g)"; done
echo "  single-process: --dp-groups 1 -> $REF1, --dp-groups 2 -> $REF2"
cluster a 2 $S || bad "cluster did not start"
r=($(run a1 40 8 --dp 1)); [ "${r[0]}" = "$REF1" ] && ok "--dp 1: identical to single-process --dp-groups 1" || bad "--dp 1 differs (${r[0]})"
cluster b 2 $S || bad "cluster did not start"
r=($(run b2 40 8 --dp 2)); [ "${r[0]}" = "$REF2" ] && ok "--dp 2: identical to single-process --dp-groups 2 (${r[0]})" || bad "--dp 2 differs (${r[0]} vs $REF2)"
cluster c 2 $S || bad "cluster did not start"
r=($(run c2 40 8 --dp 2 --microbatches 2)); [ "${r[0]}" = "$REF2" ] && ok "--dp 2 with 2 micro-batches per group: identical as well" || bad "--dp 2 --microbatches 2 differs (${r[0]})"
cluster d 1 $S || bad "cluster did not start"
$T dtrain --master $M --data $D/corpus.txt --steps 3 --batch 8 --dp 2 --retries 1 > $D/d.log 2>&1 && bad "--dp 2 with replication 1 was accepted" || { grep -q "needs 2 current replicas" $D/d.log && ok "--dp 2 without a second replica of every shard is refused: $(grep -m1 'needs 2' $D/d.log | cut -c1-110)" || bad "refused without the reason: $(tail -1 $D/d.log)"; }

echo; echo "== speed with 8 workers (more than one pipeline keeps busy): d=256, 6 layers, ctx 64, batch 32 (4.9M parameters), 6 steps"
B="--d 256 --heads 8 --layers 6 --ctx 64 --ff 1024"
for g in 1 2; do $T init $D/refb$g --nodes 1 $B --seed 1 > /dev/null; $T train $D/refb$g --data $D/corpus.txt --steps 6 --batch 32 --lr 3e-3 --log-every 100 --threads 8 --dp-groups $g > /dev/null 2>&1; eval "RB$g=$(fp $D/refb$g)"; done
declare -A TOK
NW=8 cluster e 2 $B || bad "cluster did not start"; r=($(run e1 6 32 --dp 1 --microbatches 4)); TOK[1]=${r[1]}; [ "${r[0]}" = "$RB1" ] && ok "--dp 1 (4 micro-batches): ${r[1]} tok/s" || bad "--dp 1 weights differ"
NW=8 cluster f 2 $B || bad "cluster did not start"; r=($(run f2 6 32 --dp 2 --microbatches 4)); TOK[2]=${r[1]}; [ "${r[0]}" = "$RB2" ] && ok "--dp 2 (4 micro-batches per group): ${r[1]} tok/s, weights identical to single-process --dp-groups 2" || bad "--dp 2 weights differ (${r[0]} vs $RB2)"
python3 -I - "${TOK[1]}" "${TOK[2]}" <<'PY' && ok "two groups are faster: $(python3 -I -c "print('%.2f' % (${TOK[2]:-0} / ${TOK[1]:-1}))")x the speed of one" || bad "no speed-up from data parallelism"
import sys
a, b = map(float, sys.argv[1:3]); sys.exit(0 if b > 1.15 * a else 1)
PY
[ $fail = 0 ] && echo "PASS: data parallelism is exact and faster" || { echo "FAIL"; exit 1; }
