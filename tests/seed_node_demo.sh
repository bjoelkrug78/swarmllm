#!/bin/bash
# The seed node (docs/DESIGN.md, "Where the whole model lives"): a node that says it runs around the clock (`--always-on`) keeps a copy of EVERY shard - with one such node, the whole model sits on it -
# while the other nodes hold some of the shards. Three nodes (node 1 is the seed, replication 2). Checked:
#   1) the seed holds every shard though the swarm has R = 2 copies of each over three nodes; the others hold the rest; `ctl status` says so
#   2) a swarm that trains by itself keeps healing: a node dies in the middle of training, a new one joins - the leader repairs only while nobody holds the model, so the trainer opens a REPAIR WINDOW at a
#      publish, the copies are made, training goes on at the same step; the seed's copies are never the ones dropped
#   3) hibernation from the seed alone: every node is stopped, ONE node - the seed - is started: it holds the whole model, so the swarm is awake at once (not "waking"), and training goes on by itself
#   4) the model is one organism through all of it: the weights are IDENTICAL to one uninterrupted single-process run of the same number of steps
export SWARMLLM_BEACON_PORT=${SWARMLLM_BEACON_PORT:-47326}   # a private beacon port: never mix with a real swarm on this network
HERE=$(cd "$(dirname "$0")/.." && pwd); T=${T:-$HERE/build/swarmllm}; D=${D:-/tmp/swarm_seed}
DIMS="--d 64 --heads 4 --layers 3 --ctx 32"; BATCH=8; fail=0; NP=()
ok() { echo "  $1"; }; bad() { echo "  FAIL: $1"; fail=1; }
rm -rf "$D"; mkdir -p "$D/corpus" "$D/nohome"
cleanup() { kill ${NP[@]} 2>/dev/null; sleep 1; pkill -9 -f "[s]warmllm (node|master|dtrain) .*$D" 2>/dev/null; for d in /dev/shm/swarmllm-*; do case "$(head -1 "$d/owner" 2>/dev/null)" in "$D"/*) rm -rf "$d";; esac; done; }
trap cleanup EXIT
fp() { $T sum "$1" | cut -d' ' -f1; }
node() { $T node --dir $D/n$1 --disk 1G --ram 256M --threads 2 "${@:2}" > $D/n$1.log 2>&1 & NP[$1]=$!; }
port() { for i in $(seq 1 100); do [ -s $D/n$1/api.port ] && { cat $D/n$1/api.port; return; }; sleep 0.1; done; }
jget() { python3 -I -c "import sys,json; d=json.load(sys.stdin); print($1)" 2>/dev/null; }
status() { curl -s -m 5 http://127.0.0.1:$(cat $D/n$1/api.port)/status; }
life() { status $1 | jget "d['life']['$2']"; }
step() { status $1 | jget "d['training']['step']"; }
health() { status $1 | jget "d['health']"; }
nshards() { ls $D/n$1/shards 2>/dev/null | grep -c "^[^.]*\.bin$"; }
wait_for() { local n=$1; shift; for i in $(seq 1 $n); do "$@" 2>/dev/null && return 0; sleep 1; done; return 1; }
eq() { [ "$("${@:2}")" = "$1" ]; }
ge() { local v; v=$("${@:2}"); [ -n "$v" ] && [ "$v" -ge "$1" ] 2>/dev/null; }
stop_node() { kill ${NP[$1]} 2>/dev/null; for i in $(seq 1 240); do kill -0 ${NP[$1]} 2>/dev/null || return 0; sleep 0.5; done; return 1; }
stored_steps() {
python3 -I - $D <<'PY'
import glob, os, struct, sys
steps = set()
for p in glob.glob(sys.argv[1] + "/n*/shards/*.opt"):
    if os.path.basename(p).count(".") != 1: continue
    h = open(p, "rb").read(16)
    if h[:8] == b"SWOPT001": steps.add(struct.unpack("<Q", h[8:16])[0])
print(" ".join(str(s) for s in sorted(steps)))
PY
}
reference() { rm -rf $D/ref; $T init $D/ref --nodes 1 $DIMS --seed 1 > /dev/null; $T train $D/ref --data $D/corpus --steps $1 --batch $BATCH --lr 3e-3 --lr-schedule constant --log-every 100000 > /dev/null 2>&1; fp $D/ref; }

cat "$HERE"/src/*.hpp > "$D/all.txt"; head -c 60000 "$D/all.txt" > "$D/corpus/a.txt"; tail -c +60001 "$D/all.txt" | head -c 50000 > "$D/corpus/b.txt"; head -c 30000 "$HERE/README.md" > "$D/corpus/c.txt"

echo "== 1) the seed holds the whole model"
node 1 --new $DIMS --replication 2 --always-on; node 2; node 3
for i in 1 2 3; do port $i > /dev/null; done
for i in $(seq 1 90); do [ "$($T ctl 127.0.0.1:$(port 1) health 2>/dev/null)" = green ] && break; sleep 1; done
[ "$($T ctl 127.0.0.1:$(port 1) health)" = green ] && ok "green with 3 nodes, replication 2" || { bad "not green"; exit 1; }
export SWARMLLM_OWNER_KEY=$D/n1/owner.key; API1=127.0.0.1:$(port 1)
[ "$(nshards 1)" = 5 ] && ok "the seed (node 1, --always-on) holds all 5 shards; node 2 holds $(nshards 2), node 3 holds $(nshards 3): every shard has its second copy on one of them" || bad "shards: seed $(nshards 1), node 2 $(nshards 2), node 3 $(nshards 3)"
[ $(( $(nshards 2) + $(nshards 3) )) = 5 ] && ok "(together 5: no shard is on both of them, none is missing)" || bad "nodes 2 and 3 hold $(( $(nshards 2) + $(nshards 3) )) copies"
OUT=$($T ctl $API1 status | grep '^ALWAYS-ON'); echo "$OUT" | grep -q "holds 5 of 5 shards: the whole model - this node alone can wake the swarm" && ok "ctl status: $(echo "$OUT" | cut -c1-120)" || bad "ALWAYS-ON line: '$OUT'"
OUT=$($T ctl $API1 train on --no-grow --repair-every 5 --snapshot-every 20 2>&1) && ok "(options for this test: a model of one size, a repair window at most every 5 s, a snapshot every 20 steps)" || bad "ctl train on: $OUT"
$T data add $D/corpus --chunk 8K > /dev/null 2>&1 || bad "data add"
for i in $(seq 1 60); do r=$(status 1 | jget "'%d %d' % (d['data']['copies_min'], d['data']['under_replicated'])"); [ "$r" = "2 0" ] && break; sleep 1; done
nchunks() { status 1 | jget "d['data']['shards']"; }; seedchunks() { ls $D/n1/data 2>/dev/null | grep -c '\.dat$'; }
for i in $(seq 1 60); do [ "$(seedchunks)" = "$(nchunks)" ] && break; sleep 1; done   # (the seed's copy of every chunk of the corpus is made first, the surplus copy elsewhere dropped after)
wait_for 90 eq auto life 1 training && wait_for 90 ge 60 step 1 && ok "the swarm trains by itself: step $(step 1)" || bad "no training: $(life 1 training) / $(life 1 note)"
[ "$(nshards 1)" = 5 ] && ok "and the seed still holds everything" || bad "the seed holds $(nshards 1) shards"
[ "$(seedchunks)" = "$(nchunks)" ] && [ "$(nchunks)" -gt 5 ] && ok "and every one of the corpus' $(nchunks) chunks: the seed can go on training alone" || bad "the seed holds $(seedchunks) of $(nchunks) chunks of the corpus"

echo; echo "== 2) a node dies in the middle of training and a new one joins: a repair window heals the swarm"
kill -9 ${NP[3]} 2>/dev/null; wait ${NP[3]} 2>/dev/null; echo "  node 3 killed at step $(step 1)"
wait_for 30 eq yellow health 1 && ok "the swarm is yellow: $(( 5 - $(nshards 2) )) shard(s) have only the seed's copy" || bad "health after the kill: $(health 1)"
node 4; port 4 > /dev/null
wait_for 120 eq green health 1 && ok "green again, while it trains: $(grep -c 'repair window at step' $D/n1/trainer.log) repair window(s) in the trainer's log: '$(grep -m1 'repair window at step' $D/n1/trainer.log | cut -c1-110)'" || bad "not healed: $(health 1); $(grep 'repair window' $D/n1/trainer.log | tail -2 | tr '\n' ' ')"
wait_for 40 grep -q "repair window over after" $D/n1/trainer.log && ok "training took the model back: '$(grep 'repair window over' $D/n1/trainer.log | tail -1 | cut -c1-90)'" || bad "no end of the window in the log"
[ "$(nshards 1)" = 5 ] && ok "the seed still holds all 5 shards; node 2 holds $(nshards 2), the new node 4 holds $(nshards 4)" || bad "the seed holds $(nshards 1) shards"
S=$(step 1); wait_for 90 ge $((S + 60)) step 1 && ok "training goes on: step $(step 1)" || bad "no training after the repair: $(step 1)"

echo; echo "== 3) hibernation: everybody is stopped, then only the seed is started"
stop_node 1 && stop_node 2 && stop_node 4; sleep 1
[ "$(pgrep -f "[s]warmllm (node|master|dtrain) .*$D" | wc -l)" = 0 ] && ok "nothing runs" || bad "processes left"
ALL=$(stored_steps); S1=${ALL##* }; ok "the newest stored step is $S1 ($ALL)"
OUT=$($T ctl status --dir $D/n1 2>&1); echo "$OUT" | grep -q "the whole model: this node alone can wake the swarm" && ok "ctl status on the seed's machine: '$(echo "$OUT" | grep 'this node keeps' | sed 's/^ *//' | cut -c1-120)'" || bad "hibernation report of the seed: '$OUT'"
if [ "$(nshards 2)" -lt 5 ]; then OUT=$($T ctl status --dir $D/n2 2>&1); echo "$OUT" | grep -q "the others are on other nodes" && ok "and on node 2's: only part of the model ($(nshards 2) of 5 shards)" || bad "hibernation report of node 2: '$OUT'"; fi
node 1; port 1 > /dev/null
wait_for 60 eq awake life 1 state && ok "the seed alone: awake (the model is whole on it)" || bad "the seed alone is '$(life 1 state)'"
A=$($T ask "static void " --node 127.0.0.1:$(port 1) --max-tokens 16 --temperature 0 2>/dev/null | head -c 60); [ -n "$A" ] && ok "and it answers at once" || bad "no answer from the seed alone"
wait_for 90 eq auto life 1 training && ok "training goes on by itself, with the seed alone: step $(step 1)" || bad "no training: $(life 1 training) / $(life 1 note)"
grep -q "steps $((S1 + 1))\.\." $D/n1/trainer.log && ok "from the stored step ($(grep -o "steps $((S1 + 1))\.\.[0-9]*" $D/n1/trainer.log | tail -1))" || bad "the trainer did not resume at step $((S1 + 1))"
wait_for 90 ge $((S1 + 60)) step 1 || bad "step $(step 1)"

echo; echo "== 4) one organism"
$T ctl $API1 train off > /dev/null 2>&1; wait_for 90 eq off life 1 training; wait_for 60 eq 0 bash -c "pgrep -f '[s]warmllm dtrain .*$D' | wc -l"
ALL=$(stored_steps); S2=${ALL##* }; [ -n "$S2" ] && [ "$S2" -gt "$S1" ] && ok "the stored step is $S2" || { bad "stored steps '$ALL'"; S2=0; }
for i in 1 2 3 4 5; do rm -rf $D/pulled; $T pull $D/pulled > /dev/null 2>&1 && break; sleep 2; done; G=$(fp $D/pulled); R=$(reference $S2)
[ "$G" = "$R" ] && ok "the weights after $S2 steps - a node killed, a repair window, everything stopped, the seed alone - are IDENTICAL to one uninterrupted single-process run ($G)" || bad "weights differ: swarm $G, uninterrupted $R"
[ $fail = 0 ] && echo "PASS: the seed holds the whole model and wakes the swarm alone" || { echo "FAIL"; exit 1; }
