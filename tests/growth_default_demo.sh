#!/bin/bash
# The swarm GROWS by itself (docs/DESIGN.md, "A living model that hibernates" and "Growing the model as resources arrive"): the model it trains is not of one size. When the disks have room AND more
# training at the current size no longer helps (the loss over the last N steps improved by less than 1% against the N before), the swarm's own trainer adds a block - a layer that at first
# computes exactly what the model computed before - and goes on training the bigger model. Nobody says anything: it is what a swarm that has a corpus does; `ctl train on --no-grow` is the opt-out.
# Three nodes with a corpus. To keep the test short its windows are small (--grow-every 40) and the loss counts as flat (--grow-gain 1000); the OPTIONS are given once, growth itself is not.
#   1) the swarm grows from 3 layers by itself, twice, up to the limit it was given; the model answers and keeps training at its new size; the weights are in step with the new shape
#   2) `ctl train on --no-grow` stops it: no more growth although every other condition holds
# (With the default policy - 1% over 500 steps - a model that is still learning fast does not grow: tests/hibernation_demo.sh trains ~1,200 steps and compares with a model of one size.)
export SYNCZERO_BEACON_PORT=${SYNCZERO_BEACON_PORT:-47325}   # a private beacon port: never mix with a real swarm on this network
HERE=$(cd "$(dirname "$0")/.." && pwd); T=${T:-$HERE/build/synczero}; D=${D:-/tmp/swarm_growthdefault}
DIMS="--d 64 --heads 4 --layers 3 --ctx 32"; fail=0; NP=()
ok() { echo "  $1"; }; bad() { echo "  FAIL: $1"; fail=1; }
rm -rf "$D"; mkdir -p "$D/corpus" "$D/nohome"
cleanup() { kill ${NP[@]} 2>/dev/null; sleep 1; pkill -9 -f "[s]ynczero (node|master|dtrain) .*$D" 2>/dev/null; for d in /dev/shm/synczero-*; do case "$(head -1 "$d/owner" 2>/dev/null)" in "$D"/*) rm -rf "$d";; esac; done; }
trap cleanup EXIT
node() { $T node --dir $D/n$1 --disk 1G --ram 256M --threads 2 "${@:2}" > $D/n$1.log 2>&1 & NP[$1]=$!; }
port() { for i in $(seq 1 100); do [ -s $D/n$1/api.port ] && { cat $D/n$1/api.port; return; }; sleep 0.1; done; }
jget() { python3 -I -c "import sys,json; d=json.load(sys.stdin); print($1)" 2>/dev/null; }
status() { curl -s -m 5 http://127.0.0.1:$(cat $D/n$1/api.port)/status; }
layers() { status $1 | jget "d['config']['layers']"; }
step() { status $1 | jget "d['training']['step']"; }
wait_for() { local n=$1; shift; for i in $(seq 1 $n); do "$@" 2>/dev/null && return 0; sleep 1; done; return 1; }
ge() { local v; v=$("${@:2}"); [ -n "$v" ] && [ "$v" -ge "$1" ] 2>/dev/null; }
cat "$HERE"/src/*.hpp > "$D/corpus/a.txt"

echo "== 1) the swarm grows by itself"
node 1 --new $DIMS --replication 2; node 2; node 3
for i in 1 2 3; do port $i > /dev/null; done
for i in $(seq 1 90); do [ "$($T ctl 127.0.0.1:$(port 1) health 2>/dev/null)" = green ] && break; sleep 1; done
[ "$($T ctl 127.0.0.1:$(port 1) health)" = green ] && ok "green with 3 nodes, a model of $(layers 1) layers" || { bad "not green"; exit 1; }
export SYNCZERO_OWNER_KEY=$D/n1/owner.key; API1=127.0.0.1:$(port 1)
$T ctl $API1 train on --grow-every 40 --grow-gain 1000 --grow-max-layers 5 --snapshot-every 20 > /dev/null 2>&1 && ok "the options of the standing run (small windows, a flat loss, at most 5 layers): the only thing said about growth" || bad "ctl train on"
$T data add $D/corpus --chunk 16K > /dev/null 2>&1 || bad "data add"
wait_for 240 ge 5 layers 1 && ok "it grew by itself: $(layers 1) layers" || bad "no growth: $(layers 1) layers; $(grep -h 'growing\|not growing' $D/n1/trainer.log | tail -2 | tr '\n' ' ')"
grep -h "^growing the model" $D/n1/trainer.log | cut -c1-80 | sed 's/^/    /'
[ "$(grep -c '^growing the model' $D/n1/trainer.log)" = 2 ] && ok "twice: 3 -> 4 -> 5 layers, and not beyond the limit it was given" || bad "growths: $(grep -c '^growing the model' $D/n1/trainer.log)"
S=$(step 1); wait_for 90 ge $((S + 60)) step 1 && ok "and it trains the bigger model: step $(step 1)" || bad "no training after the growth: $(step 1)"
A=$($T ask "static void " --node 127.0.0.1:$(port 2) --max-tokens 16 --temperature 0 2>/dev/null | head -c 60); [ -n "$A" ] && ok "the grown model answers (through node 2)" || bad "no answer after the growth"

echo; echo "== 2) --no-grow"
$T ctl $API1 train on --no-grow --grow-every 40 --grow-gain 1000 --snapshot-every 20 > /dev/null 2>&1 && ok "ctl train on --no-grow" || bad "ctl train on --no-grow"
L=$(layers 1); sleep 3; S=$(step 1); wait_for 120 ge $((S + 200)) step 1; N=$(grep -c '^growing the model' $D/n1/trainer.log)
[ "$(layers 1)" = "$L" ] && [ "$N" = 2 ] && ok "no more growth in 200 more steps (still $L layers)" || bad "layers $(layers 1), growths $N"
[ $fail = 0 ] && echo "PASS: the swarm grows by itself when more training no longer helps" || { echo "FAIL"; exit 1; }
