#!/bin/bash
# A living model that hibernates (docs/DESIGN.md, "A living model that hibernates"). The model is one consistent, growing organism: while no node runs it is stored on the nodes' disks,
# stationary and ready ("hibernating"); when the first nodes come back it wakes - and when the swarm was told to train by itself, training goes on from where it stopped, with nobody
# starting anything. Three nodes (replication 2, so any two of them hold the whole model), a corpus in the swarm. Checked:
#   1) the swarm TRAINS BY ITSELF: the moment it has a corpus (the only thing anybody does) a node that holds the owner's key starts the swarm's trainer; one trainer only (a manual
#      `dtrain` is refused while it runs); the model keeps answering meanwhile, and training takes only the owner's reserved share of the time while it is being asked and everything
#      when it is not (spare cycles); options that do not belong to a standing run are refused
#   2) hibernation: stopping the owner's node ends the trainer with a final snapshot first; then every node is stopped; nothing is left running; the model is on the disks at one
#      optimizer step, and `ctl status` on a machine with a node directory says "HIBERNATING" and where the model stands
#   3) waking: ONE node that is not the owner's wakes the swarm alone - but it does not hold every shard, so the swarm is "waking", not awake; when the owner's node comes back too the
#      model is whole, it answers at once, and training goes on by itself from the stored step (the intent was in the swarm's state, nobody said it again)
#   4) the organism: the weights after stop -> hibernate -> wake -> go on are IDENTICAL, bit for bit, to those of one uninterrupted single-process run of the same number of steps
export SWARMLLM_BEACON_PORT=${SWARMLLM_BEACON_PORT:-47322}   # a private beacon port: never mix with a real swarm on this network
HERE=$(cd "$(dirname "$0")/.." && pwd); T=${T:-$HERE/build/swarmllm}; D=${D:-/tmp/swarm_hibernation}
DIMS="--d 64 --heads 4 --layers 3 --ctx 32"; BATCH=8;   # (the default batch of a standing run)
 fail=0; NP=()
ok() { echo "  $1"; }; bad() { echo "  FAIL: $1"; fail=1; }
rm -rf "$D"; mkdir -p "$D/corpus" "$D/nohome"
cleanup() { kill ${NP[@]} 2>/dev/null; sleep 1; pkill -9 -f "[s]warmllm (node|master|dtrain) .*$D" 2>/dev/null; for d in /dev/shm/swarmllm-*; do case "$(head -1 "$d/owner" 2>/dev/null)" in "$D"/*) rm -rf "$d";; esac; done; }
trap cleanup EXIT
fp() { $T sum "$1" | cut -d' ' -f1; }
node() { $T node --dir $D/n$1 --disk 1G --ram 256M --threads 2 "${@:2}" > $D/n$1.log 2>&1 & NP[$1]=$!; }
port() { for i in $(seq 1 100); do [ -s $D/n$1/api.port ] && { cat $D/n$1/api.port; return; }; sleep 0.1; done; }
jget() { python3 -I -c "import sys,json; d=json.load(sys.stdin); print($1)" 2>/dev/null; }
status() { curl -s -m 5 http://127.0.0.1:$(cat $D/n$1/api.port)/status; }   # status N: the swarm, seen through node N
life() { status $1 | jget "d['life']['$2']"; }
step() { status $1 | jget "d['training']['step']"; }
trainers() { pgrep -f "[s]warmllm dtrain .*$D" | wc -l; }
running() { pgrep -f "[s]warmllm (node|master|dtrain) .*$D" | wc -l; }
stop_node() {   # a clean stop (SIGTERM) and wait for the process to be gone
  kill ${NP[$1]} 2>/dev/null; for i in $(seq 1 240); do kill -0 ${NP[$1]} 2>/dev/null || return 0; sleep 0.5; done; return 1
}
stored_steps() {   # the optimizer steps found in the live .opt files of every node directory
python3 -I - $D <<'PY'
import glob, os, struct, sys
steps = set()
for p in glob.glob(sys.argv[1] + "/n*/shards/*.opt"):
    if os.path.basename(p).count(".") != 1: continue   # the live copies only (l0.opt), not the snapshot sets (l0.s100.opt)
    h = open(p, "rb").read(16)
    if h[:8] == b"SWOPT001": steps.add(struct.unpack("<Q", h[8:16])[0])
print(" ".join(str(s) for s in sorted(steps)))
PY
}
nshards() { ls $D/n$1/shards 2>/dev/null | grep -c "^[^.]*\.bin$"; }   # live copies only (a snapshot set is l0.s100.bin)
wait_for() {  # wait_for SECONDS COMMAND...: until the command succeeds
  local n=$1; shift; for i in $(seq 1 $n); do "$@" 2>/dev/null && return 0; sleep 1; done; return 1; }
eq() { [ "$("${@:2}")" = "$1" ]; }
ge() { local v; v=$("${@:2}"); [ -n "$v" ] && [ "$v" -ge "$1" ] 2>/dev/null; }
reference() {  # reference STEPS: single-process training with the constant schedule on the same files
  rm -rf $D/ref; $T init $D/ref --nodes 1 $DIMS --seed 1 > /dev/null; $T train $D/ref --data $D/corpus --steps $1 --batch $BATCH --lr 3e-3 --lr-schedule constant --log-every 100000 > /dev/null 2>&1; fp $D/ref
}

# the corpus: three files (the swarm will hold their bytes, a newline between files)
cat "$HERE"/src/*.hpp > "$D/all.txt"; head -c 60000 "$D/all.txt" > "$D/corpus/a.txt"; tail -c +60001 "$D/all.txt" | head -c 50000 > "$D/corpus/b.txt"; head -c 30000 "$HERE/README.md" > "$D/corpus/c.txt"

echo "== 1) three nodes, no corpus yet; then the corpus goes in - and nothing else is said: the swarm trains by itself"
node 1 --new $DIMS --replication 2; node 2; node 3
for i in 1 2 3; do port $i > /dev/null; done
for i in $(seq 1 90); do [ "$($T ctl 127.0.0.1:$(port 1) health 2>/dev/null)" = green ] && break; sleep 1; done
[ "$($T ctl 127.0.0.1:$(port 1) health)" = green ] && ok "green with 3 nodes" || { bad "not green"; exit 1; }
export SWARMLLM_OWNER_KEY=$D/n1/owner.key; API1=127.0.0.1:$(port 1); LEADER=$(status 1 | jget 'd["master"]["address"]')
OUT=$($T ctl $API1 status | grep '^LIFE'); echo "$OUT" | grep -q "awake | the swarm trains by itself: waiting - the swarm holds no corpus yet" && ok "$OUT" || bad "LIFE line before the corpus: '$OUT'"
OUT=$($T ctl $API1 train on --steps 5 2>&1); RC=$?; [ $RC != 0 ] && echo "$OUT" | grep -q "not an option of a standing run" && ok "options that do not belong to a standing run are refused: '$(echo "$OUT" | head -1 | cut -c1-110)'" || bad "ctl train on --steps 5: rc $RC '$OUT'"
C=$(curl -s -o /dev/null -w '%{http_code}' -X POST http://$LEADER/admin/intent -d '{"on":false,"args":""}'); [ "$C" = 401 ] && ok "switching it off is the owner's to do: HTTP $C without the owner's signature" || bad "unsigned intent: HTTP $C"
$T ctl $API1 budget capacity 5000 > /dev/null 2>&1   # (a generous serving capacity: the requests below must not run into the budget)
$T data add $D/corpus --chunk 8K > /dev/null 2>&1 && ok "the corpus is in the swarm - the only thing that was done" || bad "data add failed"
T0=$(date +%s); wait_for 90 eq auto life 1 training && ok "the swarm trains by itself, $(( $(date +%s) - T0 )) s later, with no command: $($T ctl $API1 status | grep '^LIFE' | cut -c1-110)" || bad "training did not start by itself: $(life 1 training) / $(life 1 note)"
wait_for 90 ge 30 step 1; S_A=$(step 1); [ "${S_A:-0}" -ge 30 ] && ok "step $S_A after a short while (the trainer is node 1's child: $(grep -c 'the swarm trains by itself: started the trainer' $D/n1.log) start in its log)" || bad "no progress: step '${S_A}'"
[ "$(trainers)" = 1 ] && ok "exactly one trainer process runs" || bad "trainer processes: $(trainers)"
for try in 1 2 3 4 5 6; do OUT=$(timeout 30 $T dtrain --steps 99999 --data $D/corpus 2>&1); RC=$?; echo "$OUT" | grep -q "shards are at different versions" || break; sleep 1; done   # (while the swarm's own trainer is in the middle of a step the route cannot be planned for a moment: the manual run then does not start at all, and the refusal comes the next time)
[ $RC = 3 ] && echo "$OUT" | grep -q "another trainer (auto-" && ok "a trainer started by hand is refused while the swarm's own runs: '$(echo "$OUT" | grep -m1 'another trainer' | cut -c1-100)'" || bad "manual dtrain: rc $RC '$(echo "$OUT" | tail -2 | tr '\n' ' ')'"
A=$($T ask "static void " --node 127.0.0.1:$(port 2) --max-tokens 16 --temperature 0 2>/dev/null | head -c 60); [ -n "$A" ] && ok "the model answers while it trains (through node 2)" || bad "no answer during training"

echo; echo "== spare cycles: training takes what the users leave (the owner's policy reserves 25% of the time for it while they ask)"
sleep 4; X0=$(step 1); sleep 8; X1=$(step 1); RIDLE=$(python3 -I -c "print(($X1 - $X0) / 8.0)")
BP=""; for c in 1 2 3; do ( end=$(( $(date +%s) + 14 )); while [ $(date +%s) -lt $end ]; do $T ask "static void " --node 127.0.0.1:$(port 2) --max-tokens 40 --temperature 0 > /dev/null 2>&1; done ) & BP="$BP $!"; done
sleep 4; Y0=$(step 1); sleep 8; Y1=$(step 1); RBUSY=$(python3 -I -c "print(($Y1 - $Y0) / 8.0)"); wait $BP 2>/dev/null
echo "  idle: $RIDLE steps/s; three clients asking all the time: $RBUSY steps/s"
python3 -I -c "import sys; sys.exit(0 if $RBUSY > 0 and $RBUSY < 0.6 * $RIDLE else 1)" && ok "while the model is being asked, training slows to a share of its speed ($(python3 -I -c "print('%.0f%%' % (100 * $RBUSY / $RIDLE))")) and never stops; when nobody asks it takes everything" || bad "pacing: idle $RIDLE, busy $RBUSY steps/s"
sleep 4; Z0=$(step 1); sleep 6; Z1=$(step 1); RAFTER=$(python3 -I -c "print(($Z1 - $Z0) / 6.0)")
python3 -I -c "import sys; sys.exit(0 if $RAFTER > 0.7 * $RIDLE else 1)" && ok "and back to full speed afterwards: $RAFTER steps/s" || bad "after the requests: $RAFTER steps/s (idle was $RIDLE)"

echo; echo "== 2) hibernation: the owner's node first (its trainer ends with a final snapshot), then everybody"
BEFORE_STEP=$(step 1)
stop_node 1 && ok "node 1 stopped" || bad "node 1 did not stop within 120 s"
grep -q "the trainer ends with a final snapshot first" $D/n1.log && ok "it ended its trainer first: $(grep -m1 'stopped on request' $D/n1/trainer.log | cut -c1-70)" || bad "the node did not stop its trainer first: $(tail -2 $D/n1.log | tr '\n' ' ')"
stop_node 2; stop_node 3; sleep 1
[ "$(running)" = 0 ] && ok "nothing is left running: every node and the trainer are gone" || bad "processes left: $(pgrep -af "[s]warmllm (node|master|dtrain) .*$D" | cut -c1-100 | tr '\n' '|')"
[ "$(trainers)" = 0 ] || bad "a trainer outlived its node"
STEPS=$(stored_steps); S1=$STEPS; case "$S1" in *" "*|"") bad "the stored optimizer steps differ or are missing: '$STEPS'"; S1=0;; *) ok "the model is on the disks at ONE optimizer step: $S1 (it was at $BEFORE_STEP when the stop began)";; esac
OUT=$($T ctl status --dir $D/n2 2>&1); echo "$OUT" | grep -q "^HIBERNATING" && echo "$OUT" | grep -q "optimizer step $S1" && echo "$OUT" | grep -q "the swarm trains by itself" && ok "ctl status on a machine that keeps the model, with nothing awake:" || bad "ctl status while hibernating: '$OUT'"
echo "$OUT" | cut -c1-210 | sed 's/^/    /'
OUT=$($T ask "hello" --dir $D/n2 2>&1); RC=$?; [ $RC != 0 ] && echo "$OUT" | grep -q "no node of the swarm is running on this machine" && ok "and nobody can be asked: '$(echo "$OUT" | head -1 | cut -c1-80)...'" || bad "ask while hibernating: rc $RC '$OUT'"

echo; echo "== 3) waking: one node that is not the owner's, then the owner's node"
W=2; [ "$(nshards 3)" -lt "$(nshards 2)" ] && W=3
echo "  node $W holds $(nshards $W) of the shards; node 2 holds $(nshards 2), node 3 holds $(nshards 3), node 1 holds $(nshards 1) (5 in all)"
node $W; port $W > /dev/null
if [ "$(nshards $W)" -lt 5 ]; then
  wait_for 90 eq waking life $W state && ok "node $W woke the swarm alone and found it incomplete: $($T ctl 127.0.0.1:$(port $W) status | grep '^LIFE' | cut -c1-130)" || bad "node $W alone: state '$(life $W state)'"
else echo "  (node $W holds every shard: the incomplete-swarm check is skipped)"; fi
T0=$(date +%s); node 1; port 1 > /dev/null
wait_for 90 eq awake life $W state && ok "with the owner's node back the model is whole: awake after $(( $(date +%s) - T0 )) s" || bad "not awake: $(life $W state)"
A=$($T ask "static void " --node 127.0.0.1:$(port 1) --max-tokens 16 --temperature 0 2>/dev/null | head -c 60); [ -n "$A" ] && ok "and it answers at once (through node 1)" || bad "no answer after waking"
OUT=$($T ctl 127.0.0.1:$(port 1) train 2>&1 | head -2 | tr '\n' ' '); echo "$OUT" | grep -q "trains by itself" && ok "nobody told it to: '$(echo "$OUT" | cut -c1-110)'" || bad "intent after waking: '$OUT'"
wait_for 90 eq auto life 1 training && ok "training goes on by itself, $(( $(date +%s) - T0 )) s after the first node was started" || bad "training did not resume: $(life 1 training) / $(life 1 note)"
grep -q "steps $((S1 + 1))\.\." $D/n1/trainer.log && ok "from the stored step: its log says '$(grep -o "steps $((S1 + 1))\.\.[0-9]*" $D/n1/trainer.log | tail -1)'" || bad "the trainer did not resume at step $((S1 + 1)): $(grep 'distributed training' $D/n1/trainer.log | tail -1 | cut -c1-200)"
wait_for 90 ge $((S1 + 40)) step 1 && ok "and it keeps going: step $(step 1), loss $(status 1 | jget "'%.2f' % d['training']['loss']")" || bad "step after waking: $(step 1)"
LOSS=$(status 1 | jget "d['training']['loss']"); python3 -I -c "import sys; sys.exit(0 if 0 < float('${LOSS:-9}') < 5.0 else 1)" && ok "its loss is where training had got to ($LOSS), not the 5.5 of a fresh model" || bad "loss after waking: '$LOSS'"

echo; echo "== 4) one organism: stop it again and compare with a run that was never interrupted"
$T ctl 127.0.0.1:$(port 1) train off > /dev/null 2>&1 && ok "ctl train off: the swarm stops training" || bad "ctl train off failed"
wait_for 90 eq off life 1 training && ok "the trainer ended with a final snapshot (life: off)" || bad "training did not stop: $(life 1 training)"
wait_for 60 eq 0 trainers && ok "no trainer process left" || bad "trainer processes: $(trainers)"
ALL=$(stored_steps); S2=${ALL##* }   # (the node that stayed away still has its copies of step $S1: it will be repaired when it returns; the running nodes are at the newest step)
[ -n "$S2" ] && [ "$S2" -gt "$S1" ] && ok "the stored step is $S2, $(( S2 - S1 )) steps after the wake-up (the node that never came back still holds step $S1: it is repaired when it returns)" || { bad "stored steps '$ALL'"; S2=0; }
for i in 1 2 3 4 5; do rm -rf $D/pulled; $T pull $D/pulled > /dev/null 2>&1 && break; sleep 2; done; G=$(fp $D/pulled); R=$(reference $S2)
[ "$G" = "$R" ] && ok "the swarm's weights after $S2 steps (stopped at step $S1, hibernated, woken) are IDENTICAL to one uninterrupted single-process run of $S2 steps ($G)" || bad "weights differ: swarm $G, uninterrupted $R"
[ $fail = 0 ] && echo "PASS: the model hibernates and wakes as one consistent organism" || { echo "FAIL"; exit 1; }
