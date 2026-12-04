#!/bin/bash
# The pre-trained demo model (models/demo) can be loaded into a swarm: a swarm of the model's shape answers noise until the owner pushes the model into it, and afterwards it answers
# exactly like the model run on its own. Checked: (1) the checked-in weights are what their recorded fingerprint says; (2) a swarm of three nodes created with the model's shape is
# untrained (its answer differs from the model's); (3) `push` without the owner's key is refused and with it works; (4) the swarm's answers (greedy, several prompts) are byte for byte the
# answers of `synczero sample` on the model directory; (5) `pull` brings back weights with the same fingerprint; (6) `push` refuses a swarm of another shape; (7) training can go on from
# the loaded weights: the first steps start near the model's own loss, not at the 5.5 of random weights.
export SYNCZERO_BEACON_PORT=${SYNCZERO_BEACON_PORT:-47318}   # a private beacon port: never mix with a real swarm on this network
export SYNCZERO_NO_INT8=1   # (this demo compares the swarm's answers with a float32 local model of the same weights)
HERE=$(cd "$(dirname "$0")/.." && pwd); T=${T:-$HERE/build/synczero}; D=${D:-/tmp/swarm_demomodel}; MODEL=$HERE/models/demo; NP=()
fail=0; ok() { echo "  $1"; }; bad() { echo "  FAIL: $1"; fail=1; }
rm -rf "$D"; mkdir -p "$D/nohome"
cleanup() { kill ${NP[@]} 2>/dev/null; sleep 0.3; for p in $(pgrep -f "[s]ynczero master --dir $D.*--child"); do kill -9 $p 2>/dev/null; done; for d in /dev/shm/synczero-*; do case "$(head -1 "$d/owner" 2>/dev/null)" in "$D"/*) rm -rf "$d";; esac; done; }
trap cleanup EXIT
node() { $T node --dir $D/n$1 --disk 1G --ram 256M --threads 2 "${@:2}" > $D/n$1.log 2>&1 & NP[$1]=$!; }
ans() { $T ask "$1" --dir $D/n1 --max-tokens 60 --temperature 0 2>/dev/null; }          # the swarm's greedy continuation, through the node of this machine (node 1)
loc() { $T sample $MODEL --prompt "$1" --n 60 --temp 0 2>/dev/null; }          # the same, from the model directory alone
PROMPTS=("static void " "#include <" "The swarm " "// ")

echo "== 1) the checked-in model is what its fingerprint says"
WANT=$(tr -d ' \n' < $MODEL/fingerprint.txt); GOT=$($T sum $MODEL | cut -d' ' -f1)
[ -n "$WANT" ] && [ "$GOT" = "$WANT" ] && ok "models/demo has fingerprint $GOT ($(grep -o '[0-9]* params\|[0-9]* parameters' <($T sum $MODEL) | head -1))" || bad "fingerprint $GOT, expected '$WANT'"
CFG=$(awk '/^config/ {print "--d " $3 " --layers " $4 " --heads " $5 " --ctx " $6 " --ff " $7}' $MODEL/cluster.txt); ok "its shape: $CFG"

echo; echo "== 2) a swarm of that shape starts untrained"
node 1 --new $CFG --replication 2; node 2; node 3
for i in $(seq 1 90); do [ "$($T ctl health 2>/dev/null)" = green ] && break; sleep 1; done
[ "$($T ctl health)" = green ] && ok "green with 3 nodes" || { bad "not green"; exit 1; }
export SYNCZERO_OWNER_KEY=$D/n1/owner.key
BEFORE=$(ans "${PROMPTS[0]}"); WANT0=$(loc "${PROMPTS[0]}")
[ -n "$BEFORE" ] && [ "$BEFORE" != "$WANT0" ] && ok "before the push the swarm's answer is not the model's (random weights)" || bad "the fresh swarm already answers like the model"

echo; echo "== 3) push: refused without the owner's key, works with it"
OUT=$(env -u SYNCZERO_OWNER_KEY HOME=$D/nohome $T push $MODEL 2>&1); RC=$?
[ $RC != 0 ] && echo "$OUT" | grep -q "HTTP 401" && ok "without the key: refused ($(echo "$OUT" | grep -m1 "HTTP 401" | cut -c1-110))" || bad "push without a key: rc $RC '$OUT'"
OUT=$($T push $MODEL 2>&1); RC=$?; [ $RC = 0 ] && ok "with the key: $(echo "$OUT" | tail -1 | cut -c1-110)" || bad "push failed: rc $RC $(echo "$OUT" | tail -2 | tr '\n' ' ')"
for i in $(seq 1 60); do [ "$($T ctl health 2>/dev/null)" = green ] && break; sleep 1; done

echo; echo "== 4) the swarm answers exactly like the model on its own"
n=0; for p in "${PROMPTS[@]}"; do a=$(ans "$p"); b=$(loc "$p"); if [ -n "$a" ] && [ "$a" = "$b" ]; then n=$((n + 1)); else bad "prompt '$p': swarm '$(echo "$a" | head -c 50)' vs local '$(echo "$b" | head -c 50)'"; fi; done
[ $n = ${#PROMPTS[@]} ] && ok "${#PROMPTS[@]} prompts: the swarm's greedy answers equal the local model's, byte for byte"
ok "for example: $(ans "#include <" | head -c 70 | tr '\n' '|')"
rm -rf $D/pulled; $T pull $D/pulled > /dev/null 2>&1; P=$($T sum $D/pulled | cut -d' ' -f1)
[ "$P" = "$WANT" ] && ok "pull gives back weights with the same fingerprint ($P)" || bad "pulled fingerprint $P, expected $WANT"

echo; echo "== 5) a model of another shape is refused"
$T init $D/other --nodes 1 --d 64 --heads 4 --layers 2 --ctx 32 --seed 1 > /dev/null 2>&1
OUT=$($T push $D/other 2>&1); RC=$?; [ $RC != 0 ] && echo "$OUT" | grep -qi "mismatch\|config" && ok "push of a differently shaped model: $(echo "$OUT" | tail -1 | cut -c1-100)" || bad "a model of another shape was not refused: rc $RC '$OUT'"

echo; echo "== 6) training goes on from the loaded weights"
$T dtrain --data $MODEL/corpus.txt --steps 40 --batch 8 --lr 3e-4 --log-every 10 --snapshot-every 20 > $D/dtrain.log 2>&1; RC=$?
L1=$(grep -E '^step +1 ' $D/dtrain.log | awk '{print $4}')
[ $RC = 0 ] && python3 -I -c "import sys; sys.exit(0 if 0 < float('${L1:-9}') < 3.5 else 1)" && ok "dtrain continued from the model: the first step's loss is $L1, not the 5.5 of random weights" || bad "dtrain after push: rc $RC, first loss '$L1' ($(tail -2 $D/dtrain.log | tr '\n' ' ' | cut -c1-160))"
[ $fail = 0 ] && echo "PASS: the pre-trained demo model loads into a swarm and answers like itself" || { echo "FAIL"; exit 1; }
