#!/bin/bash
# A training run outlives a change of leader. The trainer used to stop with "the swarm has a newer leader" and had to be started again by hand. Now it waits for the
# swarm's new leader (it asks the workers who leads), finds where training stands in the shards' own state - exactly what running the same command again does - and
# goes on, without being restarted. The master (a dedicated process here) is killed with kill -9 in the middle of the run; a worker is elected; the run ends with
# weights bit-identical to single-process training, and the swarm answers like the trained single-process model.
HERE=$(cd "$(dirname "$0")/.." && pwd); T=${T:-$HERE/build/synczero}; D=${D:-/tmp/swarm_failover_train}; M=127.0.0.1:${SYNCZERO_HTTP_PORT:-7080}
export SYNCZERO_BEACON_PORT=${SYNCZERO_BEACON_PORT:-47313}   # a private beacon port: never mix with a real swarm on this network
PIDS=""; fail=0; STEPS=${STEPS:-300}; BATCH=4; DIMS="--d 64 --heads 4 --layers 3 --ctx 32"
cleanup() { kill $PIDS 2>/dev/null; pkill -f "[s]ynczero.*$D" 2>/dev/null; for d in /dev/shm/synczero-*; do case "$(head -1 "$d/owner" 2>/dev/null)" in "$D"/*) rm -rf "$d";; esac; done; }
rm -rf "$D"; mkdir -p "$D"; trap cleanup EXIT
ok() { echo "  $1"; }; bad() { echo "  FAIL: $1"; fail=1; }
fp() { $T sum "$1" | cut -d' ' -f1; }
term() { $T leader 2>/dev/null | sed -n '1s/.* term \([0-9]*\).*/\1/p'; }
api() { $T leader 2>/dev/null | sed -n '1s/.*API http:\/\/\([^ ]*\).*/\1/p'; }
wait_green() { for i in $(seq 1 ${2:-60}); do [ "$($T ctl $1 health 2>/dev/null)" = green ] && return 0; sleep 1; done; return 1; }
wait_term_above() { for i in $(seq 1 ${2:-90}); do t=$(term); [ -n "$t" ] && [ "$t" -gt "$1" ] && return 0; sleep 1; done; return 1; }
ask_at() { curl -s -m 60 "http://$1/v1/messages" -d '{"max_tokens":40,"temperature":0,"messages":[{"role":"user","content":"static void "}]}' | python3 -I -c 'import sys,json; sys.stdout.write(json.load(sys.stdin)["content"][0]["text"])' 2>/dev/null; }
cat "$HERE"/src/*.hpp > "$D/corpus.txt"

echo "== reference: single-process training, $STEPS steps"
$T init $D/ref --nodes 1 $DIMS --seed 1 > /dev/null; $T train $D/ref --data $D/corpus.txt --steps $STEPS --batch $BATCH --lr 3e-3 --log-every 1000 > /dev/null 2>&1; REF=$(fp $D/ref); echo "  fingerprint $REF"
$T serve $D/ref --port 18081 > $D/ref.serve.log 2>&1 & PIDS="$PIDS $!"

echo "== a dedicated master and 4 workers that find it on the network"
$T cluster-init --dir "$D/master" $DIMS --replication 2 --seed 1 > /dev/null   ; export SYNCZERO_OWNER_KEY="$D/master"/owner.key   # the swarm has an owner: dtrain, push, ctl grow ... sign with this key
$T master --dir "$D/master" --port ${SYNCZERO_CTL_PORT:-7000} --http ${SYNCZERO_HTTP_PORT:-7080} > "$D/master.log" 2>&1 & MP=$!; PIDS="$PIDS $MP"; sleep 3
for i in 1 2 3 4; do $T worker --dir "$D/w$i" --disk 1G --ram 256M --threads 2 > "$D/w$i.log" 2>&1 & PIDS="$PIDS $!"; done
wait_green $M 60 && ok "green, leader at term $(term)" || { bad "cluster not green"; exit 1; }
T1=$(term)

echo "== the master is killed (kill -9) in the middle of the run"
$T dtrain --master $M --data $D/corpus.txt --steps $STEPS --batch $BATCH --lr 3e-3 --log-every 1 --snapshot-every 50 > $D/dtrain.log 2>&1 & DTP=$!
until [ "$(grep -c '^step .* loss' $D/dtrain.log 2>/dev/null)" -ge $((STEPS * 4 / 10)) ] 2>/dev/null || ! kill -0 $DTP 2>/dev/null; do sleep 0.05; done
echo "  the trainer is at step $(grep -c '^step .* loss' $D/dtrain.log); killing the master"; kill -9 $MP
# Every snapshot is also made the live copy (hard links): the files on disk are at the last PUBLISHED version, not at the version the run started from (0). This is
# what a worker that restarts, or a leader that has just been elected, sees.
LV=$(cat $D/w*/shards/emb.ver 2>/dev/null | sort -n | tail -1)
[ "$LV" -ge 100 ] 2>/dev/null && ok "the live copies on disk are at version $LV (the last published snapshot), not at the start version 0" || bad "the live copies on disk are at version '$LV'"
if wait_term_above $T1 90; then ok "a worker was elected: term $(term), leader at $(api)"; else bad "no new leader within 90 s"; fi
if wait $DTP; then ok "the trainer was never restarted and finished the run (exit 0)"; else bad "the trainer exited with an error: $(tail -2 $D/dtrain.log | tr '\n' ' ' | cut -c1-200)"; fi
grep -E "lost the leader|found the leader|resumed after" $D/dtrain.log | cut -c1-170 | sed 's/^/  /'
grep -q "resumed after the change of leader" $D/dtrain.log && ok "it noticed the change of leader, found the new one and resumed from the shards' state" || bad "no resume message in the trainer's log"
grep -qE "^step +$STEPS +loss" $D/dtrain.log && ok "step $STEPS was reached" || bad "the run did not reach step $STEPS"

echo "== the result"
wait_green $(api) 60 || bad "the swarm is not green after the run"
rm -rf $D/pulled; $T pull $D/pulled --master $(api) > /dev/null 2>&1; G=$(fp $D/pulled)
[ "$G" = "$REF" ] && ok "weights IDENTICAL to single-process training ($G) - the change of leader cost nothing but time" || bad "weights differ ($G vs $REF)"
A=$(ask_at $(api)); B=$(ask_at 127.0.0.1:18081); [ -n "$A" ] && [ "$A" = "$B" ] && ok "the swarm (through the new leader) answers like the trained single-process model" || bad "answers differ: '$(echo "$A" | cut -c1-30)' vs '$(echo "$B" | cut -c1-30)'"
S=$(curl -s http://$(api)/status | python3 -I -c 'import sys,json; d=json.load(sys.stdin)["serving"]; print(d["mode"], d["version"])')
[ "$S" = "live $STEPS" ] && ok "and it serves the final model live (version $STEPS)" || bad "the new leader serves: $S"
[ $fail = 0 ] && echo "PASS: a training run survives a change of leader" || { echo "FAIL"; exit 1; }
