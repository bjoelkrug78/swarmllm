#!/bin/bash
# Serving while training. A trainer that keeps its working state in the workers' RAM leaves the disk copies alone, so the model stays in service while it is
# being trained. The master serves it at a PUBLISHED version - the one the run starts from, then each snapshot - and every answer is exactly the answer of that
# version of the model: bit for bit what a single-process model trained that many steps says. Nothing in between (no torn state) is ever served, no request
# fails, and the training result does not depend on all the serving that went on.
#   1) three request streams run against the swarm for the whole training run
#   2) the trainer is killed (kill -9) in the middle: the swarm keeps answering, falls back to the disk copies when the trainer stays silent, and a restarted
#      trainer completes the run with weights identical to single-process training
export SYNCZERO_BEACON=off PYTHONIOENCODING=utf-8
export SYNCZERO_NO_INT8=1   # (this demo compares the swarm's answers with a float32 single-process model of the same version: it serves in float32 (tests/int8_demo.sh checks the int8 answers against an int8 single-process model))
HERE=$(cd "$(dirname "$0")/.." && pwd); T=${T:-$HERE/build/synczero}; D=${D:-/tmp/swarm_servetrain}; M=127.0.0.1:${SYNCZERO_HTTP_PORT:-7080}
DIMS="--d 64 --heads 4 --layers 3 --ctx 32"; STEPS=${STEPS:-200}; BATCH=4; SNAP=${SNAP:-25}; LR=1e-2; NTOK=48; NLONG=400; fail=0
ok() { echo "  $1"; }; bad() { echo "  FAIL: $1"; fail=1; }
rm -rf "$D"; mkdir -p "$D"; WP=(); MP=""; PIDS=""
wipe_all() { for d in /dev/shm/synczero-*; do case "$(head -1 "$d/owner" 2>/dev/null)" in "$D"/*) rm -rf "$d";; esac; done; }
cleanup() { touch "$D/stop" 2>/dev/null; kill $MP ${WP[@]} $PIDS 2>/dev/null; wipe_all; }
trap cleanup EXIT; wipe_all
cat "$HERE"/src/*.hpp > "$D/corpus.txt"
PROMPTS=("The " "static void " "#include <" "static void ")   # the fourth is a LONG request (NLONG tokens): it runs across several snapshots
fp() { $T sum "$1" | cut -d' ' -f1; }
worker() { $T worker --name w0$2 --dir $D/$1/w0$2 --port $((7100+$2)) --master 127.0.0.1:${SYNCZERO_CTL_PORT:-7000} --threads 2 > $D/$1.w0$2.log 2>&1 & WP[$2]=$!; }
start_cluster() {   # start_cluster NAME [ENV=VALUE]
  kill $MP ${WP[@]} 2>/dev/null; sleep 1.2; wipe_all
  $T cluster-init --dir $D/$1/master $DIMS --replication 2 --seed 1 > /dev/null   ; export SYNCZERO_OWNER_KEY=$D/$1/master/owner.key   # the swarm has an owner: dtrain, push, ctl grow ... sign with this key
  env $2 $T master --dir $D/$1/master --port ${SYNCZERO_CTL_PORT:-7000} --http ${SYNCZERO_HTTP_PORT:-7080} > $D/$1.master.log 2>&1 & MP=$!; sleep 0.4
  for i in 1 2 3 4; do worker $1 $i; done
  for i in $(seq 1 40); do [ "$($T ctl $M health 2>/dev/null)" = green ] && return 0; sleep 1; done; echo "cluster did not become green"; return 1
}
DT() { $T dtrain --master $M --data $D/corpus.txt --batch $BATCH --lr $LR --log-every 1 --snapshot-every $SNAP --steps $STEPS "$@"; }
pulled() { local d=$D/$1_pulled; rm -rf $d; $T pull $d --master $M > /dev/null 2>&1 && fp $d || echo "PULL-FAILED"; }
steps_logged() { grep -c '^step .* loss' "$1" 2>/dev/null; }
text() { python3 -I -c 'import sys,json; d=json.load(sys.stdin); sys.stdout.write(d["content"][0]["text"] if "content" in d else "ERROR "+str(d))'; }
ask() { curl -s -m 120 localhost:$1/v1/messages -d "{\"max_tokens\":${3:-$NTOK},\"temperature\":0,\"messages\":[{\"role\":\"user\",\"content\":\"$2\"}]}" | text; }
# one request, one line: time, prompt number, HTTP status, the response (JSON has no raw tabs or newlines)
askj() { local out code n=$NTOK t0; [ $1 = 3 ] && n=$NLONG; t0=$(date +%s.%N); out=$(curl -s -m 120 -w '\n%{http_code}' localhost:${SYNCZERO_HTTP_PORT:-7080}/v1/messages -d "{\"max_tokens\":$n,\"temperature\":0,\"messages\":[{\"role\":\"user\",\"content\":\"${PROMPTS[$1]}\"}]}"); code=${out##*$'\n'}
  printf '%s\t%s\t%s\t%s\t%s\n' "$t0" "$(date +%s.%N)" "$1" "$code" "${out%$'\n'*}"; }
streams() {   # streams TAG: three request loops (one per prompt) until $D/stop exists
  rm -f "$D/stop"; SP=()
  for p in 0 1 2 3; do ( while [ ! -e "$D/stop" ]; do askj $p; done >> "$D/$1.stream$p.log" ) & SP+=($!); done
  ( while [ ! -e "$D/stop" ]; do echo "$(date +%s.%N) $(curl -s http://$M/status | grep -o '"serving": *{[^}]*}')"; sleep 0.1; done >> "$D/$1.modes.log" ) & SP+=($!)
}
stop_streams() { touch "$D/stop"; wait ${SP[@]} 2>/dev/null; }
EPOCHS="0"; for ((e = SNAP; e <= STEPS; e += SNAP)); do EPOCHS="$EPOCHS $e"; done

echo "== references: single-process models at every version the swarm may serve ($EPOCHS)"
$T init $D/ref0 --nodes 1 $DIMS --seed 1 > /dev/null
for e in $EPOCHS; do
  [ $e != 0 ] && { cp -r $D/ref0 $D/ref$e; $T train $D/ref$e --data $D/corpus.txt --steps $STEPS --stop-after $e --batch $BATCH --lr $LR --log-every 1000 > /dev/null 2>&1; }
done
port=18100; for e in $EPOCHS; do $T serve $D/ref$e --port $port > $D/ref$e.serve.log 2>&1 & PIDS="$PIDS $!"; port=$((port+1)); done; sleep 1.5
port=18100; for e in $EPOCHS; do for p in 0 1 2 3; do ask $port "${PROMPTS[$p]}" $([ $p = 3 ] && echo $NLONG || echo $NTOK) > $D/ref.$e.$p.txt; done; port=$((port+1)); done
kill $PIDS 2>/dev/null; PIDS=""
python3 -I - "$D" "$EPOCHS" <<'PY'
import sys
D=sys.argv[1]; ep=sys.argv[2].split(); txt={e:[open("%s/ref.%s.%d.txt"%(D,e,p), newline="", encoding="utf-8").read() for p in range(4)] for e in ep}
distinct=len({tuple(v) for v in txt.values()})
print("  %d versions, %d different sets of answers (e.g. version %s: %r)" % (len(ep), distinct, ep[-1], txt[ep[-1]][1][:40]))
if distinct < 3: print("  NOTE: the models answer alike at most versions: the test is weak");
PY

echo; echo "== 1) three request streams while the swarm trains $STEPS steps (snapshot every $SNAP)"
start_cluster a || exit 1
[ "$(ask ${SYNCZERO_HTTP_PORT:-7080} "${PROMPTS[1]}")" = "$(cat $D/ref.0.1.txt)" ] && ok "before training the swarm answers like the initial single-process model" || bad "the untrained swarm does not answer like the initial model"
streams a; sleep 1
DT > $D/a1.out 2>&1; RC=$?
sleep 1; stop_streams
grep -E "^distributed|stays in service" $D/a1.out | cut -c1-170 | sed 's/^/  /'
[ $RC = 0 ] || bad "the trainer failed (rc $RC)"
python3 -I "$HERE/tests/servetrain_check.py" "$D" a "$EPOCHS" monotone
[ $? = 0 ] || fail=1
modes=$(cut -d' ' -f2- $D/a.modes.log | sort | uniq -c | sed 's/"serving": *//' | tr '\n' ' ' | sed 's/  */ /g' | cut -c1-300)
grep -q maintenance $D/a.modes.log && bad "the master went into maintenance mode: $modes" || ok "the master was never in maintenance mode"
grep -q '"mode":"training"' $D/a.modes.log && ok "it served in training mode while the run was going" || bad "no sample showed training mode"
G=$(pulled a); R=$(fp $D/ref$STEPS); [ "$G" = "$R" ] && ok "training result with all that serving: weights IDENTICAL to single-process training ($G)" || bad "weights differ ($G vs $R)"
S=$(curl -s http://$M/status | python3 -I -c 'import sys,json; d=json.load(sys.stdin)["serving"]; print(d["mode"], d["version"])')
[ "$S" = "live $STEPS" ] && ok "afterwards the swarm serves the final model live (version $STEPS)" || bad "after training the swarm serves: $S"
for p in 0 1 2; do [ "$(ask ${SYNCZERO_HTTP_PORT:-7080} "${PROMPTS[$p]}")" = "$(cat $D/ref.$STEPS.$p.txt)" ] || bad "answer $p after training differs from the single-process model"; done
left=$(ls $D/a/w0*/shards/*.meta 2>/dev/null | wc -l); [ $left = 0 ] && ok "the snapshot sets were cleaned up" || bad "$left snapshot sets are left on disk"

echo; echo "== 2) the trainer is killed in the middle; the swarm keeps serving; a restarted trainer completes the run"
start_cluster b SYNCZERO_TRAINER_SILENCE_S=4 || exit 1
streams b; sleep 1
( exec $T dtrain --master $M --data $D/corpus.txt --steps $STEPS --batch $BATCH --lr $LR --log-every 1 --snapshot-every $SNAP ) > $D/b1.out 2>&1 & TP=$!
until [ "$(steps_logged $D/b1.out)" -ge $((STEPS * 55 / 100)) ] 2>/dev/null || ! kill -0 $TP 2>/dev/null; do sleep 0.05; done; kill -9 $TP 2>/dev/null; wait $TP 2>/dev/null
echo "  trainer killed after $(steps_logged $D/b1.out) steps"
sleep 2; S1=$(curl -s http://$M/status | python3 -I -c 'import sys,json; d=json.load(sys.stdin)["serving"]; print(d["mode"], d["version"])')
echo "  2 s later the master still serves: $S1"
case "$S1" in "training "*) ok "the swarm keeps serving the last published version while the trainer is silent";; *) bad "unexpected state 2 s after the kill: $S1";; esac
sleep 6; S2=$(curl -s http://$M/status | python3 -I -c 'import sys,json; d=json.load(sys.stdin)["serving"]; print(d["mode"], d["version"])')
V2=${S2#live }; { [ "${S2%% *}" = live ] && [ "$V2" -ge $((SNAP * 2)) ] && [ $((V2 % SNAP)) = 0 ]; } && ok "after 4 s of silence the master leaves training mode and serves the disk copies - which are the last PUBLISHED version ($V2), not the version the run started from: every snapshot is also made the live copy (hard links, nothing written)" || bad "after the silence the master serves: $S2"
DT > $D/b2.out 2>&1; RC=$?
grep -E "restoring|^distributed|stays in service" $D/b2.out | cut -c1-170 | sed 's/^/  /'
sleep 1; stop_streams
[ $RC = 0 ] || bad "the restarted trainer failed (rc $RC)"
python3 -I "$HERE/tests/servetrain_check.py" "$D" b "$EPOCHS"
[ $? = 0 ] || fail=1
G=$(pulled b); [ "$G" = "$R" ] && ok "the resumed run ended with weights IDENTICAL to single-process training ($G)" || bad "weights differ after the kill and resume ($G vs $R)"
[ $fail = 0 ] && echo "PASS: the model is served at published versions while it trains" || { echo "FAIL"; exit 1; }
