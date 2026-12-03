#!/bin/bash
# A standing run: `dtrain --steps 0` has no end. The learning rate is constant after the warm-up, the corpus may be a directory that grows while the run goes on, a
# step that cannot be completed is waited out instead of ending the run, and SIGTERM / SIGINT stop it cleanly (the step in progress finishes, a final snapshot is
# written, the final model becomes the live one). Checked: (1) the stop is clean and the weights at the step it stopped on are bit-identical to single-process
# training with the same constant schedule on the same (directory) corpus; (2) a new file in the corpus directory is picked up; (3) three of four workers are
# rebooted (RAM state gone) while the run goes on: it waits, goes back to the newest snapshot every shard has, replays - and ends bit-identical again.
export SYNCZERO_BEACON=off
HERE=$(cd "$(dirname "$0")/.." && pwd); T=${T:-$HERE/build/synczero}; D=${D:-/tmp/swarm_standing}; M=127.0.0.1:${SYNCZERO_HTTP_PORT:-7080}
DIMS="--d 64 --heads 4 --layers 3 --ctx 32"; BATCH=4; SNAP=25; fail=0; WP=(); MP=""
ok() { echo "  $1"; }; bad() { echo "  FAIL: $1"; fail=1; }
rm -rf "$D"; mkdir -p "$D/corpus"
wipe_all() { for d in /dev/shm/synczero-*; do case "$(head -1 "$d/owner" 2>/dev/null)" in "$D"/*) rm -rf "$d";; esac; done; }
wipe_ram_of() { for d in /dev/shm/synczero-*; do [ "$(head -1 "$d/owner" 2>/dev/null)" = "$1" ] && rm -rf "$d"; done; }
cleanup() { kill $MP ${WP[@]} $TP 2>/dev/null; wipe_all; }
trap cleanup EXIT; wipe_all
fp() { $T sum "$1" | cut -d' ' -f1; }
worker() { $T worker --name w0$2 --dir $D/$1/w0$2 --port $((7100+$2)) --master 127.0.0.1:${SYNCZERO_CTL_PORT:-7000} --threads 2 --no-api > $D/$1.w0$2.log 2>&1 & WP[$2]=$!; }
start_cluster() {
  kill $MP ${WP[@]} 2>/dev/null; sleep 1.2; wipe_all
  $T cluster-init --dir $D/$1/master $DIMS --replication 2 --seed 1 > /dev/null   ; export SYNCZERO_OWNER_KEY=$D/$1/master/owner.key   # the swarm has an owner: dtrain, push, ctl grow ... sign with this key
  $T master --dir $D/$1/master --port ${SYNCZERO_CTL_PORT:-7000} --http ${SYNCZERO_HTTP_PORT:-7080} > $D/$1.master.log 2>&1 & MP=$!; sleep 0.4
  for i in 1 2 3 4; do worker $1 $i; done
  for i in $(seq 1 40); do [ "$($T ctl $M health 2>/dev/null)" = green ] && return 0; sleep 1; done; echo "cluster did not become green"; return 1
}
steps_logged() { grep -c '^step .* loss' "$1" 2>/dev/null; }
last_step() { grep -E '^step +[0-9]+ +loss' "$1" | tail -1 | awk '{print $2}'; }
pulled() { local d=$D/$1_pulled; rm -rf $d; $T pull $d --master $M > /dev/null 2>&1 && fp $d || echo "PULL-FAILED"; }
DT() { exec $T dtrain --master $M --data $D/corpus --steps 0 --batch $BATCH --lr 3e-3 --log-every 1 --snapshot-every $SNAP "$@"; }   # exec: run in the background, $! is the trainer itself (the signals go to it)
# the corpus: two files in a directory (read in name order, one newline between them)
cat "$HERE"/src/*.hpp > "$D/all.txt"; N=$(wc -c < "$D/all.txt"); head -c $((N / 2)) "$D/all.txt" > "$D/corpus/a.txt"; tail -c +$((N / 2 + 1)) "$D/all.txt" > "$D/corpus/b.txt"
{ cat "$D/corpus/a.txt"; printf '\n'; cat "$D/corpus/b.txt"; } > "$D/ref_corpus.txt"
reference() {  # reference STEPS : single-process training with the same constant schedule on the same corpus
  rm -rf $D/ref; $T init $D/ref --nodes 1 $DIMS --seed 1 > /dev/null; $T train $D/ref --data $D/ref_corpus.txt --steps $1 --batch $BATCH --lr 3e-3 --lr-schedule constant --log-every 100000 > /dev/null 2>&1; fp $D/ref
}

echo "== 1) a standing run is stopped with SIGTERM"
start_cluster a || exit 1
DT --rescan 0 > $D/a1.out 2>&1 & TP=$!
until [ "$(steps_logged $D/a1.out)" -ge 130 ] 2>/dev/null || ! kill -0 $TP 2>/dev/null; do sleep 0.05; done
grep -m1 "standing run" $D/a1.out | cut -c1-160 | sed 's/^/  /'
kill -TERM $TP; wait $TP; RC=$?
S=$(last_step $D/a1.out)
[ $RC = 0 ] && ok "SIGTERM ended the run cleanly (exit 0) at step $S" || bad "exit code $RC after SIGTERM: $(tail -2 $D/a1.out | tr '\n' ' ' | cut -c1-200)"
grep -q "stop requested" $D/a1.out && grep -q "stopped on request at step $S" $D/a1.out && ok "it said so: $(grep -m1 'stop requested' $D/a1.out | cut -c1-90)" || bad "no stop messages in the log"
G=$(pulled a); R=$(reference $S)
[ "$G" = "$R" ] && ok "weights at step $S: IDENTICAL to single-process training with the constant schedule on the same corpus directory ($G)" || bad "weights differ ($G vs $R)"
SV=$(curl -s http://$M/status | python3 -I -c 'import sys,json; d=json.load(sys.stdin); print(d["serving"]["mode"], d["serving"]["version"], d["training"]["steps"])')
[ "$SV" = "live $S 0" ] && ok "the swarm serves the final model live (version $S); the dashboard run shows no end (steps = 0)" || bad "after the stop: serving/steps = $SV"
left=$(ls $D/a/w0*/shards/*.meta 2>/dev/null | wc -l); [ $left = 0 ] && ok "the snapshot sets were cleaned up" || bad "$left snapshot sets left"

echo; echo "== 2) the run is started again (it resumes) and a file is added to the corpus directory while it runs"
DT --rescan 1 > $D/a2.out 2>&1 & TP=$!
until [ "$(steps_logged $D/a2.out)" -ge 40 ] 2>/dev/null || ! kill -0 $TP 2>/dev/null; do sleep 0.05; done
echo "  resumed at step $(grep -m1 -E '^step +[0-9]+ +loss' $D/a2.out | awk '{print $2}') (it was stopped at $S)"
printf 'A new file in the corpus directory: standing runs keep learning from what is added. %.0s' $(seq 1 400) > "$D/corpus/c.txt"
for i in $(seq 1 60); do grep -q "the corpus changed" $D/a2.out && break; sleep 0.5; done
grep -q "the corpus changed" $D/a2.out && ok "$(grep -m1 'the corpus changed' $D/a2.out | cut -c1-120)" || bad "the new file was not noticed"
n0=$(steps_logged $D/a2.out); until [ "$(steps_logged $D/a2.out)" -ge $((n0 + 40)) ] 2>/dev/null || ! kill -0 $TP 2>/dev/null; do sleep 0.05; done
kill -TERM $TP; wait $TP; RC=$?; [ $RC = 0 ] && ok "and it kept training on the grown corpus, then stopped cleanly at step $(last_step $D/a2.out)" || bad "exit code $RC"
rm -f "$D/corpus/c.txt"

echo; echo "== 3) three of four workers are rebooted while the run goes on (their RAM state is gone)"
start_cluster b || exit 1
DT --rescan 0 > $D/b1.out 2>&1 & TP=$!
until [ "$(steps_logged $D/b1.out)" -ge 170 ] 2>/dev/null || ! kill -0 $TP 2>/dev/null; do sleep 0.05; done
SURV=$(curl -s http://$M/status | python3 -I -c 'import sys,json; d=json.load(sys.stdin); print(min(d["nodes"], key=lambda n: len(n["shards"]))["name"][-1])')
echo "  at step $(last_step $D/b1.out): rebooting all workers but w0$SURV"
for i in 1 2 3 4; do [ $i != $SURV ] && { kill -9 ${WP[$i]} 2>/dev/null; wait ${WP[$i]} 2>/dev/null; wipe_ram_of "$D/b/w0$i"; }; done; sleep 1
for i in 1 2 3 4; do [ $i != $SURV ] && worker b $i; done
until [ "$(last_step $D/b1.out)" -ge 300 ] 2>/dev/null || ! kill -0 $TP 2>/dev/null; do sleep 0.1; done
if kill -0 $TP 2>/dev/null; then ok "the trainer was never restarted: it is at step $(last_step $D/b1.out), past the point where the workers were rebooted"; else bad "the trainer ended by itself: $(tail -3 $D/b1.out | tr '\n' ' ' | cut -c1-240)"; fi
grep -E "could not be completed|cannot go on yet|restoring the snapshot" $D/b1.out | head -3 | cut -c1-170 | sed 's/^/  /'
kill -TERM $TP; wait $TP; RC=$?; S3=$(last_step $D/b1.out)
[ $RC = 0 ] && ok "SIGTERM: clean stop at step $S3" || bad "exit code $RC"
G=$(pulled b); R=$(reference $S3)
[ "$G" = "$R" ] && ok "weights at step $S3 after the reboots: IDENTICAL to single-process training ($G)" || bad "weights differ after the reboots ($G vs $R)"
[ $fail = 0 ] && echo "PASS: a standing run keeps going and stops cleanly" || { echo "FAIL"; exit 1; }
