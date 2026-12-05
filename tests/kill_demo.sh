#!/bin/bash
# The trainer is killed (kill -9) at RANDOM instants - during a step, between steps, in the middle of a commit - again and again, and restarted every time. Whatever it left behind (a torn commit: some shards
# one step ahead, a step half staged) the next trainer must repair or redo, and the finished run must have the weights of an uninterrupted one, bit for bit. KILLS=8 (default) rounds; SEED fixes the instants.
export SYNCZERO_BEACON=off SYNCZERO_NO_UPNP=1
HERE=$(cd "$(dirname "$0")/.." && pwd); T=${T:-$HERE/build/synczero}; D=${D:-/tmp/swarm_kill}; M=127.0.0.1:${SYNCZERO_HTTP_PORT:-7080}
DIMS="--d 64 --heads 4 --layers 3 --ctx 32 ${ARCH:+--arch $ARCH} ${KVH:+--kv-heads $KVH} ${EXPERTS:+--experts $EXPERTS --topk ${TOPK:-2}} ${EXGROUP:+--expert-group $EXGROUP}"; STEPS=${STEPS:-120}; KILLS=${KILLS:-8}; CPIDS=""
RANDOM=${SEED:-$$}
wipe_ram() { for d in /dev/shm/synczero-*; do case "$(head -1 "$d/owner" 2>/dev/null)" in "$D"/*) rm -rf "$d";; esac; done; }
rm -rf "$D"; mkdir -p "$D"; wipe_ram; trap 'kill $CPIDS $(jobs -p) 2>/dev/null; wipe_ram' EXIT; cat $HERE/src/*.hpp > $D/corpus.txt
fp() { $T sum $1 | cut -d' ' -f1; }
echo "== reference: single-process training, $STEPS steps"
$T init $D/ref --nodes 1 $DIMS --seed 1 > /dev/null; $T train $D/ref --data $D/corpus.txt --steps $STEPS --batch 4 --lr 3e-3 --log-every 1 > /dev/null 2>&1; REF=$(fp $D/ref); echo "  fingerprint $REF"
$T cluster-init --dir $D/c/master $DIMS --replication 2 --seed 1 > /dev/null; export SYNCZERO_OWNER_KEY=$D/c/master/owner.key
$T master --dir $D/c/master --port ${SYNCZERO_CTL_PORT:-7000} --http ${SYNCZERO_HTTP_PORT:-7080} > $D/master.log 2>&1 & CPIDS="$CPIDS $!"; sleep 0.4
for i in 1 2 3 4; do $T worker --name w0$i --dir $D/c/w0$i --port $((7100+i)) --master 127.0.0.1:${SYNCZERO_CTL_PORT:-7000} --threads 2 > $D/w0$i.log 2>&1 & CPIDS="$CPIDS $!"; done
for i in $(seq 1 120); do [ "$($T ctl $M health 2>/dev/null)" = green ] && break; sleep 1; done
echo "== distributed training, the trainer killed at random instants (up to $KILLS times)"
DT() { $T dtrain --master $M --data $D/corpus.txt --steps $STEPS --batch 4 --lr 3e-3 --log-every 1 "$@"; }
k=0; REPAIRS=0
while [ $k -lt $KILLS ]; do
  DT > $D/run$k.out 2>&1 & P=$!; sleep 0.$((RANDOM % 9 + 1))$((RANDOM % 10)); kill -9 $P 2>/dev/null; wait $P 2>/dev/null
  first=$(grep -o "steps [0-9]*\.\." $D/run$k.out | head -1 | tr -dc 0-9); last=$(grep -E "^step +[0-9]+ +loss" $D/run$k.out | tail -1 | awk '{print $2}')
  rep=""; if grep -q "interrupted while committing" $D/run$k.out; then rep=" - repaired a torn commit left by the round before"; REPAIRS=$((REPAIRS+1)); fi
  echo "  round $((k+1)): started at step ${first:-?}, killed after step ${last:--}$rep"; k=$((k+1)); sleep 1.5
done
echo "== the last trainer runs to the end"; DT > $D/final.out 2>&1; grep -E "interrupted while committing|cannot start|different" $D/final.out | head -2 | cut -c1-160
$T pull $D/pulled --master $M > /dev/null 2>&1; GOT=$(fp $D/pulled)
[ "$GOT" = "$REF" ] && echo "PASS: after $KILLS random kills ($REPAIRS torn commits repaired) the weights equal the uninterrupted run ($GOT)" || { echo "FAIL: $GOT vs $REF"; tail -5 $D/final.out; exit 1; }
