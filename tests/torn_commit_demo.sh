#!/bin/bash
# A trainer killed while its commit messages are on their way leaves some shards one step ahead (docs/DESIGN.md, "A torn commit"). The next trainer must finish the commit and carry on - and
# end with the weights of an uninterrupted run. The tear is made deterministic: every node skips the commit of ONE shard at step K (SYNCZERO_TEST_SKIP_COMMIT), then the trainer stops.
export SYNCZERO_BEACON=off SYNCZERO_NO_UPNP=1
HERE=$(cd "$(dirname "$0")/.." && pwd); T=${T:-$HERE/build/synczero}; D=${D:-/tmp/swarm_torn}; M=127.0.0.1:${SYNCZERO_HTTP_PORT:-7080}
DIMS="--d 64 --heads 4 --layers 3 --ctx 32 ${ARCH:+--arch $ARCH} ${KVH:+--kv-heads $KVH} ${EXPERTS:+--experts $EXPERTS --topk ${TOPK:-2}} ${EXGROUP:+--expert-group $EXGROUP}"; SH=${SHARD:-emb}; K=${K:-6}; STEPS=${STEPS:-12}; CPIDS=""
wipe_ram() { for d in /dev/shm/synczero-*; do case "$(head -1 "$d/owner" 2>/dev/null)" in "$D"/*) rm -rf "$d";; esac; done; }   # RAM state of workers this demo killed
rm -rf "$D"; mkdir -p "$D"; wipe_ram; trap 'kill $CPIDS 2>/dev/null; wipe_ram' EXIT; cat $HERE/src/*.hpp > $D/corpus.txt
fp() { $T sum $1 | cut -d' ' -f1; }
cluster() {  # name, skip-spec
  kill $CPIDS 2>/dev/null; for p in $CPIDS; do for i in $(seq 1 100); do kill -0 $p 2>/dev/null || break; sleep 0.1; done; done; sleep 1; wipe_ram; CPIDS=""
  $T cluster-init --dir $D/$1/master $DIMS --replication 2 --seed 1 > /dev/null; export SYNCZERO_OWNER_KEY=$D/$1/master/owner.key
  $T master --dir $D/$1/master --port ${SYNCZERO_CTL_PORT:-7000} --http ${SYNCZERO_HTTP_PORT:-7080} > $D/$1.master.log 2>&1 & CPIDS="$CPIDS $!"; sleep 0.4
  for i in 1 2 3 4; do SYNCZERO_TEST_SKIP_COMMIT="$2" $T worker --name w0$i --dir $D/$1/w0$i --port $((7100+i)) --master 127.0.0.1:${SYNCZERO_CTL_PORT:-7000} --threads 2 > $D/$1.w0$i.log 2>&1 & CPIDS="$CPIDS $!"; done
  for i in $(seq 1 120); do [ "$($T ctl $M health 2>/dev/null)" = green ] && return 0; sleep 1; done; echo "cluster did not become green"; $T ctl $M status 2>&1 | head -14 | cut -c1-170; return 1
}
DT() { $T dtrain --master $M --data $D/corpus.txt --batch 4 --lr 3e-3 --log-every 1 "$@"; }
echo "== reference: the same two runs (to step $K, then on to $STEPS) with nothing torn"
cluster ref "" || exit 1; DT --steps $K > $D/ref1.out 2>&1; sleep 3; DT --steps $STEPS > $D/ref.out 2>&1; $T pull $D/ref_pulled --master $M > /dev/null 2>&1; REF=$(fp $D/ref_pulled); echo "  fingerprint $REF"
echo "== torn: step $K is committed everywhere except for shard $SH, then the trainer stops"
cluster torn "$K:$SH" || exit 1; DT --steps $K > $D/torn1.out 2>&1; sleep 3
echo "  second trainer, to step $STEPS (must finish the commit of step $K and go on)"
DT --steps $STEPS > $D/torn2.out 2>&1; grep -E "interrupted|different|cannot|ERR" $D/torn2.out | head -3 | cut -c1-200; grep -q interrupted $D/torn2.out && echo "  (the repair ran)" || echo "  (NO tear was seen: the hook did not fire)"
$T pull $D/torn_pulled --master $M > /dev/null 2>&1; GOT=$(fp $D/torn_pulled)
# (the skip applies at step K only: the second run starts from K, so the hook is not hit again)
[ "$GOT" = "$REF" ] && echo "PASS: the torn commit was completed and the weights equal the uninterrupted run ($GOT)" || { echo "FAIL: $GOT vs $REF"; tail -5 $D/torn2.out; exit 1; }
