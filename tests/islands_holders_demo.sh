#!/bin/bash
# Islands with the OUTER STEP AT THE SHARD HOLDERS (`synczero islands serve --at-holders`; EXPERIMENTAL): the coordinator keeps no model and no momentum - it queues the arrivals and runs the swarm's trainer in outer mode, which has
# every shard's holders apply their slice of each pseudo-gradient (Nesterov momentum in the shard's .opt, replicas doing the same step) and commit it like a training step. Checked: the model improves, both replicas of every
# shard agree, the swarm keeps answering while it happens, and REPLAYING the kept arrivals on the starting model gives the swarm's model bit for bit (the coordinator-side run and the holder-side run do the same arithmetic).
# (A second part: a stale arrival is refused with --max-stale and the island pulls again.)
export SYNCZERO_BEACON_PORT=${SYNCZERO_BEACON_PORT:-47570} SYNCZERO_CTL_PORT=${SYNCZERO_CTL_PORT:-17700} SYNCZERO_HTTP_PORT=${SYNCZERO_HTTP_PORT:-17780} SYNCZERO_NO_UPNP=1 SYNCZERO_NO_INT8=1
export SYNCZERO_SECURE=always   # (on one machine a connection is plain unless told otherwise; the allow-list needs the key of the other end, which only the secure channel gives)
CP=${CP:-17790}
HERE=$(cd "$(dirname "$0")/.." && pwd); T=${T:-$HERE/build/synczero}; D=${D:-/tmp/synczero_islands}; fail=0; NP=(); CPID=""
ok() { echo "  $1"; }; bad() { echo "  FAIL: $1"; fail=1; }
cleanup() { kill ${NP[@]} $CPID 2>/dev/null; sleep 1; for p in $(ps -eo pid,args | grep "[s]ynczero.* $D/" | awk '{print $1}'); do kill -9 $p 2>/dev/null; done; for d in /dev/shm/synczero-*; do case "$(head -1 "$d/owner" 2>/dev/null)" in "$D"/*) rm -rf "$d";; esac; done; }
trap cleanup EXIT
rm -rf "$D"; mkdir -p "$D/home"; export HOME=$D/home; cat $HERE/src/model.hpp $HERE/src/master.hpp $HERE/src/net.hpp > $D/text.txt
jget() { python3 -I -c "import sys,json; d=json.load(sys.stdin); print($1)" 2>/dev/null; }
loss() { $T eval "$1" --data $D/text.txt --windows 60 2>&1 | tail -1 | sed 's/.*: loss \([0-9.]*\) nats.*/\1/'; }
$T node --dir $D/n1 --disk 1G --ram 256M --threads 2 --new --d 64 --heads 4 --layers 3 --ctx 32 --ff 256 --replication 2 > $D/n1.log 2>&1 & NP[1]=$!
for i in $(seq 1 60); do [ -s $D/n1/api.port ] && break; sleep 1; done; API=127.0.0.1:$(cat $D/n1/api.port); export SYNCZERO_OWNER_KEY=$D/n1/owner.key
$T node --dir $D/n2 --disk 1G --ram 256M --threads 2 > $D/n2.log 2>&1 & NP[2]=$!
for i in $(seq 1 90); do [ "$($T ctl $API health 2>/dev/null)" = green ] && [ "$($T ctl $API status 2>/dev/null | grep -c '^[a-f0-9]\{8\} ')" -ge 0 ] && curl -s http://$API/status | jget "sum(1 for x in d['nodes'] if x['state']=='alive')" | grep -q 2 && break; sleep 1; done
[ "$($T ctl $API health)" = green ] && ok "a swarm of two nodes, green" || { bad "not green"; exit 1; }
$T pull $D/before --master $API > /dev/null 2>&1; L0=$(loss $D/before); ok "the swarm's model before: held-out-style loss $L0 nats per byte (random weights: about 5.5)"
$T island --key $D/kA --coordinator 127.0.0.1:1 --data $D/text.txt > $D/keyA.out 2>&1; $T island --key $D/kB --coordinator 127.0.0.1:1 --data $D/text.txt > $D/keyB.out 2>&1
SDIR=$D
echo "== 1) two islands, a coordinator with the outer step at the holders"
$T pull $D/start --master $API > /dev/null 2>&1
$T islands serve --at-holders --master $API --islands 2 --port $CP --allow-any --max-arrivals 12 --publish-every 4 --dir $D/work --keep-deltas $D/deltas > $D/coord.log 2>&1 & CPID=$!
for i in $(seq 1 120); do grep -q "listening on port" $D/coord.log && break; sleep 1; done
grep -q "listening on port" $D/coord.log && ok "the coordinator is up: $(grep 'listening' $D/coord.log | cut -c1-80)" || { bad "no coordinator: $(tail -3 $D/coord.log | cut -c1-150)"; exit 1; }
$T island --key $D/kA --id fast --coordinator 127.0.0.1:$CP --data $D/text.txt --rounds 6 --local-steps 20 > $D/fast.out 2>&1 & P1=$!
$T island --key $D/kB --id slow --coordinator 127.0.0.1:$CP --data $D/text.txt --rounds 6 --local-steps 20 --delay-ms 1500 --f32 > $D/slow.out 2>&1 & P2=$!
sleep 25; A=$(curl -s -m 60 http://$API/v1/messages -d '{"max_tokens":8,"temperature":0,"messages":[{"role":"user","content":"The "}]}' | jget "len(d['content'][0]['text'])"); [ "${A:-0}" -gt 0 ] && ok "the swarm answers while the outer steps are applied at the holders ($A characters)" || bad "no answer during the run"
wait $P1 $P2; for i in $(seq 1 120); do kill -0 $CPID 2>/dev/null || break; sleep 1; done
grep -q "done: 12 arrivals" $D/coord.log && ok "the coordinator: $(grep 'done:' $D/coord.log | cut -c1-110)" || bad "the coordinator did not finish 12 arrivals: $(tail -3 $D/coord.log | cut -c1-150)"
$T pull $D/after --master $API > $D/pull.log 2>&1 && ok "a consistent pull afterwards: every replica of every shard agrees (the pull refuses otherwise)" || bad "pull after: $(tail -2 $D/pull.log)"
L1=$(loss $D/after); python3 -I -c "import sys; sys.exit(0 if float('$L1') < float('$L0') - 1.0 else 1)" && ok "the swarm's model is better: loss $L0 -> $L1 nats per byte" || bad "loss $L0 -> $L1"
echo "== 2) the arrivals"
grep "arrival" $D/coord.log | sed -n '1,3p;$p' | cut -c1-150 | sed 's/^/  /'
NDEL=$(ls $D/deltas 2>/dev/null | wc -l); [ "$NDEL" -ge 12 ] && ok "$NDEL pseudo-gradients kept" || bad "only $NDEL deltas kept"
echo "== 3) the replay: the kept arrivals applied to the starting model give the swarm's model, bit for bit"
$T islands replay --model $D/start --deltas $D/deltas --out $D/replayed --islands 2 > $D/replay.log 2>&1
R1=$($T sum $D/replayed 2>/dev/null | cut -d' ' -f1); R2=$($T sum $D/after 2>/dev/null | cut -d' ' -f1)
[ -n "$R1" ] && [ "$R1" = "$R2" ] && ok "$(cut -c1-90 $D/replay.log): the weights equal the swarm's ($R1)" || bad "replay $R1 vs swarm $R2: $(tail -2 $D/replay.log | cut -c1-150)"
echo "== 4) too old: an arrival that started more than --max-stale outer steps ago is refused, and the island pulls again"
$T islands serve --at-holders --master $API --islands 2 --port $CP --allow-any --max-arrivals 5 --max-stale 1 --publish-every 2 --dir $D/work2 > $D/coord2.log 2>&1 & CPID=$!
for i in $(seq 1 120); do grep -q "listening on port" $D/coord2.log && break; sleep 1; done
$T island --key $D/kA --id fast2 --coordinator 127.0.0.1:$CP --data $D/text.txt --rounds 8 --local-steps 10 > $D/fast2.out 2>&1 & P1=$!
$T island --key $D/kB --id slow2 --coordinator 127.0.0.1:$CP --data $D/text.txt --rounds 8 --local-steps 10 --delay-ms 3000 --f32 > $D/slow2.out 2>&1 & P2=$!
for i in $(seq 1 120); do kill -0 $CPID 2>/dev/null || break; sleep 1; done
if kill -0 $CPID 2>/dev/null; then command -v gdb > /dev/null && gdb --batch -p $CPID -ex "thread apply all bt 14" > $D/hang.txt 2>&1; fi   # (still there after 2 minutes: where is it stuck?)
kill $P1 $P2 2>/dev/null; wait $P1 $P2 2>/dev/null
grep -q "done: 5 arrivals" $D/coord2.log && ok "the coordinator applied 5 arrivals with --max-stale 1" || bad "coordinator 2: $(tail -3 $D/coord2.log | cut -c1-150)"
NREF=$(grep -c "refused" $D/coord2.log); [ "$NREF" -ge 1 ] && ok "$NREF arrival(s) refused as too old: $(grep -m1 'refused' $D/coord2.log | cut -c1-120)" || bad "nothing was refused (the islands were never more than 1 step apart?)"
grep -q "pulling again" $D/slow2.out $D/fast2.out && ok "the island pulled again after a refusal" || bad "no island reported pulling again"
$T pull $D/after2 --master $API > /dev/null 2>&1 && ok "still a consistent swarm" || bad "inconsistent pull after the second run"
echo; [ $fail = 0 ] && echo "PASS: islands (experimental) with the outer step at the shard holders" || { echo "FAIL"; exit 1; }
