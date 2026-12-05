#!/bin/bash
# Islands (src/islands.hpp; EXPERIMENTAL): training over slow links, on a real swarm. A swarm of two nodes (replication 2) with a freshly initialised model; a COORDINATOR (`synczero islands serve`) pulls the model; two ISLANDS
# (`synczero island`, one slower than the other, one sending int8 pseudo-gradients and one float32) train on their own copies and exchange only every 20 steps; the coordinator applies the outer steps and publishes the model back
# into the swarm. Checked: 1) the swarm's model is better afterwards (held-out loss) and both replicas of every shard agree (a consistent pull); 2) arrivals were logged with staleness; 3) an island whose key the coordinator does
# not know is refused, and an island that expects another coordinator key does not join; 4) every arrival is kept as a file (--keep-deltas).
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
echo "== 3) who may join (before the real run)"
$T island --key $D/kA --coordinator 127.0.0.1:1 --data $D/text.txt > $D/keyA.out 2>&1; KA=$(grep -o 'key [0-9a-f]\{64\}' $D/keyA.out | head -1 | cut -c5-); $T island --key $D/kB --coordinator 127.0.0.1:1 --data $D/text.txt > $D/keyB.out 2>&1
[ ${#KA} = 64 ] && ok "an island prints its key: ${KA:0:16}..." || bad "no island key"
$T islands serve --master $API --islands 2 --port $CP --allow $KA --max-arrivals 1 --publish-every 0 --dir $D/work0 > $D/coord0.log 2>&1 & CPID=$!
for i in $(seq 1 90); do grep -q "listening on port" $D/coord0.log && break; sleep 1; done; OWNERKEY=$(grep -o 'coordinator key [0-9a-f]\{64\}' $D/coord0.log | cut -c17-)
[ ${#OWNERKEY} = 64 ] && ok "the coordinator speaks with the owner's key ($OWNERKEY | cut)" | cut -c1-90 || bad "no coordinator key"
$T island --key $D/kB --id stranger --coordinator 127.0.0.1:$CP --data $D/text.txt --rounds 1 --local-steps 2 > $D/stranger.out 2>&1
grep -q "not allowed" $D/stranger.out && ok "an island with an unknown key is refused: '$(grep -m1 'not allowed' $D/stranger.out | cut -c1-110)'" || bad "the stranger was not refused: $(tail -2 $D/stranger.out)"
$T island --key $D/kA --id wrongpin --coordinator 127.0.0.1:$CP --coordinator-key $(printf 'a%.0s' $(seq 1 64)) --data $D/text.txt --rounds 1 --local-steps 2 > $D/pin.out 2>&1
grep -q "cannot join" $D/pin.out && ok "an island that expects another coordinator key does not join" || bad "the key pin did not hold: $(tail -2 $D/pin.out)"
$T island --key $D/kA --id friend --coordinator 127.0.0.1:$CP --coordinator-key $OWNERKEY --data $D/text.txt --rounds 1 --local-steps 2 > $D/friend.out 2>&1
grep -q "pushed" $D/friend.out && ok "the allowed island with the right pin trains and pushes" || bad "the friend was not served: $(tail -2 $D/friend.out)"
kill $CPID 2>/dev/null; sleep 2   # (it waited for one more arrival: the first coordinator has done its job)
echo "== 1) two islands, a coordinator, a published model"
$T pull $D/start --master $API > /dev/null 2>&1   # (the weights the arrivals start from: a replay needs them)
$T islands serve --master $API --islands 2 --port $CP --allow-any --max-arrivals 12 --publish-every 0 --dir $D/work --keep-deltas $D/deltas > $D/coord.log 2>&1 & CPID=$!
for i in $(seq 1 90); do grep -q "listening on port" $D/coord.log && break; sleep 1; done
$T island --key $D/kA --id fast --coordinator 127.0.0.1:$CP --data $D/text.txt --rounds 6 --local-steps 20 > $D/fast.out 2>&1 & P1=$!
$T island --key $D/kB --id slow --coordinator 127.0.0.1:$CP --data $D/text.txt --rounds 6 --local-steps 20 --delay-ms 1500 --f32 > $D/slow.out 2>&1 & P2=$!
wait $P1 $P2; for i in $(seq 1 90); do kill -0 $CPID 2>/dev/null || break; sleep 1; done
grep -q "done: 12 arrivals" $D/coord.log && ok "the coordinator: $(grep 'done:' $D/coord.log | cut -c1-110)" || bad "the coordinator did not finish 12 arrivals: $(tail -3 $D/coord.log | cut -c1-150)"
grep -q "publishing version 12 into the swarm" $D/coord.log && ok "it published the model into the swarm at the end" || bad "no publish"
$T pull $D/after --master $API > $D/pull.log 2>&1 && ok "a consistent pull afterwards: every replica of every shard agrees (the pull refuses otherwise)" || bad "pull after: $(tail -2 $D/pull.log)"
L1=$(loss $D/after); python3 -I -c "import sys; sys.exit(0 if float('$L1') < float('$L0') - 1.0 else 1)" && ok "the swarm's model is better: loss $L0 -> $L1 nats per byte" || bad "loss $L0 -> $L1"
echo "== 2) the arrivals"
grep "arrival" $D/coord.log | sed -n '1,3p;$p' | cut -c1-150 | sed 's/^/  /'
ST=$(grep -o "stale [0-9]*" $D/coord.log | awk '{s+=$2; if ($2>m) m=$2} END {print s/NR, m}'); ok "staleness (mean, largest): $ST"
echo "== 4) the deltas are kept"
NDEL=$(ls $D/deltas 2>/dev/null | wc -l); [ "$NDEL" -ge 12 ] && ok "$NDEL pseudo-gradients kept in $D/deltas (a run can be replayed from them and the log)" || bad "only $NDEL deltas kept"
echo "== 5) the replay: the kept arrivals applied to the starting model give the published model, bit for bit"
$T islands replay --model $D/start --deltas $D/deltas --out $D/replayed --islands 2 > $D/replay.log 2>&1
R1=$($T sum $D/replayed 2>/dev/null | cut -d' ' -f1); R2=$($T sum $D/after 2>/dev/null | cut -d' ' -f1)
[ -n "$R1" ] && [ "$R1" = "$R2" ] && ok "$(cut -c1-90 $D/replay.log): the weights equal the swarm's ($R1)" || bad "replay $R1 vs swarm $R2: $(tail -2 $D/replay.log | cut -c1-150)"
echo; [ $fail = 0 ] && echo "PASS: islands (experimental) train a shared model over rarely-used links and publish it" || { echo "FAIL"; exit 1; }
