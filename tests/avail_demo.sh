#!/bin/bash
# Availability-aware copies (src/avail.hpp, docs/DESIGN.md "Surviving churn"). Four nodes, two copies of every shard. The three nodes that do not host the leader are away for 30 s (frozen) and come back.
#   A) the usual averaging time (days): 30 s away changes nothing; 40 s after their return there are two copies of every shard, as before
#   B) an averaging time of 60 s (SYNCZERO_TEST_AVAIL_TAU_S): the nodes that came back have availability well below 1, so the shards that live only on them get a copy on the one reliable node - more than two copies in total
# Ports: a private beacon and private leader ports, so that the test can run next to a swarm that uses 7000 / 7080.
export SYNCZERO_BEACON_PORT=${SYNCZERO_BEACON_PORT:-47563} SYNCZERO_CTL_PORT=${SYNCZERO_CTL_PORT:-17100} SYNCZERO_HTTP_PORT=${SYNCZERO_HTTP_PORT:-17180}
HERE=$(cd "$(dirname "$0")/.." && pwd); T=${T:-$HERE/build/synczero}; D=${D:-/tmp/synczero_avail}; DIMS="--d 64 --heads 4 --layers 3 --ctx 32 --ff 256"; fail=0; NP=()
ok() { echo "  $1"; }; bad() { echo "  FAIL: $1"; fail=1; }
cleanup() { for p in ${NP[@]}; do kill -CONT $p 2>/dev/null; done; kill ${NP[@]} 2>/dev/null; sleep 1; for p in $(ps -eo pid,args | grep "[s]ynczero.* $D/" | awk '{print $1}'); do kill -9 $p 2>/dev/null; done; for d in /dev/shm/synczero-*; do case "$(head -1 "$d/owner" 2>/dev/null)" in "$D"/*) rm -rf "$d";; esac; done; }
trap cleanup EXIT
jget() { python3 -I -c "import sys,json; d=json.load(sys.stdin); print($1)" 2>/dev/null; }
status() { curl -s -m 5 http://127.0.0.1:$SYNCZERO_HTTP_PORT/status; }
copies() { status | jget "' '.join(str(s['fresh_copies']) for s in d['shards'])"; }   # fresh copies of every shard
total() { local t=0; for c in $(copies); do t=$((t+c)); done; echo $t; }
run() {   # NAME TAU: a swarm of four nodes, two of them away for 40 s
  local name=$1 tau=$2; rm -rf "$D/$name"; mkdir -p "$D/$name"; NP=()
  [ -n "$tau" ] && export SYNCZERO_TEST_AVAIL_TAU_S=$tau || unset SYNCZERO_TEST_AVAIL_TAU_S
  for i in 1 2 3 4; do $T node --dir $D/$name/n$i --disk 1G --ram 256M --threads 2 $( [ $i = 1 ] && echo "--new $DIMS --replication 2" ) > $D/$name/n$i.log 2>&1 & NP[$i]=$!; [ $i = 1 ] && sleep 5; done
  for i in $(seq 1 90); do [ "$($T ctl 127.0.0.1:$SYNCZERO_HTTP_PORT health 2>/dev/null)" = green ] && break; sleep 1; done
  [ "$($T ctl 127.0.0.1:$SYNCZERO_HTTP_PORT health 2>&1)" = green ] || { bad "$name: not green"; return 1; }
  sleep 10; ok "$name: green, copies per shard: $(copies) (total $(total))"
  kill -STOP ${NP[2]} ${NP[3]} ${NP[4]}; sleep 30; kill -CONT ${NP[2]} ${NP[3]} ${NP[4]}; ok "$name: nodes 2, 3 and 4 were away for 30 s ($(status | jget "[(x['label'][:6], x['state']) for x in d['nodes']]" | cut -c1-120))"
  for i in $(seq 1 60); do [ "$(status | jget "sum(1 for x in d['nodes'] if x['state']=='alive')")" = 4 ] && break; sleep 1; done
  sleep 40; ok "$name: 40 s after their return: copies per shard $(copies) (total $(total)); availability of the nodes: $(status | jget "sorted(x['availability'] for x in d['nodes'])")"
}
echo "== A) a long averaging time: a short absence changes nothing"
run A ""; TA=$(total); NS=$(copies | wc -w)
[ "$TA" = $((NS*2)) ] && ok "A: exactly two copies of every shard ($TA for $NS shards)" || bad "A: $TA copies for $NS shards"
cleanup; sleep 3
echo; echo "== B) a short averaging time: the nodes that were away are unreliable: a third copy on the reliable node"
run B 60; TB=$(total)
[ "$TB" -gt $((NS*2)) ] && ok "B: more than two copies somewhere ($TB for $NS shards): shards that live only on unreliable nodes got another copy" || bad "B: $TB copies for $NS shards (expected more than $((NS*2)))"
AV=$(status | jget "min(x['availability'] for x in d['nodes'])"); python3 -I -c "import sys; sys.exit(0 if float('$AV') < 0.95 else 1)" && ok "B: the least available node has availability $AV" || bad "B: availability $AV"
[ "$($T ctl 127.0.0.1:$SYNCZERO_HTTP_PORT health 2>&1)" = green ] && ok "B: the swarm is green" || bad "B: not green"
echo; [ $fail = 0 ] && echo "PASS: copies follow how often the nodes are there" || { echo "FAIL"; exit 1; }
