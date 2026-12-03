#!/bin/bash
# How far apart are the nodes? (docs/DESIGN.md, "Over the internet": latency-aware planning; README, "Where the nodes are"). Every node asks one peer PING per second and tells the leader how long it took;
# the leader shows it (/status nodes[].rtt_ms, ctl status LATENCY) and a route prefers the NEARER of two nodes that could take the same shards. Three nodes keep a copy of everything (replication 3);
# node 2 answers PING after a delay of 40 ms (a test switch that makes it look far away). Checked: the delay is measured, the others are near, and the pipeline does not go through node 2.
export SWARMLLM_BEACON_PORT=${SWARMLLM_BEACON_PORT:-47570}
HERE=$(cd "$(dirname "$0")/.." && pwd); T=${T:-$HERE/build/swarmllm}; D=${D:-/tmp/swarm_latency}; DIMS="--d 64 --heads 4 --layers 3 --ctx 32 --ff 256"; fail=0; NP=()
ok() { echo "  $1"; }; bad() { echo "  FAIL: $1"; fail=1; }
rm -rf "$D"; mkdir -p "$D"
cleanup() { kill ${NP[@]} 2>/dev/null; sleep 1; for p in $(ps -eo pid,args | grep "[s]warmllm.* $D/" | awk '{print $1}'); do kill -9 $p 2>/dev/null; done; for d in /dev/shm/swarmllm-*; do case "$(head -1 "$d/owner" 2>/dev/null)" in "$D"/*) rm -rf "$d";; esac; done; }
trap cleanup EXIT
node() { env ${DELAY:+SWARMLLM_TEST_PING_DELAY_MS=$DELAY} $T node --dir $D/n$1 --disk 1G --ram 256M --threads 2 "${@:2}" > $D/n$1.log 2>&1 & NP[$1]=$!; }
port() { for i in $(seq 1 100); do [ -s $D/n$1/api.port ] && { cat $D/n$1/api.port; return; }; sleep 0.1; done; }
jget() { python3 -I -c "import sys,json; d=json.load(sys.stdin); print($1)" 2>/dev/null; }
status() { curl -s -m 5 http://127.0.0.1:$(cat $D/n$1/api.port)/status; }
echo "== three nodes with a copy of everything; node 2 looks 40 ms away"
node 1 --new $DIMS --replication 3; DELAY=40 node 2; node 3; for i in 1 2 3; do port $i > /dev/null; done
API1=127.0.0.1:$(port 1); for i in $(seq 1 90); do [ "$($T ctl $API1 health 2>/dev/null)" = green ] && break; sleep 1; done
[ "$($T ctl $API1 health)" = green ] && ok "green with 3 nodes" || { bad "not green"; exit 1; }
ID1=$(cut -c1-8 $D/n1/worker.id); ID2=$(cut -c1-8 $D/n2/worker.id); ID3=$(cut -c1-8 $D/n3/worker.id)
for i in $(seq 1 60); do R=$(status 1 | jget "'ok' if all(len(x['rtt_ms']) >= 2 for x in d['nodes']) else ''"); [ "$R" = ok ] && break; sleep 1; done
[ "$R" = ok ] && ok "every node has measured both of its peers (after about $i s)" || bad "measurements: $(status 1 | jget "[(x['label'], x['rtt_ms']) for x in d['nodes']]")"
sleep 6
R12=$(status 1 | jget "[x['rtt_ms'].get('$ID2', -1) for x in d['nodes'] if x['label']=='$ID1'][0]"); R13=$(status 1 | jget "[x['rtt_ms'].get('$ID3', -1) for x in d['nodes'] if x['label']=='$ID1'][0]")
python3 -I -c "import sys; a,b=float('$R12'),float('$R13'); sys.exit(0 if a >= 35 and b < 20 else 1)" && ok "node 1 measured node 2 at $R12 ms (the delay is 40) and node 3 at $R13 ms" || bad "node 1 to node 2: $R12 ms, to node 3: $R13 ms"
OUT=$($T ctl $API1 status | grep '^LATENCY'); echo "$OUT" | grep -q "slowest 4[0-9]\|slowest [5-9][0-9]" && ok "ctl status: $(echo "$OUT" | cut -c1-120)" || bad "LATENCY line: '$OUT'"
ROUTE=$(status 1 | jget "' '.join(h['label'] for h in d['pipeline']['route'])")
[ "$ROUTE" = "$ID1" ] || [ "$ROUTE" = "$ID3" ] && ok "the pipeline goes through $ROUTE, not through the far node 2 ($ID2)" || bad "the pipeline: '$ROUTE' (node 1 $ID1, node 2 $ID2, node 3 $ID3)"
A=$($T ask "The swarm " --node $API1 --max-tokens 6 2>&1 | head -c 30); [ -n "$A" ] && ok "and the model answers" || bad "no answer"
echo; [ $fail = 0 ] && echo "PASS: the nodes measure how far apart they are, the leader shows it, and a route prefers the nearer node" || { echo "FAIL"; exit 1; }
