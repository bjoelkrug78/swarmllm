#!/bin/bash
# The status shows how big the network is and what it has done (src/master.hpp "totals"): ctl status has a MODEL line (parameters, shape, nodes), a TOTALS line (tokens trained, requests and tokens served)
# and a RATES line (training tok/s, inference tok/s over the last minute). The totals are in the replicated state: they survive a restart of the leader.
export SYNCZERO_BEACON_PORT=${SYNCZERO_BEACON_PORT:-47564} SYNCZERO_CTL_PORT=${SYNCZERO_CTL_PORT:-17200} SYNCZERO_HTTP_PORT=${SYNCZERO_HTTP_PORT:-17280}
HERE=$(cd "$(dirname "$0")/.." && pwd); T=${T:-$HERE/build/synczero}; D=${D:-/tmp/synczero_totals}; fail=0; NP=()
ok() { echo "  $1"; }; bad() { echo "  FAIL: $1"; fail=1; }
cleanup() { kill ${NP[@]} 2>/dev/null; sleep 1; for p in $(ps -eo pid,args | grep "[s]ynczero.* $D/" | awk '{print $1}'); do kill -9 $p 2>/dev/null; done; for d in /dev/shm/synczero-*; do case "$(head -1 "$d/owner" 2>/dev/null)" in "$D"/*) rm -rf "$d";; esac; done; }
trap cleanup EXIT
rm -rf "$D"; mkdir -p "$D/corpus"; head -c 150000 "$HERE/README.md" > $D/corpus/a.txt; head -c 80000 "$HERE/docs/DESIGN.md" > $D/corpus/b.txt
start() { $T node --dir $D/n1 --disk 1G --ram 256M --threads 2 "$@" > $D/n1.log 2>&1 & NP[1]=$!; for i in $(seq 1 60); do [ -s $D/n1/api.port ] && break; sleep 1; done; API=127.0.0.1:$(cat $D/n1/api.port); for i in $(seq 1 60); do [ "$($T ctl $API health 2>/dev/null)" = green ] && break; sleep 1; done; }
start --new --d 64 --heads 4 --layers 2 --ctx 32 --ff 256 --replication 1; export SYNCZERO_OWNER_KEY=$D/n1/owner.key
[ "$($T ctl $API health)" = green ] && ok "a node, green" || { bad "not green"; exit 1; }
S=$($T ctl $API status); echo "$S" | grep -q "^MODEL   .* parameters (2 layers, d 64, ctx 32, vocab" && ok "$(echo "$S" | grep '^MODEL' | cut -c1-150)" || bad "MODEL line: $(echo "$S" | grep '^MODEL')"
echo "$S" | grep -q "^TOTALS  trained on 0 tokens" && ok "nothing trained yet: $(echo "$S" | grep '^TOTALS' | cut -c1-130)" || bad "TOTALS line: $(echo "$S" | grep '^TOTALS')"
$T data add $D/corpus --chunk 8K > /dev/null 2>&1; $T ctl $API train on --batch 8 --lr 3e-3 --snapshot-every 20 > /dev/null 2>&1
for i in $(seq 1 90); do st=$($T ctl $API status | grep '^TRAINING' | sed 's/.*step \([0-9]*\).*/\1/'); [ "${st:-0}" -ge 40 ] && break; sleep 1; done
A1=$($T ask "The swarm " --max-tokens 12 --node $API 2>&1 | head -c 30); A2=$($T ask "In a swarm " --max-tokens 12 --node $API 2>&1 | head -c 30); sleep 3
S=$($T ctl $API status); TL=$(echo "$S" | grep '^TOTALS'); RL=$(echo "$S" | grep '^RATES')
echo "$TL" | grep -qE "trained on [0-9.]+ ?[KM]? tokens in all" && ! echo "$TL" | grep -q "trained on 0 tokens" && ok "$(echo "$TL" | cut -c1-170)" || bad "TOTALS after training: $TL"
echo "$TL" | grep -q "served 2 requests" && ok "two questions counted (12 + 12 tokens at most)" || bad "requests: $TL"
echo "$RL" | grep -qE "training [0-9]+ tok/s .*inference [0-9.]+ tok/s generated over the last minute \(2 requests\)" && ok "$(echo "$RL" | cut -c1-170)" || bad "RATES: $RL"
J=$(curl -s http://$API/status); TRAINED=$(echo "$J" | python3 -I -c "import sys,json; print(int(json.load(sys.stdin)['totals']['trained_tokens']))"); STEP=$(echo "$J" | python3 -I -c "import sys,json; print(json.load(sys.stdin)['training']['step'])")
[ "$TRAINED" -gt 0 ] && [ $((TRAINED % (8*32))) = 0 ] && ok "trained tokens: $TRAINED = a whole number of steps of 8 x 32 tokens (step $STEP)" || bad "trained tokens $TRAINED (step $STEP)"
echo "== the totals survive a restart of the node (and with it the leader)"
$T ctl $API train off > /dev/null 2>&1; sleep 8; kill ${NP[1]}; for i in $(seq 1 60); do kill -0 ${NP[1]} 2>/dev/null || break; sleep 1; done; sleep 2
for p in $(ps -eo pid,args | grep "[s]ynczero master --dir $D/" | awk '{print $1}'); do kill $p 2>/dev/null; done; sleep 2
rm -f $D/n1/api.port; start; TRAINED2=$($T ctl $API status >/dev/null; curl -s http://$API/status | python3 -I -c "import sys,json; print(int(json.load(sys.stdin)['totals']['trained_tokens']))"); REQ2=$(curl -s http://$API/status | python3 -I -c "import sys,json; print(json.load(sys.stdin)['totals']['requests'])")
[ "$TRAINED2" -ge $((TRAINED - 8*32*10)) ] && [ "$TRAINED2" -gt 0 ] && ok "after the restart: $TRAINED2 tokens trained (before: $TRAINED; the last 30 s before a stop are not saved)" || bad "after the restart: $TRAINED2 (before: $TRAINED)"
[ "$REQ2" -ge 1 ] && ok "and $REQ2 requests served are still counted" || bad "requests after the restart: $REQ2"
echo; [ $fail = 0 ] && echo "PASS: the status shows the size of the network, the totals and the rates; the totals survive a restart" || { echo "FAIL"; exit 1; }
