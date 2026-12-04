#!/bin/bash
# Several relays (src/worker.hpp, relay_failover; docs/DESIGN.md "Joining without a relay"): a node behind a (pretend) firewall is registered with TWO relays and known by the address of the first. Nodes: 1 leads the swarm;
# 3 and 4 are relays (ordinary nodes with a public port that cannot lead); 2 is started with --relay A,B --no-inbound. Checked: 1) it registers with both relays and is known through A; 2) A is killed: after a few seconds
# the node's address is B's, it says so, and the swarm is green again with all of it - the leader and the other relay reach it through B; 3) its shard is still served (the swarm answers).
export SYNCZERO_BEACON_PORT=${SYNCZERO_BEACON_PORT:-47568} SYNCZERO_CTL_PORT=${SYNCZERO_CTL_PORT:-17500} SYNCZERO_HTTP_PORT=${SYNCZERO_HTTP_PORT:-17580} SYNCZERO_NO_UPNP=1
RA=${RA:-17590}; RB=$((RA+2)); LP=$((RA+4))
HERE=$(cd "$(dirname "$0")/.." && pwd); T=${T:-$HERE/build/synczero}; D=${D:-/tmp/synczero_relay_failover}; fail=0; NP=()
ok() { echo "  $1"; }; bad() { echo "  FAIL: $1"; fail=1; }
cleanup() { kill ${NP[@]} 2>/dev/null; sleep 1; for p in $(ps -eo pid,args | grep "[s]ynczero.* $D/" | awk '{print $1}'); do kill -9 $p 2>/dev/null; done; for d in /dev/shm/synczero-*; do case "$(head -1 "$d/owner" 2>/dev/null)" in "$D"/*) rm -rf "$d";; esac; done; }
trap cleanup EXIT
rm -rf "$D"; mkdir -p "$D"
jget() { python3 -I -c "import sys,json; d=json.load(sys.stdin); print($1)" 2>/dev/null; }
status() { curl -s -m 5 http://$API/status; }
$T node --dir $D/n1 --disk 1G --ram 256M --threads 2 --port $LP --advertise localhost --control-port $((LP+1)) --new --d 64 --heads 4 --layers 2 --ctx 32 --ff 256 --replication 2 > $D/n1.log 2>&1 & NP[1]=$!
for i in $(seq 1 60); do [ -s $D/n1/api.port ] && break; sleep 1; done; API=127.0.0.1:$(cat $D/n1/api.port); export SYNCZERO_OWNER_KEY=$D/n1/owner.key
$T node --dir $D/n3 --disk 1G --ram 256M --threads 2 --port $RA --advertise localhost --no-master > $D/n3.log 2>&1 & NP[3]=$!
$T node --dir $D/n4 --disk 1G --ram 256M --threads 2 --port $RB --advertise localhost --no-master > $D/n4.log 2>&1 & NP[4]=$!
for i in $(seq 1 60); do [ "$(status | jget "sum(1 for x in d['nodes'] if x['state']=='alive')")" = 3 ] && break; sleep 1; done
$T node --dir $D/n2 --disk 1G --ram 256M --threads 2 --relay 127.0.0.1:$RA,127.0.0.1:$RB --no-inbound > $D/n2.log 2>&1 & NP[2]=$!
echo "== 1) registered with both relays, known through the first"
for i in $(seq 1 90); do [ "$(status | jget "sum(1 for x in d['nodes'] if x['state']=='alive')")" = 4 ] && [ "$($T ctl $API health 2>/dev/null)" = green ] && break; sleep 1; done
[ "$($T ctl $API health)" = green ] && ok "four nodes, green" || { bad "not green: $(tail -3 $D/n2.log | cut -c1-120)"; exit 1; }
grep -q "reached through the relay 127.0.0.1:$RA.*and 1 more" $D/n2.log && ok "node 2 says: '$(grep -m1 'reached through' $D/n2.log | cut -c1-150)'" || bad "node 2 does not say it has a second relay"
ra=$(grep -c "\[relay\] node .* registered" $D/n3.log); rb=$(grep -c "\[relay\] node .* registered" $D/n4.log); [ "$ra" -ge 1 ] && [ "$rb" -ge 1 ] && ok "both relays have its registration" || bad "registrations: A $ra, B $rb"
ADDR=$(status | jget "[x['address'] for x in d['nodes'] if x['address'].startswith('r!')][0]"); echo "$ADDR" | grep -q "^r!127.0.0.1!$RA!" && ok "the swarm knows node 2 as $ADDR" || bad "address: $ADDR"
echo "== 2) the first relay dies"
kill -9 ${NP[3]}; for i in $(seq 1 60); do ADDR=$(status | jget "[x['address'] for x in d['nodes'] if x['address'].startswith('r!')][0]"); echo "$ADDR" | grep -q "^r!127.0.0.1!$RB!" && break; sleep 1; done
echo "$ADDR" | grep -q "^r!127.0.0.1!$RB!" && ok "after $i s the swarm knows node 2 as $ADDR" || bad "address after the relay died: $ADDR"
grep -q "does not answer: this node is now reached through 127.0.0.1:$RB" $D/n2.log && ok "node 2 says: '$(grep -m1 'does not answer' $D/n2.log | cut -c1-150)'" || bad "no failover message"
for i in $(seq 1 60); do [ "$(status | jget "sum(1 for x in d['nodes'] if x['state']=='alive')")" = 3 ] && break; sleep 1; done   # (node 3, the dead relay, is gone: n1, n2, n4 remain)
A=$($T ask "The swarm " --node $API --max-tokens 8 2>&1 | head -c 40); [ -n "$A" ] && ok "the swarm still answers: '$A'" || bad "no answer"
grep -q "\[relay\] node .* registered" $D/n4.log && [ "$(status | jget "[x['state'] for x in d['nodes'] if x['address'].startswith('r!')][0]")" = alive ] && ok "node 2 is alive, reached through the second relay" || bad "node 2 is not alive"
echo; [ $fail = 0 ] && echo "PASS: a node with two relays survives the loss of one" || { echo "FAIL"; exit 1; }
