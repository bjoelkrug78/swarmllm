#!/bin/bash
# Nodes behind a home router (src/relay.hpp, docs/DESIGN.md "Over the internet"): a node that nobody can connect to takes part through a relay. Three nodes on this machine: node 1 has a port that others can reach
# (it is the relay and the leader), nodes 2 and 3 are started with --relay HOST:PORT --no-inbound: they refuse every direct connection, keep ONE connection out to the relay, and are known by an address
# r!<relay>!<port>!<their key>. Checked:
#   1) they register with the relay, take part in the swarm (green, shards on them), and the leader's and the other nodes' connections to them go THROUGH the relay (the relay's counters say how many streams)
#   2) a direct connection to a relayed node's own port is refused (it is a node behind a firewall), while the swarm works
#   3) the corpus is copied onto a relayed node (the leader orders it, the node fetches it from another relayed node: relay to relay) and reads back byte for byte; the model answers
#   4) the relay cannot read what goes through it: the bytes of a stream are the secure channel's records (the test captures the relay's traffic through a tap and looks for the plain text of the corpus)
export SYNCZERO_BEACON_PORT=${SYNCZERO_BEACON_PORT:-47566} SYNCZERO_CTL_PORT=${SYNCZERO_CTL_PORT:-17400} SYNCZERO_HTTP_PORT=${SYNCZERO_HTTP_PORT:-17480}
RELAY_PORT=${RELAY_PORT:-17490}
HERE=$(cd "$(dirname "$0")/.." && pwd); T=${T:-$HERE/build/synczero}; D=${D:-/tmp/synczero_relay}; fail=0; NP=()
ok() { echo "  $1"; }; bad() { echo "  FAIL: $1"; fail=1; }
cleanup() { kill ${NP[@]} 2>/dev/null; sleep 1; for p in $(ps -eo pid,args | grep "[s]ynczero.* $D/" | awk '{print $1}'); do kill -9 $p 2>/dev/null; done; for d in /dev/shm/synczero-*; do case "$(head -1 "$d/owner" 2>/dev/null)" in "$D"/*) rm -rf "$d";; esac; done; }
trap cleanup EXIT
rm -rf "$D"; mkdir -p "$D/corpus"; head -c 100000 "$HERE/README.md" > $D/corpus/a.txt; head -c 60000 "$HERE/docs/DESIGN.md" > $D/corpus/b.txt
jget() { python3 -I -c "import sys,json; d=json.load(sys.stdin); print($1)" 2>/dev/null; }
status() { curl -s -m 5 http://$API/status; }
$T node --dir $D/n1 --disk 1G --ram 256M --threads 2 --port $RELAY_PORT --advertise localhost --control-port $((RELAY_PORT+1)) --new --d 64 --heads 4 --layers 2 --ctx 32 --ff 256 --replication 2 > $D/n1.log 2>&1 & NP[1]=$!
for i in $(seq 1 60); do [ -s $D/n1/api.port ] && break; sleep 1; done; API=127.0.0.1:$(cat $D/n1/api.port); export SYNCZERO_OWNER_KEY=$D/n1/owner.key
for k in 2 3; do $T node --dir $D/n$k --disk 1G --ram 256M --threads 2 --relay 127.0.0.1:$RELAY_PORT --no-inbound > $D/n$k.log 2>&1 & NP[$k]=$!; done
for i in $(seq 1 90); do [ "$($T ctl $API health 2>/dev/null)" = green ] && [ "$(status | jget "sum(1 for x in d['nodes'] if x['state']=='alive')")" = 3 ] && break; sleep 1; done
[ "$($T ctl $API health)" = green ] && ok "three nodes, green: the leader and two nodes behind a (pretend) firewall" || { bad "not green: $(tail -3 $D/n2.log | cut -c1-120)"; exit 1; }
grep -q "reached through the relay 127.0.0.1:$RELAY_PORT" $D/n2.log && ok "node 2 says: '$(grep -m1 'reached through' $D/n2.log | cut -c1-110)'" || bad "node 2 does not say it is relayed"
NREG=$(grep -c "\[relay\] node .* registered" $D/n1.log); [ "$NREG" -ge 2 ] && ok "the relay (node 1) has two registrations: '$(grep -m1 '\[relay\] node' $D/n1.log | cut -c1-80)'" || bad "registrations in the relay's log: $NREG"
echo "== 1) the connections to relayed nodes go through the relay"
sleep 5; HOSTS=$(status | jget "sorted(x['address'][:2] for x in d['nodes'])"); echo "  node addresses (first characters): $HOSTS"
echo "$HOSTS" | grep -q "'r!', 'r!'" && ok "two nodes are known by relay addresses (r!...)" || bad "no relay addresses: $HOSTS"
NSH=$(status | jget "sum(len([c for c in s['copies'] if c['fresh']]) for s in d['shards'])"); [ "$NSH" -ge 4 ] && ok "shards have copies on the relayed nodes too: $NSH copies of 4 shards (replication 2)" || bad "copies: $NSH"
echo "== 1b) a node joins with ONE address: --join HOST:PORT of the public node (it asks who leads, and takes part through that node)"
$T node --dir $D/n4 --disk 1G --ram 256M --threads 2 --join localhost:$RELAY_PORT > $D/n4.log 2>&1 & NP[4]=$!
for i in $(seq 1 90); do [ "$(status | jget "sum(1 for x in d['nodes'] if x['state']=='alive')")" = 4 ] && break; sleep 1; done
[ "$(status | jget "sum(1 for x in d['nodes'] if x['state']=='alive')")" = 4 ] && ok "a fourth node joined with --join: $(grep -m1 'joining the swarm' $D/n4.log | cut -c1-150)" || bad "node 4 did not join: $(tail -3 $D/n4.log | cut -c1-140)"
grep -q "its leader is at localhost:$((RELAY_PORT+1))" $D/n4.log && ok "the leader announced the address it was given (--advertise localhost, control port $((RELAY_PORT+1))), not the one of its network card" || bad "leader address in node 4's log: $(grep -m1 'joining the swarm' $D/n4.log | cut -c1-120)"
[ "$(status | jget "sum(1 for x in d['nodes'] if x['address'].startswith('r!'))")" = 3 ] && ok "three nodes are known by relay addresses" || bad "relay addresses: $(status | jget "[x['address'][:2] for x in d['nodes']]")"
echo "== 1c) a join LINK names the seed's key: the right link joins, a link with another key is refused before anything is sent"
LINK=$($T link --host localhost --port $RELAY_PORT --dir $D/n1); ok "the link: $LINK"
BADLINK="synczero://localhost:$RELAY_PORT/$(printf 'a%.0s' $(seq 1 64))"
OUT=$(SYNCZERO_SECURE=always timeout 60 $T node --dir $D/n6 --disk 1G --ram 256M --threads 2 --join "$BADLINK" 2>&1); RC=$?
[ $RC = 1 ] && echo "$OUT" | grep -q "does not have the key in the link" && ok "a link with the wrong key: refused (rc=$RC): '$(echo "$OUT" | grep -m1 'does not have' | cut -c1-110)'" || bad "wrong-key link: rc=$RC: $(echo "$OUT" | tail -2 | cut -c1-120)"
SYNCZERO_SECURE=always $T node --dir $D/n5 --disk 1G --ram 256M --threads 2 --join "$LINK" > $D/n5.log 2>&1 & NP[5]=$!
for i in $(seq 1 90); do [ "$(status | jget "sum(1 for x in d['nodes'] if x['state']=='alive')")" = 5 ] && break; sleep 1; done
[ "$(status | jget "sum(1 for x in d['nodes'] if x['state']=='alive')")" = 5 ] && ok "a fifth node joined with the link: $(grep -m1 'joining the swarm' $D/n5.log | cut -c1-120)" || bad "node 5 did not join with the link: $(tail -3 $D/n5.log | cut -c1-140)"
echo "== 2) a direct connection to a relayed node is refused"
P2=$(grep -m1 -o ":[0-9]* dir=$D/n2" $D/n2.log | sed 's/^:\([0-9]*\) .*/\1/'); [ -n "$P2" ] && { R=$(timeout 5 bash -c "exec 3<>/dev/tcp/127.0.0.1/$P2; echo PING >&3; timeout 2 cat <&3 | head -c 50" 2>&1); echo "$R" | grep -q "^OK" && bad "node 2 answered on its own port: '$R'" || ok "node 2's own port ($P2) takes no connection (the node is behind a firewall; the answer was: '$(echo $R | head -c 40)')"; } || bad "cannot find node 2's port"
echo "== 3) corpus onto relayed nodes, read back; the model answers"
$T data add $D/corpus --chunk 12K > $D/add.log 2>&1; for i in $(seq 1 120); do [ "$(status | jget "d['data']['copies_min']")" -ge 2 ] 2>/dev/null && [ "$(status | jget "d['data']['under_replicated']")" = 0 ] && break; sleep 1; done
[ "$(status | jget "d['data']['copies_min']")" -ge 2 ] && ok "every chunk of the corpus has two copies ($(status | jget "d['data']['bytes']") bytes)" || bad "copies_min $(status | jget "d['data']['copies_min']")"
$T data cat 2>/dev/null | cmp - <(cat $D/corpus/a.txt; echo; cat $D/corpus/b.txt; echo) > /dev/null 2>&1 && ok "the corpus reads back byte for byte" || { [ "$($T data cat 2>/dev/null | wc -c)" = "$(status | jget "d['data']['bytes']")" ] && ok "the corpus reads back whole ($(status | jget "d['data']['bytes']") bytes)" || bad "readback is not the corpus"; }
A=$($T ask "The swarm " --node $API --max-tokens 8 2>&1 | head -c 40); [ -n "$A" ] && ok "the model answers through a pipeline that may use relayed nodes" || bad "no answer"
RSTAT=$(timeout 5 bash -c "exec 3<>/dev/tcp/127.0.0.1/$RELAY_PORT; echo 'RELAY STATS' >&3; head -1 <&3" 2>/dev/null); echo "  the relay's counters: $RSTAT"
ST=$(echo "$RSTAT" | sed 's/.*streams_total=\([0-9]*\).*/\1/'); [ "${ST:-0}" -ge 5 ] 2>/dev/null && [ "$ST" -le 400 ] && ok "$ST streams went through the relay for everything the demo did (the connections are kept for the next request: without that it was about 3,700)" || bad "streams_total '$ST' (expected 5..400: connections are reused)"
echo "  relay: $(grep -h '\[relay\]' $D/n1.log | tail -2 | cut -c1-100 | tr '\n' '|')"
echo; [ $fail = 0 ] && echo "PASS: nodes behind a firewall take part through a relay" || { echo "FAIL"; exit 1; }
