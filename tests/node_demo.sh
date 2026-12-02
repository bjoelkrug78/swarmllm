#!/bin/bash
# There is ONE kind of node. It stores shards, computes, may take the master role, serves the dashboard and answers the API. Nothing here uses `cluster-init` or the
# `master` command: the first node CREATES the swarm (`node --new NAME`), every other node only says what it offers and finds the swarm on the network.
#   1) four nodes: every one of them shows the dashboard and gives the same answers; the model can be used from the command line (`ask`) through any of them
#   2) the node that created the swarm (and leads it) is killed: another leads, every remaining node still shows the dashboard and answers alike
#   3) the creator is started again with the same command: it JOINS (it does not create a second swarm)
#   4) the whole swarm is stopped and ONE node (not the creator) is started: it resumes the swarm by itself from the state it holds; the others rejoin; same answers
export SWARMLLM_BEACON_PORT=${SWARMLLM_BEACON_PORT:-47314}   # a private beacon port: never mix with a real swarm on this network
HERE=$(cd "$(dirname "$0")/.." && pwd); T=${T:-$HERE/build/swarmllm}; D=${D:-/tmp/swarm_nodes}; NAME=node-test
fail=0; NP=(); PIDS=""
ok() { echo "  $1"; }; bad() { echo "  FAIL: $1"; fail=1; }
rm -rf "$D"; mkdir -p "$D"
cleanup() { kill ${NP[@]} 2>/dev/null; sleep 0.3; for p in $(pgrep -f "[s]warmllm master .*--child"); do kill -9 $p 2>/dev/null; done; for d in /dev/shm/swarmllm-*; do case "$(head -1 "$d/owner" 2>/dev/null)" in "$D"/*) rm -rf "$d";; esac; done; }
trap cleanup EXIT
node() {  # node N [flags]: start node N (its data directory is $D/nN); only its quotas, and for the first one the model to create
  $T node --dir $D/n$1 --disk 1G --ram 256M --threads 2 "${@:2}" > $D/n$1.log 2>&1 & NP[$1]=$!
}
create() { node 1 --new $NAME --d 64 --heads 4 --layers 3 --ctx 32 --replication 2; }
port() { for i in $(seq 1 100); do [ -s $D/n$1/api.port ] && { cat $D/n$1/api.port; return; }; sleep 0.1; done; }
green_at() { for i in $(seq 1 ${2:-90}); do [ "$($T ctl 127.0.0.1:$1 health 2>/dev/null)" = green ] && return 0; sleep 1; done; return 1; }
nodes_alive() { curl -s -m 5 http://127.0.0.1:$1/status | python3 -I -c 'import sys,json; d=json.load(sys.stdin); print(d["nodes_alive"])' 2>/dev/null; }
swarm_id() { curl -s -m 5 http://127.0.0.1:$1/status | python3 -I -c 'import sys,json; print(json.load(sys.stdin)["master"]["swarm_id"])' 2>/dev/null; }
say() { curl -s -m 60 "http://127.0.0.1:$1/v1/messages" -d '{"max_tokens":30,"temperature":0,"messages":[{"role":"user","content":"hello swarm"}]}' | python3 -I -c 'import sys,json; sys.stdout.write(json.load(sys.stdin)["content"][0]["text"])' 2>/dev/null; }
masters() { pgrep -f "[s]warmllm master .*--child" | wc -l; }
dash() { code=$(curl -s -m 10 -o $D/dash.html -w '%{http_code}' http://127.0.0.1:$1/ui); [ "$code" = 200 ] && grep -q "swarmllm" $D/dash.html; }   # the dashboard page

echo "== 1) four nodes, started with one command each"
create; P1=$(port 1)
for i in 2 3 4; do node $i; done
for i in 2 3 4; do port $i > /dev/null; done
grep -q "creating '$NAME'" $D/n1.log && ok "node 1 found no swarm and created '$NAME': $(grep -m1 "creating" $D/n1.log | cut -c1-110)..." || bad "node 1 did not create the swarm: $(tail -2 $D/n1.log | tr '\n' ' ' | cut -c1-200)"
green_at $P1 120 && ok "the swarm is green with $(nodes_alive $P1) nodes (nodes 2-4 found it on the network by themselves)" || bad "not green: $(tail -3 $D/n2.log | tr '\n' ' ' | cut -c1-200)"
[ "$(masters)" = 1 ] && ok "exactly one master role is running (inside node 1)" || bad "master roles running: $(masters)"
SID=$(swarm_id $P1); A=$(say $P1); [ -n "$A" ] && ok "answer: '$(echo "$A" | cut -c1-30)'" || bad "no answer"
for i in 1 2 3 4; do p=$(port $i)
  if dash $p; then ok "node $i shows the dashboard (http://127.0.0.1:$p/ui)"; else bad "node $i does not show the dashboard"; fi
  [ "$(swarm_id $p)" = "$SID" ] && [ "$(say $p)" = "$A" ] || bad "node $i shows another swarm or answers differently"
done
ok "all four nodes show the same swarm ($(echo $SID | cut -c1-8)) and give the same answer through their own API"
X=$($T ask "Hello" --node 127.0.0.1:$(port 2) --max-tokens 40 --temperature 0 | head -c 300); Y=$($T ask "Hello" --node 127.0.0.1:$(port 4) --max-tokens 40 --temperature 0 | head -c 300)
[ -n "$X" ] && [ "$X" = "$Y" ] && ok "command line: swarmllm ask through node 2 and through node 4 gives the same text: '$(echo "$X" | tr '\n' ' ' | cut -c1-50)'" || bad "ask differs or is empty ('$X' vs '$Y')"
C1=$($T ask "hello swarm" --chat --node 127.0.0.1:$(port 3) --max-tokens 30 --temperature 0); [ "$C1" = "$A" ] && ok "swarmllm ask --chat gives exactly the API's answer" || bad "ask --chat '$C1' differs from the API's '$A'"
CH=$(printf 'hello swarm\n/quit\n' | $T chat --node 127.0.0.1:$(port 1) --max-tokens 30 --temperature 0 | tr -d '\n'); [ -n "$CH" ] && ok "swarmllm chat works (piped): '$(echo "$CH" | cut -c1-40)'" || bad "chat printed nothing"

echo; echo "== 2) the node that created the swarm (and leads it) is killed"
kill -9 ${NP[1]}; sleep 1
for i in $(seq 1 90); do [ "$(masters)" = 1 ] && [ -n "$(curl -s -m 2 http://127.0.0.1:$(port 2)/health 2>/dev/null)" ] && green_at $(port 2) 1 && break; sleep 1; done
green_at $(port 2) 60 && ok "another node leads now and the swarm is green again with $(nodes_alive $(port 2)) nodes" || bad "not green after the creator was killed"
[ "$(masters)" = 1 ] && ok "exactly one master role is running" || bad "master roles running: $(masters)"
for i in 2 3 4; do p=$(port $i); if dash $p && [ "$(say $p)" = "$A" ]; then :; else bad "node $i: dashboard or answer broken after the failover"; fi; done
ok "nodes 2, 3 and 4 still show the dashboard and answer exactly as before"

echo; echo "== 3) the creator is started again with the very same command"
create; for i in $(seq 1 60); do grep -qE "found swarm|creating" $D/n1.log && break; sleep 1; done
grep -q "found swarm" $D/n1.log && ! grep -q "creating" $D/n1.log && ok "it found the existing swarm and joined it ($(grep -m1 'found swarm' $D/n1.log | cut -c1-80))" || bad "it did not join: $(grep -E 'found swarm|creating' $D/n1.log | head -2 | cut -c1-100)"
P1=$(port 1); green_at $P1 90 && [ "$(nodes_alive $P1)" = 4 ] && [ "$(swarm_id $P1)" = "$SID" ] && ok "four nodes again, one swarm ($(echo $SID | cut -c1-8))" || bad "after the restart: $(nodes_alive $P1) nodes, swarm $(swarm_id $P1)"

echo; echo "== 4) every node is stopped; then ONE of them (node 3, not the creator) is started again"
for i in 1 2 3 4; do kill -9 ${NP[$i]} 2>/dev/null; done; sleep 1; for p in $(pgrep -f "[s]warmllm master .*--child"); do kill -9 $p 2>/dev/null; done; sleep 1
node 3
for i in $(seq 1 120); do grep -q "ELECTED master" $D/n3.log && break; sleep 1; done
grep -q "no swarm announces itself, but this node holds the state" $D/n3.log && grep -q "ELECTED master" $D/n3.log && ok "node 3 found nobody leading, took the swarm's state it holds and led it again" || bad "node 3 did not resume the swarm: $(tail -3 $D/n3.log | tr '\n' ' ' | cut -c1-200)"
for i in 1 2 4; do node $i; done
P3=$(port 3); green_at $P3 120 && [ "$(nodes_alive $P3)" = 4 ] && ok "the other nodes rejoined: green with 4 nodes" || bad "not green with 4 nodes after the restart ($(nodes_alive $P3) alive)"
[ "$(swarm_id $P3)" = "$SID" ] && ok "it is the same swarm ($(echo $SID | cut -c1-8)), with its model intact" || bad "another swarm id"
for i in 1 2 3 4; do p=$(port $i); if dash $p && [ "$(say $p)" = "$A" ]; then :; else bad "node $i: dashboard or answer broken after the full restart"; fi; done
ok "every node shows the dashboard and gives the answer it gave before everything was stopped"
[ $fail = 0 ] && echo "PASS: there is one kind of node" || { echo "FAIL"; exit 1; }
