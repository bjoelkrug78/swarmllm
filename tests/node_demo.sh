#!/bin/bash
# There is ONE kind of node. It stores shards, computes, may take the master role, serves the dashboard and answers the API. Nothing here uses `cluster-init` or the
# `master` command: the first node CREATES the swarm (`node --new`), every other node only says what it offers and finds the swarm on the network.
#   1) four nodes: every one of them shows the dashboard and gives the same answers; the model can be used from the command line (`ask`) through any of them - and only through a node:
#      on a machine that runs none, `ask` has nothing to talk to
#   2) the node that created the swarm (and leads it) is killed: another leads, every remaining node still shows the dashboard and answers alike
#   3) the creator is started again with the same command: it JOINS (it does not create a second swarm)
#   4) the whole swarm is stopped and ONE node (not the creator) is started: it resumes the swarm by itself from the state it holds; the others rejoin; same answers
#   5) there is only ONE swarm: --new next to a running swarm is refused; when two swarms announce themselves nodes and clients refuse to choose; a node whose directory belongs
#      to the swarm will not join another one (its shards would be overwritten)
export SYNCZERO_BEACON_PORT=${SYNCZERO_BEACON_PORT:-47314}   # a private beacon port: never mix with a real swarm on this network
export SYNCZERO_NO_INT8=1   # (this demo checks that the same swarm gives the same answer before and after a full restart: the int8 serving copies (made in the background) could change which precision answers)
HERE=$(cd "$(dirname "$0")/.." && pwd); T=${T:-$HERE/build/synczero}; D=${D:-/tmp/swarm_nodes}
fail=0; NP=(); PIDS=""; OP=""
ok() { echo "  $1"; }; bad() { echo "  FAIL: $1"; fail=1; }
rm -rf "$D"; mkdir -p "$D"
cleanup() { kill ${NP[@]} $OP 2>/dev/null; sleep 0.3; for p in $(pgrep -f "[s]ynczero master --dir $D.*--child"); do kill -9 $p 2>/dev/null; done; for d in /dev/shm/synczero-*; do case "$(head -1 "$d/owner" 2>/dev/null)" in "$D"/*) rm -rf "$d";; esac; done; }
trap cleanup EXIT
node() {  # node N [flags]: start node N (its data directory is $D/nN); only its quotas, and for the first one the model to create
  $T node --dir $D/n$1 --disk 1G --ram 256M --threads 2 "${@:2}" > $D/n$1.log 2>&1 & NP[$1]=$!
}
create() { node 1 --new --d 64 --heads 4 --layers 3 --ctx 32 --replication 2; }
port() { for i in $(seq 1 100); do [ -s $D/n$1/api.port ] && { cat $D/n$1/api.port; return; }; sleep 0.1; done; }
green_at() { for i in $(seq 1 ${2:-90}); do [ "$($T ctl 127.0.0.1:$1 health 2>/dev/null)" = green ] && return 0; sleep 1; done; return 1; }
nodes_alive() { curl -s -m 5 http://127.0.0.1:$1/status | python3 -I -c 'import sys,json; d=json.load(sys.stdin); print(d["nodes_alive"])' 2>/dev/null; }
swarm_id() { curl -s -m 5 http://127.0.0.1:$1/status | python3 -I -c 'import sys,json; print(json.load(sys.stdin)["master"]["swarm_id"])' 2>/dev/null; }
say() { curl -s -m 60 "http://127.0.0.1:$1/v1/messages" -d '{"max_tokens":30,"temperature":0,"messages":[{"role":"user","content":"hello swarm"}]}' | python3 -I -c 'import sys,json; sys.stdout.write(json.load(sys.stdin)["content"][0]["text"])' 2>/dev/null; }
masters() { pgrep -f "[s]ynczero master --dir $D.*--child" | wc -l; }
dash() { code=$(curl -s -m 10 -o $D/dash.html -w '%{http_code}' http://127.0.0.1:$1/ui); [ "$code" = 200 ] && grep -q "synczero" $D/dash.html; }   # the dashboard page

echo "== 1) four nodes, started with one command each"
create; P1=$(port 1)
for i in 2 3 4; do node $i; done
for i in 2 3 4; do port $i > /dev/null; done
grep -q "creating it" $D/n1.log && ok "node 1 found no swarm and created it: $(grep -m1 "creating" $D/n1.log | cut -c1-110)..." || bad "node 1 did not create the swarm: $(tail -2 $D/n1.log | tr '\n' ' ' | cut -c1-200)"
green_at $P1 120 && ok "the swarm is green with $(nodes_alive $P1) nodes (nodes 2-4 found it on the network by themselves)" || bad "not green: $(tail -3 $D/n2.log | tr '\n' ' ' | cut -c1-200)"
[ "$(masters)" = 1 ] && ok "exactly one master role is running (inside node 1)" || bad "master roles running: $(masters)"
SID=$(swarm_id $P1); A=$(say $P1); [ -n "$A" ] && ok "answer: '$(echo "$A" | cut -c1-30)'" || bad "no answer"
for i in 1 2 3 4; do p=$(port $i)
  if dash $p; then ok "node $i shows the dashboard (http://127.0.0.1:$p/ui)"; else bad "node $i does not show the dashboard"; fi
  [ "$(swarm_id $p)" = "$SID" ] && [ "$(say $p)" = "$A" ] || bad "node $i shows another swarm or answers differently"
done
ok "all four nodes show the same swarm ($(echo $SID | cut -c1-8)) and give the same answer through their own API"
X=$($T ask "Hello" --node 127.0.0.1:$(port 2) --max-tokens 40 --temperature 0 | head -c 300); Y=$($T ask "Hello" --node 127.0.0.1:$(port 4) --max-tokens 40 --temperature 0 | head -c 300)
[ -n "$X" ] && [ "$X" = "$Y" ] && ok "command line: synczero ask through node 2 and through node 4 gives the same text: '$(echo "$X" | tr '\n' ' ' | cut -c1-50)'" || bad "ask differs or is empty ('$X' vs '$Y')"
C1=$($T ask "hello swarm" --chat --node 127.0.0.1:$(port 3) --max-tokens 30 --temperature 0); [ "$C1" = "$A" ] && ok "synczero ask --chat gives exactly the API's answer" || bad "ask --chat '$C1' differs from the API's '$A'"
CH=$(printf 'hello swarm\n/quit\n' | $T chat --node 127.0.0.1:$(port 1) --max-tokens 30 --temperature 0 | tr -d '\n'); [ -n "$CH" ] && ok "synczero chat works (piped): '$(echo "$CH" | cut -c1-40)'" || bad "chat printed nothing"
mkdir -p $D/nohome; OUT=$(HOME=$D/nohome $T ask "hello" 2>&1); RC=$?
[ $RC != 0 ] && echo "$OUT" | grep -q "no node of the swarm is running on this machine" && ok "on a machine that runs no node there is nothing to ask: '$(echo "$OUT" | head -1 | cut -c1-90)...' (the swarm is used by running a node of it)" || bad "ask without a node on this machine: rc $RC '$OUT'"

echo; echo "== 2) the node that created the swarm (and leads it) is killed"
kill -9 ${NP[1]}; sleep 1
for i in $(seq 1 90); do [ "$(masters)" = 1 ] && [ -n "$(curl -s -m 2 http://127.0.0.1:$(port 2)/health 2>/dev/null)" ] && green_at $(port 2) 1 && break; sleep 1; done
green_at $(port 2) 60 && ok "another node leads now and the swarm is green again with $(nodes_alive $(port 2)) nodes" || bad "not green after the creator was killed"
[ "$(masters)" = 1 ] && ok "exactly one master role is running" || bad "master roles running: $(masters)"
for i in 2 3 4; do p=$(port $i); if dash $p && [ "$(say $p)" = "$A" ]; then :; else bad "node $i: dashboard or answer broken after the failover"; fi; done
ok "nodes 2, 3 and 4 still show the dashboard and answer exactly as before"

echo; echo "== 3) the creator is started again with the very same command"
create; for i in $(seq 1 60); do grep -qE "found the swarm|creating" $D/n1.log && break; sleep 1; done
grep -q "found the swarm" $D/n1.log && ! grep -q "creating" $D/n1.log && ok "it found the existing swarm and joined it ($(grep -m1 'found the swarm' $D/n1.log | cut -c1-80)): its directory belongs to the swarm, so --new is not a second swarm" || bad "it did not join: $(grep -E 'found the swarm|creating' $D/n1.log | head -2 | cut -c1-100)"
P1=$(port 1); green_at $P1 90 && [ "$(nodes_alive $P1)" = 4 ] && [ "$(swarm_id $P1)" = "$SID" ] && ok "four nodes again, one swarm ($(echo $SID | cut -c1-8))" || bad "after the restart: $(nodes_alive $P1) nodes, swarm $(swarm_id $P1)"

echo; echo "== 4) every node is stopped; then ONE of them (node 3, not the creator) is started again"
for i in 1 2 3 4; do kill -9 ${NP[$i]} 2>/dev/null; done; sleep 1; for p in $(pgrep -f "[s]ynczero master --dir $D.*--child"); do kill -9 $p 2>/dev/null; done; sleep 1
node 3
for i in $(seq 1 120); do grep -q "ELECTED master" $D/n3.log && break; sleep 1; done
grep -q "no swarm announces itself, but this node holds the state" $D/n3.log && grep -q "ELECTED master" $D/n3.log && ok "node 3 found nobody leading, took the swarm's state it holds and led it again" || bad "node 3 did not resume the swarm: $(tail -3 $D/n3.log | tr '\n' ' ' | cut -c1-200)"
for i in 1 2 4; do node $i; done
P3=$(port 3); green_at $P3 120 && [ "$(nodes_alive $P3)" = 4 ] && ok "the other nodes rejoined: green with 4 nodes" || bad "not green with 4 nodes after the restart ($(nodes_alive $P3) alive)"
[ "$(swarm_id $P3)" = "$SID" ] && ok "it is the same swarm ($(echo $SID | cut -c1-8)), with its model intact" || bad "another swarm id"
for i in 1 2 3 4; do p=$(port $i); if dash $p && [ "$(say $p)" = "$A" ]; then :; else bad "node $i: dashboard or answer broken after the full restart"; fi; done
ok "every node shows the dashboard and gives the answer it gave before everything was stopped"
echo; echo "== 5) there is only ONE swarm"
OUT=$(timeout 60 $T node --dir $D/n5 --disk 1G --ram 256M --threads 2 --new --d 64 --heads 4 --layers 3 --ctx 32 2>&1); RC=$?
[ $RC = 2 ] && echo "$OUT" | grep -q "only ONE swarm" && ok "--new next to a running swarm is refused: '$(echo "$OUT" | grep -m1 'only ONE' | cut -c1-100)...'" || bad "a second swarm was not refused: rc $RC '$(echo "$OUT" | tail -2 | tr '\n' ' ' | cut -c1-200)'"
[ ! -e $D/n5/master-state ] && [ ! -e $D/n5/owner.key ] && ok "and nothing was created: no state and no owner key in that directory" || bad "the refused node left a swarm behind"
# a second swarm that announces itself (a dedicated master made the old way): nobody guesses which one is meant
$T cluster-init --dir $D/other --d 64 --heads 4 --layers 3 --ctx 32 --no-owner > /dev/null 2>&1
$T master --dir $D/other --port 7010 --http 7090 > $D/other.log 2>&1 & OP=$!; sleep 4
OUT=$(timeout 60 $T node --dir $D/n6 --disk 1G --ram 256M --threads 2 2>&1); RC=$?
[ $RC = 2 ] && echo "$OUT" | grep -q "more than one swarm" && ok "with two swarms announcing, a new node refuses to choose: '$(echo "$OUT" | grep -m1 'more than one' | cut -c1-110)...'" || bad "a node chose between two swarms: rc $RC '$(echo "$OUT" | tail -1 | cut -c1-150)'"
$T leader 2>&1 | grep -q "more than one swarm" && ok "synczero leader warns that there must be only one" || bad "leader did not warn"
# a node of the first swarm pointed at the other swarm's leader must not become part of it
kill -9 ${NP[4]} 2>/dev/null; sleep 1; BEFORE=$(ls $D/n4/shards | md5sum)
OUT=$(timeout 60 $T node --dir $D/n4 --disk 1G --ram 256M --threads 2 --master 127.0.0.1:7010 2>&1); RC=$?
[ $RC = 2 ] && echo "$OUT" | grep -q "leads a different swarm" && [ "$(ls $D/n4/shards | md5sum)" = "$BEFORE" ] && ok "a node of this swarm refuses to join the other one, and its shards are untouched: '$(echo "$OUT" | grep -m1 'different swarm' | cut -c1-120)...'" || bad "the node joined another swarm or touched its shards: rc $RC '$(echo "$OUT" | tail -2 | tr '\n' ' ' | cut -c1-200)'"
[ $fail = 0 ] && echo "PASS: there is one kind of node, and one swarm" || { echo "FAIL"; exit 1; }
