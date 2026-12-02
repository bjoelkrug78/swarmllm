#!/bin/bash
# One swarm computes with ONE class of build (src/numerics.hpp): measured, builds of the same source for another instruction set or compiler end a training run in other bits, so replicas that
# mix them would drift apart. Every node says its class with its heartbeat; the leader remembers the swarm's (the first node's) and refuses a node of another class, saying which build to use.
# A node is started that pretends to be a build of another class (SWARMLLM_NUMERICS_CLASS): it is refused, and a node of the right class still joins.
export SWARMLLM_BEACON_PORT=${SWARMLLM_BEACON_PORT:-47327}   # a private beacon port: never mix with a real swarm on this network
HERE=$(cd "$(dirname "$0")/.." && pwd); T=${T:-$HERE/build/swarmllm}; D=${D:-/tmp/swarm_numerics}
DIMS="--d 64 --heads 4 --layers 3 --ctx 32"; fail=0; NP=()
ok() { echo "  $1"; }; bad() { echo "  FAIL: $1"; fail=1; }
rm -rf "$D"; mkdir -p "$D"
cleanup() { kill ${NP[@]} 2>/dev/null; sleep 1; pkill -9 -f "[s]warmllm (node|master|dtrain) .*$D" 2>/dev/null; for d in /dev/shm/swarmllm-*; do case "$(head -1 "$d/owner" 2>/dev/null)" in "$D"/*) rm -rf "$d";; esac; done; }
trap cleanup EXIT
node() { $T node --dir $D/n$1 --disk 1G --ram 256M --threads 2 "${@:2}" > $D/n$1.log 2>&1 & NP[$1]=$!; }
port() { for i in $(seq 1 100); do [ -s $D/n$1/api.port ] && { cat $D/n$1/api.port; return; }; sleep 0.1; done; }
jget() { python3 -I -c "import sys,json; d=json.load(sys.stdin); print($1)" 2>/dev/null; }
status() { curl -s -m 5 http://127.0.0.1:$(cat $D/n$1/api.port)/status; }

V=$($T version); echo "$V" | grep -q "^swarmllm .* (computes with: " && ok "swarmllm version: $V" || bad "version: '$V'"
echo "== the first node sets the swarm's class; a node of another class is refused"
node 1 --new $DIMS --replication 2; port 1 > /dev/null
for i in $(seq 1 30); do [ "$(status 1 | jget "d['master']['numerics']")" != "" ] && break; sleep 1; done
CLASS=$(status 1 | jget "d['master']['numerics']"); [ "$CLASS" = "$(echo "$V" | sed 's/.*computes with: \(.*\))/\1/')" ] && ok "the swarm computes with builds of class $CLASS" || bad "the swarm's class: '$CLASS' (this build: '$V')"
SWARMLLM_NUMERICS_CLASS=clang14-x86_64-avx2-fma node 2; sleep 12
grep -q "ERR numerics: this swarm computes with builds of class $CLASS" $D/n2.log && ok "the other build is refused: '$(grep -m1 'ERR numerics' $D/n2.log | cut -c1-150)...'" || bad "no refusal in node 2's log: $(tail -2 $D/n2.log | tr '\n' ' ' | cut -c1-200)"
[ "$(status 1 | jget "d['nodes_alive']")" = 1 ] && ok "and it is not part of the swarm: $(status 1 | jget "d['nodes_alive']") node alive" || bad "nodes alive: $(status 1 | jget "d['nodes_alive']")"
node 3; port 3 > /dev/null
for i in $(seq 1 60); do [ "$(status 1 | jget "d['nodes_alive']")" = 2 ] && break; sleep 1; done
[ "$(status 1 | jget "d['nodes_alive']")" = 2 ] && ok "a node of the swarm's class joins as usual" || bad "node 3 did not join: $(status 1 | jget "d['nodes_alive']") alive"
kill ${NP[2]} 2>/dev/null; sleep 1

echo; echo "== a swarm that is stopped and started with another build: the new build's class becomes the swarm's (nobody of the old class is left to disagree)"
kill ${NP[1]} ${NP[3]} 2>/dev/null; for i in $(seq 1 40); do [ "$(ps -eo args | grep -E "swarmllm (node|master) .*$D" | grep -v grep | wc -l)" = 0 ] && break; sleep 0.5; done
SWARMLLM_NUMERICS_CLASS=clang21-x86_64-avx2-fma node 1; port 1 > /dev/null
for i in $(seq 1 60); do [ "$(status 1 | jget "d['master']['numerics']")" = clang21-x86_64-avx2-fma ] && break; sleep 1; done
[ "$(status 1 | jget "d['master']['numerics']")" = clang21-x86_64-avx2-fma ] && ok "node 1 woke the swarm with the new build: its class, clang21-x86_64-avx2-fma, is the swarm's now" || bad "the swarm's class after the restart: '$(status 1 | jget "d['master']['numerics']")'"
SWARMLLM_NUMERICS_CLASS=$CLASS node 3; sleep 12
grep -q "ERR numerics" $D/n3.log && ok "and a node of the OLD class is the one that is refused now" || bad "node 3 (old class) was not refused"
[ $fail = 0 ] && echo "PASS: a swarm is one class of build" || { echo "FAIL"; exit 1; }
