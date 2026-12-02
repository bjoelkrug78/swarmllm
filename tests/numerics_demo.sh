#!/bin/bash
# One swarm computes with ONE version of the arithmetic (src/numerics.hpp). Every build computes the same bits whatever the machine (src/fmath.hpp, tests/portable_demo.sh), so the class is a
# version tag ("portable-1"): a release that changes the arithmetic takes the next number. Every node says its class with its heartbeat; the leader remembers the swarm's (the first node's) and
# refuses a node of another, saying so. A node is started that pretends to be another version (SWARMLLM_NUMERICS_CLASS): it is refused, and a node of the right version still joins.
# A build whose self-test fails (made with -ffp-contract=fast, say) says so in `swarmllm version` and refuses to start a node.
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

V=$($T version | tr '\n' ' '); echo "$V" | grep -q "^swarmllm .* arithmetic: portable-[0-9]* (" && ok "swarmllm version: $V" || bad "version: '$V'"
echo "== the first node sets the swarm's version of the arithmetic; a node of another version is refused"
node 1 --new $DIMS --replication 2; port 1 > /dev/null
for i in $(seq 1 30); do [ "$(status 1 | jget "d['master']['numerics']")" != "" ] && break; sleep 1; done
CLASS=$(status 1 | jget "d['master']['numerics']"); [ "$CLASS" = "$(echo "$V" | sed 's/.*arithmetic: \([^ ]*\) .*/\1/')" ] && ok "the swarm computes with arithmetic version $CLASS" || bad "the swarm's class: '$CLASS' (this build: '$V')"
SWARMLLM_NUMERICS_CLASS=portable-0 node 2; sleep 12
grep -q "ERR numerics: this swarm computes with arithmetic version $CLASS" $D/n2.log && ok "the other version is refused: '$(grep -m1 'ERR numerics' $D/n2.log | cut -c1-150)...'" || bad "no refusal in node 2's log: $(tail -2 $D/n2.log | tr '\n' ' ' | cut -c1-200)"
[ "$(status 1 | jget "d['nodes_alive']")" = 1 ] && ok "and it is not part of the swarm: $(status 1 | jget "d['nodes_alive']") node alive" || bad "nodes alive: $(status 1 | jget "d['nodes_alive']")"
node 3; port 3 > /dev/null
for i in $(seq 1 60); do [ "$(status 1 | jget "d['nodes_alive']")" = 2 ] && break; sleep 1; done
[ "$(status 1 | jget "d['nodes_alive']")" = 2 ] && ok "a node of the swarm's version joins as usual" || bad "node 3 did not join: $(status 1 | jget "d['nodes_alive']") alive"
kill ${NP[2]} 2>/dev/null; sleep 1

echo; echo "== a swarm that is stopped and started with another release: the new version becomes the swarm's (nobody of the old one is left to disagree)"
kill ${NP[1]} ${NP[3]} 2>/dev/null; for i in $(seq 1 40); do [ "$(ps -eo args | grep -E "swarmllm (node|master) .*$D" | grep -v grep | wc -l)" = 0 ] && break; sleep 0.5; done
SWARMLLM_NUMERICS_CLASS=portable-2 node 1; port 1 > /dev/null
for i in $(seq 1 60); do [ "$(status 1 | jget "d['master']['numerics']")" = portable-2 ] && break; sleep 1; done
[ "$(status 1 | jget "d['master']['numerics']")" = portable-2 ] && ok "node 1 woke the swarm with the new release: its version, portable-2, is the swarm's now" || bad "the swarm's class after the restart: '$(status 1 | jget "d['master']['numerics']")'"
SWARMLLM_NUMERICS_CLASS=$CLASS node 3; sleep 12
grep -q "ERR numerics" $D/n3.log && ok "and a node of the OLD version is the one that is refused now" || bad "node 3 (old version) was not refused"
echo; echo "== a build that does not compute the reference arithmetic does not start a node"
BAD=$D/bad_build; clang++ -std=c++20 -O2 -march=native -ffp-contract=fast -fno-math-errno -I$HERE/src -pthread -DSWARMLLM_VERSION=\"badbuild\" $HERE/tools/main.cpp -o $BAD 2> $D/bad_build.log
if [ -x $BAD ]; then
  OUT=$($BAD version | tr '\n' ' '); echo "$OUT" | grep -q "arithmetic: portable-1!" && echo "$OUT" | grep -q "DOES NOT COMPUTE THE REFERENCE ARITHMETIC" && ok "a build made with -ffp-contract=fast says so: '$(echo "$OUT" | cut -c1-130)...'" || bad "version of a build with fused multiply-adds: '$OUT'"
  OUT=$($BAD node --dir $D/nbad --disk 1G --ram 256M --threads 2 --new $DIMS 2>&1); RC=$?; [ $RC = 3 ] && echo "$OUT" | grep -q "does not compute the reference arithmetic" && ok "and it refuses to start a node (exit $RC): '$(echo "$OUT" | head -1 | cut -c1-110)...'" || bad "a node of a wrongly built binary: rc $RC '$(echo "$OUT" | head -2 | tr '\n' ' ')'"
  [ ! -e $D/nbad/worker.id ] && ok "and it created nothing: no identity, no swarm" || bad "the refused build left files in $D/nbad"
else bad "could not build the test binary: $(tail -2 $D/bad_build.log | tr '\n' ' ')"; fi
[ $fail = 0 ] && echo "PASS: a swarm computes with one version of the arithmetic" || { echo "FAIL"; exit 1; }
