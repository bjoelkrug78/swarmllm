#!/bin/bash
# A node asks the router to forward its ports (src/upnp.hpp, docs/DESIGN.md "Joining without a relay") - against a FAKE router (tests/fake_gateway.cpp, loopback only; no real router is ever touched). Checked:
#   1) a node that is meant to be reached from outside (--advertise) asks for its worker port and its control port, with the right internal address, and says so in its log
#   2) the swarm works (the node reports the router's external address, here 127.0.0.1 so that it stays reachable on this machine)
#   3) when the node is stopped, the mappings are removed (DeletePortMapping for both ports)
#   4) with --no-upnp the router is not asked at all; and a node on this machine that is not meant to be reached from outside never asks (no --advertise, no --relay)
export SYNCZERO_BEACON_PORT=${SYNCZERO_BEACON_PORT:-47569} SYNCZERO_CTL_PORT=${SYNCZERO_CTL_PORT:-17600} SYNCZERO_HTTP_PORT=${SYNCZERO_HTTP_PORT:-17680}
unset SYNCZERO_NO_UPNP
HERE=$(cd "$(dirname "$0")/.." && pwd); T=${T:-$HERE/build/synczero}; GW=${GW:-$HERE/build/fake_gateway}; D=${D:-/tmp/synczero_upnp}; fail=0; NP=()
ok() { echo "  $1"; }; bad() { echo "  FAIL: $1"; fail=1; }
cleanup() { kill ${NP[@]} $GWP 2>/dev/null; sleep 1; for p in $(ps -eo pid,args | grep "[s]ynczero.* $D/" | awk '{print $1}'); do kill -9 $p 2>/dev/null; done; for d in /dev/shm/synczero-*; do case "$(head -1 "$d/owner" 2>/dev/null)" in "$D"/*) rm -rf "$d";; esac; done; }
trap cleanup EXIT
rm -rf "$D"; mkdir -p "$D"; [ -x "$GW" ] || { echo "build/fake_gateway is missing (cmake --build build)"; exit 1; }
$GW $D/gateway.log 127.0.0.1 > $D/gw.out 2>&1 & GWP=$!; for i in $(seq 1 20); do grep -q "^ssdp=" $D/gw.out && break; sleep 0.2; done; SSDP=$(sed -n 's/^ssdp=//p' $D/gw.out | head -1)
[ -n "$SSDP" ] && ok "the fake router listens (SSDP on loopback port $SSDP)" || { bad "no fake router"; exit 1; }
export SYNCZERO_UPNP_SSDP=127.0.0.1:$SSDP SYNCZERO_UPNP_LOCAL_IP=192.168.1.50
PORT=17610
echo "== 1) a node meant to be reached from outside asks for its ports"
$T node --dir $D/n1 --disk 1G --ram 256M --threads 2 --port $PORT --control-port $((PORT+1)) --http-port $((PORT+2)) --advertise localhost --new --d 64 --heads 4 --layers 2 --ctx 32 --ff 256 --replication 1 > $D/n1.log 2>&1 & NP[1]=$!
for i in $(seq 1 60); do [ -s $D/n1/api.port ] && break; sleep 1; done; API=127.0.0.1:$(cat $D/n1/api.port 2>/dev/null)
for i in $(seq 1 30); do grep "AddPortMapping" $D/gateway.log 2>/dev/null | grep -q "<NewExternalPort>$((PORT+2))</NewExternalPort>" && break; sleep 1; done   # (the worker port is asked for first, at start, and again with the control port by the renewing thread)
grep -q "the router forwards port $PORT (UPnP): this node is reachable at 127.0.0.1:$PORT" $D/n1.log && ok "the node says: '$(grep -m1 'router forwards' $D/n1.log | cut -c1-140)'" || bad "no 'router forwards' line: $(grep -i router $D/n1.log | head -2)"
grep "AddPortMapping" $D/gateway.log | grep -q "<NewExternalPort>$PORT</NewExternalPort>.*<NewInternalClient>192.168.1.50</NewInternalClient>" && ok "the router was asked for the worker port $PORT (internal client 192.168.1.50)" || bad "no mapping for the worker port"
grep "AddPortMapping" $D/gateway.log | grep -q "<NewExternalPort>$((PORT+1))</NewExternalPort>" && ok "and for the control port $((PORT+1))" || bad "no mapping for the control port"
grep "AddPortMapping" $D/gateway.log | grep -q "<NewExternalPort>$((PORT+2))</NewExternalPort>" && ok "and for the leader's API port $((PORT+2))" || bad "no mapping for the API port"
echo "== 2) the swarm works"
for i in $(seq 1 60); do [ "$($T ctl $API health 2>/dev/null)" = green ] && break; sleep 1; done; [ "$($T ctl $API health 2>/dev/null)" = green ] && ok "green" || bad "not green"
echo "== 3) the mappings go when the node stops"
kill ${NP[1]}; for i in $(seq 1 60); do kill -0 ${NP[1]} 2>/dev/null || break; sleep 1; done; sleep 1
[ "$(grep -c DeletePortMapping $D/gateway.log)" -ge 3 ] && ok "DeletePortMapping for all three ports ($(grep -c DeletePortMapping $D/gateway.log) calls)" || bad "the mappings were not all removed: $(grep -c DeletePortMapping $D/gateway.log) calls"
echo "== 4) --no-upnp, and a node that is not meant to be reached from outside, never ask"
: > $D/gateway.log
$T node --dir $D/n2 --disk 1G --ram 256M --threads 2 --port $((PORT+10)) --advertise localhost --no-upnp --new --d 64 --heads 4 --layers 2 --ctx 32 --ff 256 --replication 1 > $D/n2.log 2>&1 & NP[2]=$!; sleep 8; kill ${NP[2]}; sleep 3
[ ! -s $D/gateway.log ] && ok "--no-upnp: the router was not asked" || bad "--no-upnp still asked: $(head -1 $D/gateway.log | cut -c1-80)"
$T node --dir $D/n3 --disk 1G --ram 256M --threads 2 --port $((PORT+20)) --new --d 64 --heads 4 --layers 2 --ctx 32 --ff 256 --replication 1 > $D/n3.log 2>&1 & NP[3]=$!; sleep 8; kill ${NP[3]}; sleep 3
[ ! -s $D/gateway.log ] && ok "a node with no --advertise / --relay: the router was not asked" || bad "a plain node asked the router: $(head -1 $D/gateway.log | cut -c1-80)"
echo; [ $fail = 0 ] && echo "PASS: a node asks the router for its ports, removes them when it stops, and leaves the router alone when it should" || { echo "FAIL"; exit 1; }
