#!/bin/bash
# The heartbeat carries one number for a node's chunks, not the list (src/worker.hpp "data_inv_", src/master.hpp "want_data", docs/DESIGN.md "Scale-out control plane"). Three nodes, replication 2, a corpus.
#   1) in the steady state the leader receives hundreds of heartbeats and the whole chunk list only a few times (when a node first joins and when something changed that the leader had not done itself)
#   2) a chunk file deleted by hand on one node (SYNCZERO_DATA_RESCAN_S=4: the node reads its directory again every 4 s) is noticed - the node's number changes, the leader asks for the list, sees the loss and has the chunk copied
#      again: two copies of every chunk, and the node has the file again or another node does
export SYNCZERO_BEACON_PORT=${SYNCZERO_BEACON_PORT:-47568} SYNCZERO_CTL_PORT=${SYNCZERO_CTL_PORT:-17600} SYNCZERO_HTTP_PORT=${SYNCZERO_HTTP_PORT:-17680} SYNCZERO_DATA_RESCAN_S=4
HERE=$(cd "$(dirname "$0")/.." && pwd); T=${T:-$HERE/build/synczero}; D=${D:-/tmp/synczero_inventory}; fail=0; NP=()
ok() { echo "  $1"; }; bad() { echo "  FAIL: $1"; fail=1; }
cleanup() { kill ${NP[@]} 2>/dev/null; sleep 1; for p in $(ps -eo pid,args | grep "[s]ynczero.* $D/" | awk '{print $1}'); do kill -9 $p 2>/dev/null; done; for d in /dev/shm/synczero-*; do case "$(head -1 "$d/owner" 2>/dev/null)" in "$D"/*) rm -rf "$d";; esac; done; }
trap cleanup EXIT
rm -rf "$D"; mkdir -p "$D/corpus"; head -c 150000 "$HERE/README.md" > $D/corpus/a.txt; head -c 100000 "$HERE/docs/DESIGN.md" > $D/corpus/b.txt
jget() { python3 -I -c "import sys,json; d=json.load(sys.stdin); print($1)" 2>/dev/null; }
status() { curl -s -m 5 http://$API/status; }
for i in 1 2 3; do $T node --dir $D/n$i --disk 1G --ram 256M --threads 2 $( [ $i = 1 ] && echo "--new --d 64 --heads 4 --layers 2 --ctx 32 --ff 256 --replication 2" ) > $D/n$i.log 2>&1 & NP[$i]=$!; [ $i = 1 ] && sleep 5; done
for i in $(seq 1 60); do [ -s $D/n1/api.port ] && break; sleep 1; done; API=127.0.0.1:$(cat $D/n1/api.port); export SYNCZERO_OWNER_KEY=$D/n1/owner.key
for i in $(seq 1 90); do [ "$($T ctl $API health 2>/dev/null)" = green ] && [ "$(status | jget "sum(1 for x in d['nodes'] if x['state']=='alive')")" = 3 ] && break; sleep 1; done
$T data add $D/corpus --chunk 8K > $D/add.log 2>&1
for i in $(seq 1 120); do [ "$(status | jget "d['data']['copies_min']")" -ge 2 ] 2>/dev/null && [ "$(status | jget "d['data']['under_replicated']")" = 0 ] && break; sleep 1; done
NCH=$(status | jget "d['data']['shards']"); [ "$($T ctl $API health)" = green ] && [ "$(status | jget "d['data']['copies_min']")" -ge 2 ] && ok "three nodes, $NCH chunks, two copies of each" || { bad "not settled"; exit 1; }
echo "== 1) the whole list is rarely sent"
H0=$(status | jget "d['data']['heartbeats']"); F0=$(status | jget "d['data']['full_lists']"); sleep 40; H1=$(status | jget "d['data']['heartbeats']"); F1=$(status | jget "d['data']['full_lists']")
echo "  in 40 s: $((H1-H0)) heartbeats, $((F1-F0)) of them with the whole chunk list (in all since the start: $F1 of $H1)"
[ $((H1-H0)) -ge 90 ] && [ $((F1-F0)) -le 3 ] && ok "$((H1-H0)) heartbeats in 40 s, $((F1-F0)) whole lists: the heartbeat is one number" || bad "heartbeats $((H1-H0)), whole lists $((F1-F0))"
echo "== 2) a chunk file deleted behind the node's back is noticed and made again"
V=$(ls $D/n2/data/*.dat | head -1); VN=$(basename $V .dat); rm -f $V; ok "deleted $VN on node 2 (it had $(ls $D/n2/data/*.dat | wc -l) chunks left)"
for i in $(seq 1 90); do C=$(for n in 1 2 3; do ls $D/n$n/data/$VN.dat 2>/dev/null; done | wc -l); [ "$C" -ge 2 ] && [ "$(status | jget "d['data']['copies_min']")" -ge 2 ] 2>/dev/null && break; sleep 1; done
[ "$C" -ge 2 ] && ok "after $i s there are $C copies of $VN again" || bad "copies of $VN: $C"
F2=$(status | jget "d['data']['full_lists']"); [ $((F2-F1)) -ge 1 ] && ok "the leader asked for a whole list ($((F2-F1)) more) and found the loss" || bad "no extra whole list was needed? ($((F2-F1)))"
[ "$($T data cat 2>/dev/null | wc -c)" = "$(status | jget "d['data']['bytes']")" ] && ok "the corpus reads back whole" || bad "readback"
echo; [ $fail = 0 ] && echo "PASS: the heartbeat is one number, and a lost chunk is still noticed" || { echo "FAIL"; exit 1; }
