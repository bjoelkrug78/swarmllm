#!/bin/bash
# Erasure coding of the corpus (src/erasure.hpp, src/master.hpp "data_cool", docs/DESIGN.md "Surviving churn"). Six nodes, replication 2, a corpus of chunks. `synczero data cool --k 4 --m 2` turns the chunks into groups of 4 data + 2 parity
# blocks, each block stored ONCE on a different node. Checked:
#   1) before: every chunk twice (2x the corpus on the disks); after: about 1.5x, every block once, the blocks of a group on different nodes, the corpus reads back byte for byte
#   2) two nodes are killed (any two): every block that was on them is REBUILT from the others (SYNCZERO_REBUILD_GRACE_S=4), and the corpus still reads back byte for byte
export SYNCZERO_BEACON_PORT=${SYNCZERO_BEACON_PORT:-47565} SYNCZERO_CTL_PORT=${SYNCZERO_CTL_PORT:-17300} SYNCZERO_HTTP_PORT=${SYNCZERO_HTTP_PORT:-17380} SYNCZERO_REBUILD_GRACE_S=4
HERE=$(cd "$(dirname "$0")/.." && pwd); T=${T:-$HERE/build/synczero}; D=${D:-/tmp/synczero_erasure}; fail=0; NP=()
ok() { echo "  $1"; }; bad() { echo "  FAIL: $1"; fail=1; }
cleanup() { kill ${NP[@]} 2>/dev/null; sleep 1; for p in $(ps -eo pid,args | grep "[s]ynczero.* $D/" | awk '{print $1}'); do kill -9 $p 2>/dev/null; done; for d in /dev/shm/synczero-*; do case "$(head -1 "$d/owner" 2>/dev/null)" in "$D"/*) rm -rf "$d";; esac; done; }
trap cleanup EXIT
rm -rf "$D"; mkdir -p "$D/corpus"; head -c 100000 "$HERE/README.md" > $D/corpus/a.txt; head -c 100000 "$HERE/docs/DESIGN.md" > $D/corpus/b.txt; head -c 94900 "$HERE/src/master.hpp" > $D/corpus/c.txt   # (24 chunks of 12288 bytes - not "12K", which is 12000: whole groups of 4, so that no chunk keeps just two plain copies, which two killed nodes could take together)
jget() { python3 -I -c "import sys,json; d=json.load(sys.stdin); print($1)" 2>/dev/null; }
status() { curl -s -m 5 http://$API/status; }
for i in 1 2 3 4 5 6; do $T node --dir $D/n$i --disk 1G --ram 256M --threads 2 $( [ $i = 1 ] && echo "--new --d 64 --heads 4 --layers 2 --ctx 32 --ff 256 --replication 2" ) > $D/n$i.log 2>&1 & NP[$i]=$!; [ $i = 1 ] && sleep 5; done
for i in $(seq 1 60); do [ -s $D/n1/api.port ] && break; sleep 1; done; API=127.0.0.1:$(cat $D/n1/api.port); export SYNCZERO_OWNER_KEY=$D/n1/owner.key
for i in $(seq 1 90); do [ "$($T ctl $API health 2>/dev/null)" = green ] && [ "$(status | jget "sum(1 for x in d['nodes'] if x['state']=='alive')")" = 6 ] && break; sleep 1; done
[ "$($T ctl $API health)" = green ] && ok "six nodes, green" || { bad "not green"; exit 1; }
$T data add $D/corpus --chunk 12288 > $D/add.log 2>&1; NCH=$(status | jget "d['data']['shards']"); for i in $(seq 1 90); do [ "$(status | jget "d['data']['copies_min']")" -ge 2 ] 2>/dev/null && [ "$(status | jget "d['data']['under_replicated']")" = 0 ] && break; sleep 1; done
SZ=$(status | jget "d['data']['bytes']"); ST0=$(status | jget "d['data']['stored_bytes']"); ok "corpus: $SZ bytes in $NCH chunks, every chunk twice: $ST0 bytes on the disks ($(python3 -I -c "print('%.2fx' % ($ST0/$SZ))"))"
readback() { $T data cat 2>/dev/null | sha256sum | cut -c1-16; }
WANT=$(readback); [ "$($T data cat 2>/dev/null | wc -c)" = "$SZ" ] && ok "the corpus reads back whole: $SZ bytes (the files, with a line end between them)" || bad "readback has $($T data cat 2>/dev/null | wc -c) bytes, the corpus $SZ"
echo "== 1) data cool --k 4 --m 2"
OUT=$($T data cool --k 4 --m 2 2>&1); echo "  $OUT" | cut -c1-200
for i in $(seq 1 180); do ST=$(status | jget "d['data']['stored_bytes']"); G=$(status | jget "d['data']['erasure_groups']"); U=$(status | jget "d['data']['under_replicated']"); python3 -I -c "import sys; sys.exit(0 if $ST < 1.7 * $SZ + 1 and $U == 0 and $G > 0 else 1)" && break; sleep 1; done
RATIO=$(python3 -I -c "print('%.2f' % ($ST/$SZ))"); [ "$G" -ge 1 ] && python3 -I -c "import sys; sys.exit(0 if float('$RATIO') < 1.7 else 1)" && ok "after $i s: $G erasure groups; the corpus takes $ST bytes = ${RATIO}x (before: 2.00x)" || bad "after cooling: $G groups, ${RATIO}x"
$T ctl $API status | grep '^ERASURE' | cut -c1-200 | sed 's/^/  /'
[ "$(readback)" = "$WANT" ] && ok "the corpus still reads back byte for byte" || bad "readback differs after cooling"
# every block once, the blocks of a group on different nodes
NFILES() { for i in 1 2 3 4 5 6; do ls $D/n$i/data/*.dat 2>/dev/null; done | wc -l; }
LOOSE=$((NCH % 4)); WANTF=$((NCH + 2 * (NCH / 4) + LOOSE))   # every block of a group once; the chunks that did not fill a group keep their two copies
# (also: no group has two of its blocks on one node - the status counts those as "being copied" until the blocks have been moved apart; killing nodes before that could take more than M blocks of a group)
GOOD=0; for i in $(seq 1 180); do F=$(NFILES); U=$(status | jget "d['data']['under_replicated']"); if [ "$F" = "$WANTF" ] && [ "$U" = 0 ]; then GOOD=$((GOOD+1)); [ $GOOD -ge 4 ] && break; else GOOD=0; fi; sleep 1; done
[ "$F" = "$WANTF" ] && ok "after $i s every block of a group is stored exactly once: $F block files = $NCH chunks + $((2 * (NCH / 4))) parity + $LOOSE second copies of the $LOOSE chunks that fill no group" || bad "$F block files, expected $WANTF"
echo "== 2) two nodes are killed"
kill -9 ${NP[5]} ${NP[6]}; for p in $(ps -eo pid,args | grep "[s]ynczero master --dir $D/n[56]/" | awk '{print $1}'); do kill -9 $p; done
for i in $(seq 1 240); do [ "$(cat $D/n*.log | grep -c 'DREBUILD .* on ')" -ge 1 ] && break; sleep 1; done
OKN=0; for i in $(seq 1 240); do L=$(status | jget "d['data']['lost']"); RB=$(status | jget "d['data']['rebuilding']"); NA=$(status | jget "sum(1 for x in d['nodes'] if x['state']=='alive')"); if [ "$NA" = 4 ] && [ "$L" = 0 ] && [ "$RB" = 0 ]; then OKN=$((OKN+1)); [ $OKN -ge 4 ] && break; else OKN=0; fi; sleep 1; done
[ "$NA" = 4 ] && [ "$L" = 0 ] && [ "$RB" = 0 ] && ok "4 nodes alive, nothing lost, nothing waiting for a rebuild" || bad "alive $NA lost $L rebuilding $RB"
grep -h "DREBUILD" $D/n*.log | head -3 | cut -c1-150 | sed 's/^/  /'; NR=$(cat $D/n*.log | grep -c "DREBUILD .* on "); [ "$NR" -ge 1 ] && ok "$NR blocks rebuilt from the others" || bad "no DREBUILD in the logs"
[ "$(readback)" = "$WANT" ] && ok "the corpus reads back byte for byte with two nodes gone" || bad "readback differs after the loss of two nodes"
echo; [ $fail = 0 ] && echo "PASS: the corpus costs 1.5x instead of 2x, survives the loss of two nodes and is rebuilt from the other blocks" || { echo "FAIL"; exit 1; }
