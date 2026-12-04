#!/bin/bash
# Automatic corpus cooling (src/master.hpp auto_cool_tick; docs/DESIGN.md "Cooling the corpus"): six nodes with small disks, no always-on node, replication 2, a corpus of 48 chunks (48 MiB twice = 67%) that fills more than 60% of the swarm's disk quota. Checked:
#   1) nobody asked for it, yet the leader makes erasure groups by itself ("corpus cooling" in its log), the newest 20% of the chunks stay outside, and the corpus takes less room afterwards
#   2) the corpus reads back byte for byte
#   3) `ctl cool off` stops it (no further groups), `ctl cool on` starts it again
export SYNCZERO_BEACON_PORT=${SYNCZERO_BEACON_PORT:-47571} SYNCZERO_CTL_PORT=${SYNCZERO_CTL_PORT:-17800} SYNCZERO_HTTP_PORT=${SYNCZERO_HTTP_PORT:-17880} SYNCZERO_COOL_EVERY_S=5 SYNCZERO_NO_UPNP=1 SYNCZERO_NO_INT8=1
HERE=$(cd "$(dirname "$0")/.." && pwd); T=${T:-$HERE/build/synczero}; D=${D:-/tmp/synczero_cooling}; fail=0; NP=()
ok() { echo "  $1"; }; bad() { echo "  FAIL: $1"; fail=1; }
cleanup() { kill ${NP[@]} 2>/dev/null; sleep 1; for p in $(ps -eo pid,args | grep "[s]ynczero.* $D/" | awk '{print $1}'); do kill -9 $p 2>/dev/null; done; for d in /dev/shm/synczero-*; do case "$(head -1 "$d/owner" 2>/dev/null)" in "$D"/*) rm -rf "$d";; esac; done; }
trap cleanup EXIT
rm -rf "$D"; mkdir -p "$D/corpus"; python3 -I - "$D/corpus/a.txt" <<'PY'
import random,sys
r=random.Random(5); words=[''.join(r.choice('abcdefghijklmnopqrstuvwxyz') for _ in range(r.randint(3,9))) for _ in range(4000)]
open(sys.argv[1],'w').write(' '.join(r.choice(words) for _ in range(6800000))[:48*1048576])   # 48 MiB of word salad: not compressible by anything here
PY
jget() { python3 -I -c "import sys,json; d=json.load(sys.stdin); print($1)" 2>/dev/null; }
status() { curl -s -m 5 http://$API/status; }
for i in 1 2 3 4 5 6; do $T node --dir $D/n$i --disk 25M --ram 256M --threads 2 $( [ $i = 1 ] && echo "--new --d 64 --heads 4 --layers 2 --ctx 32 --ff 256 --replication 2" ) > $D/n$i.log 2>&1 & NP[$i]=$!; [ $i = 1 ] && sleep 5; done
for i in $(seq 1 60); do [ -s $D/n1/api.port ] && break; sleep 1; done; API=127.0.0.1:$(cat $D/n1/api.port); export SYNCZERO_OWNER_KEY=$D/n1/owner.key
for i in $(seq 1 90); do [ "$($T ctl $API health 2>/dev/null)" = green ] && [ "$(status | jget "sum(1 for x in d['nodes'] if x['state']=='alive')")" = 6 ] && break; sleep 1; done
[ "$($T ctl $API health)" = green ] && ok "six nodes with 25 MB each, green" || { bad "not green"; exit 1; }
$T ctl $API cool off > /dev/null; $T data add $D/corpus --chunk 1048576 > $D/add.log 2>&1; NCH=$(status | jget "d['data']['shards']")
for i in $(seq 1 180); do [ "$(status | jget "d['data']['copies_min']")" -ge 2 ] 2>/dev/null && [ "$(status | jget "d['data']['under_replicated']")" = 0 ] && break; sleep 1; done
SZ=$(status | jget "d['data']['bytes']"); ST0=$(status | jget "d['data']['stored_bytes']"); Q=$(status | jget "d['network']['disk_quota_bytes']")
ok "corpus: $SZ bytes in $NCH chunks, every chunk twice: $ST0 bytes stored = $(python3 -I -c "print('%.0f%%' % (100*$ST0/$Q))") of the swarm's disk quota ($Q)"
python3 -I -c "import sys; sys.exit(0 if $ST0 > 0.62 * $Q else 1)" || { bad "the corpus fills only $(python3 -I -c "print('%.0f%%' % (100*$ST0/$Q))") of the quota: not above the 60% that starts cooling (a mistake of this demo)"; exit 1; }
readback() { $T data cat 2>/dev/null | sha256sum | cut -c1-16; }; WANT=$(readback)
echo "== 1) cooling by itself"
$T ctl $API cool on > /dev/null
for i in $(seq 1 240); do G=$(status | jget "d['data'].get('erasure_groups',0)"); [ "$G" -ge 2 ] 2>/dev/null && break; sleep 1; done
G=$(status | jget "d['data'].get('erasure_groups',0)"); grep -h "corpus cooling:" $D/n*.log | head -2 | cut -c1-150 | sed 's/^/  /'
[ "$G" -ge 2 ] && ok "after $i s the leader has made $G erasure groups without being asked" || bad "no groups after $i s ($G)"
for i in $(seq 1 120); do U=$(status | jget "d['data']['under_replicated']"); ST=$(status | jget "d['data']['stored_bytes']"); python3 -I -c "import sys; sys.exit(0 if $ST < 0.95 * $ST0 and $U == 0 else 1)" && break; sleep 1; done
python3 -I -c "import sys; sys.exit(0 if $ST < 0.95 * $ST0 else 1)" && ok "the corpus takes less room: $ST0 -> $ST bytes" || bad "stored bytes $ST0 -> $ST"
LOOSE=$(status | jget "d['data']['shards'] - 4 * d['data'].get('erasure_groups',0)"); [ "$LOOSE" -ge $((NCH / 5)) ] && ok "the newest chunks stay outside the groups ($LOOSE of $NCH chunks are not in one)" || bad "only $LOOSE chunks outside groups"
echo "== 2) readback"
[ "$(readback)" = "$WANT" ] && ok "the corpus reads back byte for byte" || bad "readback differs"
echo "== 3) ctl cool off / on"
$T ctl $API cool off > /dev/null; sleep 4; G1=$(status | jget "d['data'].get('erasure_groups',0)"); sleep 25; G2=$(status | jget "d['data'].get('erasure_groups',0)")
[ "$G1" = "$G2" ] && ok "cooling is off: $G1 groups, and still $G2 after 25 s" || bad "groups grew while off: $G1 -> $G2"
$T ctl $API cool on > /dev/null; sleep 12; G3=$(status | jget "d['data'].get('erasure_groups',0)")
ST2=$(status | jget "d['data']['stored_bytes']"); python3 -I -c "import sys; sys.exit(0 if $ST2 < 0.6 * $Q else 1)" && [ "$G3" = "$G2" ] && ok "on again, the disks are below 60% ($(python3 -I -c "print('%.0f%%' % (100*$ST2/$Q))")): nothing more to cool, $G3 groups" || bad "on again: $G2 -> $G3 groups, stored $ST2"
head -c 4194304 $D/corpus/a.txt | tr 'a-y' 'b-z' > $D/more.txt; mkdir -p $D/more; mv $D/more.txt $D/more/b.txt; $T data add $D/more --chunk 1048576 > $D/add2.log 2>&1   # (4 MiB more text: 87.3 MB + 2 x 4.2 MB = 64% of the quota: above 60% again, not so full that the parity has no room)
for i in $(seq 1 240); do G4=$(status | jget "d['data'].get('erasure_groups',0)"); [ "$G4" -gt "$G3" ] 2>/dev/null && break; sleep 1; done
[ "$G4" -gt "$G3" ] && ok "the corpus grew and the disks are above 60% again: cooling started by itself again ($G3 -> $G4 groups)" || bad "no more groups after the corpus grew ($G3 -> $G4)"
WANT2=$($T data cat 2>/dev/null | sha256sum | cut -c1-16); [ "$(readback)" = "$WANT2" ] && ok "and the corpus (now with the new text) reads back consistently" || bad "readback differs at the end"
echo; [ $fail = 0 ] && echo "PASS: the leader cools the corpus by itself when the disks fill, and can be told to stop" || { echo "FAIL"; exit 1; }
