#!/bin/bash
# Backups to drives you can unplug (docs/DESIGN.md, "Backups to drives you can unplug"). The living model is spread over the nodes' disks and cannot go into git, so `swarmllm backup`
# copies the WHOLE model - every shard's weights and Adam state, and the corpus - to directories on drives you can take away; when a drive is full the backup goes on on the next, every
# volume describes itself and the last one lists the whole. Swarm A (three nodes) trains; then its model is backed up on three small "drives"; swarm B is a new swarm of the same shape
# that never saw the model. Checked:
#   1) a backup of a swarm that trains by itself: the swarm's training is paused while the model is copied (it must not change meanwhile) and goes on afterwards; the backup is spread over
#      several volumes when a volume is limited; --verify reads it all back against its hashes; a damaged file and a missing volume are found and named; --info says what it is
#   2) restore into swarm B (a different swarm, other random IDs, other initial weights): the weights are IDENTICAL to what was backed up - bit for bit, also the corpus - and training
#      goes on exactly where the backup was taken: K more steps end with the weights of one uninterrupted single-process run of S + K steps, which only holds if the Adam state came back too
export SWARMLLM_BEACON_PORT=${SWARMLLM_BEACON_PORT:-47323}   # a private beacon port: never mix with a real swarm on this network
HERE=$(cd "$(dirname "$0")/.." && pwd); T=${T:-$HERE/build/swarmllm}; D=${D:-/tmp/swarm_backup}
DIMS="--d 64 --heads 4 --layers 3 --ctx 32"; BATCH=8; K=40; fail=0; NP=()
ok() { echo "  $1"; }; bad() { echo "  FAIL: $1"; fail=1; }
rm -rf "$D"; mkdir -p "$D/corpus" "$D/driveA" "$D/driveB" "$D/driveC" "$D/driveD" "$D/driveE"
cleanup() { kill ${NP[@]} 2>/dev/null; sleep 1; pkill -9 -f "[s]warmllm (node|master|dtrain) .*$D" 2>/dev/null; for d in /dev/shm/swarmllm-*; do case "$(head -1 "$d/owner" 2>/dev/null)" in "$D"/*) rm -rf "$d";; esac; done; }
trap cleanup EXIT
fp() { $T sum "$1" | cut -d' ' -f1; }
node() { $T node --dir $D/$1 --disk 1G --ram 256M --threads 2 "${@:2}" > $D/$1.log 2>&1 & NP[${1: -1}]=$!; }
port() { for i in $(seq 1 100); do [ -s $D/$1/api.port ] && { cat $D/$1/api.port; return; }; sleep 0.1; done; }
jget() { python3 -I -c "import sys,json; d=json.load(sys.stdin); print($1)" 2>/dev/null; }
status() { curl -s -m 5 http://127.0.0.1:$(cat $D/$1/api.port)/status; }
wait_for() { local n=$1; shift; for i in $(seq 1 $n); do "$@" 2>/dev/null && return 0; sleep 1; done; return 1; }
eq() { [ "$("${@:2}")" = "$1" ]; }
ge() { local v; v=$("${@:2}"); [ -n "$v" ] && [ "$v" -ge "$1" ] 2>/dev/null; }
life() { status $1 | jget "d['life']['$2']"; }
step() { status $1 | jget "d['training']['step']"; }
pulled() { for i in 1 2 3 4 5; do rm -rf $D/pulled; $T pull $D/pulled > /dev/null 2>&1 && break; sleep 2; done; fp $D/pulled; }
reference() { rm -rf $D/ref; $T init $D/ref --nodes 1 $DIMS --seed 1 > /dev/null; $T train $D/ref --data $D/corpus --steps $1 --batch $BATCH --lr 3e-3 --lr-schedule constant --log-every 100000 > /dev/null 2>&1; fp $D/ref; }
replicated() { for i in $(seq 1 90); do r=$(status $1 | jget "'%d %d' % (d['data']['copies_min'], d['data']['under_replicated'])"); [ "$r" = "2 0" ] && return 0; sleep 1; done; return 1; }
stop_all() { kill ${NP[@]} 2>/dev/null; for i in $(seq 1 120); do pgrep -f "[s]warmllm (node|master|dtrain) .*$D" > /dev/null || return 0; sleep 0.5; done; return 1; }

cat "$HERE"/src/*.hpp > "$D/all.txt"; head -c 60000 "$D/all.txt" > "$D/corpus/a.txt"; tail -c +60001 "$D/all.txt" | head -c 50000 > "$D/corpus/b.txt"; head -c 30000 "$HERE/README.md" > "$D/corpus/c.txt"

echo "== 1) swarm A trains by itself; its model is backed up on small volumes"
node a1 --new $DIMS --replication 2 --seed 1; node a2; node a3
for i in 1 2 3; do port a$i > /dev/null; done
for i in $(seq 1 90); do [ "$($T ctl 127.0.0.1:$(port a1) health 2>/dev/null)" = green ] && break; sleep 1; done
[ "$($T ctl 127.0.0.1:$(port a1) health)" = green ] && ok "swarm A is green with 3 nodes" || { bad "not green"; exit 1; }
export SWARMLLM_OWNER_KEY=$D/a1/owner.key; A1=127.0.0.1:$(port a1)
$T data add $D/corpus --chunk 8K > /dev/null 2>&1 || bad "data add"; replicated a1 || bad "corpus not replicated"
wait_for 90 eq auto life a1 training && wait_for 90 ge 60 step a1 && ok "it trains by itself: step $(step a1)" || bad "no training: $(life a1 training) / $(life a1 note)"
OUT=$($T backup $D/driveA $D/driveB $D/driveC $D/driveD --max-volume-bytes 800K --corpus 2>&1); RC=$?
[ $RC = 0 ] && ok "backup finished: $(echo "$OUT" | grep '^backup .* done' | cut -c1-150)" || bad "backup failed: rc $RC $(echo "$OUT" | tail -3 | tr '\n' ' ')"
echo "$OUT" | grep -q "swarm's own training is paused" && echo "$OUT" | grep -q "trains by itself again" && ok "the swarm's training was paused while the model was copied, and went on after it" || bad "no pause / resume in the output: $(echo "$OUT" | grep -i 'paus\|again' | head -2 | tr '\n' ' ')"
wait_for 60 eq auto life a1 training && X0=$(step a1) && sleep 3 && [ "$(step a1)" -gt "$X0" ] && ok "and it is training again (step $(step a1))" || bad "training did not resume after the backup"
NV=$(ls -d $D/drive?/swarmllm-backup 2>/dev/null | wc -l); [ "$NV" -ge 2 ] && [ "$NV" -le 4 ] && ok "the model did not fit on one 800 KB volume: $NV volumes ($(ls -d $D/drive?/swarmllm-backup | sed "s|$D/||; s|/swarmllm-backup||" | tr '\n' ' '))" || bad "volumes used: $NV"
IDS=$(cat $D/drive?/swarmllm-backup/volume.txt | grep '^id ' | sort -u | wc -l); [ "$IDS" = 1 ] && ok "every volume carries the same backup id and says which number it is: $(grep -h '^volume ' $D/drive?/swarmllm-backup/volume.txt | tr '\n' ' ')" || bad "backup ids: $IDS"
VDIRS=""; for d in A B C D; do [ -f $D/drive$d/swarmllm-backup/volume.txt ] && VDIRS="$VDIRS $D/drive$d"; done
OUT=$($T backup --verify $VDIRS 2>&1); RC=$?; [ $RC = 0 ] && echo "$OUT" | grep -q "COMPLETE" && ok "--verify reads everything back against its hashes: $(echo "$OUT" | grep COMPLETE | sed 's/^ *//' | cut -c1-80)" || bad "verify: rc $RC $(echo "$OUT" | tail -3 | tr '\n' ' ')"
echo "$OUT" | grep -E "^backup|^  [0-9]+ volume" | cut -c1-210 | sed 's/^/    /'
# a damaged file is found and named
V1=$(for d in $VDIRS; do grep -l "^volume 1$" $d/swarmllm-backup/volume.txt > /dev/null && echo $d; done | head -1); F=$(ls $V1/swarmllm-backup/shards/*.bin | head -1)
cp $F $D/saved.bin; printf '\xff' | dd of=$F bs=1 seek=100 count=1 conv=notrunc 2>/dev/null
OUT=$($T backup --verify $VDIRS 2>&1); RC=$?; [ $RC != 0 ] && echo "$OUT" | grep -q "$(basename $F) is damaged" && ok "a damaged file is found and named: '$(echo "$OUT" | grep PROBLEM | head -1 | sed 's/^ *//' | cut -c1-90)'" || bad "damaged file not found: rc $RC $(echo "$OUT" | tail -2 | tr '\n' ' ')"
cp $D/saved.bin $F
LASTV=$(for d in $VDIRS; do grep -l "^last 1$" $d/swarmllm-backup/volume.txt > /dev/null && echo $d; done | head -1); REST=""; for d in $VDIRS; do [ "$d" != "$LASTV" ] && REST="$REST $d"; done
OUT=$($T backup --verify $REST 2>&1); RC=$?; [ $RC != 0 ] && echo "$OUT" | grep -q "last volume is not among them" && ok "without the last volume the backup is known to be incomplete: '$(echo "$OUT" | grep PROBLEM | head -1 | sed 's/^ *//' | cut -c1-100)'" || bad "missing last volume: rc $RC $(echo "$OUT" | tail -2 | tr '\n' ' ')"
OUT=$($T backup --info $VDIRS 2>&1 | grep '^backup' | cut -c1-200); echo "$OUT" | grep -q "optimizer step" && ok "--info: $OUT" || bad "info: $OUT"
OUT=$($T backup $D/driveA 2>&1); RC=$?; [ $RC != 0 ] && echo "$OUT" | grep -q "already holds a finished backup volume" && ok "a drive that already holds a backup is not overwritten: '$(echo "$OUT" | head -1 | cut -c1-90)'" || bad "overwrite: rc $RC '$OUT'"

echo; echo "== the backup that restore will use: taken with the training off, so that its state is known exactly"
$T ctl $A1 train off > /dev/null 2>&1; wait_for 90 eq off life a1 training; for i in $(seq 1 60); do [ "$(status a1 | jget "d['serving']['mode']")" = live ] && break; sleep 1; done
sleep 2; FB=$(pulled)
rm -rf $D/driveA/swarmllm-backup $D/driveB/swarmllm-backup $D/driveC/swarmllm-backup $D/driveD/swarmllm-backup
OUT=$($T backup $D/driveA $D/driveB $D/driveC $D/driveD --max-volume-bytes 800K --corpus 2>&1); RC=$?
echo "$OUT" | grep -q "swarm's own training is paused" && bad "it paused a swarm that was not training"
[ $RC = 0 ] && ok "second backup: $(echo "$OUT" | grep '^backup .* done' | cut -c1-120)" || bad "second backup failed: $(echo "$OUT" | tail -3 | tr '\n' ' ')"
SB=$($T backup --info $D/driveA $D/driveB $D/driveC $D/driveD 2>&1 | sed -n 's/.*optimizer step \([0-9]*\).*/\1/p' | head -1); [ -n "$SB" ] && [ "$SB" -ge 60 ] && ok "it holds optimizer step $SB (the weights fingerprint of A at that moment: $FB)" || bad "step of the backup: '$SB'"
REF=$(reference $SB); [ "$FB" = "$REF" ] && ok "(and those weights are, as they should be, those of one uninterrupted single-process run of $SB steps)" || bad "A's weights at the backup: $FB, single-process run: $REF"
VDIRS=""; for d in A B C D; do [ -f $D/drive$d/swarmllm-backup/volume.txt ] && VDIRS="$VDIRS $D/drive$d"; done
OUT=$($T backup $D/driveE --weights-only 2>&1); RC=$?; [ $RC = 0 ] && W=$(du -sb $D/driveE/swarmllm-backup | cut -f1) && ok "a weights-only backup is smaller: $W bytes in one volume" || bad "weights-only backup: rc $RC $(echo "$OUT" | tail -2 | tr '\n' ' ')"
stop_all && ok "swarm A is stopped (the backup volumes are all that is left of its model)" || bad "swarm A did not stop"

echo; echo "== 2) swarm B: new nodes, other initial weights; the backup is restored into it"
node b1 --new $DIMS --replication 2 --seed 7; node b2; node b3
for i in 1 2 3; do port b$i > /dev/null; done
for i in $(seq 1 90); do [ "$($T ctl 127.0.0.1:$(port b1) health 2>/dev/null)" = green ] && break; sleep 1; done
[ "$($T ctl 127.0.0.1:$(port b1) health)" = green ] && ok "swarm B is green with 3 nodes" || { bad "B not green"; exit 1; }
export SWARMLLM_OWNER_KEY=$D/b1/owner.key; B1=127.0.0.1:$(port b1)
$T ctl $B1 train off > /dev/null 2>&1
GB=$(pulled); [ "$GB" != "$FB" ] && ok "B starts with other weights ($GB)" || bad "B already has A's weights?"
OUT=$($T restore $VDIRS 2>&1); RC=$?
[ $RC = 0 ] && ok "restore: $(echo "$OUT" | grep -E '^model restored' | cut -c1-110)" || bad "restore failed: rc $RC $(echo "$OUT" | tail -3 | tr '\n' ' ')"
echo "$OUT" | grep -q "^corpus restored" && ok "$(echo "$OUT" | grep '^corpus restored' | cut -c1-100)" || bad "the corpus was not restored: $(echo "$OUT" | tail -2 | tr '\n' ' ')"
for i in $(seq 1 60); do [ "$($T ctl $B1 health)" = green ] && break; sleep 1; done; replicated b1 || bad "B's corpus is not replicated"
GR=$(pulled); [ "$GR" = "$FB" ] && ok "B's weights are IDENTICAL to those that were backed up ($GR)" || bad "restored weights $GR, backed up $FB"
$T data cat $D/readback.txt > /dev/null 2>&1; cat $D/corpus/a.txt > $D/expected.txt; printf '\n' >> $D/expected.txt; cat $D/corpus/b.txt >> $D/expected.txt; printf '\n' >> $D/expected.txt; cat $D/corpus/c.txt >> $D/expected.txt
cmp -s $D/readback.txt $D/expected.txt && ok "and so is its corpus: data cat gives back the original files' bytes ($(wc -c < $D/readback.txt))" || bad "the restored corpus differs"
OUT=$($T dtrain --steps $((SB + K)) --batch $BATCH --lr 3e-3 --lr-schedule constant --log-every 20 --snapshot-every 20 2>&1); RC=$?
[ $RC = 0 ] && echo "$OUT" | grep -q "steps $((SB + 1))\.\." && ok "training goes on in B from step $((SB + 1)) (the backup's step), not from 1" || bad "dtrain in B: rc $RC $(echo "$OUT" | head -2 | cut -c1-150 | tr '\n' ' ')"
G2=$(pulled); R2=$(reference $((SB + K)))
[ "$G2" = "$R2" ] && ok "$K more steps in B end with the weights of one uninterrupted single-process run of $((SB + K)) steps ($G2): the Adam state came back with the weights" || bad "after $K more steps: B $G2, uninterrupted $R2"
$T ctl $B1 train on > /dev/null 2>&1; wait_for 60 eq auto life b1 training && ok "and switched back on, B trains by itself on the corpus that was restored" || bad "B does not train by itself: $(life b1 training) / $(life b1 note)"
[ $fail = 0 ] && echo "PASS: a backup on drives you can unplug brings the whole organism back" || { echo "FAIL"; exit 1; }
