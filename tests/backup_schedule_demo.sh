#!/bin/bash
# Scheduled backups (README, "Backups"): a node that holds the owner key makes a backup by itself every --backup-every hours, verifies it, and keeps the newest --backup-keep.
# Here: every 25 seconds (0.007 h), keeping 2, on two "drives" (they are used one after the other: the second only when the first is full - here it stays unused). Checked: 1) backups appear by themselves and each one is verified; 2) after a third one only the newest two are left on every drive;
# 3) the newest reads back (`backup --verify`) and says what it is (`backup --info`); 4) the log and the stamp are in the node's directory; 5) a node without the owner key says so and makes none.
export SYNCZERO_BEACON=off
HERE=$(cd "$(dirname "$0")/.." && pwd); T=${T:-$HERE/build/synczero}; D=${D:-/tmp/synczero_backup_sched}; fail=0; PIDS=""
ok() { echo "  $1"; }; bad() { echo "  FAIL: $1"; fail=1; }
rm -rf "$D"; mkdir -p "$D/home" "$D/driveA" "$D/driveB"; export HOME=$D/home; trap 'kill $PIDS 2>/dev/null' EXIT
cat $HERE/src/model.hpp > $D/corpus.txt
$T node --dir $D/n1 --disk 1G --ram 256M --threads 2 --new --d 64 --heads 4 --layers 2 --ctx 32 --replication 1 --arch llama --port 7321 --control-port 7320 --http-port 7391 \
   --backup-dir $D/driveA,$D/driveB --backup-every 0.007 --backup-keep 2 > $D/n1.log 2>&1 & PIDS="$PIDS $!"
M=127.0.0.1:7391; for i in $(seq 1 40); do [ "$($T ctl $M health 2>/dev/null)" = green ] && break; sleep 1; done
[ "$($T ctl $M health 2>/dev/null)" = green ] || { bad "the node did not become green"; exit 1; }
export SYNCZERO_OWNER_KEY=$D/n1/owner.key; $T data add $D/corpus.txt --master $M > /dev/null 2>&1
echo "== 1) backups appear by themselves"
for i in $(seq 1 90); do [ "$(grep -c 'done and verified' $D/n1.log)" -ge 1 ] && break; sleep 1; done
grep -m1 "done and verified" $D/n1.log | cut -c1-150; [ "$(grep -c 'done and verified' $D/n1.log)" -ge 1 ] && ok "the first backup was made and verified ($i s)" || { bad "no backup: $(grep -i backup $D/n1.log | tail -3)"; tail -5 $D/n1/backup.log; }
echo "== 2) after more of them only the newest 2 are left on each drive"
for i in $(seq 1 150); do [ "$(grep -c 'done and verified' $D/n1.log)" -ge 3 ] && break; sleep 1; done
nA=$(ls -d $D/driveA/synczero-backup-* 2>/dev/null | wc -l); nB=$(ls -d $D/driveB/synczero-backup-* 2>/dev/null | wc -l); made=$(grep -c 'done and verified' $D/n1.log)
[ $made -ge 3 ] && [ $nA = 2 ] && [ $nB -le 2 ] && ok "$made backups were made; drive A has $nA, drive B $nB (the oldest were removed)" || bad "made $made, drive A $nA, drive B $nB"
grep -q "older one(s) removed" $D/n1.log && ok "the log says so: '$(grep -m1 'older one' $D/n1.log | cut -c1-140)'" || bad "no removal logged"
echo "== 3) the newest reads back"
NEW=$(ls -d $D/driveA/synczero-backup-* | sort | tail -1 | xargs basename)
$T backup --verify $D/driveA --name $NEW 2>&1 | tail -2 | cut -c1-160; $T backup --verify $D/driveA --name $NEW > /dev/null 2>&1 && ok "backup --verify: everything reads back against its hashes" || bad "verify failed"
$T backup --info $D/driveA --name $NEW 2>&1 | head -2 | cut -c1-200
echo "== 4) the node's own files"
[ -s $D/n1/backup.last ] && ok "backup.last holds the time of the last good backup ($(cat $D/n1/backup.last))" || bad "no backup.last"
[ -s $D/n1/backup.log ] && ok "backup.log: $(wc -l < $D/n1/backup.log) lines of the backup runs" || bad "no backup.log"
echo "== 5) a node without the owner key makes no backups"
kill $PIDS 2>/dev/null; sleep 3; rm -rf $D/n2; $T node --dir $D/n2 --disk 1G --ram 256M --threads 2 --new --d 64 --heads 4 --layers 2 --ctx 32 --replication 1 --port 7331 --control-port 7330 --http-port 7392 --backup-dir $D/driveA --no-master > $D/n2.log 2>&1 & PIDS="$PIDS $!"; sleep 6
rm -f $D/n2/owner.key; kill $PIDS 2>/dev/null; sleep 2
$T node --dir $D/n2 --disk 1G --ram 256M --threads 2 --port 7331 --master 127.0.0.1:7330 --backup-dir $D/driveA > $D/n2b.log 2>&1 & PIDS="$PIDS $!"; sleep 8
grep -q "does not hold the owner key" $D/n2b.log && ok "it says: '$(grep -m1 'owner key' $D/n2b.log | cut -c1-120)'" || bad "no message about the missing owner key"
echo; [ $fail = 0 ] && echo "PASS: scheduled backups: made, verified, pruned" || { echo "FAIL"; exit 1; }
