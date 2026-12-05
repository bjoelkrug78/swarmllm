#!/bin/bash
# Format versions and upgrade safety (src/formats.hpp, docs/DESIGN.md "Format versions and upgrades"). Programs of different releases meet; every format says which it is, and a program that meets one that is not its own
# does not damage it. Checked, with releases that are copies of the program whose launchers say which formats they read (SYNCZERO_TEST_*):
#   1) a directory from before the versions starts (and gets its FORMAT file and the state its first line); a directory in a NEWER format is refused with a message, exit code 3, and left as it was
#   2) the protocol: a leader that speaks no protocol older than 2 refuses a node that speaks 1 ("update it") and takes one that speaks 2
#   3) a release that migrates the node's directory (format 1 -> 2) and then does not work is rolled back, and the migration is UNDONE: the older program reads its directory again, the files are what they were
#   4) a release that works keeps its migration; and a LATER release that cannot read the migrated directory (it would be a downgrade over changed data) is refused before anything is swapped
export SYNCZERO_BEACON_PORT=${SYNCZERO_BEACON_PORT:-47574} SYNCZERO_CTL_PORT=${SYNCZERO_CTL_PORT:-17900} SYNCZERO_HTTP_PORT=${SYNCZERO_HTTP_PORT:-17980}
HERE=$(cd "$(dirname "$0")/.." && pwd); T=${T:-$HERE/build/synczero}; D=${D:-/tmp/synczero_formats}; DIMS="--d 64 --heads 4 --layers 2 --ctx 32 --ff 256"; fail=0; NP=()
ok() { echo "  $1"; }; bad() { echo "  FAIL: $1"; fail=1; }
rm -rf "$D"; mkdir -p "$D"
cleanup() { kill ${NP[@]} 2>/dev/null; sleep 1; for p in $(ps -eo pid,args | grep "[s]ynczero.* $D/" | awk '{print $1}'); do kill -9 $p 2>/dev/null; done; for d in /dev/shm/synczero-*; do case "$(head -1 "$d/owner" 2>/dev/null)" in "$D"/*) rm -rf "$d";; esac; done; }
trap cleanup EXIT
V0=$($T version | head -1 | awk '{print $2}'); [ ${#V0} = 5 ] || { echo "the program's version '$V0' is not 5 characters long: this test patches the version in a copy"; exit 1; }
CLEAN="unset SYNCZERO_TEST_NODE_FORMAT SYNCZERO_TEST_MIGRATE SYNCZERO_TEST_NEVER_HEALTHY SYNCZERO_TEST_PROTO SYNCZERO_TEST_MIN_PROTO"
mkrel() {   # DIR VERSION LAUNCHER-LINES
  mkdir -p $1/libexec; python3 -I -c "b=open('$T','rb').read().replace(b'$V0', b'$2'); open('$1/libexec/synczero-baseline','wb').write(b)"; chmod +x $1/libexec/synczero-baseline
  printf '#!/bin/sh\n%s\nexec "$(dirname "$0")/libexec/synczero-baseline" "$@"\n' "$3" > $1/synczero; chmod +x $1/synczero; echo "a release folder" > $1/START-HERE.txt; }
pkg() { mkrel $D/pkg/synczero-$1-linux-x86_64 $1 "$2"; tar czf $D/synczero-$1-linux-x86_64.tar.gz -C $D/pkg synczero-$1-linux-x86_64; }
jget() { python3 -I -c "import sys,json; d=json.load(sys.stdin); print($1)" 2>/dev/null; }
node() { local n=$1; shift; $D/r1/synczero node --dir $D/n$n --disk 1G --ram 256M --threads 2 "$@" > $D/n$n.log 2>&1 & NP[$n]=$!; }
port() { for i in $(seq 1 100); do [ -s $D/n$1/api.port ] && { cat $D/n$1/api.port; return; }; sleep 0.1; done; }
mkrel $D/r1 $V0 "$CLEAN; export SYNCZERO_UPDATE_PROBATION_S=30"

echo "== 1) a directory from before the versions, and one from a newer release"
node 1 --new $DIMS --replication 1; API=127.0.0.1:$(port 1); export SYNCZERO_OWNER_KEY=$D/n1/owner.key
for i in $(seq 1 60); do [ "$($T ctl $API health 2>/dev/null)" = green ] && break; sleep 1; done
[ "$($T ctl $API health)" = green ] && grep -q "synczero-node-format 1" $D/n1/FORMAT && [ "$(head -1 $D/n1/master-state/master.txt)" = "format 1" ] && ok "a new node writes its formats: FORMAT 'synczero-node-format 1', master.txt starts with 'format 1'" || { bad "formats of a new node: $(cat $D/n1/FORMAT 2>&1) / $(head -1 $D/n1/master-state/master.txt)"; exit 1; }
kill ${NP[1]}; for i in $(seq 1 60); do kill -0 ${NP[1]} 2>/dev/null || break; sleep 1; done; sleep 2; for p in $(ps -eo pid,args | grep "[s]ynczero master --dir $D/n1/" | awk '{print $1}'); do kill $p 2>/dev/null; done; sleep 2
rm -f $D/n1/FORMAT; sed -i '1d' $D/n1/master-state/master.txt   # (what a directory of the release before had: no FORMAT file, no format line)
node 1; for i in $(seq 1 60); do [ "$($T ctl $API health 2>/dev/null)" = green ] && break; sleep 1; done
[ "$($T ctl $API health 2>&1)" = green ] && [ "$(cat $D/n1/FORMAT)" = "synczero-node-format 1" ] && ok "a directory from before starts, and gets its FORMAT file back" || bad "legacy directory: $(tail -2 $D/n1.log | cut -c1-120)"
kill ${NP[1]}; for i in $(seq 1 60); do kill -0 ${NP[1]} 2>/dev/null || break; sleep 1; done; sleep 2; for p in $(ps -eo pid,args | grep "[s]ynczero master --dir $D/n1/" | awk '{print $1}'); do kill $p 2>/dev/null; done; sleep 2
echo "synczero-node-format 9" > $D/n1/FORMAT; node 1; wait ${NP[1]} 2>/dev/null; RC=$?
[ $RC = 3 ] && grep -q "format 9, written by a newer synczero" $D/n1.log && ok "a newer directory is refused (exit code $RC): '$(grep -m1 'newer synczero' $D/n1.log | cut -c1-130)'" || bad "newer directory: rc=$RC $(tail -2 $D/n1.log | cut -c1-140)"
[ "$(cat $D/n1/FORMAT)" = "synczero-node-format 9" ] && ok "and left as it was" || bad "FORMAT changed: $(cat $D/n1/FORMAT)"
echo "synczero-node-format 1" > $D/n1/FORMAT

echo "== 2) the protocol: a leader that takes nothing older than 2"
mkrel $D/r2 $V0 ""; for n in 21 22 23; do rm -rf $D/n$n; done
SYNCZERO_TEST_PROTO=2 SYNCZERO_TEST_MIN_PROTO=2 $D/r2/synczero node --dir $D/n21 --disk 1G --ram 256M --threads 2 --new $DIMS --replication 1 --api-port 0 > $D/n21.log 2>&1 & NP[21]=$!
for i in $(seq 1 60); do [ -s $D/n21/api.port ] && break; sleep 1; done; API2=127.0.0.1:$(cat $D/n21/api.port)
for i in $(seq 1 60); do [ "$($T ctl $API2 health 2>/dev/null)" = green ] && break; sleep 1; done
SYNCZERO_TEST_PROTO=1 $D/r2/synczero node --dir $D/n22 --disk 1G --ram 256M --threads 2 > $D/n22.log 2>&1 & NP[22]=$!
SYNCZERO_TEST_PROTO=2 $D/r2/synczero node --dir $D/n23 --disk 1G --ram 256M --threads 2 > $D/n23.log 2>&1 & NP[23]=$!
for i in $(seq 1 60); do grep -q "master refused: ERR proto" $D/n22.log && break; sleep 1; done
grep -q "master refused: ERR proto: this leader speaks protocol 2 and no node older than 2; this node speaks 1" $D/n22.log && ok "a node of protocol 1 is refused: '$(grep -m1 'ERR proto' $D/n22.log | cut -c1-150)'" || bad "node 22: $(tail -2 $D/n22.log | cut -c1-120)"
for i in $(seq 1 60); do [ "$(curl -s http://$API2/status | jget "sum(1 for x in d['nodes'] if x['state']=='alive')")" = 2 ] && break; sleep 1; done
[ "$(curl -s http://$API2/status | jget "sum(1 for x in d['nodes'] if x['state']=='alive')")" = 2 ] && ok "the node of protocol 2 takes part: 2 nodes alive (the leader's and node 23)" || bad "alive: $(curl -s http://$API2/status | jget "[x['state'] for x in d['nodes']]")"
kill ${NP[21]} ${NP[22]} ${NP[23]} 2>/dev/null; sleep 2; for p in $(ps -eo pid,args | grep "[s]ynczero.* $D/n2[123]" | awk '{print $1}'); do kill -9 $p 2>/dev/null; done

echo "== 3) a migrating release that does not work: rolled back, the migration undone"
node 1; API=127.0.0.1:$(cat $D/n1/api.port); for i in $(seq 1 60); do [ "$($T ctl $API health 2>/dev/null)" = green ] && break; sleep 1; done
echo before > $D/n1/test-data.txt
pkg 0.9.9 "export SYNCZERO_TEST_NODE_FORMAT=2 SYNCZERO_TEST_MIGRATE=1 SYNCZERO_TEST_NEVER_HEALTHY=1 SYNCZERO_UPDATE_PROBATION_S=30"
$T release push $D/synczero-0.9.9-linux-x86_64.tar.gz --master $API 2>&1 | head -1 | cut -c1-80
for i in $(seq 1 240); do grep -q "putting the previous program back" $D/n1.log && break; sleep 1; done
for i in $(seq 1 60); do grep -q "were undone" $D/n1.log && break; sleep 1; done
sleep 12; grep -q "installed in" $D/n1.log && ok "the release was installed (the old program checked that the new one reads what is here)" || bad "no install in the log"
grep -q "does not work here" $D/n1.log && grep -q "migration" $D/n1.log && ok "it was rolled back, and: '$(grep -m1 'were undone' $D/n1.log | cut -c1-150)'" || bad "rollback/undo: $(grep -i 'migrat\|rolled\|previous' $D/n1.log | tail -3 | cut -c1-120)"
[ "$(cat $D/n1/FORMAT)" = "synczero-node-format 1" ] && [ "$(cat $D/n1/test-data.txt)" = "before" ] && [ ! -e $D/n1/test-new.txt ] && ok "the directory is what it was: FORMAT 1, test-data.txt 'before', the new file gone" || bad "directory after the rollback: FORMAT $(cat $D/n1/FORMAT), test-data '$(cat $D/n1/test-data.txt | tr '\n' '|')', new file $(ls $D/n1/test-new.txt 2>&1 | head -1)"
for i in $(seq 1 90); do [ "$($T ctl $API health 2>/dev/null)" = green ] && break; sleep 1; done
[ "$($D/r1/synczero version | head -1)" = "synczero $V0" ] && [ "$($T ctl $API health 2>&1)" = green ] && ok "the older program runs again and the swarm is green" || bad "after the rollback: $($D/r1/synczero version | head -1), health $($T ctl $API health 2>&1 | head -1)"

echo "== 4) a good migrating release keeps its migration; a later release that cannot read it is refused"
pkg 0.9.7 "export SYNCZERO_TEST_NODE_FORMAT=2 SYNCZERO_TEST_MIGRATE=1 SYNCZERO_UPDATE_PROBATION_S=30"
$T release push $D/synczero-0.9.7-linux-x86_64.tar.gz --master $API 2>&1 | head -1 | cut -c1-80
for i in $(seq 1 240); do [ "$($D/r1/synczero version | head -1)" = "synczero 0.9.7" ] && break; sleep 1; done
for i in $(seq 1 120); do grep -q "release 0.9.7 works here" $D/n1.log && break; sleep 1; done
[ "$(cat $D/n1/FORMAT)" = "synczero-node-format 2" ] && grep -q "migrated to format 2" $D/n1/test-data.txt && grep -q "release 0.9.7 works here" $D/n1.log && ok "release 0.9.7 migrated the directory to format 2 and was kept" || bad "after 0.9.7: FORMAT $(cat $D/n1/FORMAT), log: $(grep 'release 0.9.7' $D/n1.log | tail -2 | cut -c1-100)"
pkg 0.9.8 "$CLEAN; export SYNCZERO_UPDATE_PROBATION_S=30"
$T ctl $API health > /dev/null 2>&1; for i in $(seq 1 90); do [ "$($T ctl 127.0.0.1:$(cat $D/n1/api.port) health 2>/dev/null)" = green ] && break; sleep 1; done; API=127.0.0.1:$(cat $D/n1/api.port)
$T release push $D/synczero-0.9.8-linux-x86_64.tar.gz --master $API 2>&1 | head -1 | cut -c1-80
for i in $(seq 1 240); do grep -q "reads a node's data directory in format 1 at most" $D/n1.log && break; sleep 1; done
grep -q "the update to 0.9.8 failed (the installed program is untouched): the new program reads a node's data directory in format 1 at most, and this one is in format 2" $D/n1.log && ok "release 0.9.8 is refused: '$(grep -m1 'reads a node' $D/n1.log | cut -c60-230)'" || bad "no refusal: $(grep 'update to 0.9.8' $D/n1.log | tail -2 | cut -c1-200)"
[ "$($D/r1/synczero version | head -1)" = "synczero 0.9.7" ] && ok "and the installed program is still 0.9.7" || bad "installed: $($D/r1/synczero version | head -1)"
echo; [ $fail = 0 ] && echo "PASS: programs of different releases do not damage each other's data" || { echo "FAIL"; exit 1; }
