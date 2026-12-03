#!/bin/bash
# A release that does not work is taken back (src/update.hpp "after an update", docs/DESIGN.md "Updates"). Two nodes run from two release folders. The owner puts release 0.9.9 into the swarm - a program that starts
# but never becomes healthy here (SYNCZERO_TEST_NEVER_HEALTHY, set by that release's launcher). Checked:
#   1) the first node installs it, restarts, is not healthy within the probation (75 s here: a node that hosts the leader needs its restart, the search for a leader and an election within it), puts the previous program back (the new folder stays as *.bad), remembers the release as bad
#   2) the leader pauses the rollout (UPDATE line: PAUSED): the second node never installs it; the swarm is green and answers
#   3) a good release 0.9.8 installs afterwards and is KEPT: the probation file is gone and the node says it works
export SYNCZERO_BEACON_PORT=${SYNCZERO_BEACON_PORT:-47561}
HERE=$(cd "$(dirname "$0")/.." && pwd); T=${T:-$HERE/build/synczero}; D=${D:-/tmp/swarm_rollback}; DIMS="--d 64 --heads 4 --layers 3 --ctx 32 --ff 256"; fail=0; NP=()
ok() { echo "  $1"; }; bad() { echo "  FAIL: $1"; fail=1; }
rm -rf "$D"; mkdir -p "$D"
cleanup() { kill ${NP[@]} 2>/dev/null; sleep 1; for p in $(ps -eo pid,args | grep "[s]ynczero.* $D/" | awk '{print $1}'); do kill -9 $p 2>/dev/null; done; for d in /dev/shm/synczero-*; do case "$(head -1 "$d/owner" 2>/dev/null)" in "$D"/*) rm -rf "$d";; esac; done; }
trap cleanup EXIT
V0=$($T version | head -1 | awk '{print $2}'); [ ${#V0} = 5 ] || { echo "the program's version '$V0' is not 5 characters long: this test patches the version in a copy"; exit 1; }
mkrel() {   # DIR VERSION [extra launcher lines]
  mkdir -p $1/libexec; python3 -I -c "b=open('$T','rb').read().replace(b'$V0', b'$2'); open('$1/libexec/synczero-baseline','wb').write(b)"; chmod +x $1/libexec/synczero-baseline
  printf '#!/bin/sh\n%s\nexec "$(dirname "$0")/libexec/synczero-baseline" "$@"\n' "$3" > $1/synczero; chmod +x $1/synczero; echo "a release folder" > $1/START-HERE.txt; }
for i in 1 2; do mkrel $D/r$i $V0 "unset SYNCZERO_TEST_NEVER_HEALTHY; export SYNCZERO_UPDATE_PROBATION_S=75"; done
node() { $D/r$1/synczero node --dir $D/n$1 --disk 1G --ram 256M --threads 2 "${@:2}" > $D/n$1.log 2>&1 & NP[$1]=$!; }
port() { for i in $(seq 1 100); do [ -s $D/n$1/api.port ] && { cat $D/n$1/api.port; return; }; sleep 0.1; done; }
jget() { python3 -I -c "import sys,json; d=json.load(sys.stdin); print($1)" 2>/dev/null; }
versions() { for n in 1 2; do v=$(curl -s -m 5 http://127.0.0.1:$(cat $D/n$n/api.port)/status | jget "' '.join(sorted(x['version'] for x in d['nodes']))"); [ -n "$v" ] && { echo "$v"; return; }; done; }
versions_old() { curl -s -m 5 http://127.0.0.1:$(cat $D/n1/api.port)/status | jget "' '.join(sorted(x['version'] for x in d['nodes']))"; }
pkg() { mkrel $D/pkg/synczero-$1-linux-x86_64 $1 "$2"; tar czf $D/synczero-$1-linux-x86_64.tar.gz -C $D/pkg synczero-$1-linux-x86_64; }

echo "== 1) a release whose program never becomes healthy is taken back"
node 1 --new $DIMS --replication 2; node 2; for i in 1 2; do port $i > /dev/null; done
API1=127.0.0.1:$(port 1); export SYNCZERO_OWNER_KEY=$D/n1/owner.key
for i in $(seq 1 90); do [ "$($T ctl $API1 health 2>/dev/null)" = green ] && break; sleep 1; done
[ "$($T ctl $API1 health)" = green ] && ok "green with 2 nodes on $V0: $(versions)" || { bad "not green"; exit 1; }
pkg 0.9.9 'export SYNCZERO_TEST_NEVER_HEALTHY=1; export SYNCZERO_UPDATE_PROBATION_S=40'
$T release push $D/synczero-0.9.9-linux-x86_64.tar.gz --master $API1 2>&1 | head -1 | cut -c1-90
for i in $(seq 1 240); do grep -q "putting the previous program back" $D/n2.log && break; sleep 1; done
grep -q "putting the previous program back" $D/n2.log && ok "node 2 says: '$(grep -m1 'does not work here' $D/n2.log | cut -c1-150)'" || { bad "node 2 did not roll back: $(tail -3 $D/n2.log | cut -c1-120)"; }
sleep 8
[ "$($D/r2/synczero version | head -1)" = "synczero $V0" ] && [ -d $D/r2.bad ] && ok "folder r2 holds $V0 again, the bad release is kept as r2.bad" || bad "folder r2: $($D/r2/synczero version | head -1); bad dir: $(ls -d $D/r2.bad 2>&1)"
[ -s $D/n2/update/bad ] && [ ! -e $D/n2/update/probation ] && ok "node 2 remembers the release as bad (update/bad), the probation file is gone" || bad "update/bad: $(cat $D/n2/update/bad 2>&1 | cut -c1-20); probation: $(ls $D/n2/update 2>&1)"

echo; echo "== 2) the rollout is paused: nobody else installs it"
for i in $(seq 1 60); do $T ctl $API1 status | grep '^UPDATE' | grep -q PAUSED && break; sleep 1; done
$T ctl $API1 status | grep '^UPDATE' | grep -q PAUSED && ok "ctl status: $($T ctl $API1 status | grep '^UPDATE' | cut -c1-200)" || bad "UPDATE line: $($T ctl $API1 status | grep '^UPDATE')"
for i in $(seq 1 30); do grep -q "is PAUSED" $D/n1.log $D/n2.log && break; sleep 1; done
grep -q "is PAUSED" $D/n1.log $D/n2.log && ok "the leader says: '$(grep -h -m1 'PAUSED' $D/n1.log $D/n2.log | cut -c1-140)'"
sleep 45; [ "$(versions)" = "$V0 $V0" ] && [ ! -d $D/r1.old ] && ok "node 1 never installed it (45 s later: $(versions))" || bad "versions: $(versions); r1.old: $(ls -d $D/r1.old 2>&1)"
for i in $(seq 1 90); do [ "$($T ctl $API1 health 2>/dev/null)" = green ] && break; sleep 1; done
[ "$($T ctl $API1 health)" = green ] && ok "the swarm is green" || bad "health: $($T ctl $API1 health)"
A=$($T ask "The swarm " --node $API1 --max-tokens 8 2>&1 | head -c 40); [ -n "$A" ] && ok "the model answers" || bad "no answer"

echo; echo "== 3) a good release is installed and kept"
pkg 0.9.8 'unset SYNCZERO_TEST_NEVER_HEALTHY; export SYNCZERO_UPDATE_PROBATION_S=240'   # (a node that hosts the leader needs its restart, the search for a leader and the election - in a swarm of two that can take a minute - within the limit)
$T release push $D/synczero-0.9.8-linux-x86_64.tar.gz --master $API1 2>&1 | head -1 | cut -c1-90
for i in $(seq 1 240); do [ "$(versions)" = "0.9.8 0.9.8" ] && break; sleep 1; done
[ "$(versions)" = "0.9.8 0.9.8" ] && ok "after $i s both nodes run 0.9.8" || bad "versions: $(versions)"
for i in $(seq 1 300); do grep -q "works here" $D/n1.log && grep -q "works here" $D/n2.log && break; sleep 1; done
grep -q "works here" $D/n2.log && ok "node 2: '$(grep -m1 'works here' $D/n2.log | cut -c1-120)'" || bad "node 2 never said the release works: $(tail -2 $D/n2.log | cut -c1-100)"
[ ! -e $D/n2/update/probation ] && [ ! -e $D/n1/update/probation ] && ok "no probation file left on either node" || bad "probation files: $(ls $D/n1/update $D/n2/update | tr '\n' ' ')"
for i in $(seq 1 90); do [ "$($T ctl $API1 health 2>/dev/null)" = green ] && break; sleep 1; done
[ "$($T ctl $API1 health)" = green ] && ok "the swarm is green" || bad "health: $($T ctl $API1 health)"
echo; [ $fail = 0 ] && echo "PASS: a release that does not work is taken back and not rolled out further; a good one is kept" || { echo "FAIL"; exit 1; }
