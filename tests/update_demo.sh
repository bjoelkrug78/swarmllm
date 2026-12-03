#!/bin/bash
# Software updates (src/update.hpp, docs/DESIGN.md "Updates"). Three nodes run from three release folders (copies of the program that look like an installed release: a launcher, libexec/, START-HERE.txt):
# node 1 (which hosts the leader), node 2, and node 3 started with --no-autoupdate. The owner puts release 0.9.9 into the swarm (`swarmllm release push`); checked:
#   1) the nodes learn of it, fetch it, and install it ONE AT A TIME, the node that hosts the leader LAST; after that they run the new program from their own folders (and the old folder is kept as *.old)
#   2) node 3, which opted out, stays on the old program and is not waited for; the swarm stays green and the model answers
#   3) a release signed by another key is refused; a release with another arithmetic class is put in the swarm but NOT installed by the nodes
#   4) the places the nodes declared (--location) are in the status: ctl status, /status
export SWARMLLM_BEACON_PORT=${SWARMLLM_BEACON_PORT:-47560}   # a private beacon port
HERE=$(cd "$(dirname "$0")/.." && pwd); T=${T:-$HERE/build/swarmllm}; D=${D:-/tmp/swarm_update}; DIMS="--d 64 --heads 4 --layers 3 --ctx 32 --ff 256"; fail=0; NP=()
ok() { echo "  $1"; }; bad() { echo "  FAIL: $1"; fail=1; }
rm -rf "$D"; mkdir -p "$D"
cleanup() { kill ${NP[@]} 2>/dev/null; sleep 1; for p in $(ps -eo pid,args | grep "[s]warmllm.* $D/" | awk '{print $1}'); do kill -9 $p 2>/dev/null; done; for d in /dev/shm/swarmllm-*; do case "$(head -1 "$d/owner" 2>/dev/null)" in "$D"/*) rm -rf "$d";; esac; done; }
trap cleanup EXIT
V0=$($T version | head -1 | awk '{print $2}'); NEW=0.9.9; [ ${#V0} = ${#NEW} ] || { echo "the program's version '$V0' is not as long as '$NEW': this test patches the version in a copy"; exit 1; }
mkrel() { mkdir -p $1/libexec; python3 -I -c "b=open('$T','rb').read().replace(b'$V0', b'$2'); open('$1/libexec/swarmllm-baseline','wb').write(b)"; chmod +x $1/libexec/swarmllm-baseline
  printf '#!/bin/sh\nexec "$(dirname "$0")/libexec/swarmllm-baseline" "$@"\n' > $1/swarmllm; chmod +x $1/swarmllm; echo "a release folder" > $1/START-HERE.txt; }
for i in 1 2 3; do mkrel $D/r$i $V0; done
node() { $D/r$1/swarmllm node --dir $D/n$1 --disk 1G --ram 256M --threads 2 "${@:2}" > $D/n$1.log 2>&1 & NP[$1]=$!; }
port() { for i in $(seq 1 100); do [ -s $D/n$1/api.port ] && { cat $D/n$1/api.port; return; }; sleep 0.1; done; }
jget() { python3 -I -c "import sys,json; d=json.load(sys.stdin); print($1)" 2>/dev/null; }
status() { curl -s -m 5 http://127.0.0.1:$(cat $D/n$1/api.port)/status; }
versions() { status 1 | jget "' '.join(sorted(x['version'] for x in d['nodes']))"; }

echo "== 1) three nodes on release $V0; the owner puts release $NEW into the swarm"
node 1 --new $DIMS --replication 2 --location "52.54,13.41,Berlin Mitte"; node 2 --location 59.9,10.7,Oslo; node 3 --no-autoupdate; for i in 1 2 3; do port $i > /dev/null; done
API1=127.0.0.1:$(port 1); export SWARMLLM_OWNER_KEY=$D/n1/owner.key
for i in $(seq 1 90); do [ "$($T ctl $API1 health 2>/dev/null)" = green ] && break; sleep 1; done
[ "$($T ctl $API1 health)" = green ] && ok "green with 3 nodes, all on $V0: $(versions)" || { bad "not green"; exit 1; }
grep -q "automatic updates: this is release $V0" $D/n1.log && ok "node 1 says: '$(grep -m1 'automatic updates' $D/n1.log | cut -c1-130)'" || bad "node 1 does not say that it updates itself"
grep -q "automatic updates are switched off" $D/n3.log && ok "node 3 (--no-autoupdate) says so" || bad "node 3: $(grep -m1 'update' $D/n3.log)"
mkrel $D/pkg/swarmllm-$NEW-linux-x86_64 $NEW; tar czf $D/swarmllm-$NEW-linux-x86_64.tar.gz -C $D/pkg swarmllm-$NEW-linux-x86_64
# 3a) a release signed by another key is refused (before the real one: nothing must have been installed)
$T owner init --out $D/other.key > /dev/null 2>&1; OUT=$(SWARMLLM_OWNER_KEY=$D/other.key $T release push $D/swarmllm-$NEW-linux-x86_64.tar.gz --master $API1 2>&1); echo "$OUT" | grep -qi "refused\|403\|401\|not signed\|signature" && ok "a release signed by another key is refused: '$(echo "$OUT" | head -1 | cut -c1-100)'" || bad "other key: '$OUT'"
sleep 3; [ "$(versions)" = "$V0 $V0 $V0" ] && ok "nothing changed" || bad "versions after the refused push: $(versions)"
OUT=$($T release push $D/swarmllm-$NEW-linux-x86_64.tar.gz --master $API1 2>&1); echo "$OUT" | grep -q "is in the swarm" && ok "the owner's push: '$(echo "$OUT" | head -1 | cut -c1-110)'" || bad "push: $OUT"
for i in $(seq 1 150); do v=$(versions); [ "$v" = "$V0 $NEW $NEW" ] && break; sleep 1; done
[ "$(versions)" = "$V0 $NEW $NEW" ] && ok "after $i s: nodes 1 and 2 run $NEW, node 3 (opted out) still runs $V0" || bad "versions: $(versions)"

echo; echo "== 2) one at a time, the node that hosts the leader last"
ID1=$(cut -c1-8 $D/n1/worker.id); ID2=$(cut -c1-8 $D/n2/worker.id); TURNS=$(grep -o "the turn of node [0-9a-f]*" $D/n1.log | awk '{print $5}' | tr '\n' ' ')
[ "$TURNS" = "$ID2 $ID1 " ] && ok "the turns, in the leader's log: node 2 ($ID2), then node 1 ($ID1) - the leader's own node last" || bad "turns: '$TURNS' (node 1 is $ID1, node 2 is $ID2)"
for r in 1 2; do [ "$($D/r$r/swarmllm version | head -1)" = "swarmllm $NEW" ] && [ -d $D/r$r.old ] && ok "folder r$r now holds $NEW, the old one is kept as r$r.old" || bad "folder r$r: $($D/r$r/swarmllm version | head -1)"; done
[ "$($D/r3/swarmllm version | head -1)" = "swarmllm $V0" ] && [ ! -d $D/r3.old ] && ok "folder r3 is untouched" || bad "folder r3 changed"
for i in $(seq 1 90); do [ "$($T ctl $API1 health 2>/dev/null)" = green ] && break; sleep 1; done
[ "$($T ctl $API1 health)" = green ] && ok "the swarm is green again, with a new leader if node 1 hosted it: $($T ctl $API1 status | grep -m1 '^MASTER' | cut -c1-70)" || bad "health: $($T ctl $API1 health)"
OUT=$($T ctl $API1 status | grep '^UPDATE'); echo "$OUT" | grep -q "2 of 3 nodes run it" && ok "ctl status: $(echo "$OUT" | cut -c1-150)" || bad "UPDATE line: '$OUT'"
A=$($T ask "The swarm " --node $API1 --max-tokens 8 2>&1 | head -c 40); [ -n "$A" ] && ok "the model answers: '$(echo $A | head -c 30)'" || bad "no answer"

echo; echo "== 3) a release with another arithmetic class is not installed by itself"
OUT=$($T release push $D/swarmllm-$NEW-linux-x86_64.tar.gz --version 0.9.10 --numerics portable-9 --master $API1 2>&1); echo "$OUT" | grep -q "NOT install" && ok "pushed, and the swarm says: '$(echo "$OUT" | head -1 | cut -c1-140)'" || bad "push (other class): $OUT"
sleep 25; [ "$(versions)" = "$V0 $NEW $NEW" ] && ok "nobody installed it" || bad "versions: $(versions)"
$T ctl $API1 status | grep '^UPDATE' | grep -q "NOT installed by itself" && ok "ctl status says so" || bad "UPDATE line: $($T ctl $API1 status | grep '^UPDATE')"
grep -q "computes with another arithmetic" $D/n1.log $D/n2.log && ok "the nodes say why: '$(grep -h -m1 'another arithmetic' $D/n1.log $D/n2.log | cut -c1-120)'" || bad "no node said why"

echo; echo "== 4) where the nodes say they are"
$T ctl $API1 status | grep '^PLACES' | grep -q "2 of 3 nodes say where they are: Berlin Mitte, Oslo" && ok "ctl status: $($T ctl $API1 status | grep '^PLACES')" || bad "PLACES line: '$($T ctl $API1 status | grep '^PLACES')'"
[ "$(status 1 | jget "sorted((x['place'], x['lat'], x['lon']) for x in d['nodes'] if x['located'])")" = "[('Berlin_Mitte', 52.5, 13.4), ('Oslo', 59.9, 10.7)]" ] && ok "/status: the places and the coordinates (rounded to 0.1 degree: 52.54 -> 52.5)" || bad "/status places: $(status 1 | jget "sorted((x['place'], x['lat'], x['lon']) for x in d['nodes'] if x['located'])")"
echo; [ $fail = 0 ] && echo "PASS: the owner's release spreads one node at a time, the leader's node last, and only what the owner signed" || { echo "FAIL"; exit 1; }
