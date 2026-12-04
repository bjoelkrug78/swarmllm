#!/bin/bash
# Audits (src/master.hpp "audit_pass", docs/DESIGN.md "Fair use, version 2: audits"): the arithmetic is the same on every machine, so two honest holders of a shard give the same bits. The leader sends all holders of a shard the
# same fixed input and compares the answers; the holders that differ from a trusted node or from a strict majority are DISTRUSTED. Four nodes, replication 3, audits every 3 s; node 4 is started with a fault (its answers are wrong
# in the lowest bit of the first number: SYNCZERO_TEST_FAULT=wrong_compute). Checked:
#   1) before the fault is used (all honest, 25 s): audits run, no wrong answer is found - no false alarm
#   2) with node 4 in the swarm: it is found and DISTRUSTED, the others are not; its copies are replaced on the honest nodes, the swarm is green without it and answers
#   3) the owner can forgive it (ctl forgive): the audit finds it again
export SYNCZERO_BEACON_PORT=${SYNCZERO_BEACON_PORT:-47567} SYNCZERO_CTL_PORT=${SYNCZERO_CTL_PORT:-17500} SYNCZERO_HTTP_PORT=${SYNCZERO_HTTP_PORT:-17580} SYNCZERO_AUDIT_S=3
HERE=$(cd "$(dirname "$0")/.." && pwd); T=${T:-$HERE/build/synczero}; D=${D:-/tmp/synczero_audit}; fail=0; NP=()
ok() { echo "  $1"; }; bad() { echo "  FAIL: $1"; fail=1; }
cleanup() { kill ${NP[@]} 2>/dev/null; sleep 1; for p in $(ps -eo pid,args | grep "[s]ynczero.* $D/" | awk '{print $1}'); do kill -9 $p 2>/dev/null; done; for d in /dev/shm/synczero-*; do case "$(head -1 "$d/owner" 2>/dev/null)" in "$D"/*) rm -rf "$d";; esac; done; }
trap cleanup EXIT
rm -rf "$D"; mkdir -p "$D"
jget() { python3 -I -c "import sys,json; d=json.load(sys.stdin); print($1)" 2>/dev/null; }
status() { curl -s -m 5 http://$API/status; }
for i in 1 2 3; do $T node --dir $D/n$i --disk 1G --ram 256M --threads 2 $( [ $i = 1 ] && echo "--new --d 64 --heads 4 --layers 3 --ctx 32 --ff 256 --replication 3" ) > $D/n$i.log 2>&1 & NP[$i]=$!; [ $i = 1 ] && sleep 5; done
for i in $(seq 1 60); do [ -s $D/n1/api.port ] && break; sleep 1; done; API=127.0.0.1:$(cat $D/n1/api.port); export SYNCZERO_OWNER_KEY=$D/n1/owner.key
for i in $(seq 1 90); do [ "$($T ctl $API health 2>/dev/null)" = green ] && [ "$(status | jget "d['data']['shards'] if False else min(s['fresh_copies'] for s in d['shards'])")" = 3 ] && break; sleep 1; done
[ "$($T ctl $API health)" = green ] && ok "three honest nodes, three copies of every shard" || { bad "not green"; exit 1; }
echo "== 1) honest nodes: audits run, nothing is found"
sleep 25; RUNS=$(status | jget "d['audit']['runs']"); MM=$(status | jget "d['audit']['mismatches']"); DS=$(status | jget "d['audit']['disputes']")
[ "$RUNS" -ge 4 ] && [ "$MM" = 0 ] && [ "$DS" = 0 ] && ok "$RUNS audits, no wrong answer, no dispute: $($T ctl $API status | grep '^AUDIT' | cut -c1-170)" || bad "audits $RUNS, wrong answers $MM, disputes $DS"
echo "== 2) a node that computes wrongly joins"
SYNCZERO_TEST_FAULT=wrong_compute $T node --dir $D/n4 --disk 1G --ram 256M --threads 2 > $D/n4.log 2>&1 & NP[4]=$!
ID4=$(for i in $(seq 1 60); do [ -s $D/n4/worker.id ] && { cut -c1-8 $D/n4/worker.id; break; }; sleep 1; done)
for i in $(seq 1 60); do [ "$(status | jget "sum(1 for x in d['nodes'] if x['state']=='alive')")" = 4 ] && break; sleep 1; done
$T ctl $API replication 4 > /dev/null 2>&1   # (replication 3 would leave the new node without a copy of anything: nothing to compare; with 4 every node holds every shard)
for i in $(seq 1 180); do DL=$(status | jget "d['audit']['distrusted']"); [ "$DL" != "[]" ] && break; sleep 1; done
[ "$DL" = "['$ID4']" ] && ok "after $i s the faulty node ($ID4) is the only one distrusted" || bad "distrusted: $DL (the faulty node is $ID4)"
$T ctl $API status | grep '^AUDIT' | cut -c1-260 | sed 's/^/  /'
grep -q "AUDIT of .*DISTRUSTED" $D/n1.log $D/n2.log $D/n3.log $D/n4.log && ok "the leader says: '$(grep -h -m1 'AUDIT of' $D/n*.log | cut -c1-170)'" || bad "no audit message in the logs"
$T ctl $API replication 3 > /dev/null 2>&1   # (four copies of everything need four honest nodes: the swarm is yellow until the owner asks for three)
sleep 15; NH=$(status | jget "sum(1 for x in d['nodes'] if x['state']=='alive')"); [ "$NH" = 3 ] && ok "the swarm counts three nodes alive (the distrusted one does not count)" || bad "alive nodes: $NH"
for i in $(seq 1 60); do [ "$($T ctl $API health 2>/dev/null)" = green ] && break; sleep 1; done
[ "$($T ctl $API health)" = green ] && ok "the swarm is green without it" || bad "health: $($T ctl $API health)"
MM=$(status | jget "d['audit']['mismatches']"); [ "$MM" = 1 ] && ok "exactly one wrong answer was ever found (no honest node was accused)" || bad "wrong answers found: $MM"
A=$($T ask "The swarm " --node $API --max-tokens 8 2>&1 | head -c 40); [ -n "$A" ] && ok "the model answers" || bad "no answer"
echo "== 3) the owner forgives it; the next audit finds it again"
OUT=$($T ctl $API forgive $ID4 2>&1); echo "$OUT" | grep -q '"ok":true' && ok "forgiven: $OUT" || bad "forgive: $OUT"
$T ctl $API replication 4 > /dev/null 2>&1   # (with three copies and four nodes one copy is surplus, and which node loses it is the leader's choice: with four, the forgiven node holds every shard again and can be audited)
for i in $(seq 1 120); do [ "$(status | jget "d['audit']['mismatches']")" -ge 2 ] 2>/dev/null && break; sleep 1; done
[ "$(status | jget "d['audit']['distrusted']")" = "['$ID4']" ] && ok "the audit found it again after $i s" || bad "after forgiving: $(status | jget "d['audit']['distrusted']")"
echo; [ $fail = 0 ] && echo "PASS: a node that computes wrongly is found by comparing answers and is not used any more" || { echo "FAIL"; exit 1; }
