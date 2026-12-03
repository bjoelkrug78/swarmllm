#!/bin/bash
# A node the owner has allowed to train (docs/DESIGN.md, "Privileges and identities", delegated trainer keys). The swarm trains by itself on a node that holds the owner's key - which is
# the owner's own machine, often switched off. `ctl trainer allow NODE` lets a node that runs around the clock train instead, with ITS OWN key and nothing else: no owner key is copied.
# Three nodes (replication 2: any two hold the whole model). Node 1 made the swarm and holds the owner's key; nodes 2 and 3 do not. Checked:
#   1) the owner's node trains by itself; it is stopped (hibernation of the trainer, not of the swarm): the two other nodes hold the whole model but nobody may train - nothing happens
#   2) the owner allows node 2: node 2 starts the trainer by itself, from the stored step, with its own key (`--trainer-key`), no owner key in its directory; the swarm trains again
#   3) what a trainer's key cannot do: change policy, the intent, the list of trainers, the corpus (HTTP: 401); push weights over the model or put a chunk (workers: forbidden); a node that
#      was not allowed cannot train either; what it can: the commands of a training run
#   4) the owner takes the permission back: node 2's trainer ends, its credential is refused
#   5) the owner's node comes back and trains again; the weights after all this - trained by the owner's node, then by an allowed node, then by the owner's node - are IDENTICAL to one
#      uninterrupted single-process run of the same number of steps
export SYNCZERO_BEACON_PORT=${SYNCZERO_BEACON_PORT:-47324}   # a private beacon port: never mix with a real swarm on this network
HERE=$(cd "$(dirname "$0")/.." && pwd); T=${T:-$HERE/build/synczero}; D=${D:-/tmp/swarm_trainerkey}
DIMS="--d 64 --heads 4 --layers 3 --ctx 32"; BATCH=8; fail=0; NP=()
ok() { echo "  $1"; }; bad() { echo "  FAIL: $1"; fail=1; }
rm -rf "$D"; mkdir -p "$D/corpus" "$D/nohome"
cleanup() { kill ${NP[@]} 2>/dev/null; sleep 1; pkill -9 -f "[s]ynczero (node|master|dtrain) .*$D" 2>/dev/null; for d in /dev/shm/synczero-*; do case "$(head -1 "$d/owner" 2>/dev/null)" in "$D"/*) rm -rf "$d";; esac; done; }
trap cleanup EXIT
fp() { $T sum "$1" | cut -d' ' -f1; }
node() { $T node --dir $D/n$1 --disk 1G --ram 256M --threads 2 "${@:2}" > $D/n$1.log 2>&1 & NP[$1]=$!; }
port() { for i in $(seq 1 100); do [ -s $D/n$1/api.port ] && { cat $D/n$1/api.port; return; }; sleep 0.1; done; }
jget() { python3 -I -c "import sys,json; d=json.load(sys.stdin); print($1)" 2>/dev/null; }
status() { curl -s -m 5 http://127.0.0.1:$(cat $D/n$1/api.port)/status; }
life() { status $1 | jget "d['life']['$2']"; }
step() { status $1 | jget "d['training']['step']"; }
wait_for() { local n=$1; shift; for i in $(seq 1 $n); do "$@" 2>/dev/null && return 0; sleep 1; done; return 1; }
eq() { [ "$("${@:2}")" = "$1" ]; }
ge() { local v; v=$("${@:2}"); [ -n "$v" ] && [ "$v" -ge "$1" ] 2>/dev/null; }
stop_node() { kill ${NP[$1]} 2>/dev/null; for i in $(seq 1 240); do kill -0 ${NP[$1]} 2>/dev/null || return 0; sleep 0.5; done; return 1; }
stored_steps() {
python3 -I - $D <<'PY'
import glob, os, struct, sys
steps = set()
for p in glob.glob(sys.argv[1] + "/n*/shards/*.opt"):
    if os.path.basename(p).count(".") != 1: continue
    h = open(p, "rb").read(16)
    if h[:8] == b"SWOPT001": steps.add(struct.unpack("<Q", h[8:16])[0])
print(" ".join(str(s) for s in sorted(steps)))
PY
}
reference() { rm -rf $D/ref; $T init $D/ref --nodes 1 $DIMS --seed 1 > /dev/null; $T train $D/ref --data $D/corpus --steps $1 --batch $BATCH --lr 3e-3 --lr-schedule constant --log-every 100000 > /dev/null 2>&1; fp $D/ref; }
trainer_lease() {   # trainer_lease KEYFILE: a trainer's lease (L2) made by the Python reference, for a raw command to a worker
python3 -I - "$1" <<PY
import sys, time; sys.path.insert(0, "$HERE/tests"); import ed25519_ref as e
seed = bytes.fromhex(open(sys.argv[1]).read().split()[0]); pk = e.secret_to_public(seed).hex(); exp = int(time.time()) + 300
print("L2.%d.%s.%s" % (exp, pk, e.sign(seed, ("synczero-lease-v2\n%d\n%s" % (exp, pk)).encode()).hex()))
PY
}
raw() { exec 3<>/dev/tcp/$1/$2; printf '%s\n' "$3" >&3; IFS= read -r -t 8 REPLY <&3; exec 3>&-; echo "$REPLY"; }
as_trainer() { env -u SYNCZERO_OWNER_KEY HOME=$D/nohome SYNCZERO_TRAINER_KEY=$D/n2/node.key "$@"; }   # a command from a machine that holds node 2's key and no owner key

cat "$HERE"/src/*.hpp > "$D/all.txt"; head -c 60000 "$D/all.txt" > "$D/corpus/a.txt"; tail -c +60001 "$D/all.txt" | head -c 50000 > "$D/corpus/b.txt"; head -c 30000 "$HERE/README.md" > "$D/corpus/c.txt"

echo "== 1) the owner's node trains by itself; then it is switched off"
node 1 --new $DIMS --replication 2; node 2; node 3
for i in 1 2 3; do port $i > /dev/null; done
for i in $(seq 1 90); do [ "$($T ctl 127.0.0.1:$(port 1) health 2>/dev/null)" = green ] && break; sleep 1; done
[ "$($T ctl 127.0.0.1:$(port 1) health)" = green ] && ok "green with 3 nodes" || { bad "not green"; exit 1; }
export SYNCZERO_OWNER_KEY=$D/n1/owner.key; API1=127.0.0.1:$(port 1)
$T data add $D/corpus --chunk 8K > /dev/null 2>&1 || bad "data add"
for i in $(seq 1 60); do r=$(status 1 | jget "'%d %d' % (d['data']['copies_min'], d['data']['under_replicated'])"); [ "$r" = "2 0" ] && break; sleep 1; done
wait_for 90 eq auto life 1 training && wait_for 90 ge 60 step 1 && ok "node 1 (the owner's key) trains by itself: step $(step 1)" || bad "no training: $(life 1 training) / $(life 1 note)"
[ ! -f $D/n2/owner.key ] && [ ! -f $D/n3/owner.key ] && ok "nodes 2 and 3 have no owner key in their directories" || bad "an owner key on node 2 or 3"
OUT=$($T ctl $API1 trainer); echo "$OUT" | grep -q "no node has been allowed to train" && ok "ctl trainer: '$(echo "$OUT" | cut -c1-90)'" || bad "ctl trainer before: '$OUT'"
stop_node 1 && ok "node 1 stopped (its trainer ended with a final snapshot first)" || bad "node 1 did not stop"
S1=$(stored_steps | tr ' ' '\n' | sort -n | tail -1); [ -n "$S1" ] && [ "$S1" -ge 60 ] && ok "the model is stored at step $S1" || bad "stored steps: '$(stored_steps)'"
wait_for 120 eq awake life 2 state && ok "nodes 2 and 3 hold the whole model: awake, a new leader was elected" || bad "not awake: $(life 2 state)"
sleep 12
[ "$(life 2 training)" = waiting ] && ok "but nobody may train: '$(life 2 note | cut -c1-120)'" || bad "state without a trainer: '$(life 2 training)'"
[ "$(pgrep -f "[s]ynczero dtrain .*$D" | wc -l)" = 0 ] && ok "no trainer runs" || bad "a trainer runs"

echo; echo "== 2) the owner allows node 2: it trains with its own key"
N2=$(cut -c1-8 $D/n2/worker.id); N3=$(cut -c1-8 $D/n3/worker.id)
OUT=$($T ctl trainer allow $N2 2>&1); RC=$?; [ $RC = 0 ] && ok "$(echo "$OUT" | cut -c1-150)" || bad "ctl trainer allow: rc $RC '$OUT'"
T0=$(date +%s); wait_for 90 eq auto life 2 training && ok "node 2 started the trainer by itself, $(( $(date +%s) - T0 )) s later: $($T ctl 127.0.0.1:$(port 2) status | grep '^LIFE' | cut -c1-110)" || bad "no training on node 2: $(life 2 training) / $(life 2 note)"
grep -q "steps $((S1 + 1))\.\." $D/n2/trainer.log && ok "from the stored step: '$(grep -o "steps $((S1 + 1))\.\.[0-9]*" $D/n2/trainer.log | tail -1)'" || bad "node 2's trainer did not resume at step $((S1 + 1)): $(grep 'distributed training' $D/n2/trainer.log | tail -1 | cut -c1-200)"
CMD=$(pgrep -af "[s]ynczero dtrain .*$D/n2/node.key" | head -1); [ -n "$CMD" ] && ! echo "$CMD" | grep -q -- "--owner-key" && ok "its trainer runs with --trainer-key $D/n2/node.key and no owner key" || bad "trainer command line: '$CMD'"
wait_for 60 ge $((S1 + 40)) step 2 && ok "the swarm trains again: step $(step 2), loss $(status 2 | jget "'%.2f' % d['training']['loss']"), without the owner's node" || bad "step after the permission: $(step 2)"
$T ctl 127.0.0.1:$(port 2) status | grep -q "^TRAINERS nodes the owner allowed to train: $N2" && ok "ctl status: $($T ctl 127.0.0.1:$(port 2) status | grep '^TRAINERS' | cut -c1-120)" || bad "no TRAINERS line"

echo; echo "== 3) what a trainer's key cannot do"
LEADER=$(status 2 | jget 'd["master"]["address"]')
for what in "budget capacity 10" "train off" "trainer allow $N3" "trainer remove $N2"; do
  OUT=$(as_trainer $T ctl $LEADER $what 2>&1); RC=$?; [ $RC != 0 ] && echo "$OUT" | grep -q "HTTP 401: a trainer's credential is good for training only" && ok "ctl $what: refused ($(echo "$OUT" | grep -m1 'HTTP 401' | cut -c1-90))" || bad "ctl $what with a trainer key: rc $RC '$(echo "$OUT" | head -2 | tr '\n' ' ')'"
done
OUT=$(as_trainer $T data add $D/corpus/a.txt 2>&1); RC=$?; [ $RC != 0 ] && echo "$OUT" | grep -q "HTTP 401" && ok "data add (the corpus is the owner's): refused" || bad "data add with a trainer key: rc $RC '$(echo "$OUT" | head -2 | tr '\n' ' ')'"
WADDR=$(status 2 | jget '[n for n in d["nodes"] if n["state"] == "alive"][0]["address"]'); WH=${WADDR%:*}; WP=${WADDR#*:}
L2=$(trainer_lease $D/n2/node.key); R=$(raw $WH $WP "~$L2 TINFO l0"); echo "$R" | grep -q "^OK" && ok "a command of a training run with node 2's lease is accepted: '$R'" || bad "TINFO with a trainer lease: '$R'"
R=$(raw $WH $WP "~$L2 PUT l0 999999"); echo "$R" | grep -q "ERR forbidden: a trainer's credential is good for training only" && ok "PUT (push weights over the model) with it: '$(echo "$R" | cut -c1-90)'" || bad "PUT with a trainer lease: '$R'"
R=$(raw $WH $WP "~$L2 TDPUT d999999 ffffffffffffffffffffffffffffffff #0"); echo "$R" | grep -q "ERR forbidden: a trainer's credential is good for training only" && ok "TDPUT (a chunk of the corpus) with it: refused" || bad "TDPUT with a trainer lease: '$R'"
L3=$(trainer_lease $D/n3/node.key); R=$(raw $WH $WP "~$L3 TINFO l0"); echo "$R" | grep -q "ERR forbidden: this key is not allowed to train" && ok "node 3's lease (the owner did not allow node 3): '$(echo "$R" | cut -c1-100)'" || bad "TINFO with node 3's lease: '$R'"

echo; echo "== 4) the owner takes the permission back"
OUT=$($T ctl trainer remove $N2 2>&1); RC=$?; [ $RC = 0 ] && ok "$(echo "$OUT" | cut -c1-110)" || bad "ctl trainer remove: rc $RC '$OUT'"
wait_for 60 eq 0 bash -c "pgrep -f '[s]ynczero dtrain .*$D/n2/node.key' | wc -l" && ok "node 2's trainer has ended" || bad "node 2's trainer still runs"
sleep 2; R=$(raw $WH $WP "~$L2 TINFO l0"); echo "$R" | grep -q "ERR forbidden" && ok "and its lease is refused now: '$(echo "$R" | cut -c1-90)'" || bad "node 2's lease after the removal: '$R'"
for i in $(seq 1 60); do [ "$(life 2 training)" != auto ] && break; sleep 1; done   # (the leader counts a trainer as running until it has reported that it ended)
[ "$(life 2 training)" != auto ] && ok "the swarm waits for a trainer: '$(life 2 note | cut -c1-90)'" || bad "training goes on after the removal"

echo; echo "== 5) the owner's node comes back: the model is one organism, whoever trained it"
node 1; port 1 > /dev/null
trainer_now() { status 2 | jget "d['training']['trainer'] if d['training']['active'] else ''"; }   # who trains right now, as the leader sees it
N1=$(cut -c1-8 $D/n1/worker.id); wait_for 150 eq auto-$N1 trainer_now && ok "training goes on, on the owner's node again: auto-$N1" || bad "no training by the owner's node after it returned: '$(trainer_now)' / $(life 2 note)"
wait_for 90 ge $((S1 + 100)) step 2; sleep 3
$T ctl $API1 train off > /dev/null 2>&1; wait_for 90 eq off life 2 training; wait_for 60 eq 0 bash -c "pgrep -f '[s]ynczero dtrain .*$D' | wc -l"
ALL=$(stored_steps); S2=${ALL##* }; [ -n "$S2" ] && [ "$S2" -gt "$S1" ] && ok "the stored step is $S2 ($(( S2 - S1 )) steps after node 1 was switched off)" || { bad "stored steps '$ALL'"; S2=0; }
for i in 1 2 3 4 5; do rm -rf $D/pulled; $T pull $D/pulled > /dev/null 2>&1 && break; sleep 2; done; G=$(fp $D/pulled); R=$(reference $S2)
[ "$G" = "$R" ] && ok "the weights after $S2 steps - trained by node 1, by node 2 under the owner's permission, by node 1 again - are IDENTICAL to one uninterrupted single-process run ($G)" || bad "weights differ: swarm $G, uninterrupted $R"
[ $fail = 0 ] && echo "PASS: a node the owner allowed to train trains the swarm with its own key, for training only" || { echo "FAIL"; exit 1; }
