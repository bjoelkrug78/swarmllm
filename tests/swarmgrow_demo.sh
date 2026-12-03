#!/bin/bash
# Growing a RUNNING swarm: train 10 steps, `ctl grow` (2 new blocks on top, MLP 256 -> 384), then check that (1) the grown swarm answers EXACTLY like before,
# (2) every shard has its replicas again (the reconciler repaired the ones that were left behind), (3) training continues and ends with weights bit-identical
# to the same operations done on a single machine: train 10 steps, grow model + checkpoint, train on.
export SYNCZERO_BEACON=off
HERE=$(cd "$(dirname "$0")/.." && pwd); T=${T:-$HERE/build/synczero}; D=${D:-/tmp/swarm_swarmgrow}; M=127.0.0.1:${SYNCZERO_HTTP_PORT:-7080}
DIMS="--d 64 --heads 4 --layers 3 --ctx 32"; COMMON="--batch 4 --lr 3e-3 --log-every 1"; fail=0; PIDS=""
ok() { echo "  $1"; }; bad() { echo "  FAIL: $1"; fail=1; }
wipe_ram() { for d in /dev/shm/synczero-*; do case "$(head -1 "$d/owner" 2>/dev/null)" in "$D"/*) rm -rf "$d";; esac; done; }
rm -rf "$D"; mkdir -p "$D"; wipe_ram; trap 'kill $PIDS 2>/dev/null; wipe_ram' EXIT
cat "$HERE"/src/*.hpp > "$D/corpus.txt"; fp() { $T sum "$1" | cut -d' ' -f1; }
green() { for i in $(seq 1 ${1:-60}); do [ "$($T ctl $M health 2>/dev/null)" = green ] && return 0; sleep 1; done; return 1; }
ask() { curl -s -m 60 http://$M/v1/messages -d '{"max_tokens":48,"temperature":0,"messages":[{"role":"user","content":"static void "}]}' | python3 -I -c 'import sys,json; print(json.load(sys.stdin)["content"][0]["text"])' 2>/dev/null; }

echo "== the same operations on one machine: train 10 steps, grow the model and its checkpoint, train on to step 15"
$T init $D/ref --nodes 1 $DIMS --seed 1 > /dev/null
$T train $D/ref --data $D/corpus.txt --steps 15 --stop-after 10 $COMMON --ckpt $D/ck --ckpt-every 10 > $D/ref1.log 2>&1
$T grow $D/ref $D/refbig --add-layers 2 --ff 384 --ckpt $D/ck --out-ckpt $D/ckbig --seed 1 > /dev/null
$T train $D/refbig --data $D/corpus.txt --steps 15 $COMMON --ckpt $D/ckbig --ckpt-every 100 > $D/ref2.log 2>&1
REF=$(fp $D/refbig); echo "  single-machine result: $REF"

echo; echo "== the swarm (4 workers, R=2)"
$T cluster-init --dir $D/master $DIMS --replication 2 --seed 1 > /dev/null   ; export SYNCZERO_OWNER_KEY=$D/master/owner.key   # the swarm has an owner: dtrain, push, ctl grow ... sign with this key
$T master --dir $D/master --port ${SYNCZERO_CTL_PORT:-7000} --http ${SYNCZERO_HTTP_PORT:-7080} > $D/master.log 2>&1 & PIDS="$PIDS $!"; sleep 0.4
for i in 1 2 3 4; do $T worker --name w0$i --dir $D/w0$i --port $((7100+i)) --master 127.0.0.1:${SYNCZERO_CTL_PORT:-7000} --threads 2 > $D/w0$i.log 2>&1 & PIDS="$PIDS $!"; done
green 40 || { bad "cluster not green"; exit 1; }
$T dtrain --master $M --data $D/corpus.txt --steps 15 --stop-after 10 $COMMON > $D/s1.log 2>&1 || bad "first training run failed"
A1=$(ask); [ -n "$A1" ] && ok "answer before growth: '$(echo "$A1" | tr -c '[:print:]' '.' | cut -c1-40)'" || bad "no answer"

echo; echo "== ctl grow --add-layers 2 --ff 384 (the swarm keeps running)"
$T ctl $M grow --add-layers 2 --ff 384 --seed 1 > $D/grow.out 2>&1 && ok "$(cat $D/grow.out)" || bad "grow failed: $(cat $D/grow.out)"
green 90 && ok "green again: every shard has its replicas" || bad "not green after growth"
curl -s http://$M/status | python3 -I -c '
import sys, json
d = json.load(sys.stdin); c = d["config"]; names = [s["name"] for s in d["shards"]]
bad = [s["name"] for s in d["shards"] if s["fresh_copies"] < d["replication"]]
vs = {s["version"] for s in d["shards"]}
print("  model: %d layers, ff %d, shards %s, versions %s, under-replicated: %s" % (c["layers"], c["ff"], ",".join(names), sorted(vs), bad or "none"))
sys.exit(0 if c["layers"] == 5 and c["ff"] == 384 and len(vs) == 1 and not bad and "l4" in names else 1)' && ok "the swarm now has the grown shape" || bad "unexpected shape after growth"
A2=$(ask); [ "$A1" = "$A2" ] && ok "the grown swarm answers EXACTLY like before (greedy, 48 bytes)" || bad "answer changed after growth: '$A2'"

echo; echo "== training continues on the grown swarm (steps 11..15)"
$T dtrain --master $M --data $D/corpus.txt --steps 15 $COMMON > $D/s2.log 2>&1 && ok "$(grep -m1 '^distributed' $D/s2.log | cut -c1-110)" || bad "training after growth failed: $(tail -2 $D/s2.log)"
rm -rf $D/pulled; $T pull $D/pulled --master $M > /dev/null 2>&1; G=$(fp $D/pulled)
[ "$G" = "$REF" ] && ok "weights are IDENTICAL to the same operations on a single machine ($G)" || bad "weights differ from the single-machine result ($G vs $REF)"
S=$(grep -E "^step +15 " $D/s2.log | awk '{print $4}'); R=$(grep -E "^step +15 " $D/ref2.log | awk '{print $4}'); [ -n "$S" ] && [ "$S" = "$R" ] && ok "loss at step 15: swarm $S, single machine $R" || bad "loss at step 15 differs ($S vs $R)"
[ $fail = 0 ] && echo "PASS: a running swarm grows without changing what it computes" || { echo "FAIL"; exit 1; }
