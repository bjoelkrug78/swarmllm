#!/bin/bash
# The write budget: every worker counts the bytes it writes to disk (kept across restarts) and refuses DEFERRABLE writes - the periodic snapshots - when its
# last 24 hours reached the budget; the trainer then snapshots less often. The final snapshot is essential and always happens. A deferred snapshot changes
# nothing in the result: the weights stay bit-identical to single-process training. The budget here is tiny (3 MB per worker) to force the situation.
export SYNCZERO_BEACON=off
HERE=$(cd "$(dirname "$0")/.." && pwd); T=${T:-$HERE/build/synczero}; D=${D:-/tmp/swarm_budget}; M=127.0.0.1:${SYNCZERO_HTTP_PORT:-7080}
DIMS="--d 64 --heads 4 --layers 3 --ctx 32"; STEPS=80; BATCH=4; BUDGET=3000000; fail=0; PIDS=""; WP=()
ok() { echo "  $1"; }; bad() { echo "  FAIL: $1"; fail=1; }
wipe_ram() { for d in /dev/shm/synczero-*; do case "$(head -1 "$d/owner" 2>/dev/null)" in "$D"/*) rm -rf "$d";; esac; done; }
rm -rf "$D"; mkdir -p "$D"; wipe_ram; trap 'kill $PIDS ${WP[@]} 2>/dev/null; wipe_ram' EXIT
cat "$HERE"/src/*.hpp > "$D/corpus.txt"; fp() { $T sum "$1" | cut -d' ' -f1; }
worker() { $T worker --name w0$1 --dir $D/w0$1 --port $((7100+$1)) --master 127.0.0.1:${SYNCZERO_CTL_PORT:-7000} --threads 2 --write-budget $BUDGET > $D/w0$1.log 2>&1 & WP[$1]=$!; }
stat_json() { curl -s http://$M/status; }

$T init $D/ref --nodes 1 $DIMS --seed 1 > /dev/null; $T train $D/ref --data $D/corpus.txt --steps $STEPS --batch $BATCH --lr 3e-3 --log-every 100 > /dev/null 2>&1; REF=$(fp $D/ref)
$T cluster-init --dir $D/master $DIMS --replication 2 --seed 1 > /dev/null   ; export SYNCZERO_OWNER_KEY=$D/master/owner.key   # the swarm has an owner: dtrain, push, ctl grow ... sign with this key
$T master --dir $D/master --port ${SYNCZERO_CTL_PORT:-7000} --http ${SYNCZERO_HTTP_PORT:-7080} > $D/master.log 2>&1 & PIDS="$PIDS $!"; sleep 0.4
for i in 1 2 3 4; do worker $i; done
for i in $(seq 1 40); do [ "$($T ctl $M health 2>/dev/null)" = green ] && break; sleep 1; done
grep -h "write budget" $D/w01.log | head -1 | sed 's/^\[worker [0-9a-z]*\] /  banner: /'
grep -q "write budget: .* per 24 h.*storage" $D/w01.log && ok "the worker says what its budget is and what kind of storage it found" || bad "no budget banner"

$T dtrain --master $M --data $D/corpus.txt --steps $STEPS --batch $BATCH --lr 3e-3 --log-every 20 --snapshot-every 10 > $D/dtrain.log 2>&1 && ok "training finished" || bad "training failed: $(tail -2 $D/dtrain.log)"
grep -m2 "write budget" $D/dtrain.log | cut -c1-170 | sed 's/^/  /'
grep -q "write budget is used up" $D/dtrain.log && ok "a worker deferred a snapshot because its budget was used up, and the trainer snapshots less often" || bad "no snapshot was deferred (budget too large for this test?)"
rm -rf $D/pulled; $T pull $D/pulled --master $M > /dev/null 2>&1; G=$(fp $D/pulled)
[ "$G" = "$REF" ] && ok "deferred snapshots changed nothing: weights IDENTICAL to single-process training ($G)" || bad "weights differ ($G vs $REF)"
sleep 12   # the counters are saved every 10 s
stat_json | python3 -I -c '
import sys, json
d = json.load(sys.stdin); ns = d["nodes"]
print("  writes in the last 24 h / budget: " + ", ".join("%.1f/%.1f MB" % (n["writes_24h_bytes"] / 1e6, n["write_budget_bytes"] / 1e6) for n in ns))
sys.exit(0 if all(n["write_budget_bytes"] == 3000000 and n["writes_24h_bytes"] > 0 for n in ns) else 1)' && ok "the status shows every worker's writes and budget" || bad "status does not show the budget"
$T ctl $M status | grep -E "^NODE|^w0|^[0-9a-f]{8} " | head -3 | cut -c1-120 | sed 's/^/  /'
BEFORE=$(stat_json | python3 -I -c 'import sys,json; d=json.load(sys.stdin); print([n for n in d["nodes"] if n["name"]=="w01"][0]["writes_24h_bytes"])')
kill -9 ${WP[1]}; wait ${WP[1]} 2>/dev/null; sleep 1; worker 1; sleep 6
AFTER=$(stat_json | python3 -I -c 'import sys,json; d=json.load(sys.stdin); print([n for n in d["nodes"] if n["name"]=="w01"][0]["writes_24h_bytes"])')
[ "$AFTER" -ge "$BEFORE" ] && [ "$AFTER" -gt 0 ] && ok "a restarted worker keeps its count ($BEFORE -> $AFTER bytes)" || bad "the count was lost on restart ($BEFORE -> $AFTER)"
[ $fail = 0 ] && echo "PASS: the write budget defers snapshots, not correctness" || { echo "FAIL"; exit 1; }
