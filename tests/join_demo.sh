#!/bin/bash
# The volunteer experience: workers are started with ONLY the master address and what the machine offers (disk, RAM, threads) - no name, no
# directory, no port. Checks: the master prints the join command; every worker gets its own random 128-bit ID and a free port; the ID survives a
# restart (same node, no duplicate); two workers cannot share a data directory; the cluster serves.
export SYNCZERO_BEACON=off   # these demos name the master explicitly: do not announce a test swarm on the real network
HERE=$(cd "$(dirname "$0")/.." && pwd); T=${T:-$HERE/build/synczero}; D=${D:-/tmp/swarm_join}; M=127.0.0.1:${SYNCZERO_HTTP_PORT:-7080}
rm -rf "$D"; mkdir -p "$D"; PIDS=""; fail=0; trap 'kill $PIDS 2>/dev/null' EXIT
ok() { echo "  $1"; }; bad() { echo "  FAIL: $1"; fail=1; }
status() { curl -s "http://$M/status"; }
ids() { status | python3 -I -c 'import sys,json; print(" ".join(sorted(n["name"] for n in json.load(sys.stdin)["nodes"])))'; }
wait_green() { for i in $(seq 1 ${1:-30}); do [ "$($T ctl $M health 2>/dev/null)" = green ] && return 0; sleep 1; done; return 1; }
worker() { # n  -> a worker whose HOME is private to it, started with nothing but quotas
  HOME=$D/home$1 $T worker --master 127.0.0.1:${SYNCZERO_CTL_PORT:-7000} --disk 1G --ram 256M --threads 2 > $D/w$1.log 2>&1 & echo $!; }

$T cluster-init --dir $D/master --d 64 --heads 4 --layers 3 --ctx 32 --replication 2 --seed 1 > /dev/null   ; export SYNCZERO_OWNER_KEY=$D/master/owner.key   # the swarm has an owner: dtrain, push, ctl grow ... sign with this key
$T master --dir $D/master --port ${SYNCZERO_CTL_PORT:-7000} --http ${SYNCZERO_HTTP_PORT:-7080} > $D/master.log 2>&1 & PIDS="$PIDS $!"; sleep 0.6
grep -q "synczero worker --master 127.0.0.1:${SYNCZERO_CTL_PORT:-7000} --disk" $D/master.log && ok "the master prints the join command: $(grep -m1 'to add a worker' $D/master.log | sed 's/.*:   //')" || bad "no join command in the master's output"
mkdir -p $D/home1 $D/home2 $D/home3
P1=$(worker 1); P2=$(worker 2); P3=$(worker 3); PIDS="$PIDS $P1 $P2 $P3"
wait_green 40 && ok "3 workers started with only --master/--disk/--ram/--threads: cluster is green" || { bad "cluster did not become green"; tail -3 $D/w1.log; }
IDS=$(ids); N=$(echo $IDS | wc -w)
[ "$N" = 3 ] && ok "3 distinct nodes registered" || bad "expected 3 nodes, got $N ($IDS)"
echo "$IDS" | tr ' ' '\n' | grep -vqE '^[0-9a-f]{32}$' && bad "an ID is not 32 hex characters: $IDS" || ok "every ID is 32 hex characters (128 random bits), e.g. $(echo $IDS | cut -d' ' -f1)"
[ "$(cat $D/home1/.synczero/worker/worker.id)" != "$(cat $D/home2/.synczero/worker/worker.id)" ] && ok "IDs differ between workers; each is kept in its data directory (\$HOME/.synczero/worker/worker.id)" || bad "two workers have the same ID"
PORTS=$(status | python3 -I -c 'import sys,json; print(" ".join(n["address"].split(":")[1] for n in json.load(sys.stdin)["nodes"]))')
[ "$(echo $PORTS | tr ' ' '\n' | sort -u | wc -l)" = 3 ] && ok "each worker picked its own free port ($PORTS)" || bad "ports not distinct: $PORTS"
$T ctl $M status | grep -qE '^[0-9a-f]{8} +alive' && ok "tables show the short form (first 8 characters)" || bad "status table does not show short IDs"
status | python3 -I -c 'import sys,json; d=json.load(sys.stdin); sys.exit(0 if d["pipeline"]["available"] else 1)' && ok "the pipeline is available" || bad "pipeline unavailable"

# a second worker in the same data directory must be refused
if HOME=$D/home2 timeout 10 $T worker --master 127.0.0.1:${SYNCZERO_CTL_PORT:-7000} --disk 1G --ram 256M --threads 2 > $D/dup.log 2>&1; then bad "a second worker in the same directory was accepted"
else grep -q "another worker is already using" $D/dup.log && ok "a second worker in the same data directory is refused ($(grep -m1 error $D/dup.log | cut -c1-90))" || bad "refused, but not with the expected message: $(tail -1 $D/dup.log)"; fi

# kill -9 one worker and start it again the same way: same identity, same node, no duplicate
kill -9 $P1; sleep 0.5; P1=$(worker 1); PIDS="$PIDS $P1"
wait_green 40 && ok "after kill -9 and a restart the cluster is green again" || bad "not green after restart"
IDS2=$(ids); [ "$IDS" = "$IDS2" ] && ok "same three identities after the restart (the restarted worker is the same node, not a new one)" || bad "identities changed: $IDS -> $IDS2"
[ $fail = 0 ] && echo "PASS: joining needs only the master address and the quotas" || { echo "FAIL"; exit 1; }
