#!/bin/bash
# The master is a role, not a machine. Workers find the swarm on the local network (no --master), the leader announces itself, and when the
# leader dies, freezes or is replaced, an eligible worker is elected and starts the master role. Checks: failover (answers identical), a restarted
# master does not depose the elected leader, a frozen leader steps down when it wakes up, exactly one leader at a time, and outdated shards are
# repaired automatically (training through the new leader while a worker is away).
HERE=$(cd "$(dirname "$0")/.." && pwd); T=${T:-$HERE/build/swarmllm}; D=${D:-/tmp/swarm_election}; M=127.0.0.1:7080
export SWARMLLM_BEACON_PORT=${SWARMLLM_BEACON_PORT:-47312}   # a private beacon port: never mix with a real swarm on this network
PIDS=""; fail=0
cleanup() { kill $PIDS 2>/dev/null; pkill -f "[s]warmllm.*$D" 2>/dev/null; }
rm -rf "$D"; mkdir -p "$D"; trap cleanup EXIT
ok() { echo "  $1"; }; bad() { echo "  FAIL: $1"; fail=1; }
term() { $T leader 2>/dev/null | sed -n '1s/.* term \([0-9]*\).*/\1/p'; }
api() { $T leader 2>/dev/null | sed -n '1s/.*API http:\/\/\([^ ]*\).*/\1/p'; }
masters() { pgrep -f "[s]warmllm master .*--child" | wc -l; }
wait_green() { for i in $(seq 1 ${1:-60}); do [ "$($T ctl $M health 2>/dev/null)" = green ] && return 0; sleep 1; done; return 1; }
wait_term_above() { for i in $(seq 1 ${2:-60}); do t=$(term); [ -n "$t" ] && [ "$t" -gt "$1" ] && return 0; sleep 1; done; return 1; }
ask_at() { curl -s -m 60 "http://$1/v1/messages" -d '{"max_tokens":24,"temperature":0,"messages":[{"role":"user","content":"hello swarm"}]}' | python3 -I -c 'import sys,json; print(json.load(sys.stdin)["content"][0]["text"])' 2>/dev/null; }
ask() { ask_at "$(api)"; }
worker() { local x=""; [ "$1" = 1 ] && x="--api-port 0"; $T worker --dir "$D/w$1" --disk 1G --ram 256M --threads 2 $x > "$D/w$1.log" 2>&1 & echo $!; }   # no --master: found on the network

$T cluster-init --dir "$D/master" --d 64 --heads 4 --layers 3 --ctx 32 --replication 2 --seed 1 > /dev/null   ; export SWARMLLM_OWNER_KEY="$D/master"/owner.key   # the swarm has an owner: dtrain, push, ctl grow ... sign with this key
$T master --dir "$D/master" --port 7000 --http 7080 > "$D/master.log" 2>&1 & MP=$!; PIDS="$PIDS $MP"; sleep 3
for i in 1 2 3 4; do eval "WP$i=$(worker $i)"; eval "PIDS=\"\$PIDS \$WP$i\""; done
wait_green 60 && ok "4 workers started with no --master found the swarm on the network: green" || { bad "cluster not green"; tail -3 "$D/w1.log"; }
T1=$(term); [ "$T1" = 1 ] && ok "the dedicated master leads at term 1" || bad "unexpected term '$T1'"
ANS=$(ask); [ -n "$ANS" ] && ok "answer before failover: '$(echo "$ANS" | cut -c1-30)'" || bad "no answer from the swarm"
$T gateway --port 18090 > "$D/gw.log" 2>&1 & PIDS="$PIDS $!"; sleep 1.5
WGW=$(grep -o 'API gateway on http://[0-9.:]*' "$D/w1.log" | sed 's|.*http://||')
[ "$(ask_at 127.0.0.1:18090)" = "$ANS" ] && ok "a gateway (swarmllm gateway, found the leader on the network) gives the same answer" || bad "gateway answer differs"
[ "$(ask_at $WGW)" = "$ANS" ] && ok "so does the gateway inside worker 1 (--api-port): $WGW" || bad "worker gateway answer differs"

echo "== 1) the master is killed (kill -9)"
kill -9 $MP; sleep 1
if wait_term_above 1 90; then ok "a worker was elected: term $(term), leader at $(api)"; else bad "no new leader within 90 s"; tail -5 "$D"/w*.log | grep -i elect; fi
wait_green 60 && ok "the new leader re-learned the swarm from heartbeats: green" || bad "not green after failover"
[ "$(masters)" = 1 ] && ok "exactly one master role is running" || bad "master roles running: $(masters)"
[ "$(ask)" = "$ANS" ] && ok "same answer after the failover (greedy, bit-identical)" || bad "answer changed after failover: '$(ask)'"
[ "$(ask_at 127.0.0.1:18090)" = "$ANS" ] && ok "the gateway still answers at the same address, now through the new leader" || bad "gateway broke across the failover"
[ "$(ask_at $WGW)" = "$ANS" ] && ok "and so does the gateway inside worker 1" || bad "worker gateway broke across the failover"
code=$(curl -s -o /dev/null -w '%{http_code}' http://127.0.0.1:18090/admin/replication -d '{"replication":1}'); [ "$code" = 403 ] && ok "a gateway refuses /admin/ (HTTP 403)" || bad "a gateway let /admin/ through ($code)"
WADDR=$(curl -s "http://$(api)/status" | python3 -I -c 'import sys,json; print(json.load(sys.stdin)["nodes"][0]["address"])')
exec 3<>/dev/tcp/${WADDR%:*}/${WADDR#*:}; printf '@1 TZERO\n' >&3; IFS= read -r -t 5 REPLY <&3; exec 3>&-
echo "$REPLY" | grep -q "stale-term" && ok "a worker refuses a trainer command of term 1 now that term $(term) leads: '$REPLY'" || bad "a command of a stale term was accepted: '$REPLY'"

echo "== 2) the old master is started again"
timeout 30 $T master --dir "$D/master" --port 7000 --http 7080 > "$D/master2.log" 2>&1; rc=$?
[ $rc = 2 ] && grep -q "already running" "$D/master2.log" && ok "it does not depose the elected leader: $(grep -m1 'already running' "$D/master2.log" | cut -c1-80)..." || bad "restarted master: exit code $rc, $(tail -1 "$D/master2.log")"

echo "== 3) the leader is frozen (SIGSTOP), then wakes up"
LP=$(pgrep -f "[s]warmllm master .*--child" | head -1); T2=$(term); kill -STOP $LP
if wait_term_above $T2 90; then ok "the others elected a new leader: term $(term)"; else bad "no election while the leader was frozen"; fi
kill -CONT $LP; sleep 4
if kill -0 $LP 2>/dev/null; then bad "the old leader is still alive after waking up"; else ok "the old leader stepped down when it woke up (it saw the newer term)"; fi
[ "$(masters)" = 1 ] && ok "exactly one master role is running" || bad "master roles running: $(masters)"
wait_green 60 && ok "green" || bad "not green"

echo "== 4) a worker is away while the swarm trains; it comes back with outdated shards"
LPP=$(ps -o ppid= -p $(pgrep -f "[s]warmllm master .*--child" | head -1) | tr -d ' ')
for i in 1 2 3 4; do eval "p=\$WP$i"; [ "$p" != "$LPP" ] && { AWAY=$i; break; }; done
eval "kill -9 \$WP$AWAY"; sleep 6
cat "$HERE"/src/*.hpp > "$D/corpus.txt"
$T dtrain --data "$D/corpus.txt" --steps 6 --batch 2 --lr 3e-3 --log-every 6 > "$D/dtrain.log" 2>&1 && ok "trained 6 steps through the new leader with worker $AWAY away" || { bad "dtrain failed: $(tail -2 "$D/dtrain.log")"; }
eval "WP$AWAY=$(worker $AWAY)"; eval "PIDS=\"\$PIDS \$WP$AWAY\""
wait_green 90 && ok "worker $AWAY is back and the swarm is green" || bad "not green after the worker returned"
stale_check() {   # 0 once every shard is at one version above 0 and no live replica is outdated
  curl -s "http://$(api)/status" | python3 -I -c '
import sys, json
d = json.load(sys.stdin); vs = {s["version"] for s in d["shards"]}
stale = [(s["name"], c["node"][:8]) for s in d["shards"] for c in s["copies"] if c["alive"] and not c["fresh"]]
print("  all shards at version %s, %d stale replicas" % (sorted(vs), len(stale)))
sys.exit(0 if len(vs) == 1 and min(vs) > 0 and not stale else 1)'
}
# (the leader refreshes or drops the returned worker's outdated copies one pass - a second - at a time once training has ended, so "green" comes first: wait for it)
for i in $(seq 1 40); do stale_check > $D/stale.txt && break; sleep 1; done; cat $D/stale.txt
stale_check > /dev/null && ok "outdated shards were repaired automatically (every replica is at the latest version)" || bad "stale replicas remain"
[ $fail = 0 ] && echo "PASS: the swarm has no fixed master" || { echo "FAIL"; exit 1; }
