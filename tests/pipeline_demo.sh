#!/bin/bash
# Pipeline-parallel inference over 10 worker "disks" (8 GB quota each, w01 only 1 MB).
# Checks: (1) output == single-process model (same seed => same weights), (2) speed,
# (3) kill a worker MID-GENERATION: the request must still finish with the identical answer.
export SYNCZERO_BEACON=off   # these demos name the master explicitly: do not announce a test swarm on the real network
T=${T:-$(dirname "$0")/../build/synczero}; D=${D:-/tmp/swarm_pipe}; M=127.0.0.1:${SYNCZERO_HTTP_PORT:-7080}
DIMS="--d 128 --heads 4 --layers 8 --ctx 128"
rm -rf "$D"; mkdir -p "$D"; trap 'kill $(jobs -p) 2>/dev/null' EXIT
ask() {  # port prompt max_tokens
  curl -s -m 120 localhost:$1/v1/messages -d "{\"max_tokens\":$3,\"temperature\":0,\"messages\":[{\"role\":\"user\",\"content\":\"$2\"}]}" |
    python3 -c 'import sys,json; d=json.load(sys.stdin); print(d["content"][0]["text"] if "content" in d else "ERROR: "+str(d))'
}
$T init $D/ref --nodes 1 $DIMS --seed 1 > /dev/null
$T serve $D/ref --port 18081 > $D/ref.log 2>&1 &
$T cluster-init --dir $D/master $DIMS --replication 2 --seed 1 > /dev/null   ; export SYNCZERO_OWNER_KEY=$D/master/owner.key   # the swarm has an owner: dtrain, push, ctl grow ... sign with this key
$T master --dir $D/master --port ${SYNCZERO_CTL_PORT:-7000} --http ${SYNCZERO_HTTP_PORT:-7080} > $D/master.log 2>&1 &
sleep 0.5
for i in $(seq 1 10); do
  n=$(printf w%02d $i)
  $T worker --name $n --dir $D/$n --port $((7100 + i)) --master 127.0.0.1:${SYNCZERO_CTL_PORT:-7000} --quota $([ $i = 1 ] && echo 1M || echo 8G) --ram ${RAM:-1G} --threads 2 > $D/$n.log 2>&1 &
  eval "PID_$n=$!"
done
for i in $(seq 1 60); do [ "$($T ctl $M health 2>/dev/null)" = green ] && break; sleep 1; done
echo "== cluster ready ($i s)"; $T ctl $M status | head -14

echo; echo "== 1) same answers as the single-process model? (greedy, 3 prompts x 80 tokens)"
ok=0
for p in "Hello there" "The quick brown fox" "int main() {"; do
  a=$(ask ${SYNCZERO_HTTP_PORT:-7080} "$p" 80); b=$(ask 18081 "$p" 80)
  if [ "$a" = "$b" ] && [ -n "$a" ]; then ok=$((ok+1)); echo "  match: '$p' -> $(echo "$a" | head -c 40 | tr '\n' ' ')..."; else echo "  MISMATCH for '$p'"; echo "   cluster: $a" | head -c 200; echo; echo "   local:   $b" | head -c 200; echo; fi
done
echo "  $ok/3 identical"
n=$(curl -sN -m 60 localhost:${SYNCZERO_HTTP_PORT:-7080}/v1/messages -d '{"max_tokens":20,"stream":true,"temperature":0,"messages":[{"role":"user","content":"hi"}]}' | grep -c '^event: content_block_delta')
echo "  streaming via master: $n delta events (expect > 0)"
curl -s -m 60 localhost:${SYNCZERO_HTTP_PORT:-7080}/v1/chat/completions -d '{"max_tokens":8,"temperature":0,"messages":[{"role":"user","content":"hi"}]}' | python3 -c 'import sys,json; d=json.load(sys.stdin); print("  openai endpoint via master:", d["choices"][0]["finish_reason"], d["usage"])'

echo; echo "== 2) speed (128-token window, 8 layers)"
t0=$(date +%s.%N); a=$(ask ${SYNCZERO_HTTP_PORT:-7080} "Speed test" 100); t1=$(date +%s.%N)
python3 -c "print('  cluster: 100 tokens in %.2fs = %.1f tok/s' % ($t1-$t0, 100/($t1-$t0)))"
t0=$(date +%s.%N); b=$(ask 18081 "Speed test" 100); t1=$(date +%s.%N)
python3 -c "print('  local:   100 tokens in %.2fs = %.1f tok/s' % ($t1-$t0, 100/($t1-$t0)))"

$T ctl $M status | grep -E "^latency|^NODE|^w0[1-3] "
[ -n "$QUICK" ] && exit 0
echo; echo "== 3) kill a worker in the middle of a 3000-token generation (window rolls over ~45x, KV caches rebuilt each time)"
victim=$($T ctl $M status | grep '^pipeline' | sed 's/.* -> //; s/\[.*//' | head -1)
route=$($T ctl $M status | grep '^pipeline'); echo "  $route"
victim=$(python3 - <<PY
import json,urllib.request
s=json.load(urllib.request.urlopen("http://$M/status")); r=s["pipeline"]["route"]; print(r[len(r)//2]["node"])
PY
)
echo "  victim = $victim (a node in the middle of the route)"
ref=$(ask 18081 "Failover test" 3000)
( ask ${SYNCZERO_HTTP_PORT:-7080} "Failover test" 3000 > $D/failover.out ) &
req=$!
sleep 1.0; eval "kill -9 \$PID_$victim"; echo "  killed $victim at +1.0s"
wait $req
if [ "$(cat $D/failover.out)" = "$ref" ] && [ -n "$ref" ]; then echo "  RESULT: identical to the reference ($(wc -c < $D/failover.out) bytes) - request survived the failure"; else echo "  RESULT: DIFFERENT"; head -c 300 $D/failover.out; fi
grep -E "re-routing|DEAD" $D/master.log | head -5
sleep 8; echo; echo "== cluster after failure"; $T ctl $M status | grep -E "^cluster|^pipeline|^latency"
