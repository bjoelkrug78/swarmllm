#!/bin/bash
# Train a small model locally, deploy it into a running worker cluster with `push`, and check that the
# cluster then answers exactly like the local trained model - also after killing a worker and after a
# full cluster restart. Also checks the maintenance gate (503 while out of service; refuses to come back
# if shards are at different versions).
export SYNCZERO_BEACON=off   # these demos name the master explicitly: do not announce a test swarm on the real network
HERE=$(cd "$(dirname "$0")/.." && pwd); T=${T:-$HERE/build/synczero}; D=${D:-/tmp/swarm_import}; M=127.0.0.1:${SYNCZERO_HTTP_PORT:-7080}
DIMS="--d 64 --heads 4 --layers 4 --ctx 64"
rm -rf "$D"; mkdir -p "$D"; PIDS=""; trap 'kill $PIDS $(jobs -p) 2>/dev/null' EXIT
ask() {  # port prompt tokens
  curl -s -m 120 localhost:$1/v1/messages -d "{\"max_tokens\":$3,\"temperature\":0,\"messages\":[{\"role\":\"user\",\"content\":\"$2\"}]}" |
    python3 -c 'import sys,json; d=json.load(sys.stdin); print(d["content"][0]["text"] if "content" in d else "ERROR: "+str(d))'
}
wait_green() { for i in $(seq 1 ${1:-60}); do [ "$($T ctl $M health 2>/dev/null)" = green ] && return 0; sleep 1; done; echo "NOT GREEN"; return 1; }
start_cluster() {
  $T master --dir $D/master --port ${SYNCZERO_CTL_PORT:-7000} --http ${SYNCZERO_HTTP_PORT:-7080} >> $D/master.log 2>&1 & PIDS="$PIDS $!"; MASTER_PID=$!
  sleep 0.5
  for i in 1 2 3 4; do $T worker --name w0$i --dir $D/w0$i --port $((7100+i)) --master 127.0.0.1:${SYNCZERO_CTL_PORT:-7000} --threads 2 >> $D/w0$i.log 2>&1 & PIDS="$PIDS $!"; eval "PID_w0$i=$!"; done
}
echo "== 1) train a small model locally (corpus = this project's own source text)"
cat $HERE/src/*.hpp $HERE/tools/main.cpp $HERE/README.md > $D/corpus.txt; wc -c < $D/corpus.txt | sed 's/^/  corpus bytes: /'
$T init $D/local --nodes 1 $DIMS --seed 1 > /dev/null
$T train $D/local --data $D/corpus.txt --steps 300 --batch 8 --lr 3e-3 2>&1 | grep -E "step +(1|300) |val loss"
$T serve $D/local --port 18081 > $D/local.log 2>&1 & PIDS="$PIDS $!"

echo; echo "== 2) cluster with seed-initialised (untrained) weights, same dimensions"
$T cluster-init --dir $D/master $DIMS --replication 2 --seed 1 > /dev/null   ; export SYNCZERO_OWNER_KEY=$D/master/owner.key   # the swarm has an owner: dtrain, push, ctl grow ... sign with this key
start_cluster; wait_green || exit 1; sleep 1
P1="The "; a=$(ask ${SYNCZERO_HTTP_PORT:-7080} "$P1" 100); b=$(ask 18081 "$P1" 100)
[ "$a" != "$b" ] && echo "  cluster (untrained) differs from the trained local model: yes (as expected)" || echo "  UNEXPECTED: identical before push"

echo; echo "== 3) maintenance gate"
curl -s -X POST $M/admin/maintenance -d '{"on":true}' > /dev/null
code=$(curl -s -o /dev/null -w "%{http_code}" -m 20 localhost:${SYNCZERO_HTTP_PORT:-7080}/v1/messages -d '{"max_tokens":5,"messages":[{"role":"user","content":"hi"}]}')
echo "  request while out of service -> HTTP $code (expect 503)"
curl -s -X POST $M/admin/maintenance -d '{"on":false}' > /dev/null
# make ONE shard newer than the rest on one node (as a half-finished update would), then try to resume
read EN EP < <(python3 - <<PY
import json,urllib.request
s=json.load(urllib.request.urlopen("http://$M/status")); h=[x for x in s["shards"] if x["name"]=="emb"][0]["copies"][0]["node"]
a=[n for n in s["nodes"] if n["name"]==h][0]["address"]; print(h, a.split(":")[1])
PY
)
f=$D/$EN/shards/emb.bin; exec 3<>/dev/tcp/127.0.0.1/$EP; printf 'PUT emb 99 #%d\n' $(stat -c%s $f) >&3; cat $f >&3; read -t 5 line <&3; exec 3>&-
echo "  manual PUT of emb v99 to $EN -> $line"
curl -s -X POST $M/admin/maintenance -d '{"on":true}' > /dev/null
echo "  resume with emb at v99 and the rest older -> $(curl -s -X POST $M/admin/maintenance -d '{"on":false}' | python3 -c 'import sys,json; d=json.load(sys.stdin); print("refused" if not d["ok"] else "ALLOWED (BAD)", "-", d["message"])')"

echo; echo "== 4) push the trained model into the cluster"
$T push $D/local --master $M || exit 1
wait_green 60 || exit 1
$T ctl $M status | grep -E "^cluster"

echo; echo "== 5) does the cluster now answer exactly like the trained local model? (greedy, 3 prompts x 150 tokens)"
ok=0; for p in "The " "static void " "#include <"; do a=$(ask ${SYNCZERO_HTTP_PORT:-7080} "$p" 150); b=$(ask 18081 "$p" 150)
  if [ "$a" = "$b" ] && [ -n "$a" ]; then ok=$((ok+1)); fi; done; echo "  $ok/3 identical"
echo "  sample from the cluster: $(ask ${SYNCZERO_HTTP_PORT:-7080} "The " 100 | tr '\n' ' ' | head -c 110)"

echo; echo "== 6) kill a worker: replicas must hold the pushed weights too"
v=$($T ctl $M status | grep '^pipeline' | sed 's/.*-> //; s/\[.*//; s/pipeline: [0-9]* hops: //; s/ .*//'); v=${v:-w01}
eval "kill -9 \$PID_$v"; echo "  killed $v"; sleep 1
a=$(ask ${SYNCZERO_HTTP_PORT:-7080} "The " 150); b=$(ask 18081 "The " 150); [ "$a" = "$b" ] && [ -n "$a" ] && echo "  still identical" || echo "  DIFFERENT after worker kill"

echo; echo "== 7) restart the whole cluster (master + workers read their state from disk)"
kill $PIDS 2>/dev/null; sleep 1; PIDS=""
$T serve $D/local --port 18081 > $D/local.log 2>&1 & PIDS="$PIDS $!"
start_cluster; wait_green 90 || exit 1; sleep 1
a=$(ask ${SYNCZERO_HTTP_PORT:-7080} "The " 150); b=$(ask 18081 "The " 150); [ "$a" = "$b" ] && [ -n "$a" ] && echo "  identical after full restart" || echo "  DIFFERENT after restart"
$T ctl $M status | grep -E "^cluster|^SHARD|^emb|^l0 |^head"
