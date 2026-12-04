#!/bin/bash
# Dynamic RAM split under concurrency. 12-layer d=512 model (~150 MB) on 4 workers with a 100 MB RAM quota.
# KV caches grow with the number of live sessions; the weight cache must give that RAM back and take it
# again when sessions end. Checks: (1) weights + KV never exceed the quota, (2) the weight capacity tracks
# quota - reserve - KV, (3) answers stay identical to a single-process reference even when KV pressure
# forces evictions (24 concurrent sessions).
export SYNCZERO_BEACON=off   # these demos name the master explicitly: do not announce a test swarm on the real network
HERE=$(cd "$(dirname "$0")/.." && pwd); T=${T:-$HERE/build/synczero}; D=${D:-/tmp/swarm_ramsplit}; M=127.0.0.1:${SYNCZERO_HTTP_PORT:-7080}
DIMS="--d 512 --heads 8 --layers 12 --ctx 128"
rm -rf "$D"; mkdir -p "$D"; PIDS=""; trap 'kill $PIDS $(jobs -p) 2>/dev/null' EXIT
ask() { curl -s -m 600 localhost:$1/v1/messages -d "{\"max_tokens\":$3,\"temperature\":0,\"messages\":[{\"role\":\"user\",\"content\":\"$2\"}]}" |
        python3 -c 'import sys,json; d=json.load(sys.stdin); print(d["content"][0]["text"] if "content" in d else "ERROR: "+str(d))'; }
wait_ready() { for i in $(seq 1 ${1:-120}); do s=$(curl -s -m 2 $M/status 2>/dev/null | python3 -c 'import sys,json; d=json.load(sys.stdin); print(d["health"], d["nodes_alive"], d["pipeline"]["available"])' 2>/dev/null); [ "$s" = "green 4 True" ] && return 0; sleep 1; done; echo "NOT READY ($s)"; return 1; }
$T init $D/local --nodes 1 $DIMS --seed 1 > /dev/null; $T serve $D/local --port 18081 --threads 8 > $D/local.log 2>&1 & PIDS="$PIDS $!"
$T cluster-init --dir $D/master $DIMS --replication 2 --seed 1 > /dev/null   ; export SYNCZERO_OWNER_KEY=$D/master/owner.key   # the swarm has an owner: dtrain, push, ctl grow ... sign with this key
$T master --dir $D/master --port ${SYNCZERO_CTL_PORT:-7000} --http ${SYNCZERO_HTTP_PORT:-7080} > $D/master.log 2>&1 & PIDS="$PIDS $!"; sleep 0.5
for i in 1 2 3 4; do $T worker --name w0$i --dir $D/w0$i --port $((7100+i)) --master 127.0.0.1:${SYNCZERO_CTL_PORT:-7000} --quota 800M --ram 100M --threads 2 > $D/w0$i.log 2>&1 & PIDS="$PIDS $!"; done
wait_ready 120 || exit 1; sleep 2
cat > $D/poll.py <<'PY'
import json,sys,time,urllib.request
out=open(sys.argv[1],"w")
while True:
    try:
        s=json.load(urllib.request.urlopen("http://127.0.0.1:" + __import__("os").environ.get("SYNCZERO_HTTP_PORT", "7080") + "/status",timeout=2))
        out.write(json.dumps({"t":time.time(),"rec":s["perf"]["recoveries"],"nodes":[{"n":n["name"],"cap":n["ram_weight_capacity_bytes"],"kv":n["ram_kv_bytes"],"w":n["ram_weights_bytes"],"q":n["ram_quota_bytes"]} for n in s["nodes"]]})+"\n"); out.flush()
    except Exception: pass
    time.sleep(0.2)
PY
python3 $D/poll.py $D/poll.jsonl & PP=$!; PIDS="$PIDS $PP"
sleep 3; echo "marker idle-before $(date +%s.%N)" >> $D/marks.txt
run_clients() {  # nclients tokens label
  local n=$1 tok=$2 pids=""
  for i in $(seq 1 $n); do ( ask ${SYNCZERO_HTTP_PORT:-7080} "Client $i says hello" $tok > $D/c$i.out ) & pids="$pids $!"; done
  wait $pids
  local ok=0; for i in $(seq 1 $n); do r=$(ask 18081 "Client $i says hello" $tok); [ "$r" = "$(cat $D/c$i.out)" ] && [ -n "$r" ] && ok=$((ok+1)); done
  echo "  $3: $ok/$n answers identical to the single-process reference"
}
echo "== 8 concurrent sessions x 40 tokens"; run_clients 8 40 "8 sessions"
sleep 2.5; echo "== 24 concurrent sessions x 20 tokens (KV demand exceeds its 50% share -> evictions + re-prefills)"; run_clients 24 20 "24 sessions"
sleep 3
kill $PP; python3 - $D/poll.jsonl <<'PY'
import json,sys
rows=[json.loads(l) for l in open(sys.argv[1])]
q=rows[0]["nodes"][0]["q"]; mb=lambda b: "%.1f MB"%(b/1e6)
first=rows[0]; last=rows[-1]
idle=max(n["cap"] for n in first["nodes"]); 
mincap=min(n["cap"] for r in rows for n in r["nodes"]); maxkv=max(n["kv"] for r in rows for n in r["nodes"])
worst=max((n["w"]+n["kv"])/n["q"] for r in rows for n in r["nodes"])
bad=[(r["t"],n) for r in rows for n in r["nodes"] if n["cap"] != 0 and abs(n["cap"] - (q - min(q//8, 64<<20) - n["kv"])) > 1]
print("RAM quota per worker: %s (scratch reserve %s)" % (mb(q), mb(min(q//8, 64<<20))))
print("weight capacity idle: %s   lowest under load: %s   peak KV on one worker: %s   weight capacity at the end: %s" % (mb(idle), mb(mincap), mb(maxkv), mb(max(n["cap"] for n in last["nodes"]))))
print("worst (weights + KV) / quota over %d samples: %.0f%%   | capacity == quota - reserve - KV in every sample: %s | recoveries (re-prefills after KV eviction): %d" % (len(rows), 100*worst, "yes" if not bad else "NO (%d samples)"%len(bad), rows[-1]["rec"]))
PY
