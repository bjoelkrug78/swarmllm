#!/bin/bash
# RAM tier vs disk tier. 16-layer d=768 model (~450 MB) on 4 workers (R=2 => ~230 MB of shards per
# worker). Each worker has a 1280 MB disk quota; RAM quota is varied (disk:RAM = 8:1 in the
# constrained runs). Same cluster, same prompt, only the worker RAM settings change.
export SYNCZERO_BEACON=off   # these demos name the master explicitly: do not announce a test swarm on the real network
T=${T:-$(dirname "$0")/../build/synczero}; D=${D:-/tmp/swarm_tier}; M=127.0.0.1:${SYNCZERO_HTTP_PORT:-7080}; N=${N:-40}
rm -rf "$D"; mkdir -p "$D"; PIDS=""; trap 'kill $PIDS $(jobs -p) 2>/dev/null' EXIT
ask() { curl -s -m 600 localhost:${SYNCZERO_HTTP_PORT:-7080}/v1/messages -d "{\"max_tokens\":$1,\"temperature\":0,\"messages\":[{\"role\":\"user\",\"content\":\"Tier test\"}]}" |
        python3 -c 'import sys,json; d=json.load(sys.stdin); print(len(d["content"][0]["text"]) if "content" in d else "ERROR "+str(d))'; }
start_workers() {  # ram policy extra-flags
  kill -9 $PIDS 2>/dev/null; PIDS=""; sleep 0.3
  for i in 1 2 3 4; do
    $T worker --name w0$i --dir $D/w0$i --port $((7100+i)) --master 127.0.0.1:${SYNCZERO_CTL_PORT:-7000} --quota 1280M --ram $1 --ram-policy $2 $3 --threads 4 >> $D/w0$i.log 2>&1 &
    PIDS="$PIDS $!"
  done
}
wait_ready() { for i in $(seq 1 ${1:-180}); do s=$(curl -s $M/status 2>/dev/null | python3 -c 'import sys,json; d=json.load(sys.stdin); print(d["health"], d["nodes_alive"], d["pipeline"]["available"])' 2>/dev/null); [ "$s" = "green 4 True" ] && return 0; sleep 1; done; echo "NOT READY: $s"; return 1; }
$T cluster-init --dir $D/master --d 768 --heads 12 --layers 16 --ctx 128 --replication 2 --seed 1   ; export SYNCZERO_OWNER_KEY=$D/master/owner.key   # the swarm has an owner: dtrain, push, ctl grow ... sign with this key
$T master --dir $D/master --port ${SYNCZERO_CTL_PORT:-7000} --http ${SYNCZERO_HTTP_PORT:-7080} > $D/master.log 2>&1 &
sleep 0.5
start_workers 1G scan ""
echo "building the cluster (init + replicate ~450 MB x2)..."; SECONDS=0; wait_ready 240 || exit 1; echo "ready after ${SECONDS}s"
$T ctl $M status | sed -n '1,2p;/^NODE/,/^SHARD/p' | grep -v "^SHARD"
cat > $D/poll.py <<'PY'
import json,os,sys,time,urllib.request
mx=0.0; rss=0; end=time.time()+float(sys.argv[1])
while time.time()<end:
    try:
        s=json.load(urllib.request.urlopen("http://127.0.0.1:" + __import__("os").environ.get("SYNCZERO_HTTP_PORT", "7080") + "/status",timeout=2))
        for n in s["nodes"]:
            if n["ram_quota_bytes"]: mx=max(mx,(n["ram_weights_bytes"]+n["ram_kv_bytes"])/n["ram_quota_bytes"]); rss=max(rss,n["rss_bytes"])
    except Exception: pass
    open(sys.argv[2]+".tmp","w").write("%f %d\n" % (mx, rss)); os.replace(sys.argv[2]+".tmp", sys.argv[2])   # running maximum, written atomically (this process gets killed at an arbitrary moment)
    time.sleep(0.25)
PY
snap() { curl -s $M/status > "$1"; }
RESULTS=""
run_cfg() {  # label ram policy flags
  start_workers "$2" "$3" "$4"; wait_ready 60 || exit 1
  ask 8 > /dev/null                                     # warm-up (fills the RAM tier as far as it fits)
  # workers report stats once per second: wait so the warm-up IO is not counted in the delta
  sleep 2.5; snap $D/a.json
  python3 $D/poll.py 600 $D/peak.txt > /dev/null 2>&1 & PP=$!
  t0=$(date +%s.%N); r=$(ask $N); t1=$(date +%s.%N); sleep 2.5; snap $D/b.json; kill $PP 2>/dev/null; wait $PP 2>/dev/null
  python3 - "$D" "$1" "$t0" "$t1" "$N" <<'PY'
import json,sys
d,name,t0,t1,n=sys.argv[1],sys.argv[2],float(sys.argv[3]),float(sys.argv[4]),int(sys.argv[5])
a=json.load(open(d+"/a.json")); b=json.load(open(d+"/b.json"))
f=lambda k: sum(x[k] for x in b["nodes"])-sum(x[k] for x in a["nodes"])
hits,miss=f("cache_hits"),f("cache_misses"); secs=t1-t0
quota=max(x["ram_quota_bytes"] for x in b["nodes"]); pk=(open(d+"/peak.txt").read().split() or ["0","0"]); peak=float(pk[0]); rss=int(pk[1])
print("%-34s %6.1f tok/s  hit %5.1f%%  disk read %6.1f MB/token  prefetched %4d  evictions %5d  stalled %5.1fs  RAM peak %3.0f%% of quota (rss %d MB)" %
      (name, n/secs, 100.0*hits/max(1,hits+miss), f("disk_read_bytes")/1e6/n, f("prefetch_loads"), f("evictions"), f("disk_stall_ms")/1000.0, 100*peak, rss>>20))
PY
}
echo; echo "== $N tokens each (greedy), cached decode, after warm-up"
run_cfg "RAM 1G   (everything fits)"       1G   scan ""
run_cfg "RAM 160M scan"                    160M scan ""
run_cfg "RAM 160M scan + prefetch"         160M scan "--prefetch"
run_cfg "RAM 160M lru"                     160M lru  ""
echo; $T ctl $M status | sed -n '/^NODE/,/^SHARD/p' | grep -v "^SHARD"
