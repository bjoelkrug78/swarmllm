#!/bin/bash
# Continuous batching. Concurrent sessions on the same route advance together: one request per hop carries all
# their rows, so a worker reads each layer's weights ONCE per step instead of once per session.
#   Part 1: correctness - batching on == batching off == single-process reference (bit for bit), batches form.
#   Part 2: aggregate throughput, 8 concurrent clients, model fully in RAM.
#   Part 3: same on the 455 MB model with 160 MB worker RAM (disk-bound): the regime batching is for.
export SYNCZERO_BEACON=off   # these demos name the master explicitly: do not announce a test swarm on the real network
HERE=$(cd "$(dirname "$0")/.." && pwd); T=${T:-$HERE/build/synczero}; D=${D:-/tmp/swarm_batch}; M=127.0.0.1:${SYNCZERO_HTTP_PORT:-7080}; NC=${NC:-8}
rm -rf "$D"; mkdir -p "$D"; PIDS=""; MPID=""; trap 'kill $PIDS $(jobs -p) 2>/dev/null' EXIT
ask() { curl -s -m 900 localhost:$1/v1/messages -d "{\"max_tokens\":$3,\"temperature\":0,\"messages\":[{\"role\":\"user\",\"content\":\"$2\"}]}" |
        python3 -c 'import sys,json; d=json.load(sys.stdin); print(d["content"][0]["text"] if "content" in d else "ERROR: "+str(d))'; }
ready() { for i in $(seq 1 ${1:-120}); do s=$(curl -s -m 2 $M/status 2>/dev/null | python3 -c 'import sys,json; d=json.load(sys.stdin); print(d["health"], d["nodes_alive"], d["pipeline"]["available"])' 2>/dev/null); [ "$s" = "green 4 True" ] && return 0; sleep 1; done; echo "NOT READY ($s)"; return 1; }
start_master() {  # dir flags   (does not wait: workers may not be up yet)
  [ -n "$MPID" ] && kill $MPID 2>/dev/null && sleep 0.6
  $T master --dir $1 --port ${SYNCZERO_CTL_PORT:-7000} --http ${SYNCZERO_HTTP_PORT:-7080} $2 >> $D/master.log 2>&1 & MPID=$!; PIDS="$PIDS $MPID"
}
start_workers() {  # dir-prefix ram quota
  for i in 1 2 3 4; do $T worker --name w0$i --dir $1/w0$i --port $((7100+i)) --master 127.0.0.1:${SYNCZERO_CTL_PORT:-7000} --quota $3 --ram $2 --threads 2 >> $D/w0$i.log 2>&1 & PIDS="$PIDS $!"; done
}
conc() {  # tokens prefix  -> wall seconds; outputs in $D/<prefix>_<i>.out
  local t0=$(date +%s.%N) pids=""
  for i in $(seq 1 $NC); do ( ask ${SYNCZERO_HTTP_PORT:-7080} "Client $i says hello" $1 > $D/$2_$i.out ) & pids="$pids $!"; done
  wait $pids; python3 -c "print('%.2f' % ($(date +%s.%N) - $t0))"
}
perf() { curl -s $M/status | python3 -c 'import sys,json; p=json.load(sys.stdin)["perf"]; print("%d batches, avg %.1f sessions/batch" % (p["batches"], p["avg_batch"]))'; }
same() {  # prefixA prefixB label
  local ok=0; for i in $(seq 1 $NC); do [ "$(cat $D/$1_$i.out)" = "$(cat $D/$2_$i.out)" ] && [ -n "$(cat $D/$1_$i.out)" ] && ok=$((ok+1)); done; echo "  $3: $ok/$NC identical"; }

echo "===== Part 1+2: 8-layer d=128 model, everything in RAM"
SM="--d 128 --heads 4 --layers 8 --ctx 128"
$T init $D/local --nodes 1 $SM --seed 1 > /dev/null; $T serve $D/local --port 18081 --threads 8 > $D/local.log 2>&1 & PIDS="$PIDS $!"
$T cluster-init --dir $D/small/master $SM --replication 2 --seed 1 > /dev/null   ; export SYNCZERO_OWNER_KEY=$D/small/master/owner.key   # the swarm has an owner: dtrain, push, ctl grow ... sign with this key
start_master $D/small/master "--batch" ; start_workers $D/small 1G 8G; ready 90 || exit 1; sleep 1
conc 10 warm > /dev/null; t_on=$(conc 80 on); echo "  batching ON : $NC clients x 80 tokens in ${t_on}s = $(python3 -c "print('%.0f' % ($NC*80/$t_on))") tok/s aggregate  [$(sleep 1.5; perf)]"
start_master $D/small/master ""; ready 60; sleep 1.5
conc 10 warm > /dev/null; t_off=$(conc 80 off); echo "  batching OFF: $NC clients x 80 tokens in ${t_off}s = $(python3 -c "print('%.0f' % ($NC*80/$t_off))") tok/s aggregate  [$(sleep 1.5; perf)]"
for i in $(seq 1 $NC); do ask 18081 "Client $i says hello" 80 > $D/ref_$i.out; done
same on off "batching on vs off"; same on ref "batching on vs single-process reference"

echo; echo "===== Part 3: 16-layer d=768 model (455 MB), 4 workers"
kill $MPID $PIDS 2>/dev/null; sleep 1.5; PIDS=""; MPID=""
BG="--d 768 --heads 12 --layers 16 --ctx 128"
$T init $D/local2 --nodes 1 $BG --seed 1 > /dev/null; $T serve $D/local2 --port 18081 --threads 8 > $D/local2.log 2>&1 & PIDS="$PIDS $!"
$T cluster-init --dir $D/big/master $BG --replication 2 --seed 1 > /dev/null   ; export SYNCZERO_OWNER_KEY=$D/big/master/owner.key   # the swarm has an owner: dtrain, push, ctl grow ... sign with this key
start_master $D/big/master "--batch"; start_workers $D/big 1G 1280M; ready 180 || exit 1; sleep 1
run_big() {  # label prefix tokens
  conc 4 warm > /dev/null; sleep 2.5; curl -s $M/status > $D/a.json
  local t=$(conc $3 $2); sleep 2.5; curl -s $M/status > $D/b.json
  python3 - "$1" "$t" "$NC" "$3" $D/a.json $D/b.json <<'PY'
import json,sys
name,t,nc,nt=sys.argv[1],float(sys.argv[2]),int(sys.argv[3]),int(sys.argv[4]); a=json.load(open(sys.argv[5])); b=json.load(open(sys.argv[6]))
f=lambda k: sum(x[k] for x in b["nodes"])-sum(x[k] for x in a["nodes"]); tok=nc*nt
p=b["perf"]; print("  %-13s %d clients x %d tokens in %6.1fs = %5.1f tok/s aggregate | disk read %6.1f MB/token | %d batches, avg %.1f sessions/batch" % (name, nc, nt, t, tok/t, f("disk_read_bytes")/1e6/tok, p["batches"], p["avg_batch"]))
PY
}
echo " -- (a) all 455 MB resident in RAM (RAM 1 GB per worker): 100 decoded tokens per client (decode is memory-bandwidth bound; the short prefill is compute-bound and cannot be batched away)"
run_big "batching ON" on 100
start_master $D/big/master ""; ready 60; sleep 1.5
run_big "batching OFF" off 100
for i in $(seq 1 $NC); do ask 18081 "Client $i says hello" 100 > $D/ref_$i.out; done
same on off "batching on vs off"; same on ref "batching on vs single-process reference"
echo " -- (b) only 160 MB RAM per worker (disk-bound): loads are already shared by sessions moving in lockstep"
kill $MPID $PIDS 2>/dev/null; sleep 1.5; PIDS=""; MPID=""; $T serve $D/local2 --port 18081 --threads 8 > $D/local2.log 2>&1 & PIDS="$PIDS $!"
start_master $D/big/master "--batch"; start_workers $D/big 160M 1280M; ready 180 || exit 1; sleep 1
run_big "batching ON" on2 6
start_master $D/big/master ""; ready 60; sleep 1.5
run_big "batching OFF" off2 6
