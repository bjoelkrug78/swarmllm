#!/bin/bash
# 1 master + 10 workers on this machine, each worker with its own directory ("disk") and quota.
# Scenario: build -> green; kill 2 workers -> self-heal; restart one; change R live (3, then 2).
export SYNCZERO_BEACON=off   # these demos name the master explicitly: do not announce a test swarm on the real network
T=${T:-$(dirname "$0")/../build/synczero}; D=${D:-/tmp/swarm_cluster}; M=127.0.0.1:${SYNCZERO_HTTP_PORT:-7080}
rm -rf "$D"; mkdir -p "$D"
trap 'kill $(jobs -p) 2>/dev/null' EXIT
wait_health() {  # wait_health green|yellow  timeout_s
  for i in $(seq 1 "$2"); do [ "$($T ctl $M health 2>/dev/null)" = "$1" ] && { echo "  -> $1 after ${i}s"; return 0; }; sleep 1; done
  echo "  -> TIMEOUT waiting for $1"; $T ctl $M status; return 1
}
start_worker() {  # name idx quota
  $T worker --name "$1" --dir "$D/$1" --port $((7100 + $2)) --master 127.0.0.1:${SYNCZERO_CTL_PORT:-7000} --quota "$3" >> "$D/$1.log" 2>&1 &
  eval "PID_$1=$!"
}
$T cluster-init --dir "$D/master" --layers 8 --d 128 --heads 4 --ctx 128 --replication 2   ; export SYNCZERO_OWNER_KEY="$D/master"/owner.key   # the swarm has an owner: dtrain, push, ctl grow ... sign with this key
$T master --dir "$D/master" --port ${SYNCZERO_CTL_PORT:-7000} --http ${SYNCZERO_HTTP_PORT:-7080} > "$D/master.log" 2>&1 &
sleep 0.5
for i in $(seq 1 10); do n=$(printf w%02d $i); start_worker $n $i $([ $i = 1 ] && echo 1M || echo 8G); done
echo "== 1) initial placement (w01 has a 1 MB quota = fits one layer shard at most)"
wait_health green 60 || exit 1; $T ctl $M status
echo; echo "== 2) kill -9 w03 and w07 (their disks stay, processes die)"
SECONDS=0
kill -9 $PID_w03 $PID_w07; wait_health yellow 15; wait_health green 60 || exit 1; $T ctl $M status
echo; echo "== 3) restart w03 with its old directory (old shard copies come back as surplus)"
start_worker w03 3 8G; sleep 6; wait_health green 30; $T ctl $M status | head -14
echo; echo "== 4) raise replication to 3 on the live cluster"
$T ctl $M replication 3; wait_health green 60; $T ctl $M status | head -1
echo; echo "== 5) lower replication back to 2"
$T ctl $M replication 2; wait_health green 60; sleep 5; $T ctl $M status
echo; echo "== master log (actions)"; grep -E "INIT|FETCH|DROP|node|FAILED|replication" "$D/master.log" | tail -14
