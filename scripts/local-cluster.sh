#!/bin/bash
# Run a whole swarm (1 master + N workers, each worker with its own directory standing in for its own disk)
# on this machine. Handy for trying things out; real deployments start the same two commands on separate machines
# (see the README, "Running on several machines").
#
#   scripts/local-cluster.sh up [N]      create the cluster definition (and its owner key, $WORK/master/owner.key) if needed, start the master and N workers (default 4)
#   scripts/local-cluster.sh add [NAME]  start one more worker (default name: next free wNN)
#   scripts/local-cluster.sh status      show the cluster (one-shot)
#   scripts/local-cluster.sh watch       live view (Ctrl-C to leave)
#   scripts/local-cluster.sh down        stop everything (data stays in $WORK; `rm -rf $WORK` to start from scratch)
#
# Settings (environment variables):
#   WORK=swarm-local       where master state, worker "disks", logs and pids live
#   SWARM=build/swarmllm   the binary
#   MODEL="--d 128 --heads 4 --layers 4 --ctx 128"   model dimensions (only used when the cluster is first created; these are the shape of the pre-trained models/demo)
#   REPLICATION=2  QUOTA=2G  RAM=512M  THREADS=2  MASTER_PORT=7000  HTTP_PORT=7080  BASE_PORT=7100  NAME=swarm
HERE=$(cd "$(dirname "$0")/.." && pwd)
WORK=${WORK:-$HERE/swarm-local}; SWARM=${SWARM:-$HERE/build/swarmllm}
MODEL=${MODEL:-"--d 128 --heads 4 --layers 4 --ctx 128"}
REPLICATION=${REPLICATION:-2}; QUOTA=${QUOTA:-2G}; RAM=${RAM:-512M}; THREADS=${THREADS:-2}
MASTER_PORT=${MASTER_PORT:-7000}; HTTP_PORT=${HTTP_PORT:-7080}; BASE_PORT=${BASE_PORT:-7100}; NAME=${NAME:-swarm}
mkdir -p "$WORK/logs"; PIDS="$WORK/pids"; touch "$PIDS"
[ -x "$SWARM" ] || { echo "binary not found: $SWARM (build first, see README)"; exit 1; }

start_worker() {  # name
  local name=$1 port=$((BASE_PORT + 10#${1//[!0-9]/}))
  if grep -q " $name\$" "$PIDS" && kill -0 "$(grep " $name\$" "$PIDS" | tail -1 | cut -d' ' -f1)" 2>/dev/null; then echo "$name is already running"; return; fi
  nohup "$SWARM" worker --name "$name" --dir "$WORK/$name" --port "$port" --master 127.0.0.1:$MASTER_PORT \
        --quota "$QUOTA" --ram "$RAM" --threads "$THREADS" >> "$WORK/logs/$name.log" 2>&1 &
  echo "$! $name" >> "$PIDS"; echo "started worker $name on port $port (disk dir $WORK/$name)"
}
case "$1" in
  up)
    N=${2:-4}
    [ -f "$WORK/master/master.txt" ] || "$SWARM" cluster-init --dir "$WORK/master" $MODEL --replication "$REPLICATION" --cluster-name "$NAME"
    if ! grep -q " master\$" "$PIDS" || ! kill -0 "$(grep ' master$' "$PIDS" | tail -1 | cut -d' ' -f1)" 2>/dev/null; then
      nohup "$SWARM" master --dir "$WORK/master" --port "$MASTER_PORT" --http "$HTTP_PORT" >> "$WORK/logs/master.log" 2>&1 &
      echo "$! master" >> "$PIDS"; echo "started master (workers connect to :$MASTER_PORT, API/dashboard on :$HTTP_PORT)"; sleep 0.5
    fi
    for i in $(seq 1 "$N"); do start_worker "$(printf w%02d "$i")"; done
    echo "dashboard: http://127.0.0.1:$HTTP_PORT/ui    live view: $0 watch"
    [ -f "$WORK/master/owner.key" ] && echo "owner key: $WORK/master/owner.key - training, push and ctl grow need it:  export SWARMLLM_OWNER_KEY=$WORK/master/owner.key" ;;
  add)
    name=$1; shift; name=${1:-}
    if [ -z "$name" ]; then n=1; while [ -d "$WORK/$(printf w%02d $n)" ]; do n=$((n+1)); done; name=$(printf w%02d $n); fi
    start_worker "$name" ;;
  status) "$SWARM" ctl 127.0.0.1:$HTTP_PORT status ;;
  watch)  "$SWARM" ctl 127.0.0.1:$HTTP_PORT watch ;;
  down)
    while read -r pid name; do kill "$pid" 2>/dev/null && echo "stopped $name"; done < "$PIDS"; : > "$PIDS" ;;
  *) sed -n '2,17p' "$0" | sed 's/^# \{0,1\}//'; exit 1 ;;
esac
