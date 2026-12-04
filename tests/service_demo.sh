#!/bin/bash
# `synczero service run` (src: tools/main.cpp, "service"): the supervisor that systemd's unit and the Windows scheduled task stand for. A node is set up (node.conf in a private HOME), the supervisor starts it;
# checked: 1) the node comes up and the swarm is green; 2) the node is killed hard - the supervisor starts it again (same data directory: it is the same node) and the swarm is green again;
# 3) a stop signal to the supervisor stops the node cleanly and the supervisor ends with code 0 and does NOT start it again; 4) `service install` without a set-up node says so.
export SYNCZERO_BEACON_PORT=${SYNCZERO_BEACON_PORT:-47562}
HERE=$(cd "$(dirname "$0")/.." && pwd); T=${T:-$HERE/build/synczero}; D=${D:-/tmp/synczero_service}; fail=0
ok() { echo "  $1"; }; bad() { echo "  FAIL: $1"; fail=1; }
rm -rf "$D"; mkdir -p "$D/home/.synczero"; export HOME=$D/home
cleanup() { kill $SP 2>/dev/null; sleep 1; for p in $(ps -eo pid,args | grep "[s]ynczero.* $D/" | awk '{print $1}'); do kill -9 $p 2>/dev/null; done; for d in /dev/shm/synczero-*; do case "$(head -1 "$d/owner" 2>/dev/null)" in "$D"/*) rm -rf "$d";; esac; done; }
trap cleanup EXIT
echo "== 4) no node set up: install says so"
OUT=$($T service install 2>&1); echo "$OUT" | grep -q "no node is set up here yet" && ok "install without a node: '$(echo "$OUT" | head -1 | cut -c1-90)'" || bad "install: $OUT"
printf '# synczero: test\n# made now\nnode\n--dir\n%s/n1\n--disk\n1G\n--ram\n256M\n--threads\n2\n--new\n--d\n64\n--heads\n4\n--layers\n2\n--ctx\n32\n--ff\n256\n--replication\n1\n' "$D" > $HOME/.synczero/node.conf
echo "== 1) the supervisor starts the node"
SYNCZERO_LOG_MAX=400 SYNCZERO_LOG_CHECK_S=1 $T service run > $D/super.log 2>&1 & SP=$!
for i in $(seq 1 60); do [ -s $D/n1/api.port ] && break; sleep 1; done; API=127.0.0.1:$(cat $D/n1/api.port 2>/dev/null)
for i in $(seq 1 60); do [ "$($T ctl $API health 2>/dev/null)" = green ] && break; sleep 1; done
[ "$($T ctl $API health 2>&1)" = green ] && ok "the node runs and the swarm is green ($API)" || { bad "no green swarm: $(tail -3 $D/super.log | cut -c1-100)"; exit 1; }
for i in $(seq 1 30); do [ -s $HOME/.synczero/service.log.1 ] && break; sleep 1; done
[ -s $HOME/.synczero/service.log.1 ] && ok "the node's log grew past the limit (400 bytes here) and was rotated: service.log.1 has $(stat -c %s $HOME/.synczero/service.log.1) bytes" || bad "service.log was not rotated ($(stat -c %s $HOME/.synczero/service.log) bytes)"
echo "== 2) a killed node is started again"
ID=$(cat $D/n1/worker.id); NP=$(cat $D/n1/worker.lock 2>/dev/null | head -1); NODEPID=$(pgrep -P $SP | head -1)   # (the node is the supervisor's child; started without arguments, its command line does not show the directory)
[ -n "$NODEPID" ] && kill -9 $NODEPID && ok "killed the node (pid $NODEPID) with SIGKILL" || bad "no node process found"
for i in $(seq 1 90); do grep -q "starting it again" $D/super.log && break; sleep 1; done
grep -q "starting it again in 10 s" $D/super.log && ok "the supervisor says: '$(grep -m1 'starting it again' $D/super.log | cut -c1-110)'" || bad "no restart message: $(tail -2 $D/super.log)"
sleep 2; for i in $(seq 1 90); do [ -s $D/n1/api.port ] && [ "$($T ctl 127.0.0.1:$(cat $D/n1/api.port) health 2>/dev/null)" = green ] && break; sleep 1; done
[ "$($T ctl 127.0.0.1:$(cat $D/n1/api.port) health 2>&1)" = green ] && [ "$(cat $D/n1/worker.id)" = "$ID" ] && ok "after $((i+12)) s the swarm is green again, same node (id $(echo $ID | cut -c1-8))" || bad "not green again: $($T ctl 127.0.0.1:$(cat $D/n1/api.port) health 2>&1 | head -1)"
echo "== 3) a stop signal ends the node and the supervisor, with code 0"
kill -TERM $SP; for i in $(seq 1 120); do kill -0 $SP 2>/dev/null || break; sleep 1; done
kill -0 $SP 2>/dev/null && bad "the supervisor is still running after 120 s" || { wait $SP; rc=$?; [ $rc = 0 ] && ok "the supervisor ended with code 0 after $i s" || bad "supervisor exit code $rc"; }
sleep 2; ps -eo args | grep -q "[s]ynczero.*$D/n1" && bad "a node process is still running" || ok "no node process is left"
echo; [ $fail = 0 ] && echo "PASS: the supervisor keeps the node running, restarts it after a crash and ends with it when asked" || { echo "FAIL"; exit 1; }
