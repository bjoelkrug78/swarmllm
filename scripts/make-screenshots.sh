#!/bin/bash
# Take screenshots of a real running swarm (browser dashboard + terminal view) for the docs. Needs firefox (headless), python3, curl.
#   scripts/make-screenshots.sh [OUTPUT_DIR]       default: docs/screenshots
# It starts a 5-worker swarm on localhost (ports 7000, 7080, 7101-7105), drives it (serving load, distributed training, a killed
# worker), photographs it and shuts everything down again.
HERE=$(cd "$(dirname "$0")/.." && pwd); T=${T:-$HERE/build/synczero}; OUT=${1:-$HERE/docs/screenshots}; W=${W:-/tmp/swarm_shots}
M=127.0.0.1:7080; mkdir -p "$OUT"; rm -rf "$W"; mkdir -p "$W"; PIDS=""; trap 'kill $PIDS $(jobs -p) 2>/dev/null' EXIT
command -v firefox > /dev/null || { echo "firefox not found"; exit 1; }
shot() {  # name height  -> dashboard screenshot
  timeout 90 firefox --headless --screenshot "$OUT/$1.png" --window-size=1200,${2:-1560} http://$M/ui > /dev/null 2>&1; echo "  wrote $OUT/$1.png"
}
terminal_shot() {  # name  (renders the text view of `ctl status` as a terminal picture)
  $T ctl $M status > $W/status.txt
  python3 - "$W/status.txt" "$W/term.html" <<'PY'
import html,sys
lines=open(sys.argv[1]).read().rstrip("\n").split("\n")
open(sys.argv[2],"w").write('<!doctype html><meta charset="utf-8"><body style="margin:0;background:#0f141b"><pre style="margin:0;padding:18px 22px;color:#d6deeb;font:13px/1.45 DejaVu Sans Mono,Menlo,Consolas,monospace;white-space:pre">'
  +'<span style="color:#7fdbca">$ synczero ctl 127.0.0.1:7080 status</span>\n'+html.escape("\n".join(lines))+'</pre>')
print(len(lines))
PY
  local h=$(( ($(wc -l < $W/status.txt) + 2) * 19 + 44 )); local wd=$(awk '{ if (length($0) > m) m = length($0) } END { print int(m * 7.9 + 60) }' $W/status.txt)
  timeout 90 firefox --headless --screenshot "$OUT/$1.png" --window-size=$wd,$h file://$W/term.html > /dev/null 2>&1; echo "  wrote $OUT/$1.png"
}
echo "starting a swarm (5 workers)"
cat $HERE/src/*.hpp > $W/corpus.txt
$T cluster-init --dir $W/master --d 128 --heads 4 --layers 6 --ctx 64 --replication 2 --seed 1 > /dev/null 2>&1
export SYNCZERO_OWNER_KEY=$W/master/owner.key   # the swarm has an owner: dtrain below is signed with this key
$T master --dir $W/master --port 7000 --http 7080 > $W/master.log 2>&1 & PIDS="$PIDS $!"; sleep 0.5
for i in 1 2 3 4 5; do $T worker --name w0$i --dir $W/w0$i --port $((7100+i)) --master 127.0.0.1:7000 --quota 2G --ram 256M --threads 2 > $W/w0$i.log 2>&1 & PIDS="$PIDS $!"; eval "PID_w0$i=$!"; done
for i in $(seq 1 40); do [ "$($T ctl $M health 2>/dev/null)" = green ] && break; sleep 1; done; sleep 2

echo "1) serving under load"
for k in 1 2 3 4; do ( for r in 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16; do curl -s -m 60 localhost:7080/v1/messages -d "{\"max_tokens\":800,\"temperature\":0.8,\"messages\":[{\"role\":\"user\",\"content\":\"Dashboard load $k.$r\"}]}" > /dev/null; done ) & LOAD="$LOAD $!"; done
sleep 5; shot dashboard-serving; terminal_shot terminal-status; wait $LOAD 2>/dev/null

echo "2) distributed training in progress"
$T data add $W/corpus.txt --chunk 64K --master $M > $W/data.log 2>&1   # the training text lives in the swarm: dtrain below has no --data, the first hop fetches the windows
$T dtrain --master $M --steps 700 --batch 8 --lr 3e-3 --log-every 100 > $W/train.log 2>&1 & TP=$!
sleep 26; shot dashboard-training; wait $TP

echo "3) a worker dies (kill -9) and the swarm heals itself"
sleep 2; kill -9 $PID_w03; sleep 8; shot dashboard-worker-failure
echo "done: $(ls $OUT/*.png | wc -l) screenshots in $OUT"
