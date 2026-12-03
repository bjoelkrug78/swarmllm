#!/bin/bash
# A standing run that GROWS the model by itself when the swarm has room (`dtrain --steps 0 --grow`). At a publish, if enough steps have passed since the last growth, the loss has stopped
# improving at this size (here: always, --grow-gain 1000; tests/growth_default_demo.sh is about that part), the
# model is below its maximum and the disks would still keep a wanted share of their quota free, the trainer publishes the model, lets the master grow it by one block (the
# growth is function-preserving: the grown model computes exactly what it did), goes back into RAM mode with the new shape and trains on. Checked: (1) it grows twice, at the
# steps it says, and ends cleanly; the final weights are bit-identical to the same operations on ONE machine (train, grow the model and its checkpoint, train on, grow, train on);
# the model is served live afterwards with its new depth; (2) with too little room it does not grow and says why.
export SYNCZERO_BEACON=off
HERE=$(cd "$(dirname "$0")/.." && pwd); T=${T:-$HERE/build/synczero}; D=${D:-/tmp/swarm_autogrow}; M=127.0.0.1:${SYNCZERO_HTTP_PORT:-7080}
DIMS="--d 64 --heads 4 --ctx 32"; BATCH=4; SNAP=20; fail=0; WP=(); MP=""
ok() { echo "  $1"; }; bad() { echo "  FAIL: $1"; fail=1; }
rm -rf "$D"; mkdir -p "$D"
wipe_all() { for d in /dev/shm/synczero-*; do case "$(head -1 "$d/owner" 2>/dev/null)" in "$D"/*) rm -rf "$d";; esac; done; }
cleanup() { kill $MP ${WP[@]} $TP 2>/dev/null; wipe_all; }
trap cleanup EXIT; wipe_all
fp() { $T sum "$1" | cut -d' ' -f1; }
worker() { $T worker --name w0$2 --dir $D/$1/w0$2 --port $((7100+$2)) --master 127.0.0.1:${SYNCZERO_CTL_PORT:-7000} --disk 200M --ram 256M --threads 2 --no-api > $D/$1.w0$2.log 2>&1 & WP[$2]=$!; }
start_cluster() {
  kill $MP ${WP[@]} 2>/dev/null; sleep 1.2; wipe_all
  $T cluster-init --dir $D/$1/master $DIMS --layers 2 --replication 2 --seed 1 > /dev/null   ; export SYNCZERO_OWNER_KEY=$D/$1/master/owner.key   # the swarm has an owner: dtrain, push, ctl grow ... sign with this key
  $T master --dir $D/$1/master --port ${SYNCZERO_CTL_PORT:-7000} --http ${SYNCZERO_HTTP_PORT:-7080} > $D/$1.master.log 2>&1 & MP=$!; sleep 0.4
  for i in 1 2 3 4; do worker $1 $i; done
  for i in $(seq 1 40); do [ "$($T ctl $M health 2>/dev/null)" = green ] && return 0; sleep 1; done; echo "cluster did not become green"; return 1
}
steps_logged() { grep -c '^step .* loss' "$1" 2>/dev/null; }
last_step() { grep -E '^step +[0-9]+ +loss' "$1" | tail -1 | awk '{print $2}'; }
DT() { exec $T dtrain --master $M --data $D/corpus.txt --steps 0 --batch $BATCH --lr 3e-3 --log-every 1 --snapshot-every $SNAP --rescan 0 "$@"; }
cat "$HERE"/src/*.hpp > "$D/corpus.txt"
status_layers() { curl -s http://$M/status | python3 -I -c 'import sys,json; d=json.load(sys.stdin); print(d["config"]["layers"], d["serving"]["mode"], d["serving"]["version"])'; }

echo "== 1) the run grows the model twice by itself (2 -> 3 -> 4 layers), then ends cleanly"
start_cluster a || exit 1
DT --grow --grow-max-layers 4 --grow-every 20 --grow-gain 1000 --grow-free 0.5 > $D/a.out 2>&1 & TP=$!   # (--grow-gain 1000: the loss always counts as having stopped improving: this test is about ROOM)
until [ "$(last_step $D/a.out)" -ge 130 ] 2>/dev/null || ! kill -0 $TP 2>/dev/null; do sleep 0.05; done
kill -TERM $TP; wait $TP; RC=$?; S=$(last_step $D/a.out)
[ $RC = 0 ] && ok "SIGTERM: clean stop at step $S" || bad "exit code $RC: $(tail -3 $D/a.out | tr '\n' ' ' | cut -c1-240)"
grep -E "^growing|^grown|not growing" $D/a.out | cut -c1-150 | sed 's/^/  /'
G1=$(grep -m1 -oE "growing the model at step [0-9]+: 2 -> 3" $D/a.out | grep -oE "step [0-9]+" | grep -oE "[0-9]+"); G2=$(grep -m1 -oE "growing the model at step [0-9]+: 3 -> 4" $D/a.out | grep -oE "step [0-9]+" | grep -oE "[0-9]+")
[ -n "$G1" ] && [ -n "$G2" ] && ok "it grew at step $G1 and at step $G2 (and not beyond the 4 layers it was allowed)" || bad "growth steps: '$G1' '$G2'"
[ "$(grep -c '^growing' $D/a.out)" = 2 ] || bad "$(grep -c '^growing' $D/a.out) growths instead of 2"
echo "  swarm now: layers / mode / version = $(status_layers)"
L=$(status_layers | cut -d' ' -f1); [ "$L" = 4 ] && ok "the swarm has 4 layers and serves its model" || bad "the swarm has $L layers"
rm -rf $D/pulled; $T pull $D/pulled --master $M > /dev/null 2>&1; GOT=$(fp $D/pulled)
# the same operations on one machine: train to G1, grow the model AND its checkpoint, train to G2, grow, train to S (constant learning rate throughout)
TR() { $T train "$1" --data $D/corpus.txt --steps $2 --batch $BATCH --lr 3e-3 --lr-schedule constant --log-every 100000 --ckpt "$3" --ckpt-every $2 > /dev/null 2>&1; }
$T init $D/r0 --nodes 1 $DIMS --layers 2 --seed 1 > /dev/null; TR $D/r0 $G1 $D/ck0
$T grow $D/r0 $D/r1 --add-layers 1 --ckpt $D/ck0 --out-ckpt $D/ck1 --seed 1 > /dev/null; TR $D/r1 $G2 $D/ck1
$T grow $D/r1 $D/r2 --add-layers 1 --ckpt $D/ck1 --out-ckpt $D/ck2 --seed 1 > /dev/null; TR $D/r2 $S $D/ck2
WANT=$(fp $D/r2)
[ "$GOT" = "$WANT" ] && ok "weights at step $S: IDENTICAL to the same operations on one machine (train $G1, grow, train to $G2, grow, train to $S) ($GOT)" || bad "weights differ ($GOT vs $WANT)"
A=$(curl -s -m 60 localhost:${SYNCZERO_HTTP_PORT:-7080}/v1/messages -d '{"max_tokens":40,"temperature":0,"messages":[{"role":"user","content":"static void "}]}' | python3 -I -c 'import sys,json; sys.stdout.write(json.load(sys.stdin)["content"][0]["text"])')
$T serve $D/r2 --port 18081 > $D/ref.serve.log 2>&1 & SP=$!; sleep 1.5
B=$(curl -s -m 60 localhost:18081/v1/messages -d '{"max_tokens":40,"temperature":0,"messages":[{"role":"user","content":"static void "}]}' | python3 -I -c 'import sys,json; sys.stdout.write(json.load(sys.stdin)["content"][0]["text"])'); kill $SP 2>/dev/null
[ -n "$A" ] && [ "$A" = "$B" ] && ok "the grown swarm answers like the grown single-machine model" || bad "answers differ"

echo; echo "== 2) with too little room it does not grow, and says why"
DT --grow --grow-max-layers 8 --grow-every 20 --grow-gain 1000 --grow-free 0.99999 > $D/b.out 2>&1 & TP=$!
until [ "$(last_step $D/b.out)" -ge $((S + 50)) ] 2>/dev/null || ! kill -0 $TP 2>/dev/null; do sleep 0.05; done
kill -TERM $TP; wait $TP
grep -q "^growing" $D/b.out && bad "it grew although the disks would have been too full" || ok "no growth"
grep -m1 "not growing" $D/b.out | cut -c1-150 | sed 's/^/  /'; grep -q "not growing: a new block would leave" $D/b.out && ok "it said why" || bad "no reason given"
[ $fail = 0 ] && echo "PASS: a standing run grows the model when there is room" || { echo "FAIL"; exit 1; }
