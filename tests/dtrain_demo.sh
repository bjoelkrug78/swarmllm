#!/bin/bash
# Distributed training must equal single-process training bit for bit - also when a worker dies in the middle of it, and when the
# trainer itself is killed and restarted. Same model, same data, same seed: compare the loss curves and a fingerprint of all weights.
export SYNCZERO_BEACON=off   # these demos name the master explicitly: do not announce a test swarm on the real network
HERE=$(cd "$(dirname "$0")/.." && pwd); T=${T:-$HERE/build/synczero}; D=${D:-/tmp/swarm_dtrain}; M=127.0.0.1:${SYNCZERO_HTTP_PORT:-7080}
DIMS="--d 64 --heads 4 --layers 3 --ctx 32 ${ARCH:+--arch $ARCH} ${KVH:+--kv-heads $KVH} ${EXPERTS:+--experts $EXPERTS --topk ${TOPK:-2}} ${EXGROUP:+--expert-group $EXGROUP}"; STEPS=${STEPS:-200}; BATCH=4; CPIDS=""; PIDS=""
wipe_ram() { for d in /dev/shm/synczero-*; do case "$(head -1 "$d/owner" 2>/dev/null)" in "$D"/*) rm -rf "$d";; esac; done; }   # RAM state of workers this demo killed
rm -rf "$D"; mkdir -p "$D"; wipe_ram; trap 'kill $CPIDS $PIDS $(jobs -p) 2>/dev/null; wipe_ram' EXIT
cat $HERE/src/*.hpp > $D/corpus.txt
fp() { $T sum $1 | cut -d' ' -f1; }
cols() { awk '{print $2, $4, $6, $8}' "$1"; }    # step loss gnorm lr
start_cluster() {  # name
  kill $CPIDS 2>/dev/null; sleep 1.2; CPIDS=""
  $T cluster-init --dir $D/$1/master $DIMS --replication 2 --seed 1 > /dev/null   ; export SYNCZERO_OWNER_KEY=$D/$1/master/owner.key   # the swarm has an owner: dtrain, push, ctl grow ... sign with this key
  $T master --dir $D/$1/master --port ${SYNCZERO_CTL_PORT:-7000} --http ${SYNCZERO_HTTP_PORT:-7080} > $D/$1.master.log 2>&1 & CPIDS="$CPIDS $!"; sleep 0.4
  for i in 1 2 3 4; do $T worker --name w0$i --dir $D/$1/w0$i --port $((7100+i)) --master 127.0.0.1:${SYNCZERO_CTL_PORT:-7000} --threads 2 > $D/$1.w0$i.log 2>&1 & CPIDS="$CPIDS $!"; eval "PID_w0$i=$!"; done
  for i in $(seq 1 40); do [ "$($T ctl $M health 2>/dev/null)" = green ] && return 0; sleep 1; done; echo "cluster did not become green"; return 1
}
DT() { $T dtrain --master $M --data $D/corpus.txt --steps $STEPS --batch $BATCH --lr 3e-3 --log-every 1 "$@"; }
verdict() {  # label pulled-dir
  local msg; if ! msg=$($T pull $2 --master $M 2>&1); then echo "  $1: PULL FAILED: $msg"; return; fi
  local got=$(fp $2)
  [ "$got" = "$REF" ] && echo "  $1: weights IDENTICAL to single-process training ($got)" || echo "  $1: DIFFERENT weights ($got vs $REF)"
}
echo "== reference: single-process training, $STEPS steps"
$T init $D/ref --nodes 1 $DIMS --seed 1 > /dev/null
$T train $D/ref --data $D/corpus.txt --steps $STEPS --batch $BATCH --lr 3e-3 --log-every 1 2>&1 | grep -E "^step +[0-9]+ +loss" > $D/ref.log
REF=$(fp $D/ref); echo "  fingerprint $REF | loss: $(head -1 $D/ref.log | awk '{print $4}') -> $(tail -1 $D/ref.log | awk '{print $4}')"

echo; echo "== A) distributed training on a healthy cluster (4 workers, replication 2)"
start_cluster a || exit 1
S0=$(date +%s.%N); DT > $D/a.out 2>&1; S1=$(date +%s.%N); grep -E "^step +[0-9]+ +loss" $D/a.out > $D/a.log
head -1 $D/a.out | cut -c1-150; echo "  $(python3 -c "print('%d steps in %.1fs = %.0f tok/s' % ($STEPS, $S1-$S0, $STEPS*$BATCH*32/($S1-$S0)))") (single process: $(tail -1 $D/ref.log | awk '{print $NF=="tok/s"?$(NF-1):""}') tok/s at the end)"
bad=$(paste <(cols $D/ref.log) <(cols $D/a.log) | awk '$1!=$5 || $2!=$6 || $3!=$7 || $4!=$8' | wc -l); echo "  loss/gnorm/lr curves: $(grep -c '' $D/a.log) of $STEPS steps logged, $(( $(grep -c '' $D/a.log) - bad )) identical to the single-process log"
verdict "after $STEPS steps" $D/a_pulled
python3 - $D/a <<'PY'
import hashlib,glob,os,sys,collections
root=sys.argv[1]; by=collections.defaultdict(lambda: collections.defaultdict(set))
for f in glob.glob(root+"/w0*/shards/*"):
    n=os.path.basename(f)
    if n.endswith(".bin") or n.endswith(".opt"): sh,ext=n.rsplit(".",1); by[sh][ext].add(hashlib.md5(open(f,"rb").read()).hexdigest())
copies={sh:len(glob.glob(root+"/w0*/shards/"+sh+".bin")) for sh in by}
bad=[sh for sh in by if len(by[sh]["bin"])!=1 or len(by[sh]["opt"])!=1]
print("  replicas: %d shards, %s copies each, weights AND optimizer state identical on every copy: %s" % (len(by), sorted(set(copies.values())), "yes" if not bad else "NO "+str(bad)))
PY
$T ctl $M status | grep -E "^cluster" | cut -c1-70
$T serve $D/ref --port 18081 > $D/ref.serve.log 2>&1 & PIDS="$PIDS $!"; sleep 1
ask() { curl -s -m 30 localhost:$1/v1/messages -d "{\"max_tokens\":120,\"temperature\":0,\"messages\":[{\"role\":\"user\",\"content\":\"$2\"}]}" | python3 -c 'import sys,json; d=json.load(sys.stdin); print(d["content"][0]["text"] if "content" in d else "ERROR "+str(d))'; }
ok=0; for p in "The " "static void " "#include <"; do [ "$(ask ${SYNCZERO_HTTP_PORT:-7080} "$p")" = "$(ask 18081 "$p")" ] && ok=$((ok+1)); done; echo "  the trained cluster answers like the trained single-process model: $ok/3 identical (model back in service)"

echo; echo "== B) a worker is killed (kill -9) in the middle of training"
start_cluster b || exit 1
DT > $D/b.out 2>&1 & DTP=$!
until [ "$(grep -c '^step .* loss' $D/b.out 2>/dev/null)" -ge $((STEPS * 35 / 100)) ] 2>/dev/null || ! kill -0 $DTP 2>/dev/null; do sleep 0.05; done   # in the middle of the run, however fast it goes
victim=$(python3 - <<PY
import json,urllib.request
s=json.load(urllib.request.urlopen("http://$M/status")); r=s["pipeline"]["route"]; print(r[len(r)//2]["node"])
PY
)
eval "kill -9 \$PID_$victim"; echo "  killed $victim ($(grep -c '^step .* loss' $D/b.out) steps done so far)"
wait $DTP; grep -E "^step +[0-9]+ +loss" $D/b.out > $D/b.log
echo "  trainer log: $(grep -c 'attempt' $D/b.out) failed attempt(s) retried; last step logged: $(tail -1 $D/b.log | awk '{print $2}') of $STEPS"; grep -E "attempt" $D/b.out | head -2 | cut -c1-160
verdict "after the worker failure" $D/b_pulled

echo; echo "== C) the trainer itself is killed and restarted (resume from the shards' own state)"
start_cluster c || exit 1
( exec $T dtrain --master $M --data $D/corpus.txt --steps $STEPS --batch $BATCH --lr 3e-3 --log-every 1 ) > $D/c1.out 2>&1 & DTP=$!   # exec: $DTP is the trainer itself
until [ "$(grep -c '^step .* loss' $D/c1.out 2>/dev/null)" -ge $((STEPS * 40 / 100)) ] 2>/dev/null || ! kill -0 $DTP 2>/dev/null; do sleep 0.05; done; kill -9 $DTP 2>/dev/null; wait $DTP 2>/dev/null
echo "  trainer killed (kill -9) after $(grep -c '^step .* loss' $D/c1.out) steps"; sleep 3
DT > $D/c2.out 2>&1; grep -E "^distributed|interrupted|completing" $D/c2.out | cut -c1-170
verdict "after resume" $D/c_pulled
