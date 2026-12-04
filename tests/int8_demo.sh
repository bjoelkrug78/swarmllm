#!/bin/bash
# int8 serving end to end (docs/DESIGN.md, "int8 serving"): a swarm of 3 workers (llama blocks with grouped-query attention, replication 2) is trained a little (600 steps); then
#  1) every worker makes the int8 copies of its shards by itself, and the leader switches to serving from them (`ctl status`: "serving: int8 weights of version N")
#  2) what the swarm answers (greedy) is bit for bit what a LOCAL model of the same weights answers when it runs in int8 (`serve --int8`): the nodes compute the same bits as one process
#  3) `ctl serve int8 off` brings back the float32 answers (= a local float32 model), `on` the int8 ones again
#  4) the int8 copies are a fraction of the float shards' size; a node that is killed and comes back still has them
unset SYNCZERO_NO_INT8; export SYNCZERO_BEACON=off SYNCZERO_TEST_Q8_LEVELS=1   # (coarse rounding on purpose: the int8 model must visibly differ from the float32 one, or equal answers would prove nothing)
HERE=$(cd "$(dirname "$0")/.." && pwd); T=${T:-$HERE/build/synczero}; D=${D:-/tmp/synczero_int8}; M=127.0.0.1:${SYNCZERO_HTTP_PORT:-7080}; CPIDS=""; PIDS=""; fail=0
ok() { echo "  $1"; }; bad() { echo "  FAIL: $1"; fail=1; }
wipe_ram() { for d in /dev/shm/synczero-*; do case "$(head -1 "$d/owner" 2>/dev/null)" in "$D"/*) rm -rf "$d";; esac; done; }
rm -rf "$D"; mkdir -p "$D"; wipe_ram; trap 'kill $CPIDS $PIDS $(jobs -p) 2>/dev/null; wipe_ram' EXIT
cat $HERE/src/*.hpp > $D/corpus.txt
$T cluster-init --dir $D/m/master --d 64 --heads 4 --layers 3 --ctx 32 --ff 192 --arch llama --kv-heads 2 --replication 2 --seed 1 > /dev/null; export SYNCZERO_OWNER_KEY=$D/m/master/owner.key
$T master --dir $D/m/master --port ${SYNCZERO_CTL_PORT:-7000} --http ${SYNCZERO_HTTP_PORT:-7080} > $D/master.log 2>&1 & CPIDS="$CPIDS $!"; sleep 0.4
for i in 1 2 3; do $T worker --name w0$i --dir $D/m/w0$i --port $((7100+i)) --master 127.0.0.1:${SYNCZERO_CTL_PORT:-7000} --threads 2 > $D/w0$i.log 2>&1 & CPIDS="$CPIDS $!"; eval "PID_w0$i=$!"; done
for i in $(seq 1 40); do [ "$($T ctl $M health 2>/dev/null)" = green ] && break; sleep 1; done
[ "$($T ctl $M health 2>/dev/null)" = green ] || { bad "the swarm did not become green"; exit 1; }
echo "== training 600 steps"
$T dtrain --master $M --data $D/corpus.txt --steps 600 --batch 4 --lr 3e-3 --log-every 100 > $D/train.log 2>&1 && ok "trained: $(grep -E '^step' $D/train.log | tail -1 | cut -c1-60)" || { bad "training failed: $(tail -2 $D/train.log)"; exit 1; }
ask() { curl -s -m 60 localhost:$1/v1/messages -d "{\"max_tokens\":300,\"temperature\":0,\"messages\":[{\"role\":\"user\",\"content\":\"$2\"}]}" | python3 -c 'import sys,json; d=json.load(sys.stdin); print(d["content"][0]["text"])' 2>/dev/null; }
echo "== 1) the nodes make the int8 copies; the leader serves from them"
for i in $(seq 1 60); do $T ctl $M status 2>/dev/null | grep -q "serving: int8 weights" && break; sleep 1; done
$T ctl $M status | grep "serving: int8" | cut -c1-150 && ok "the leader serves int8 ($i s after training)" || bad "no int8 serving: $($T ctl $M status | grep -i serving)"
N8=$(ls $D/m/w0*/shards/*.q8 2>/dev/null | wc -l); ok "$N8 int8 files on the 3 workers (shards of 2 copies each)"
[ "$N8" -ge 5 ] || bad "too few int8 files"
python3 - $D/m <<'PY'
import glob,os,sys,hashlib
root=sys.argv[1]; f=g=0; same=True; by={}
for p in glob.glob(root+"/w0*/shards/l0.bin"): f=os.path.getsize(p)
for p in glob.glob(root+"/w0*/shards/l0.v*.q8"): g=os.path.getsize(p); by.setdefault(os.path.basename(p),set()).add(hashlib.md5(open(p,"rb").read()).hexdigest())
print("  block l0: %d bytes as float32, %d bytes as int8 (%.2fx); all copies of one version are the same bytes on every node: %s" % (f,g,f/max(g,1), "yes" if all(len(v)==1 for v in by.values()) else "NO"))
sys.exit(0 if f/max(g,1)>2.5 and all(len(v)==1 for v in by.values()) else 1)
PY
[ $? = 0 ] && ok "int8 copies are small and identical across replicas" || bad "int8 copy size or identity"
curl -s $M/metrics | grep -q "^synczero_serving_int8 1" && ok "GET /metrics (Prometheus text): synczero_serving_int8 is 1" || bad "/metrics does not say int8: $(curl -s $M/metrics | grep serving_int8)"
echo "== 2) the swarm answers like a local int8 model of the same weights"
$T pull $D/pulled --master $M > $D/pull.log 2>&1 || bad "pull failed: $(tail -1 $D/pull.log)"
$T serve $D/pulled --int8 --port 18081 > $D/serve8.log 2>&1 & PIDS="$PIDS $!"; $T serve $D/pulled --port 18082 > $D/servef.log 2>&1 & PIDS="$PIDS $!"; sleep 1.5
n=0; same8=0; samef=0; for p in "The " "static void " "#include <" "int main" "return " "namespace " "const std::string" "if ("; do n=$((n+1)); a=$(ask ${SYNCZERO_HTTP_PORT:-7080} "$p"); [ -n "$a" ] && [ "$a" = "$(ask 18081 "$p")" ] && same8=$((same8+1)); [ "$a" = "$(ask 18082 "$p")" ] && samef=$((samef+1)); done
[ $same8 = $n ] && ok "$same8/$n answers identical to the local int8 model (300 greedy tokens each)" || bad "only $same8/$n answers equal the local int8 model"
[ $samef -lt $n ] && ok "the check can tell the precisions apart: the local float32 model's answer differs from the int8 one in $((n-samef))/$n cases" || bad "int8 and float32 gave the same text in all $n cases: this run cannot tell them apart"
echo "== 3) int8 off: float32 answers; on: int8 again"
$T ctl $M serve int8 off > /dev/null; sleep 2; $T ctl $M status | grep -q "serving: int8" && bad "still int8 after 'off'" || ok "status: no int8 line"
nf=0; for p in "The " "static void " "#include <" "int main" "return " "namespace " "const std::string" "if ("; do [ "$(ask ${SYNCZERO_HTTP_PORT:-7080} "$p")" = "$(ask 18082 "$p")" ] && nf=$((nf+1)); done; [ $nf = $n ] && ok "$nf/$n answers identical to the local float32 model" || bad "float32 answers differ from the local float32 model ($nf/$n)"
$T ctl $M serve int8 on > /dev/null; for i in $(seq 1 30); do $T ctl $M status | grep -q "serving: int8" && break; sleep 1; done; $T ctl $M status | grep -q "serving: int8" && ok "int8 on again: serving from the int8 copies" || bad "no int8 after 'on'"
echo "== 4) a node that is killed and starts again still has its int8 copies"
eval "kill -9 \$PID_w02"; sleep 1; $T worker --name w02 --dir $D/m/w02 --port 7102 --master 127.0.0.1:${SYNCZERO_CTL_PORT:-7000} --threads 2 > $D/w02b.log 2>&1 & CPIDS="$CPIDS $!"
for i in $(seq 1 40); do [ "$($T ctl $M health 2>/dev/null)" = green ] && break; sleep 1; done
ls $D/m/w02/shards/*.q8 > /dev/null 2>&1 && ok "w02 has $(ls $D/m/w02/shards/*.q8 | wc -l) int8 file(s) after the restart" || bad "w02 lost its int8 files"
a=$(ask ${SYNCZERO_HTTP_PORT:-7080} "The "); [ "$a" = "$(ask 18081 "The ")" ] && ok "the swarm still answers like the local int8 model" || bad "answers changed after the restart"
echo; [ $fail = 0 ] && echo "PASS: int8 serving works end to end" || { echo "FAIL"; exit 1; }
