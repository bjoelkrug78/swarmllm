#!/bin/bash
# The corpus lives in the swarm. `synczero data add` cuts text into chunks (data shards) that the swarm stores, replicates and repairs like the model's own shards, and `dtrain`
# without --data trains on them: the trainer only DESCRIBES the windows of a step and the first hop of the pipeline fetches the bytes from the nodes that hold the chunks, so the
# trainer never holds the text. Four nodes, replication 2. Checked:
#   1) only the owner can put a corpus in; every chunk gets its second copy; `data cat` reads back exactly the files' bytes (a newline between files, like a directory corpus)
#   2) dtrain on the swarm's corpus - with the files moved away from the trainer - ends with bit for bit the weights of single-process `train` on the same files; and a run that goes on
#      from there with the files given again (--data) ends where one single-process run does: both ways of reading the corpus draw the same windows
#   3) a node that holds chunks is killed while a run goes on: the first hop falls back to the other copy, the weights stay identical, and the swarm makes the lost copies again
#   4) a file is added to the corpus (read back byte for byte) and training goes on on the grown corpus
#   5) a chunk needs the owner's lease and its hash; a chunk nobody listed (an add that never finished) is dropped after a grace period; `data clear` empties the corpus
export SYNCZERO_BEACON_PORT=${SYNCZERO_BEACON_PORT:-47319}   # a private beacon port: never mix with a real swarm on this network
export SYNCZERO_DATA_ORPHAN_S=12                              # unlisted chunks are dropped after 12 s here (ten minutes by default)
HERE=$(cd "$(dirname "$0")/.." && pwd); T=${T:-$HERE/build/synczero}; D=${D:-/tmp/swarm_data}
DIMS="--d 64 --heads 4 --layers 3 --ctx 32"; BATCH=4; fail=0; NP=()
ok() { echo "  $1"; }; bad() { echo "  FAIL: $1"; fail=1; }
rm -rf "$D"; mkdir -p "$D/corpus" "$D/nohome"
cleanup() { kill ${NP[@]} 2>/dev/null; sleep 0.3; for p in $(pgrep -f "[s]ynczero master --dir $D.*--child"); do kill -9 $p 2>/dev/null; done; for d in /dev/shm/synczero-*; do case "$(head -1 "$d/owner" 2>/dev/null)" in "$D"/*) rm -rf "$d";; esac; done; }
trap cleanup EXIT
fp() { $T sum "$1" | cut -d' ' -f1; }
node() { $T node --dir $D/n$1 --disk 1G --ram 256M --threads 2 "${@:2}" > $D/n$1.log 2>&1 & NP[$1]=$!; }
jget() { python3 -I -c "import sys,json; d=json.load(sys.stdin); print($1)" 2>/dev/null; }
LEADER() { $T leader 2>/dev/null | grep -o 'API http://[^ ]*' | head -1 | sed 's|API http://||'; }
STATUS() { curl -s -m 5 http://$API/status; }   # (the leader stays where it is: it is node 1's child, and node 1 is never killed)
replicated() {  # replicated N: wait until every chunk has N copies and none is being copied
  for i in $(seq 1 90); do local r; r=$(STATUS | jget "'%d %d %d' % (d['data']['copies_min'], d['data']['under_replicated'], d['data']['shards'])"); [ "${r%% *}" -ge $1 ] 2>/dev/null && [ "$(echo $r | cut -d' ' -f2)" = 0 ] && return 0; sleep 1; done; return 1
}
reference() {  # reference STEPS FILES: single-process training with the constant schedule on the corpus of those files (a directory: read in name order, a newline between files)
  rm -rf $D/ref; $T init $D/ref --nodes 1 $DIMS --seed 1 > /dev/null; $T train $D/ref --data "$2" --steps $1 --batch $BATCH --lr 3e-3 --lr-schedule constant --log-every 100000 > /dev/null 2>&1; fp $D/ref
}
DT() { $T dtrain --steps $1 --batch $BATCH --lr 3e-3 --lr-schedule constant --log-every ${LOGE:-10} --snapshot-every 20 "${@:2}"; }
pulled() { local d=$D/$1_pulled; rm -rf $d; $T pull $d > /dev/null 2>&1 && fp $d || echo "PULL-FAILED"; }
steps_logged() { grep -c '^step .* loss' "$1" 2>/dev/null; }
rawput() {  # rawput HOST PORT NAME HASH FILE nolease|lease: one TDPUT over a plain TCP connection (no tool of ours in between); prints the reply line
python3 -I - "$@" <<PY
import socket, sys, time
sys.path.insert(0, "$HERE/tests"); import ed25519_ref as e
host, port, name, hashv, pf, use = sys.argv[1], int(sys.argv[2]), sys.argv[3], sys.argv[4], sys.argv[5], sys.argv[6]
payload = open(pf, "rb").read(); line = "TDPUT %s %s" % (name, hashv)
if use == "lease":
    seed = bytes.fromhex(open("$D/n1/owner.key").read().split()[0]); exp = int(time.time()) + 300
    line = "~L1.%d.%s %s" % (exp, e.sign(seed, ("synczero-lease-v1\n%d" % exp).encode()).hex(), line)
s = socket.create_connection((host, port), timeout=10); s.sendall((line + " #%d\n" % len(payload)).encode() + payload)
buf = b""
while not buf.endswith(b"\n"):
    c = s.recv(4096)
    if not c: break
    buf += c
print(buf.decode(errors="replace").strip())
PY
}

# the corpus: three files of different sizes (so that chunks of 20K cut across the file boundaries)
cat "$HERE"/src/*.hpp > "$D/all.txt"; head -c 90000 "$D/all.txt" > "$D/corpus/a.txt"; tail -c +90001 "$D/all.txt" | head -c 61000 > "$D/corpus/b.txt"; cat "$HERE/README.md" | head -c 47000 > "$D/corpus/c.txt"
python3 -I -c "
import os,sys
fs = sorted(os.listdir('$D/corpus')); open('$D/expected1.txt','wb').write(b'\n'.join(open('$D/corpus/'+f,'rb').read() for f in fs))"

echo "== 1) four nodes; the owner puts a corpus of three files into the swarm"
node 1 --new $DIMS --replication 2; node 2; node 3; node 4
for i in $(seq 1 90); do [ "$($T ctl health 2>/dev/null)" = green ] && break; sleep 1; done
[ "$($T ctl health)" = green ] && ok "green with 4 nodes" || { bad "not green"; exit 1; }
export SYNCZERO_OWNER_KEY=$D/n1/owner.key; API=$(LEADER)
$T ctl train off > /dev/null 2>&1   # (a swarm with a corpus trains by itself: this test runs its own training, so the swarm's is switched off)
OUT=$(env -u SYNCZERO_OWNER_KEY HOME=$D/nohome $T data add $D/corpus --chunk 2K 2>&1); RC=$?
[ $RC != 0 ] && echo "$OUT" | grep -q "HTTP 401" && ok "without the owner's key: refused ($(echo "$OUT" | grep -m1 'HTTP 401' | cut -c1-90))" || bad "data add without a key: rc $RC '$OUT'"
OUT=$($T data list); echo "$OUT" | grep -q "no corpus" && ok "and nothing was stored: $OUT" || bad "data list after the refused add: $OUT"
OUT=$($T data add $D/corpus --chunk 2K 2>&1); RC=$?; [ $RC = 0 ] && ok "$(echo "$OUT" | tail -1 | cut -c1-200)" || bad "data add: rc $RC $OUT"
N1=$(STATUS | jget "d['data']['shards']"); TOTAL=$(STATUS | jget "d['data']['bytes']"); WANT=$(wc -c < $D/expected1.txt)
[ "$TOTAL" = "$WANT" ] && [ "$N1" -ge 9 ] && ok "the corpus is $TOTAL bytes in $N1 chunks (the three files, plus two newlines)" || bad "the corpus: $TOTAL bytes (want $WANT) in $N1 chunks"
replicated 2 && ok "every chunk has its second copy: $($T ctl status | grep '^DATA' | cut -c1-150)" || bad "the chunks were not replicated: $($T ctl status | grep '^DATA')"
$T data cat $D/readback1.txt && cmp -s $D/readback1.txt $D/expected1.txt && ok "data cat reads back exactly the files' bytes ($(wc -c < $D/readback1.txt)), every chunk checked against its hash" || bad "the corpus read back differs from the files"
$T data list | head -4 | sed 's/^/    /'

echo; echo "== 2) training on the swarm's corpus, with the files moved away from the trainer"
mv $D/corpus $D/corpus.away
DT 30 > $D/dtrain1.log 2>&1; echo "  $(head -1 $D/dtrain1.log | cut -c1-200)"
G=$(pulled s1); R=$(reference 30 $D/corpus.away)
[ "$G" = "$R" ] && ok "30 steps on the swarm's corpus: weights IDENTICAL to single-process training on the files ($G)" || bad "weights differ ($G vs $R): $(tail -3 $D/dtrain1.log | tr '\n' ' ' | cut -c1-200)"
grep -q "fetched by the first hop" $D/dtrain1.log && ok "the first hop fetched the windows (the trainer had no corpus)" || bad "the run did not say that the first hop fetched the data"
DT 60 --data $D/corpus.away > $D/dtrain2.log 2>&1; G=$(pulled s2); R=$(reference 60 $D/corpus.away)
[ "$G" = "$R" ] && ok "then 30 more steps with the files given again (--data): IDENTICAL to ONE single-process run of 60 steps ($G): both ways of reading the corpus draw the same windows" || bad "weights differ after switching to --data ($G vs $R): $(tail -2 $D/dtrain2.log | tr '\n' ' ' | cut -c1-200)"

echo; echo "== 3) a node that holds chunks is killed during a run"
VICTIM=2; MAX=0; for i in 2 3 4; do c=$(ls $D/n$i/data/*.dat 2>/dev/null | wc -l); [ $c -gt $MAX ] && { MAX=$c; VICTIM=$i; }; done
LOGE=1 DT 90 > $D/dtrain3.log 2>&1 & TP=$!
until [ "$(steps_logged $D/dtrain3.log)" -ge 8 ] 2>/dev/null || ! kill -0 $TP 2>/dev/null; do sleep 0.02; done
kill -9 ${NP[$VICTIM]} 2>/dev/null; wait ${NP[$VICTIM]} 2>/dev/null; AT=$(grep -E '^step' $D/dtrain3.log | tail -1 | awk '{print $2}'); echo "  killed node $VICTIM (it held $MAX chunks) at step $AT of 90"
[ "${AT:-90}" -lt 88 ] && ok "the run was still going when the node died" || bad "the run was already over when the node was killed (step $AT)"
wait $TP; RC=$?; G=$(pulled s3); R=$(reference 90 $D/corpus.away)
[ $RC = 0 ] && [ "$G" = "$R" ] && ok "the run finished and its weights are IDENTICAL to single-process training ($G)" || bad "rc $RC, weights $G vs $R: $(tail -3 $D/dtrain3.log | tr '\n' ' ' | cut -c1-240)"
grep -E "attempt .* failed" $D/dtrain3.log | head -2 | cut -c1-150 | sed 's/^/  /'
sleep 6   # (the leader calls a node dead after 4 s)
replicated 2 && ok "the remaining three nodes made the lost copies again: $($T ctl status | grep '^DATA' | cut -c1-120)" || bad "the chunks were not re-replicated: $($T ctl status | grep '^DATA')"
mv $D/corpus.away $D/corpus
node $VICTIM; for i in $(seq 1 90); do [ "$($T ctl health 2>/dev/null)" = green ] && break; sleep 1; done   # the node comes back with its old chunks: those that are now surplus are dropped
[ "$($T ctl health)" = green ] && ok "the killed node is back and the swarm is green again (its model shards were repaired, its surplus chunks dropped)" || bad "not green after the node came back: $($T ctl status | head -3 | cut -c1-150 | tr '\n' '|')"

echo; echo "== 4) a file is added to the corpus"
printf 'An addition to the swarm corpus: the training text can grow while the swarm lives. %.0s' $(seq 1 300) > $D/extra.txt
OUT=$($T data add $D/extra.txt --chunk 20K 2>&1); RC=$?; [ $RC = 0 ] && ok "$(echo "$OUT" | tail -1 | cut -c1-170)" || bad "data add of a second file: rc $RC $OUT"
{ cat $D/expected1.txt; printf '\n'; cat $D/extra.txt; } > $D/expected4.txt
$T data cat $D/readback4.txt && cmp -s $D/readback4.txt $D/expected4.txt && ok "read back: the old corpus, a newline, the new file ($(wc -c < $D/readback4.txt) bytes)" || bad "the grown corpus differs from what was added"
replicated 2 || bad "the new chunks were not replicated"
DT 100 > $D/dtrain4.log 2>&1; RC=$?; L=$(grep -E '^step +100 ' $D/dtrain4.log | awk '{print $4}')
[ $RC = 0 ] && python3 -I -c "import sys; sys.exit(0 if 0 < float('${L:-9}') < 5.4 else 1)" && ok "training went on on the grown corpus (step 100, loss $L)" || bad "training on the grown corpus: rc $RC loss '$L' $(tail -2 $D/dtrain4.log | tr '\n' ' ' | cut -c1-200)"

echo; echo "== 5) the rules for chunks"
WADDR=$(STATUS | jget '[n for n in d["nodes"] if n["state"] == "alive"][0]["address"]'); WH=${WADDR%:*}; WP=${WADDR#*:}; head -c 3000 $D/all.txt > $D/blob.bin; HASH=$(sha512sum $D/blob.bin | cut -c1-32)
R=$(rawput $WH $WP d000990 $HASH $D/blob.bin nolease); echo "$R" | grep -q "forbidden" && ok "TDPUT without the owner's lease: '$(echo $R | cut -c1-80)'" || bad "a chunk was accepted without a lease: '$R'"
R=$(rawput $WH $WP d000990 ffffffffffffffffffffffffffffffff $D/blob.bin lease); echo "$R" | grep -q "hash mismatch" && ok "with the lease but a wrong hash: '$(echo $R | cut -c1-80)'" || bad "a chunk with a wrong hash was accepted: '$R'"
R=$(rawput $WH $WP d000990 $HASH $D/blob.bin lease); [ "$R" = "OK 3000" ] && ok "with the lease and the right hash it is stored: '$R'" || bad "a valid TDPUT failed: '$R'"
for i in $(seq 1 15); do O=$(STATUS | jget "d['data']['orphans']"); [ "$O" -ge 1 ] 2>/dev/null && break; sleep 1; done
[ "$O" -ge 1 ] 2>/dev/null && ok "but nobody listed it (an add that never finished): the leader counts it as unlisted" || bad "the unlisted chunk is not counted ($O)"
for i in $(seq 1 40); do O=$(STATUS | jget "d['data']['orphans']"); [ "$O" = 0 ] && break; sleep 1; done
[ "$O" = 0 ] && [ -z "$(ls $D/n*/data/d000990.dat 2>/dev/null)" ] && ok "and after the grace period the nodes dropped it" || bad "the unlisted chunk is still there ($O): $(ls $D/n*/data/d000990.dat 2>/dev/null | tr '\n' ' ')"
$T data clear > /dev/null; OUT=$($T data list); echo "$OUT" | grep -q "no corpus" && ok "data clear: $OUT" || bad "data clear: $OUT"
OUT=$(DT 10 2>&1); echo "$OUT" | grep -q "no corpus to train on" && ok "and dtrain without --data says so: '$(echo "$OUT" | head -1 | cut -c1-90)'" || bad "dtrain on an empty swarm corpus: '$OUT'"
for i in $(seq 1 40); do n=$(ls $D/n*/data/*.dat 2>/dev/null | wc -l); [ "$n" = 0 ] && break; sleep 1; done
[ "$n" = 0 ] && ok "the nodes dropped every chunk of the cleared corpus" || bad "$n chunk files are left after the clear"
[ $fail = 0 ] && echo "PASS: the corpus lives in the swarm and training reads it from there" || { echo "FAIL"; exit 1; }
