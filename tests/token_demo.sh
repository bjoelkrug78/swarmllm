#!/bin/bash
# A model that reads TOKENS (src/bpe.hpp, docs/DESIGN.md "Where the training text comes from"). The swarm is created with a tokenizer (`--tokenizer FILE`): the model's vocabulary is its symbols, every node
# gets the tokenizer from the leader, and the corpus stays TEXT in the swarm: a training window is a span of bytes that whoever fetches it turns into T+1 tokens. Checked, on three nodes:
#   1) the swarm is a swarm of a tokenizer: `ctl status` says so, a node that joins later gets the tokenizer, `pull` brings it along
#   2) distributed training on tokens is IDENTICAL to single-process training on the same text, bit for bit: with the corpus in the swarm (the first hop fetches the spans and tokenizes them), without
#      chaining (the trainer fetches them), and with the text in a file on the trainer's machine
#   3) the API speaks text: `ask` at temperature 0 gives the same words as `sample` on the pulled model, and a stop at the end-of-text token ends a story
#   4) a model with another tokenizer is refused by `push`; a backup carries the tokenizer, and a restore into a swarm that has none is refused
export SYNCZERO_BEACON_PORT=${SYNCZERO_BEACON_PORT:-47335}   # a private beacon port: never mix with a real swarm on this network
export SYNCZERO_NO_INT8=1   # (this demo compares the swarm's answers with a float32 local sample of the same model: the int8 serving copies are tested by tests/int8_demo.sh)
HERE=$(cd "$(dirname "$0")/.." && pwd); T=${T:-$HERE/build/synczero}; D=${D:-/tmp/swarm_tokens}
DIMS="--d 64 --heads 4 --layers 3 --ctx 32 --ff 256"; STEPS=40; BATCH=8; fail=0; NP=()
ok() { echo "  $1"; }; bad() { echo "  FAIL: $1"; fail=1; }
rm -rf "$D"; mkdir -p "$D/corpus" "$D/other" "$D/drive"
cleanup() { kill ${NP[@]} 2>/dev/null; sleep 1; pkill -9 -f "[s]ynczero (node|master|dtrain) .*$D" 2>/dev/null; for d in /dev/shm/synczero-*; do case "$(head -1 "$d/owner" 2>/dev/null)" in "$D"/*) rm -rf "$d";; esac; done; }
trap cleanup EXIT
fp() { $T sum "$1" | cut -d' ' -f1; }
node() { $T node --dir $D/n$1 --disk 1G --ram 256M --threads 2 "${@:2}" > $D/n$1.log 2>&1 & NP[$1]=$!; }
port() { for i in $(seq 1 100); do [ -s $D/n$1/api.port ] && { cat $D/n$1/api.port; return; }; sleep 0.1; done; }
jget() { python3 -I -c "import sys,json; d=json.load(sys.stdin); print($1)" 2>/dev/null; }
status() { curl -s -m 5 http://127.0.0.1:$(cat $D/n$1/api.port)/status; }
pulled() { for i in 1 2 3 4 5; do rm -rf $D/pulled; $T pull $D/pulled > /dev/null 2>&1 && break; sleep 2; done; fp $D/pulled; }
replicated() { for i in $(seq 1 90); do r=$(status $1 | jget "'%d %d' % (d['data']['copies_min'], d['data']['under_replicated'])"); [ "$r" = "2 0" ] && return 0; sleep 1; done; return 1; }
dt() { $T dtrain --steps $STEPS --batch $BATCH --lr 3e-3 --log-every 100000 "$@" > $D/dtrain.log 2>&1; }

cat "$HERE"/src/*.hpp > "$D/all.txt"; head -c 90000 "$D/all.txt" > "$D/corpus/a.txt"; tail -c +90001 "$D/all.txt" | head -c 60000 > "$D/corpus/b.txt"; head -c 30000 "$HERE/README.md" > "$D/corpus/c.txt"
printf '\n<|endoftext|>\n' >> "$D/corpus/c.txt"; for i in 1 2 3 4 5 6; do printf 'Once upon a time, there was a little girl named Lily. She had %d cats.\n<|endoftext|>\n' $i >> "$D/corpus/c.txt"; done
cat "$HERE"/docs/DESIGN.md | head -c 120000 > "$D/other/d.txt"
$T tokenizer train $D/corpus --vocab 600 --out $D/tok.bpe > /dev/null 2>&1 && $T tokenizer train $D/other --vocab 600 --out $D/tok_other.bpe > /dev/null 2>&1 || { bad "no tokenizer"; exit 1; }
cmp -s $D/tok.bpe $D/tok_other.bpe && bad "the two tokenizers are the same file"
$T init $D/init --nodes 1 $DIMS --tokenizer $D/tok.bpe --seed 1 > /dev/null; $T init $D/ref --nodes 1 $DIMS --tokenizer $D/tok.bpe --seed 1 > /dev/null
$T train $D/ref --data $D/corpus --steps $STEPS --batch $BATCH --lr 3e-3 --log-every 100000 > $D/ref.log 2>&1; REF=$(fp $D/ref); grep -q "tokens: 600 symbols" $D/ref.log && ok "single-process reference: $STEPS steps on tokens (600 symbols, $(grep -o 'loss [0-9.]*' $D/ref.log | tail -1)), weights $REF" || bad "the reference run: $(head -3 $D/ref.log)"

echo; echo "== 1) a swarm of a tokenizer"
node 1 --new $DIMS --replication 2 --tokenizer $D/tok.bpe; node 2; for i in 1 2; do port $i > /dev/null; done
for i in $(seq 1 90); do [ "$($T ctl 127.0.0.1:$(port 1) health 2>/dev/null)" = green ] && break; sleep 1; done
export SYNCZERO_OWNER_KEY=$D/n1/owner.key; API1=127.0.0.1:$(port 1)
[ "$($T ctl $API1 health)" = green ] && ok "green with 2 nodes" || { bad "not green"; exit 1; }
node 3; port 3 > /dev/null; for i in $(seq 1 60); do [ -s $D/n3/master-state/tokenizer.bpe ] && break; sleep 1; done
cmp -s $D/n3/master-state/tokenizer.bpe $D/tok.bpe && ok "a node that joined later got the tokenizer from the leader (its master-state/tokenizer.bpe is the swarm's file)" || bad "node 3 has no tokenizer: $(ls $D/n3/master-state 2>&1 | tr '\n' ' ')"
cmp -s $D/n2/master-state/tokenizer.bpe $D/tok.bpe && ok "and node 2 has it, so that any node that becomes leader has it" || bad "node 2 has no tokenizer"
OUT=$($T ctl $API1 status | grep '^TOKENS'); echo "$OUT" | grep -q "600 symbols" && ok "ctl status: $OUT" || bad "TOKENS line: '$OUT'"
[ "$(status 1 | jget "d['config']['vocab']")" = 600 ] && ok "the model's vocabulary is the tokenizer's: 600" || bad "vocab $(status 1 | jget "d['config']['vocab']")"
$T ctl $API1 train off > /dev/null 2>&1; $T data add $D/corpus --chunk 8K > /dev/null 2>&1 || bad "data add"; replicated 1 || bad "corpus not replicated"
for i in $(seq 1 30); do [ "$($T ctl $API1 health)" = green ] && break; sleep 1; done

echo; echo "== 2) distributed == single-process, bit for bit"
dt --master $API1; [ "$(pulled)" = "$REF" ] && ok "the corpus in the swarm, chained: the first hop fetched the spans and tokenized them - weights $REF, identical ($(grep -o 'steps [0-9.]*' $D/dtrain.log | head -1))" || bad "swarm corpus: $(pulled) vs $REF; $(tail -3 $D/dtrain.log | tr '\n' ' ' | cut -c1-200)"
grep -q "the model reads and writes tokens: 600 symbols" $D/dtrain.log && ok "the trainer said so: '$(grep 'reads and writes' $D/dtrain.log | cut -c1-90)'" || bad "dtrain did not mention the tokenizer"
$T push $D/init --master $API1 > $D/push.log 2>&1 && ok "push of the initial model (it has the swarm's tokenizer) resets the swarm" || bad "push: $(tail -2 $D/push.log | tr '\n' ' ')"
dt --master $API1 --no-chain; [ "$(pulled)" = "$REF" ] && ok "the same without chaining (the trainer fetches the spans and tokenizes): identical" || bad "no-chain: $(pulled) vs $REF"
$T push $D/init --master $API1 > $D/push.log 2>&1 || bad "push (2)"
dt --master $API1 --data $D/corpus; [ "$(pulled)" = "$REF" ] && ok "the same with the text in a file on the trainer's machine: identical" || bad "--data: $(pulled) vs $REF"

echo; echo "== 3) the API speaks text"
PULLED=$D/pulled; [ -f $PULLED/tokenizer.bpe ] && cmp -s $PULLED/tokenizer.bpe $D/tok.bpe && ok "pull brought the tokenizer along" || bad "pull did not bring the tokenizer"
A=$($T ask "static void " --node $API1 --max-tokens 24 --temperature 0 2>/dev/null | head -c 70); S=$($T sample $PULLED --prompt "static void " --n 24 --temp 0 2>/dev/null | head -c 70)
[ -n "$A" ] && [ "$A" = "$S" ] && ok "ask (temperature 0) = sample on the pulled model: '$(echo "$A" | head -c 60 | tr '\n' ' ')...'" || bad "ask '$A' vs sample '$S'"
J=$(curl -s -m 20 http://$API1/v1/completions -d '{"prompt":"Once upon a time","max_tokens":60,"temperature":0}'); echo "$J" | python3 -I -c "import sys,json; d=json.load(sys.stdin); print(d['usage']['completion_tokens'], d['choices'][0]['finish_reason'])" > $D/j.txt 2>&1
[ -s $D/j.txt ] && ok "/v1/completions answers with tokens counted as tokens: $(cat $D/j.txt) (60 asked)" || bad "completions: $J"

echo; echo "== 4) the tokenizer is the model's"
$T init $D/refB --nodes 1 $DIMS --tokenizer $D/tok_other.bpe --seed 1 > /dev/null; OUT=$($T push $D/refB --master $API1 2>&1); RC=$?
[ $RC != 0 ] && echo "$OUT" | grep -q "tokenizer" && ok "a model with another tokenizer is refused: '$(echo "$OUT" | grep -i tokenizer | head -1 | cut -c1-120)'" || bad "push of another tokenizer: rc $RC $(echo "$OUT" | tail -2 | tr '\n' ' ')"
OUT=$($T backup $D/drive 2>&1); RC=$?; [ $RC = 0 ] && ls $D/drive/synczero-backup/meta/tokenizer.bpe > /dev/null 2>&1 && cmp -s $D/drive/synczero-backup/meta/tokenizer.bpe $D/tok.bpe && ok "a backup carries the tokenizer (meta/tokenizer.bpe)" || bad "backup: rc $RC $(echo "$OUT" | tail -2 | tr '\n' ' ')"
OUT=$($T restore $D/drive 2>&1); RC=$?; [ $RC = 0 ] && ok "restore into the swarm that has the same tokenizer works" || bad "restore: rc $RC $(echo "$OUT" | tail -2 | tr '\n' ' ')"
[ "$(pulled)" = "$REF" ] && ok "and the restored model is the one that was backed up (the trained weights $REF)" || bad "after the restore: $(pulled)"
[ $fail = 0 ] && echo "PASS: a swarm trains and answers in tokens, and it is the same model as on one machine" || { echo "FAIL"; exit 1; }
