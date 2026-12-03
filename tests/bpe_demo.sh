#!/bin/bash
# The BPE tokenizer (src/bpe.hpp) against an independent naive implementation in Python (tests/bpe_ref.py): trained on the same text with the same vocabulary size, the two make the SAME
# tokenizer file, byte for byte, and encode other text to the same ids. Then the command line: train, stats, encode, decode, and a restart-free round trip of every byte value. No swarm.
HERE=$(cd "$(dirname "$0")/.." && pwd); T=${T:-$HERE/build/swarmllm}; D=${D:-/tmp/swarm_bpe}; PY=${PY:-python3}; fail=0
ok() { echo "  $1"; }; bad() { echo "  FAIL: $1"; fail=1; }
rm -rf "$D"; mkdir -p "$D/train" "$D/test"; cd "$D"
cat "$HERE"/src/*.hpp "$HERE"/README.md | head -c 150000 > train/a.txt
{ for i in 1 2 3 4 5 6 7 8; do printf 'Once upon a time, there was a little girl named Lily. She had 12 cats and %d dogs.\n<|endoftext|>\n' $i; done; } >> train/a.txt
tail -c 60000 "$HERE/docs/DESIGN.md" > test/b.txt; printf 'caf\xc3\xa9 \xff\xfe bytes\n<|endoftext|>\nend  \n\n  x' >> test/b.txt
echo "== the same tokenizer as the independent implementation"
for V in 300 1000; do
  $T tokenizer train train/a.txt --vocab $V --out cpp_$V.bpe > cpp_$V.log 2>&1; $PY "$HERE/tests/bpe_ref.py" train train/a.txt $V > ref_$V.bpe
  cmp -s cpp_$V.bpe ref_$V.bpe && ok "vocab $V: the two tokenizer files are identical ($(sed -n 2p cpp_$V.bpe) merges): $(tail -1 cpp_$V.log | cut -c1-140)" || bad "vocab $V: the tokenizer files differ (first difference: $(cmp cpp_$V.bpe ref_$V.bpe 2>&1 | head -1))"
done
$T tokenizer encode cpp_1000.bpe --file test/b.txt > cpp_ids.txt; $PY "$HERE/tests/bpe_ref.py" encode ref_1000.bpe test/b.txt > ref_ids.txt
cmp -s cpp_ids.txt ref_ids.txt && ok "encoding unseen text gives the same $(wc -w < cpp_ids.txt) ids" || bad "the ids differ"
echo; echo "== the command line"
OUT=$($T tokenizer stats cpp_1000.bpe test/b.txt); echo "$OUT" | grep -q "bytes per token" && ok "stats: $(echo "$OUT" | head -1 | cut -c1-120)" || bad "stats: $OUT"
IDS=$($T tokenizer encode cpp_1000.bpe "Once upon a time"); [ "$($T tokenizer decode cpp_1000.bpe $IDS)" = "Once upon a time" ] && ok "encode then decode: 'Once upon a time' -> $IDS" || bad "round trip of a sentence: $IDS"
$PY -c "import sys; sys.stdout.buffer.write(bytes(range(256)) * 3)" > allbytes.bin; $T tokenizer encode cpp_1000.bpe --file allbytes.bin > allbytes.ids; $T tokenizer decode cpp_1000.bpe $(cat allbytes.ids) > allbytes.back
[ "$(head -c 768 allbytes.back | cmp - allbytes.bin 2>&1 | wc -l)" = 0 ] && ok "every byte value survives encode and decode (768 bytes, $(wc -w < allbytes.ids) tokens)" || bad "the bytes changed on the way: $(cmp allbytes.back allbytes.bin 2>&1 | head -1)"
OUT=$($T tokenizer train /nonexistent_dir --vocab 300 --out x.bpe 2>&1); RC=$?; [ $RC != 0 ] && ok "a missing corpus is refused: '$(echo "$OUT" | head -1 | cut -c1-70)'" || bad "no error for a missing corpus"
OUT=$($T tokenizer encode train/a.txt "x" 2>&1); RC=$?; [ $RC != 0 ] && echo "$OUT" | grep -q "not a tokenizer file" && ok "a file that is not a tokenizer is refused" || bad "not-a-tokenizer: rc $RC $OUT"
[ $fail = 0 ] && echo "PASS: the tokenizer equals an independent implementation and loses nothing" || { echo "FAIL"; exit 1; }
