#!/bin/bash
# Portable numerics (docs/DESIGN.md, "Releases and portable numerics"): a node of any Linux machine computes the same bits as every other node. The same source is built for
# different instruction sets and with different compilers - AVX-512, the scalar code on the same machine, AVX2 + FMA, SSE4.2 with NO fused multiply-add (software fma),
# plain x86-64, and GCC as well as clang - and every build trains the same model from the same seed on the same text. The weights must be IDENTICAL, bit for bit, and so must
# the text it samples. Three shapes: a head size that is a multiple of 16 (the vector attention kernels), one that is not (the portable kernels), and a wider model.
# Needs clang++ and, if it is installed, GCC 14 (/opt/rh/gcc-toolset-14).   REUSE=1 keeps the binaries of the last run.
HERE=$(cd "$(dirname "$0")/.." && pwd); D=${D:-/tmp/swarm_portable}
CLANG=${CLANG:-clang++}; GCC=${GCC:-/opt/rh/gcc-toolset-14/root/usr/bin/g++}; [ -x "$GCC" ] || GCC=$(command -v g++)
command -v "$CLANG" > /dev/null || { echo "needs clang++ (CLANG=...)"; exit 1; }
FLAGS="-std=c++20 -O3 -fno-fast-math -ffp-contract=off -fno-math-errno -fno-trapping-math -I$HERE/src -pthread -DSYNCZERO_VERSION=\"portable-test\""
fail=0; ok() { echo "  $1"; }; bad() { echo "  FAIL: $1"; fail=1; }
[ "$REUSE" = 1 ] || rm -rf "$D"; mkdir -p "$D/bin"; cd "$D"
declare -A CMD=(
  [avx512]="$CLANG $FLAGS -march=native"
  [scalar]="$CLANG $FLAGS -march=native -DSWARM_FORCE_SCALAR"
  [avx2]="$CLANG $FLAGS -march=x86-64-v3"
  [sse42_nofma]="$CLANG $FLAGS -march=x86-64-v2"
  [x86_64]="$CLANG $FLAGS -march=x86-64"
  [gcc_avx512]="$GCC $FLAGS -march=native"
  [gcc_x86_64]="$GCC $FLAGS -march=x86-64"
)
ORDER="avx512 scalar avx2 sse42_nofma x86_64"
GCCMAJOR=$("$GCC" -dumpversion 2>/dev/null | cut -d. -f1); [ "${GCCMAJOR:-0}" -ge 11 ] 2>/dev/null && ORDER="$ORDER gcc_avx512 gcc_x86_64" || echo "(no GCC 11 or later found: the GCC builds are left out)"
echo "== building one binary per instruction set / compiler"
for v in $ORDER; do [ -x bin/$v ] || { ${CMD[$v]} $HERE/tools/main.cpp -o bin/$v > build_$v.log 2>&1 || echo "build of $v failed" > build_$v.failed; } & done; wait
for v in $ORDER; do if [ -f build_$v.failed ]; then bad "$v did not build: $(grep -m3 'error' build_$v.log | tr '\n' ' ')"; else ok "$v: ${CMD[$v]%% *} $(echo "${CMD[$v]}" | grep -o -- '-march=[a-z0-9-]*\|-DSWARM_FORCE_SCALAR' | tr '\n' ' ')"; fi; done
[ $fail = 0 ] || { echo "FAIL"; exit 1; }
cat "$HERE"/src/*.hpp > all.txt; head -c 120000 all.txt > corpus.txt
# shape name | init options | steps
SHAPES=("hd16|--d 64 --heads 4 --layers 3 --ctx 32 --ff 256|60" "hd12|--d 48 --heads 4 --layers 2 --ctx 24 --ff 100|50" "hd64|--d 128 --heads 2 --layers 2 --ctx 64 --ff 384|25" "llama16|--d 64 --heads 4 --layers 3 --ctx 32 --ff 192 --arch llama|60" "llama12|--d 48 --heads 4 --layers 2 --ctx 24 --ff 100 --arch llama|50" "gqa16|--d 64 --heads 4 --layers 3 --ctx 32 --ff 192 --arch llama --kv-heads 2|60" "gqa64|--d 128 --heads 2 --layers 2 --ctx 64 --ff 256 --arch llama --kv-heads 1|25" "moe16|--d 64 --heads 4 --layers 3 --ctx 32 --ff 128 --experts 4 --topk 2|40" "moegrp|--d 64 --heads 4 --layers 2 --ctx 32 --arch llama --kv-heads 2 --experts 4 --topk 2 --expert-group 2|30")
declare -A FP SAMPLE LOSS
run_variant() {   # run_variant VARIANT: every shape, one directory each
  local v=$1 s name opts steps
  for s in "${SHAPES[@]}"; do IFS='|' read -r name opts steps <<< "$s"
    rm -rf "m_${v}_$name"; bin/$v init "m_${v}_$name" --nodes 1 $opts --seed 7 > /dev/null 2>&1
    bin/$v train "m_${v}_$name" --data corpus.txt --steps $steps --batch 8 --lr 3e-3 --seed 11 --log-every 1000000 > "train_${v}_$name.log" 2>&1
    bin/$v sum "m_${v}_$name" | cut -d' ' -f1 > "fp_${v}_$name"
    bin/$v sample "m_${v}_$name" --prompt "static " --n 150 --temp 0.9 --seed 5 2>/dev/null | md5sum | cut -c1-16 > "sample_${v}_$name"
    bin/$v sample "m_${v}_$name" --prompt "static " --n 150 --temp 0.9 --seed 5 --int8 2>/dev/null | md5sum | cut -c1-16 > "sample8_${v}_$name"   # served in int8 (src/quant.hpp)
  done
}
echo; echo "== every build trains the same model"
for v in $ORDER; do run_variant $v & done; wait
for s in "${SHAPES[@]}"; do IFS='|' read -r name opts steps <<< "$s"
  ref=$(cat fp_avx512_$name); refs=$(cat sample_avx512_$name); same=1; samples=1; line=""
  for v in $ORDER; do f=$(cat fp_${v}_$name 2>/dev/null); t=$(cat sample_${v}_$name 2>/dev/null); line="$line $v:${f:0:8}"; [ -n "$f" ] && [ "$f" = "$ref" ] || same=0; [ -n "$t" ] && [ "$t" = "$refs" ] || samples=0; done
  [ $same = 1 ] && ok "$name ($opts, $steps steps): the weights of all ${#CMD[@]} builds are identical: $ref" || bad "$name: weights differ:$line"
  r8=$(cat sample8_avx512_$name); s8=1; for v in $ORDER; do [ "$(cat sample8_${v}_$name 2>/dev/null)" = "$r8" ] || s8=0; done
  [ $s8 = 1 ] && ok "$name: and so is the text sampled from its int8 copy" || bad "$name: the int8 text differs between builds"
  [ $samples = 1 ] && ok "$name: and the sampled text is identical ($(bin/avx512 sample m_avx512_$name --prompt 'static ' --n 150 --temp 0.9 --seed 5 2>/dev/null | head -c 60 | tr '\n' ' ')...)" || bad "$name: the sampled text differs between builds"
done
echo; echo "== the thread count does not matter either"
bin/avx512 init m_t1 --nodes 1 --d 64 --heads 4 --layers 3 --ctx 32 --ff 256 --seed 7 > /dev/null 2>&1; bin/avx512 train m_t1 --data corpus.txt --steps 60 --batch 8 --lr 3e-3 --seed 11 --log-every 1000000 --threads 1 > /dev/null 2>&1
[ "$(bin/avx512 sum m_t1 | cut -d' ' -f1)" = "$(cat fp_avx512_hd16)" ] && ok "one thread == the default number of threads" || bad "the weights depend on the number of threads"
[ $fail = 0 ] && echo "PASS: every Linux machine computes the same model" || { echo "FAIL"; exit 1; }
