#!/bin/bash
# What the Windows job does (run in MSYS2 CLANG64). Stage 0: does clang for Windows compute the reference arithmetic?
set -x
clang++ --version; uname -a
FLAGS="-std=c++20 -O2 -fno-fast-math -ffp-contract=off -I src"
LIBS="-lbcrypt -lws2_32 -lpsapi"
DRIVE=$(pwd -W | cut -c1-1 | tr A-Z a-z); mkdir -p /$DRIVE/tmp   # (the tests write to /tmp: for a native Windows program that is the root of the current drive)
for t in test_fmath test_basic test_model test_kernels test_growth test_crypto test_secure test_backup test_data test_budget test_bpe test_netsec; do
  echo "=== $t"; clang++ $FLAGS tests/$t.cpp -o out/$t.exe $LIBS > out/$t.cc 2>&1; grep -E 'error|fatal' out/$t.cc 2>/dev/null | sed 's#^.*/##' | cut -c1-170 | head -6 | sed "s/^/$t: /" >> out/test_errors.txt
  if [ -f out/$t.exe ]; then ./out/$t.exe > out/$t.out 2>&1; echo "$t rc=$?"; tail -3 out/$t.out; else echo "$t: did not compile"; fi
done

echo "=== the whole program: tools/main.cpp"
clang++ $FLAGS tools/main.cpp -o out/swarmllm.exe $LIBS -static > out/main.log 2>&1; echo "main.cpp exit $?"
grep -E "error|fatal" out/main.log | sed 's#^.*src/##' | cut -c1-175 | head -30 > out/main_errors.txt; cat out/main_errors.txt
echo "errors: $(grep -c -E 'error|fatal' out/main.log)"
