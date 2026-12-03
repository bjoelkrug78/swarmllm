#!/bin/bash
# What the Windows job does (run in MSYS2 CLANG64). Stage 0: does clang for Windows compute the reference arithmetic?
set -x
clang++ --version; uname -a
FLAGS="-std=c++20 -O2 -fno-fast-math -ffp-contract=off -I src"
for t in test_fmath test_basic test_model test_kernels test_growth test_crypto test_secure test_backup test_data test_budget test_bpe; do
  echo "=== $t"; clang++ $FLAGS tests/$t.cpp -o out/$t.exe 2>&1 | grep -E 'error|fatal' | head -6; [ -f out/$t.exe ] && ./out/$t.exe 2>&1 | tail -3
done
