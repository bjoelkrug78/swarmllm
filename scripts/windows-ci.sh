#!/bin/bash
# What the Windows job does (run in MSYS2 CLANG64). Stage 0: does clang for Windows compute the reference arithmetic?
set -x
clang++ --version; uname -a
FLAGS="-std=c++20 -O2 -fno-fast-math -ffp-contract=off -I src"
LIBS="-lbcrypt -lws2_32 -lpsapi"
DRIVE=$(pwd -W | cut -c1-1 | tr A-Z a-z); mkdir -p /$DRIVE/tmp   # (the tests write to /tmp: for a native Windows program that is the root of the current drive)
for t in test_fmath test_basic test_model test_kernels test_growth test_crypto test_secure test_backup test_data test_budget test_bpe test_netsec test_httpwait test_erasure test_avail test_route test_relay test_formats; do
  echo "=== $t"; clang++ $FLAGS tests/$t.cpp -o out/$t.exe $LIBS > out/$t.cc 2>&1; grep -E 'error|fatal' out/$t.cc 2>/dev/null | sed 's#^.*/##' | cut -c1-170 | head -6 | sed "s/^/$t: /" >> out/test_errors.txt
  if [ -f out/$t.exe ]; then ./out/$t.exe > out/$t.out 2>&1; rc=$?; echo "$t rc=$rc"; tail -3 out/$t.out; [ $rc = 0 ] || tail -6 out/$t.out | cut -c1-160 | sed "s/^/$t: /" >> out/test_errors.txt; else echo "$t: did not compile"; fi
done

echo "=== the whole program: tools/main.cpp"
clang++ $FLAGS tools/main.cpp -o out/synczero.exe $LIBS -static > out/main.log 2>&1; echo "main.cpp exit $?"
grep -E "error|fatal" out/main.log | sed 's#^.*src/##' | cut -c1-175 | head -30 > out/main_errors.txt; cat out/main_errors.txt
echo "errors: $(grep -c -E 'error|fatal' out/main.log)"

if [ -f out/synczero.exe ]; then
EXE=./out/synczero.exe
echo ">> version: $($EXE version 2>&1 | tr '\n' ' ' | cut -c1-170)"
seq 1 3000 > out/check.txt
$EXE init out/m --nodes 1 --d 64 --heads 4 --layers 2 --ctx 32 --ff 256 --seed 3 > out/init.log 2>&1; echo ">> init rc=$?"
$EXE train out/m --data out/check.txt --steps 25 --batch 4 --lr 3e-3 --log-every 100000 > out/train.log 2>&1; echo ">> train rc=$? $(tail -3 out/train.log | head -1)"
echo ">> weights: $($EXE sum out/m 2>&1 | cut -c1-40)    (Linux: 788b776f9048268f)"
export SYNCZERO_BEACON_PORT=47777
$EXE node --dir out/n1 --disk 1G --ram 256M --threads 2 --new --d 64 --heads 4 --layers 2 --ctx 32 --ff 256 --replication 1 > out/n1.log 2>&1 &
for i in $(seq 1 30); do sleep 2; [ -s out/n1/api.port ] && break; done; API=127.0.0.1:$(cat out/n1/api.port 2>/dev/null)
for i in $(seq 1 30); do sleep 2; [ "$($EXE ctl $API health 2>/dev/null)" = green ] && break; done
echo ">> node: health '$($EXE ctl $API health 2>&1 | head -1)' after about $((i*2)) s, api $API"
$EXE ctl $API status 2>&1 | head -5 | cut -c1-150 | sed 's/^/>> /'
echo ">> ask: $($EXE ask "The swarm " --max-tokens 8 --node $API 2>&1 | head -c 90 | tr '\n' ' ')"
echo ">> node log:"; tail -14 out/n1.log | cut -c1-170 | sed 's/^/>>   /'
taskkill //F //IM synczero.exe > /dev/null 2>&1
fi

echo "=== two nodes: data, training, kill, wake"
EXE=./out/synczero.exe; export SYNCZERO_BEACON_PORT=47778; rm -rf out/t1 out/t2
node() { $EXE node --dir out/t$1 --disk 1G --ram 256M --threads 2 "${@:2}" > out/t$1.log 2>&1 & }
node 1 --new --d 64 --heads 4 --layers 3 --ctx 32 --ff 256 --replication 2; sleep 6; node 2
for i in $(seq 1 45); do sleep 2; [ -s out/t1/api.port ] && [ -s out/t2/api.port ] && break; done
API=127.0.0.1:$(cat out/t1/api.port); export SYNCZERO_OWNER_KEY=out/t1/owner.key
for i in $(seq 1 45); do sleep 2; [ "$($EXE ctl $API health 2>/dev/null)" = green ] && break; done
echo ">> two nodes: health $($EXE ctl $API health 2>&1 | head -1) after about $((i*2)) s"
okg=0; okd=0; for i in $(seq 1 60); do [ "$($EXE ctl $API health 2>/dev/null)" = green ] && okg=$((okg+1)); [ "$($EXE ctl 127.0.0.1:7080 health 2>/dev/null)" = green ] && okd=$((okd+1)); done
echo ">> 60 health calls each: through the node's gateway $okg answered, straight to the leader $okd answered"
okp=0; code=""; for i in $(seq 1 30); do code=$(curl -s -m 10 -o /dev/null -w '%{http_code}' -X POST http://127.0.0.1:7080/admin/train -d '{"on":false}'); [ "$code" != "000" ] && okp=$((okp+1)); done
echo ">> 30 unsigned POSTs to the leader: $okp got an HTTP answer (the last: $code)"
for i in $(seq 1 10); do $EXE ctl $API train off < /dev/null > out/bg$i.log 2>&1 & done; sleep 5
echo ">> 10 signed requests from background processes with their output in files: $(cat out/bg*.log | grep -c 'no longer trains\|already') answered, $(cat out/bg*.log | grep -ci 'eof\|failed\|error') failed"
okq=0; for i in $(seq 1 15); do out=$($EXE ctl $API train off 2>&1 | head -1); case "$out" in *eof*|"") ;; *) okq=$((okq+1));; esac; done
echo ">> 15 signed requests (ctl train off) through the gateway: $okq answered (the last: $(echo "$out" | cut -c1-90))"
mkdir -p out/corpus; head -c 150000 README.md > out/corpus/a.txt; head -c 80000 docs/DESIGN.md > out/corpus/b.txt
$EXE data add out/corpus --chunk 8K > out/dataadd.log 2>&1; echo ">> data add rc=$? $(tail -1 out/dataadd.log | cut -c1-110)"
$EXE ctl $API train on --batch 8 --lr 3e-3 --snapshot-every 20 > out/trainon.log 2>&1; echo ">> train on rc=$?"
n=0; for i in $(seq 1 40); do sleep 2; st=$($EXE ctl $API status 2>/dev/null | grep '^TRAINING'); case "$st" in *"running: step"*) n=$(echo "$st" | sed 's/.*step \([0-9]*\).*/\1/'); [ "$n" -ge 60 ] && break;; esac; done
echo ">> training: $st"; S1=$n
{ echo "--- status:"; $EXE ctl $API status 2>&1 | grep -E '^(cluster|pipeline|LIFE|TRAINING|DATA)' | cut -c1-200
  echo "--- slow file operations:"; grep -h "slow" out/t1.log out/t2.log | head -14 | cut -c1-200
  echo "--- trainer.log (first lines):"; head -16 out/t1/trainer.log 2>/dev/null | cut -c1-210
  echo "--- t1.log (last lines):"; tail -8 out/t1.log | cut -c1-200; echo "--- t2.log (last lines):"; tail -8 out/t2.log | cut -c1-200; } > out/diag.txt 2>&1
taskkill //F //IM synczero.exe > /dev/null 2>&1; sleep 4
node 1; sleep 6; node 2
for i in $(seq 1 45); do sleep 2; [ "$($EXE ctl $API health 2>/dev/null)" = green ] && break; done
life=""; for i in $(seq 1 60); do sleep 2; life=$($EXE ctl $API status 2>/dev/null | grep '^LIFE'); case "$life" in *"running at step"*) break;; esac; done
echo ">> after a kill and a restart, in about $((i*2)) s: health $($EXE ctl $API health 2>&1 | head -1); $(echo "$life" | cut -c1-150)   (before the kill: step $S1)"
echo ">> trainer log (node 1): $(tail -3 out/t1/trainer.log 2>/dev/null | tr '\n' '|' | cut -c1-230)"
echo ">> messages with error/cannot/failed in the logs: $(cat out/t1.log out/t2.log | grep -ciE 'error|cannot|failed|exception')"
cat out/t1.log out/t2.log | grep -iE "error|cannot|failed|exception" | head -5 | cut -c1-170 | sed 's/^/>>   /'
taskkill //F //IM synczero.exe > /dev/null 2>&1

echo "=== self-update: scripts/windows-update-test.sh"
bash scripts/windows-update-test.sh > out/update.log 2>&1; echo ">> update test rc=$?"; grep '^>>' out/update.log

echo "=== the package: scripts/package-windows.sh"
bash scripts/package-windows.sh v0.0.0-ci > out/package.log 2>&1; echo ">> package rc=$?"
tail -9 out/package.log | cut -c1-175 | sed 's/^/>> /'
