#!/bin/bash
# The self-update on Windows (src/update.hpp, docs/DESIGN.md "Updates", "Windows"), as far as one node shows it. Run in MSYS2 CLANG64 from the repository root (scripts/windows-ci.sh calls it).
# A release folder 0.0.1 (the launcher swarmllm.exe with the program inside, START-HERE.txt) runs a node; the owner puts release 0.0.2 (the same program with another version in it) into the swarm;
# the node has to install it by itself: swarmllm.exe is renamed to swarmllm.exe.old and replaced, the launcher starts the NEW swarmllm.exe with the same arguments, the node comes back green.
# Lines that start with ">>" are what the CI annotation shows.
U=out/u; rm -rf $U; mkdir -p $U/blob; export SWARMLLM_BEACON_PORT=47779
FLAGS="-std=c++20 -O2 -fno-fast-math -ffp-contract=off -I src"; LIBS="-lbcrypt -lws2_32 -lpsapi -static"
mkdir -p $U/blob2; clang++ $FLAGS '-DSWARMLLM_VERSION="0.0.2"' tools/main.cpp -o $U/blob2/swarmllm-baseline.exe $LIBS > $U/build2.log 2>&1 &   # (a second build: patching the bytes of the first with sed broke the executable - exit code 0xC000007B)
clang++ $FLAGS '-DSWARMLLM_VERSION="0.0.1"' tools/main.cpp -o $U/blob/swarmllm-baseline.exe $LIBS > $U/build.log 2>&1 || { echo ">> update test: the program does not build"; grep error $U/build.log | head -5 | sed 's/^/>> /'; exit 1; }
cp $U/blob/swarmllm-baseline.exe $U/blob/swarmllm-avx2.exe; cp $U/blob/swarmllm-baseline.exe $U/blob/swarmllm-avx512.exe
mkrel() {   # VERSION BLOBDIR
  local d=$U/rel/swarmllm-$1-windows-x86_64; mkdir -p $d; echo "a release folder" > $d/START-HERE.txt; echo "readme $1" > $d/README.md
  clang -O2 "-DBLOB_DIR=\"$PWD/$2\"" tools/launcher_win.c -o $d/swarmllm.exe -static || return 1; }
wait; [ -f $U/blob2/swarmllm-baseline.exe ] || { echo ">> update test: the 0.0.2 program does not build"; exit 1; }; cp $U/blob2/swarmllm-baseline.exe $U/blob2/swarmllm-avx2.exe; cp $U/blob2/swarmllm-baseline.exe $U/blob2/swarmllm-avx512.exe
mkrel 0.0.1 $U/blob && mkrel 0.0.2 $U/blob2 || { echo ">> update test: the launcher does not build"; exit 1; }
OLD=$U/rel/swarmllm-0.0.1-windows-x86_64; (cd $U/rel && zip -qr ../swarmllm-0.0.2-windows-x86_64.zip swarmllm-0.0.2-windows-x86_64)
echo ">> release folders: $($OLD/swarmllm.exe version | head -1) in $OLD; the package for 0.0.2 is $(du -k $U/swarmllm-0.0.2-windows-x86_64.zip | cut -f1) KB"
$OLD/swarmllm.exe node --dir $U/n1 --disk 1G --ram 256M --threads 2 --new --d 64 --heads 4 --layers 2 --ctx 32 --ff 256 --replication 1 > $U/n1.log 2>&1 &
for i in $(seq 1 40); do sleep 2; [ -s $U/n1/api.port ] && break; done; API=127.0.0.1:$(cat $U/n1/api.port 2>/dev/null)
for i in $(seq 1 40); do sleep 2; [ "$($OLD/swarmllm.exe ctl $API health 2>/dev/null)" = green ] && break; done
echo ">> before: health $($OLD/swarmllm.exe ctl $API health 2>&1 | head -1); $(grep -m1 'automatic updates' $U/n1.log | cut -c1-150)"
export SWARMLLM_OWNER_KEY=$U/n1/owner.key
OUT=$($OLD/swarmllm.exe release push $U/swarmllm-0.0.2-windows-x86_64.zip --master $API 2>&1); echo ">> push: $(echo "$OUT" | head -2 | tr '\n' ' ' | cut -c1-200)"
for i in $(seq 1 90); do sleep 2; [ "$($OLD/swarmllm.exe version 2>/dev/null | head -1)" = "swarmllm 0.0.2" ] && break; done
echo ">> after about $((i*2)) s the folder's program says: $($OLD/swarmllm.exe version 2>&1 | head -1); files: $(ls $OLD | tr '\n' ' ')"
for i in $(seq 1 40); do sleep 2; [ "$($OLD/swarmllm.exe ctl $API health 2>/dev/null)" = green ] && break; done
echo ">> after the restart: health $($OLD/swarmllm.exe ctl $API health 2>&1 | head -1) (waited about $((i*2)) s); $($OLD/swarmllm.exe ctl $API status 2>&1 | grep -m1 '^UPDATE' | cut -c1-140)"
echo ">> the node's log:"; grep -E "updat|release|restart|install" $U/n1.log | cut -c1-200 | tail -12 | sed 's/^/>>   /'; echo ">> folder: $(ls -la $OLD $OLD/.. 2>&1 | head -20 | tr '\n' '|')"
echo ">> the new program answers: $($OLD/swarmllm.exe ask "The swarm " --max-tokens 6 --node $API 2>&1 | head -c 60 | tr '\n' ' ')"
taskkill //F //IM swarmllm.exe > /dev/null 2>&1; sleep 2
