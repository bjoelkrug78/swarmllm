#!/bin/bash
# The Windows release package: scripts/package-windows.sh VERSION      (in MSYS2 CLANG64; the "windows" job of .github/workflows/release.yml runs it)
# Builds the program three times (any x86-64; AVX2 + FMA; AVX-512 - the same flags as the Linux release, statically linked: no DLLs), checks that every build this machine can run trains the SAME weights - and
# the weights Linux trains (the reference below) - and puts the three builds into ONE file, synczero.exe (tools/launcher_win.c), which runs the one that suits the CPU.
# Result: dist/synczero-VERSION-windows-x86_64.zip (synczero.exe, START-HERE.txt, README.md, LICENSE, docs, the demo model) and its .sha256.
set -e
VERSION=${1:?usage: scripts/package-windows.sh VERSION}; HERE=$(cd "$(dirname "$0")/.." && pwd); NAME=synczero-$VERSION-windows-x86_64; B=$HERE/build-win; OUT=$HERE/dist/$NAME
REFERENCE=788b776f9048268f   # the weights that `init --d 64 --heads 4 --layers 2 --ctx 32 --ff 256 --seed 3` + `train --data (seq 1 3000) --steps 25 --batch 4 --lr 3e-3` makes on the reference (Linux) build
rm -rf "$B" "$OUT"; mkdir -p "$B" "$OUT"
FLAGS="-std=c++20 -O3 -fno-fast-math -ffp-contract=off -fno-math-errno -fno-trapping-math -DSYNCZERO_VERSION=\"$VERSION\" -I $HERE/src"; LIBS="-lbcrypt -lws2_32 -lpsapi -static"
build() { clang++ $FLAGS $2 "$HERE/tools/main.cpp" -o "$B/synczero-$1.exe" $LIBS > "$B/build-$1.log" 2>&1 || { echo "build $1 failed:"; grep -E "error" "$B/build-$1.log" | head -10; return 1; }; }
build baseline "" & build avx2 "-march=x86-64-v3" & build avx512 "-march=x86-64-v4" & wait
for v in baseline avx2 avx512; do [ -f "$B/synczero-$v.exe" ] || { echo "no $v build"; exit 1; }; done
seq 1 3000 > "$B/check.txt"; RAN=""; SKIPPED=""
for v in baseline avx2 avx512; do
  P="$B/synczero-$v.exe"; VER=$("$P" version 2>&1) || { SKIPPED="$SKIPPED $v"; continue; }
  echo "$VER" | grep -q "^arithmetic: portable-[0-9]* (" || { echo "build $v does not compute the reference arithmetic:"; echo "$VER"; exit 1; }
  rm -rf "$B/m_$v"; "$P" init "$B/m_$v" --nodes 1 --d 64 --heads 4 --layers 2 --ctx 32 --ff 256 --seed 3 > /dev/null 2>&1
  "$P" train "$B/m_$v" --data "$B/check.txt" --steps 25 --batch 4 --lr 3e-3 --log-every 100000 > /dev/null 2>&1
  FP=$("$P" sum "$B/m_$v" | cut -d' ' -f1); [ "$FP" = "$REFERENCE" ] || { echo "build $v trained other weights ($FP) than Linux ($REFERENCE): the arithmetic differs"; exit 1; }
  RAN="$RAN $v"
done
echo "builds checked on this machine:$RAN (all train the weights Linux trains: $REFERENCE)${SKIPPED:+; this CPU cannot run:$SKIPPED}"
case "$RAN" in *baseline*) ;; *) echo "the baseline build could not be run here"; exit 1;; esac
clang -O2 -Wall -Wextra "-DBLOB_DIR=\"$B\"" "$HERE/tools/launcher_win.c" -o "$OUT/synczero.exe" -static
cp "$HERE/README.md" "$HERE/LICENSE" "$OUT/"; mkdir -p "$OUT/docs" "$OUT/models"; cp "$HERE/docs/DESIGN.md" "$OUT/docs/"; cp -r "$HERE/models/demo" "$OUT/models/demo"
cat > "$OUT/START-HERE.txt" <<TXT
synczero $VERSION (Windows, x86-64)

This is an early research prototype of a language model that lives on many volunteers' computers. It is a command-line program: open a terminal (Windows Terminal, PowerShell or cmd) in this folder.

 1. Run it with nothing after it:        .\\synczero.exe
    It explains what a node is, asks how much disk, memory and CPU THREADS this computer may give (it never uses more than you say), finds the swarm on your network - or offers to create
    one - saves your answers and starts. Next time .\\synczero.exe alone starts the same node again without asking (".\\synczero.exe setup" asks again). Stop it with Ctrl+C.
 2. Talk to the model through the node:  .\\synczero.exe ask "The swarm "      (or: .\\synczero.exe chat)
 3. .\\synczero.exe version says which build is running and which version of the arithmetic it computes. synczero.exe is ONE file: it holds three builds (AVX-512, AVX2, any x86-64), unpacks
    the one that suits this CPU into %LOCALAPPDATA%\\synczero\\bin the first time and runs it. They all compute exactly the same bits - also the same as the Linux builds: computers with different
    processors and systems take part in one swarm as equals.
 4. Windows may ask whether to allow the program through the firewall the first time a node listens on the network: it listens on this computer only unless you say --host 0.0.0.0.
 5. README.md explains everything (the "Getting started" chapter is the one to read), docs\\DESIGN.md is the design, models\\demo is a small trained model to try.

Updates: when the owner of the swarm puts a newer release into it, this node installs it by itself (synczero.exe is renamed to synczero.exe.old and replaced, the node starts again with the same
arguments; --no-autoupdate switches that off). Not on Windows yet: the RAM-resident training state (training keeps its working state in ordinary files), and the program is unsigned:
Windows SmartScreen may warn about an unknown publisher.
TXT
(cd "$HERE/dist" && zip -qr "$NAME.zip" "$NAME" && sha256sum "$NAME.zip" > "$NAME.zip.sha256")
echo "built $HERE/dist/$NAME.zip ($(du -h "$HERE/dist/$NAME.zip" | cut -f1)); synczero.exe is $(du -h "$OUT/synczero.exe" | cut -f1)"
# the one file works: the launcher unpacks and runs a build, with the arguments, and the weights are the same through it
"$OUT/synczero.exe" version | head -2 | tr '\n' ' '; echo
rm -rf "$B/m_l"; "$OUT/synczero.exe" init "$B/m_l" --nodes 1 --d 64 --heads 4 --layers 2 --ctx 32 --ff 256 --seed 3 > /dev/null 2>&1; "$OUT/synczero.exe" train "$B/m_l" --data "$B/check.txt" --steps 25 --batch 4 --lr 3e-3 --log-every 100000 > /dev/null 2>&1
FP=$("$OUT/synczero.exe" sum "$B/m_l" | cut -d' ' -f1); [ "$FP" = "$REFERENCE" ] && echo "through synczero.exe: the same weights ($FP)" || { echo "through synczero.exe: weights $FP, expected $REFERENCE"; exit 1; }
