#!/bin/bash
# Make a release package: scripts/package-release.sh VERSION PLATFORM    e.g.  scripts/package-release.sh v0.1.0 linux-x86_64
# Builds the portable binary (src/numerics.hpp: every release of a version computes the same arithmetic), runs the unit tests, and writes dist/swarmllm-VERSION-PLATFORM.tar.gz (+ .sha256):
#   swarmllm  START-HERE.txt  README.md  LICENSE  docs/DESIGN.md  models/demo/
# The .github/workflows/release.yml workflow does this on GitHub for a tag; run it yourself to try it. CXX picks the compiler (a release is built with clang 20: the same class as the author's builds).
set -e
VERSION=${1:?usage: scripts/package-release.sh VERSION PLATFORM}; PLATFORM=${2:?usage: scripts/package-release.sh VERSION PLATFORM}
HERE=$(cd "$(dirname "$0")/.." && pwd); B=$HERE/build-release; NAME=swarmllm-$VERSION-$PLATFORM; OUT=$HERE/dist/$NAME
rm -rf "$OUT" "$B"; mkdir -p "$OUT"
cmake -S "$HERE" -B "$B" -DCMAKE_BUILD_TYPE=Release -DSWARM_PORTABLE=ON -DSWARMLLM_VERSION_STRING="$VERSION" ${CXX:+-DCMAKE_CXX_COMPILER=$CXX} > /dev/null
cmake --build "$B" -j"$(nproc 2>/dev/null || sysctl -n hw.ncpu)" > "$B/build.log" 2>&1 || { tail -30 "$B/build.log"; exit 1; }
for t in test_basic test_model test_kernels test_growth test_crypto test_budget test_data test_backup; do "$B/$t" > "$B/$t.log" 2>&1 || { echo "unit test $t failed:"; tail -5 "$B/$t.log"; exit 1; }; done
cp "$B/swarmllm" "$OUT/swarmllm"; strip "$OUT/swarmllm" 2>/dev/null || true
cp "$HERE/README.md" "$HERE/LICENSE" "$OUT/"; mkdir -p "$OUT/docs" "$OUT/models"; cp "$HERE/docs/DESIGN.md" "$OUT/docs/"; cp -r "$HERE/models/demo" "$OUT/models/demo"
cat > "$OUT/START-HERE.txt" <<TXT
swarmllm $VERSION ($PLATFORM)

This is an early research prototype of a language model that lives on many volunteers' computers. It is a command-line program (there is no installer and no window yet).

 1. Open a terminal in this folder.
 2. See what this build is:        ./swarmllm version
 3. Start the first node of a swarm on this machine and try it (a tiny model, 2 GB of disk, 1 GB of RAM, 2 threads):
        ./swarmllm node --new --d 128 --heads 4 --layers 4 --ctx 128 --disk 2G --ram 1G --threads 2 --dir ./swarm1
    then, in another terminal:      ./swarmllm ask "The swarm " --dir ./swarm1
 4. To join a swarm that is already running on your network, start a node without --new:
        ./swarmllm node --disk 8G --ram 1G --threads 2
 5. README.md explains everything (the "Getting started" chapter is the one to read), docs/DESIGN.md is the design.

What you give is always explicit: --disk, --ram and --threads are the most this program will ever use of your machine.
Nodes of one swarm must run the SAME build (./swarmllm version prints which): a swarm is bit-exact only among builds that do the same arithmetic.
Nodes on other networks cannot find each other yet (no NAT traversal): see README.md, "Running on several machines".
TXT
mkdir -p "$HERE/dist"; (cd "$HERE/dist" && tar czf "$NAME.tar.gz" "$NAME" && (sha256sum "$NAME.tar.gz" 2>/dev/null || shasum -a 256 "$NAME.tar.gz") > "$NAME.tar.gz.sha256")
echo "built $HERE/dist/$NAME.tar.gz ($(du -h "$HERE/dist/$NAME.tar.gz" | cut -f1)); $("$OUT/swarmllm" version)"
