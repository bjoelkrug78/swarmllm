#!/bin/bash
# Where the corpus came from (docs/DESIGN.md, "Where the training text comes from"): `data add` records the provenance of the text it adds - the dataset, its revision, its license, which bytes
# of the corpus it became - in the swarm's replicated state, and `data sources` / `ctl status` show it. The provenance file of a directory (.source.json, written by scripts/hf_fetch.py) is NOT text:
# it is read, not trained on. Text of your own gets a name and a license on the command line. Checked on two nodes:
#   1) a directory with a .source.json: recorded, with the corpus bytes it became (offset and length); the corpus is exactly the files' text, without the provenance file
#   2) text with --source-name / --source-license; text without any source says so; a .source.json that is not JSON does not stop the add
#   3) the records survive a restart of the swarm, and a backup (with the corpus) brings them back on restore; `data clear` removes them with the corpus
export SYNCZERO_BEACON_PORT=${SYNCZERO_BEACON_PORT:-47331}   # a private beacon port: never mix with a real swarm on this network
HERE=$(cd "$(dirname "$0")/.." && pwd); T=${T:-$HERE/build/synczero}; D=${D:-/tmp/swarm_sources}
DIMS="--d 64 --heads 4 --layers 2 --ctx 32"; fail=0; NP=()
ok() { echo "  $1"; }; bad() { echo "  FAIL: $1"; fail=1; }
rm -rf "$D"; mkdir -p "$D/c1" "$D/c2" "$D/c3" "$D/c4" "$D/driveA"
cleanup() { kill ${NP[@]} 2>/dev/null; sleep 1; pkill -9 -f "[s]ynczero (node|master|dtrain) .*$D" 2>/dev/null; for d in /dev/shm/synczero-*; do case "$(head -1 "$d/owner" 2>/dev/null)" in "$D"/*) rm -rf "$d";; esac; done; }
trap cleanup EXIT
node() { $T node --dir $D/n$1 --disk 1G --ram 256M --threads 2 "${@:2}" > $D/n$1.log 2>&1 & NP[$1]=$!; }
port() { for i in $(seq 1 100); do [ -s $D/n$1/api.port ] && { cat $D/n$1/api.port; return; }; sleep 0.1; done; }
jget() { python3 -I -c "import sys,json; d=json.load(sys.stdin); print($1)" 2>/dev/null; }
status() { curl -s -m 5 http://127.0.0.1:$(cat $D/n$1/api.port)/status; }
wait_for() { local n=$1; shift; for i in $(seq 1 $n); do "$@" 2>/dev/null && return 0; sleep 1; done; return 1; }
replicated() { for i in $(seq 1 90); do r=$(status $1 | jget "'%d %d' % (d['data']['copies_min'], d['data']['under_replicated'])"); [ "$r" = "2 0" ] && return 0; sleep 1; done; return 1; }
stop_all() { kill ${NP[@]} 2>/dev/null; for i in $(seq 1 120); do pgrep -f "[s]ynczero (node|master|dtrain) .*$D" > /dev/null || return 0; sleep 0.5; done; return 1; }

cat "$HERE"/src/*.hpp > "$D/all.txt"; head -c 30000 "$D/all.txt" > "$D/c1/a.txt"; tail -c +30001 "$D/all.txt" | head -c 20000 > "$D/c1/b.txt"
cat > "$D/c1/.source.json" <<JSON
{"kind": "huggingface", "dataset": "example/Tiny", "revision": "abc123def4567890abc123def4567890abc123de", "license": "cc-by-4.0", "url": "https://huggingface.co/datasets/example/Tiny",
 "files": [{"name": "a.txt", "text_bytes": 30000, "sha256": "00"}, {"name": "b.txt", "text_bytes": 20000, "sha256": "11"}], "text_bytes": 50000, "documents": 12, "partial": true, "fetched": "2026-12-02T23:00:00Z", "tool": "test"}
JSON
tail -c +60001 "$D/all.txt" | head -c ${SYNCZERO_CTL_PORT:-7000} > "$D/c2/notes.txt"; tail -c +70001 "$D/all.txt" | head -c 5000 > "$D/c3/more.txt"; tail -c +80001 "$D/all.txt" | head -c 3000 > "$D/c4/x.txt"; echo "this is not json" > "$D/c4/.source.json"
A=$(stat -c %s $D/c1/a.txt); B=$(stat -c %s $D/c1/b.txt); N=$(stat -c %s $D/c2/notes.txt)

echo "== 1) a directory with a .source.json"
node 1 --new $DIMS --replication 2; node 2; port 1 > /dev/null; port 2 > /dev/null
for i in $(seq 1 90); do [ "$($T ctl 127.0.0.1:$(port 1) health 2>/dev/null)" = green ] && break; sleep 1; done
[ "$($T ctl 127.0.0.1:$(port 1) health)" = green ] && ok "green with 2 nodes" || { bad "not green"; exit 1; }
export SYNCZERO_OWNER_KEY=$D/n1/owner.key; API1=127.0.0.1:$(port 1)
$T ctl $API1 train off > /dev/null 2>&1
OUT=$($T data sources 2>&1); echo "$OUT" | grep -q "no source is recorded" && ok "before anything is added: '$(echo "$OUT" | cut -c1-70)...'" || bad "empty sources: $OUT"
OUT=$($T data add $D/c1 --chunk 8K 2>&1); echo "$OUT" | grep -q "recorded 1 source(s)" && ok "data add: $(echo "$OUT" | grep recorded)" || bad "data add: $OUT"
replicated 1 || bad "corpus not replicated"
OUT=$($T data sources); echo "$OUT" | grep -q "example/Tiny" && echo "$OUT" | grep -q "license cc-by-4.0" && echo "$OUT" | grep -q "revision abc123def4" && echo "$OUT" | grep -q "corpus bytes 0 .. $((A + 1 + B))" && ok "data sources: $(echo "$OUT" | sed -n 2p | sed 's/^ *//' | cut -c1-150)" || bad "sources: $OUT (expected bytes 0 .. $((A + 1 + B)))"
echo "$OUT" | grep -q "a part of the dataset" && echo "$OUT" | grep -q "12 documents" && ok "and says it is a part of the dataset, 12 documents" || bad "partial / documents missing: $OUT"
$T data cat $D/cat1.txt > /dev/null 2>&1; { cat $D/c1/a.txt; echo; cat $D/c1/b.txt; } > $D/expect1.txt
cmp -s $D/cat1.txt $D/expect1.txt && ok "the corpus is exactly the text of the two files ($((A + 1 + B)) bytes): the .source.json was read, not added" || bad "corpus differs from the files ($(stat -c %s $D/cat1.txt) vs $(stat -c %s $D/expect1.txt) bytes)"

echo; echo "== 2) text of your own; text with no source; a .source.json that is not JSON"
OUT=$($T data add $D/c2 --chunk 8K --source-name "my notes" --source-license MIT --source-url https://example.org/notes 2>&1); echo "$OUT" | grep -q "recorded 1 source(s)" && ok "with --source-name and --source-license" || bad "data add (own text): $OUT"
OUT=$($T data sources); echo "$OUT" | grep -q "my notes" && echo "$OUT" | grep -q "license MIT" && echo "$OUT" | grep -q "corpus bytes $((A + 1 + B)) .. $((A + 1 + B + 1 + N))" && ok "recorded at the right place: $(echo "$OUT" | grep 'my notes' | sed 's/^ *//' | cut -c1-110)" || bad "second source: $OUT (expected $((A + 1 + B)) .. $((A + 1 + B + 1 + N)))"
OUT=$($T data add $D/c3 --chunk 8K 2>&1); echo "$OUT" | grep -q "note: no source recorded" && ok "text without a source says so: '$(echo "$OUT" | grep note | cut -c1-90)...'" || bad "no-source note: $OUT"
OUT=$($T data add $D/c4 --chunk 8K 2>&1); RC=$?; [ $RC = 0 ] && echo "$OUT" | grep -q "is not valid JSON" && ok "a .source.json that is not JSON is reported and the text is added all the same" || bad "bad json: rc $RC $OUT"
[ "$($T data sources | head -1 | grep -o '[0-9]* source' | grep -o '[0-9]*')" = 2 ] && ok "two sources are on record (the two with provenance)" || bad "number of sources: $($T data sources | head -1)"
replicated 1 || bad "corpus not replicated (2)"
OUT=$($T ctl $API1 status | grep '^SOURCES'); echo "$OUT" | grep -q "example/Tiny (cc-by-4.0" && echo "$OUT" | grep -q "my notes (MIT" && ok "ctl status: $(echo "$OUT" | cut -c1-140)" || bad "SOURCES line: '$OUT'"

echo; echo "== 3) a restart, a backup, a restore, and clear"
stop_all || bad "nodes did not stop"; node 1; node 2; port 1 > /dev/null; port 2 > /dev/null   # (both at once, on purpose: two nodes that stand for election at the same moment must not stay two leaders)
wait_for 90 bash -c "[ \"\$($T data sources 2>/dev/null | head -1 | grep -o '[0-9]* source' | grep -o '[0-9]*')\" = 2 ]" && ok "after the swarm was stopped and started again the two sources are still on record" || bad "sources after restart: $($T data sources 2>&1 | head -2)"
for i in $(seq 1 90); do [ "$($T ctl 127.0.0.1:$(port 1) health 2>/dev/null)" = green ] && break; sleep 1; done; replicated 1; $T ctl 127.0.0.1:$(port 1) train off > /dev/null 2>&1
one_master() { [ "$(status 1 | jget "d['master']['address']")" = "$(status 2 | jget "d['master']['address']")" ]; }
wait_for 60 one_master && ok "after the restart of both nodes at once ONE master leads: both nodes name $(status 1 | jget "d['master']['address']") (term $(status 1 | jget "d['master']['term']"))" || bad "two masters after a simultaneous restart: node 1 sees $(status 1 | jget "d['master']['address']"), node 2 sees $(status 2 | jget "d['master']['address']")"
OUT=$($T backup $D/driveA --corpus 2>&1); RC=$?; [ $RC = 0 ] && ok "backup with the corpus: $(echo "$OUT" | grep '^backup .* done' | cut -c1-110)" || bad "backup: rc $RC $(echo "$OUT" | tail -3 | tr '\n' ' ')"
ls $D/driveA/synczero-backup/meta/sources.json > /dev/null 2>&1 && ok "the provenance records are in the backup (meta/sources.json: $(stat -c %s $D/driveA/synczero-backup/meta/sources.json) bytes)" || bad "no meta/sources.json in the backup"
OUT=$($T backup --verify $D/driveA 2>&1); echo "$OUT" | grep -q "COMPLETE" && ok "the backup verifies, with the records in it" || bad "verify: $(echo "$OUT" | tail -2 | tr '\n' ' ')"
peek() { for n in 1 2; do echo "    node $n sees: master $(status $n | jget "d['master']['address'] + ' term ' + str(d['master']['term'])") | corpus $(status $n | jget "d['data']['bytes']") bytes, $(status $n | jget "len(d['data'].get('sources', []))") sources"; done; }
echo "    (before clear:)"; peek
CLR=$($T data clear 2>&1); echo "    (data clear: $CLR at $(date +%T))"
for k in $(seq 1 4); do echo "    $(date +%T) data sources says: $($T data sources 2>&1 | head -1 | cut -c1-60)"; peek; sleep 3; done
$T data sources 2>&1 | grep -q 'no source is recorded' && ok "data clear removes the records with the corpus" || bad "after clear: $($T data sources 2>&1 | head -2)"
OUT=$($T restore $D/driveA 2>&1); RC=$?; [ $RC = 0 ] && echo "$OUT" | grep -q "sources of the corpus restored: 2" && ok "restore: '$(echo "$OUT" | grep 'sources of the corpus' | cut -c1-80)'" || bad "restore: rc $RC $(echo "$OUT" | tail -3 | tr '\n' ' ')"
OUT=$($T data sources); echo "$OUT" | grep -q "corpus bytes 0 .. $((A + 1 + B))" && echo "$OUT" | grep -q "corpus bytes $((A + 1 + B)) .. $((A + 1 + B + 1 + N))" && ok "and they are where they were: the same offsets in the restored corpus" || bad "restored sources: $OUT"
[ $fail = 0 ] && echo "PASS: the swarm knows where its text came from" || { echo "FAIL"; exit 1; }
