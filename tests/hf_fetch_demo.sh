#!/bin/bash
# scripts/hf_fetch.py against a FAKE Hugging Face hub (a small local HTTP server): the owner-side helper that brings a dataset's text to `swarmllm data add`. No network, no swarm.
# Checked: the license and files are listed; a whole file arrives byte for byte, behind a redirect to a "CDN" (as the real Hub does it); --max-bytes takes the first part and cuts after a
# complete document (a Range request); a connection that breaks half way is resumed; .jsonl.gz is converted to text; the access token goes to the Hub but is NOT sent to the CDN host;
# a gated dataset and an unknown one are explained; and the provenance file (.source.json) says dataset, revision, license and the sha256 of what was written.
HERE=$(cd "$(dirname "$0")/.." && pwd); D=${D:-/tmp/swarm_hffetch}; PY=${PY:-python3}; fail=0
ok() { echo "  $1"; }; bad() { echo "  FAIL: $1"; fail=1; }
rm -rf "$D"; mkdir -p "$D"; cd "$D"
cat > hub.py <<'PY'
import gzip, http.server, json, os, socketserver, sys, threading
S = "<|endoftext|>"
docs = ["Story number %d. " % i + "word " * (30 + i % 40) + "\nThe end of %d.\n" % i for i in range(400)]
TRAIN = ("\n" + S + "\n").join(docs) + "\n" + S + "\n"; TRAIN = TRAIN.encode()
JSONL = gzip.compress("".join(json.dumps({"id": i, "text": "doc %d about swarms " % i + "x" * 20}) + "\n" for i in range(50)).encode())
FILES = {"tiny-train.txt": TRAIN, "tiny-valid.txt": TRAIN[:2000], "notes.jsonl.gz": JSONL, "flaky.txt": TRAIN[:20000], "README.md": b"# readme\n"}
seen = {"auth_hub": [], "auth_cdn": [], "flaky_calls": 0}
class H(http.server.BaseHTTPRequestHandler):
    def log_message(self, *a): pass
    def send_json(self, o, code=200):
        b = json.dumps(o).encode(); self.send_response(code); self.send_header("Content-Type", "application/json"); self.send_header("Content-Length", str(len(b))); self.end_headers(); self.wfile.write(b)
    def do_GET(self):
        p = self.path.split("?")[0]; auth = self.headers.get("Authorization")
        if p == "/_stats": return self.send_json(seen)
        if p.startswith("/cdn/"):
            seen["auth_cdn"].append(auth); name = p[5:]; body = FILES[name]; rng = self.headers.get("Range")
            start, end = 0, len(body) - 1
            if rng:
                a, b = rng.replace("bytes=", "").split("-"); start = int(a); end = min(int(b), len(body) - 1) if b else len(body) - 1
                if start >= len(body): self.send_response(416); self.end_headers(); return
            if name == "flaky.txt" and not rng and seen["flaky_calls"] == 0:      # the first full download breaks half way
                seen["flaky_calls"] += 1; self.send_response(200); self.send_header("Content-Length", str(len(body))); self.end_headers(); self.wfile.write(body[:len(body) // 2]); self.wfile.flush(); self.close_connection = True; return
            chunk = body[start:end + 1]; self.send_response(206 if rng else 200)
            if rng: self.send_header("Content-Range", "bytes %d-%d/%d" % (start, end, len(body)))
            self.send_header("Content-Length", str(len(chunk))); self.end_headers(); self.wfile.write(chunk); return
        parts = p.strip("/").split("/")
        if p == "/api/datasets/test/tiny": seen["auth_hub"].append(auth); return self.send_json({"sha": "abc123def4567890abc123def4567890abc123de", "cardData": {"license": "cc-by-sa-4.0"}, "tags": ["license:cc-by-sa-4.0"], "gated": False})
        if p == "/api/datasets/test/nolicense": return self.send_json({"sha": "0" * 40, "cardData": {}, "tags": [], "gated": False})
        if p == "/api/datasets/test/gated": return self.send_json({"sha": "1" * 40, "cardData": {"license": "other"}, "tags": [], "gated": "manual"})
        if p == "/api/datasets/test/gated/tree/main": return self.send_json([{"type": "file", "path": "secret.txt", "size": 10}])
        if p.startswith("/api/datasets/test/") and "/tree/" in p:
            seen["auth_hub"].append(auth); return self.send_json([{"type": "file", "path": n, "size": len(b)} for n, b in FILES.items()] + [{"type": "directory", "path": "data"}])
        if p.startswith("/datasets/test/gated/resolve/"): self.send_response(401); self.end_headers(); return
        if p.startswith("/datasets/test/tiny/resolve/main/"):
            name = p.split("/resolve/main/")[1]
            if name not in FILES: self.send_response(404); self.end_headers(); return
            self.send_response(302); self.send_header("Location", "http://localhost:%d/cdn/%s" % (self.server.server_address[1], name)); self.end_headers(); return    # (another host name: the token must not follow)
        self.send_response(404); self.end_headers()
class T(socketserver.ThreadingMixIn, http.server.HTTPServer): daemon_threads = True
srv = T(("127.0.0.1", 0), H); open(sys.argv[1], "w").write(str(srv.server_address[1])); srv.serve_forever()
PY
$PY hub.py port.txt & HUB=$!; trap 'kill $HUB 2>/dev/null' EXIT
for i in $(seq 1 50); do [ -s port.txt ] && break; sleep 0.1; done; PORT=$(cat port.txt); EP=http://127.0.0.1:$PORT
fetch() { $PY "$HERE/scripts/hf_fetch.py" "$@" --endpoint $EP; }
jq_() { $PY -I -c "import sys,json; d=json.load(open(sys.argv[1])); print($2)" "$1"; }

echo "== listing"
OUT=$(fetch test/tiny --list 2>&1); echo "$OUT" | grep -q "license   cc-by-sa-4.0" && ok "the license is printed: '$(echo "$OUT" | grep license | head -1)'" || bad "no license line: $OUT"
echo "$OUT" | grep -q "share-alike" && ok "and a share-alike license is flagged" || bad "no share-alike note"
echo "$OUT" | grep -q "tiny-train.txt" && echo "$OUT" | grep -q "notes.jsonl.gz" && ok "the files are listed with sizes" || bad "file list: $OUT"
OUT=$(fetch test/nolicense --list 2>&1); echo "$OUT" | grep -q "NOT STATED" && ok "a dataset without a stated license says so" || bad "no-license note: $OUT"

echo; echo "== a whole file, behind a redirect"
fetch test/tiny --file tiny-train.txt --out whole --token SECRET123 > whole.log 2>&1; rc=$?
[ $rc = 0 ] && cmp -s whole/tiny-train.txt <($PY -c "
import sys; sys.argv=['x']; exec(open('hub.py').read().split('FILES =')[0]); sys.stdout.buffer.write(TRAIN)") && ok "tiny-train.txt arrived byte for byte ($(stat -c %s whole/tiny-train.txt) bytes)" || bad "whole file differs or failed (rc $rc): $(tail -3 whole.log)"
SHA=$(sha256sum whole/tiny-train.txt | cut -d' ' -f1)
[ "$(jq_ whole/.source.json "d['files'][0]['sha256']")" = "$SHA" ] && ok ".source.json holds the sha256 of what was written" || bad "sha256 in .source.json"
[ "$(jq_ whole/.source.json "d['license'] + ' ' + d['revision'][:8] + ' ' + d['dataset'] + ' ' + str(d['documents']) + ' ' + str(d['partial'])")" = "cc-by-sa-4.0 abc123de test/tiny 400 False" ] && ok "license, revision, dataset, 400 documents, not partial: $(jq_ whole/.source.json "d['license'] + ' ' + d['revision'][:8]")" || bad "record: $(cat whole/.source.json | head -c 300)"
STATS=$(curl -s $EP/_stats); echo "$STATS" | $PY -I -c "
import sys, json; d = json.load(sys.stdin)
assert 'Bearer SECRET123' in d['auth_hub'], d
assert all(a is None for a in d['auth_cdn']), d
print('  the token went to the hub (%d requests) and to the CDN host in none of %d requests' % (sum(1 for a in d['auth_hub'] if a), len(d['auth_cdn'])))" || bad "the token reached the CDN host: $STATS"

echo; echo "== the first part of a file (--max-bytes), cut after a complete document"
fetch test/tiny --file tiny-train.txt --max-bytes 50K --out part > part.log 2>&1
SZ=$(stat -c %s part/tiny-train.txt); [ "$SZ" -le 51200 ] && [ "$SZ" -gt 40000 ] && ok "$SZ bytes (limit 51200)" || bad "size $SZ: $(tail -2 part.log)"
[ "$(tail -n 1 part/tiny-train.txt)" = "<|endoftext|>" ] && ok "the text ends with a separator: no document is cut in half" || bad "ends with: $(tail -c 40 part/tiny-train.txt | cat -A)"
cmp -s part/tiny-train.txt <(head -c $SZ whole/tiny-train.txt) && ok "and it is exactly the first $SZ bytes of the file" || bad "not a prefix"
[ "$(jq_ part/.source.json "d['partial']")" = True ] && ok "the record says it is a part of the dataset" || bad "partial flag"

echo; echo "== a connection that breaks half way is resumed"
fetch test/tiny --file flaky.txt --out flaky > flaky.log 2>&1; [ "$(stat -c %s flaky/flaky.txt)" = 20000 ] && grep -q "resuming" flaky.log && ok "the file is complete (20000 bytes) after: '$(grep resuming flaky.log | head -1 | cut -c1-90)'" || bad "flaky: $(cat flaky.log | tail -3)"

echo; echo "== .jsonl.gz becomes text"
fetch test/tiny --file notes.jsonl.gz --out notes > notes.log 2>&1
[ "$(grep -c '<|endoftext|>' notes/notes.txt)" = 50 ] && head -1 notes/notes.txt | grep -q "doc 0 about swarms" && ok "50 documents, each followed by the separator: '$(head -1 notes/notes.txt)'" || bad "jsonl: $(tail -3 notes.log)"

echo; echo "== what can go wrong is explained"
OUT=$(fetch test/gated --out g 2>&1); echo "$OUT" | grep -q "gated" && ok "a gated dataset: '$(echo "$OUT" | grep hf_fetch | cut -c1-110)...'" || bad "gated: $OUT"
OUT=$(fetch test/nonexistent --list 2>&1); echo "$OUT" | grep -q "not found" && ok "an unknown dataset: '$(echo "$OUT" | grep hf_fetch | cut -c1-90)'" || bad "unknown: $OUT"
OUT=$(fetch test/tiny --file nope.txt --out n 2>&1); echo "$OUT" | grep -q "has no file" && ok "an unknown file: '$(echo "$OUT" | grep hf_fetch | cut -c1-70)'" || bad "unknown file: $OUT"
[ $fail = 0 ] && echo "PASS: the owner-side fetch helper brings a dataset's text and its provenance" || { echo "FAIL"; exit 1; }
