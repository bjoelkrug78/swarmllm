#!/bin/bash
# synczero probe (docs/DESIGN.md, "Toward a model that answers questions"): the progress of a model as a number, with nothing treated differently - a probe is a prompt that the model continues as plain text, scored by whether the
# continuation contains an expected word. The demo model (it has only read this project's files) is served on its own: it continues what it has read, so probes made from its corpus hit, and general-knowledge probes do not.
#   1) probes from the model's corpus (code and licence text) hit; probes of general knowledge do not (the model has never read about Paris)
#   2) the shared probe file of the project (data/probes/general.jsonl) runs and scores nothing for this model; the output is stable (greedy), and --log appends a line
export SYNCZERO_BEACON_PORT=${SYNCZERO_BEACON_PORT:-47572}
HERE=$(cd "$(dirname "$0")/.." && pwd); T=${T:-$HERE/build/synczero}; D=${D:-/tmp/synczero_probe}; fail=0; PORT=${PORT:-17990}
ok() { echo "  $1"; }; bad() { echo "  FAIL: $1"; fail=1; }
rm -rf "$D"; mkdir -p "$D"
cleanup() { kill $SP 2>/dev/null; }; trap cleanup EXIT
$T serve $HERE/models/demo --port $PORT > $D/serve.log 2>&1 & SP=$!
for i in $(seq 1 30); do curl -s -m 1 http://127.0.0.1:$PORT/health > /dev/null 2>&1 && break; sleep 0.5; done
# what the model really continues (greedy): three prompts from its corpus; the expected words of the probes that must hit are taken from that, those of the probes that must miss are words it never says
python3 -I - <<PY2
import json, urllib.request
def cont(prompt, n):
    req = urllib.request.Request("http://127.0.0.1:$PORT/v1/completions", json.dumps({"prompt": prompt, "max_tokens": n, "temperature": 0}).encode(), {"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(req, timeout=60))["choices"][0]["text"]
rows = []
for prompt, kind in [("#include <", "corpus"), ("MIT License\n\nCopyright (c) 2026", "corpus"), ("Permission is hereby granted, free of charge, to any person obtaining a copy", "corpus")]:
    out = cont(prompt, 12); word = [w for w in out.replace("\n", " ").split() if len(w) >= 3][0]; rows.append({"prompt": prompt, "expect": [word.upper(), word.lower()], "max_tokens": 12, "kind": kind})
rows.append({"prompt": "The capital of France is", "expect": ["Paris"], "max_tokens": 12, "kind": "general"})
rows.append({"prompt": "The opposite of hot is", "expect": ["cold"], "max_tokens": 12, "kind": "general"})
rows.append({"prompt": "Once upon a time", "max_tokens": 20, "kind": "story"})
open("$D/corpus.jsonl", "w").write("".join(json.dumps(r) + "\n" for r in rows))
PY2
OUT=$($T probe $D/corpus.jsonl --node 127.0.0.1:$PORT 2>&1); echo "$OUT" | sed 's/^/    /' | cut -c1-150
echo "$OUT" | grep -q "probes: 3 of 5 hit" && ok "the words the model says are found (3 of 3), the ones it does not say are not (0 of 2): $(echo "$OUT" | grep '^probes:' | cut -c1-110)" || bad "scores: $(echo "$OUT" | grep '^probes:')"
echo "$OUT" | grep -q "corpus 3/3" && echo "$OUT" | grep -q "general 0/2" && ok "per kind: $(echo "$OUT" | grep -o 'corpus [0-9/]*, general [0-9/]*')" || bad "per kind missing"
OUT2=$($T probe $D/corpus.jsonl --node 127.0.0.1:$PORT --quiet 2>&1); [ "$(echo "$OUT" | grep '^probes:')" = "$(echo "$OUT2" | grep '^probes:')" ] && ok "greedy: the same result again" || bad "not repeatable"
G=$($T probe $HERE/data/probes/general.jsonl --node 127.0.0.1:$PORT --quiet --log $D/progress.jsonl 2>&1 | grep '^probes:'); echo "$G" | grep -q "probes: [0-9]* of 41 hit" && ok "the project's probe file runs: $(echo "$G" | cut -c1-140)" || bad "general.jsonl: $G"
[ "$(wc -l < $D/progress.jsonl)" = 1 ] && grep -q '"scored":41' $D/progress.jsonl && ok "--log appended one line: $(cat $D/progress.jsonl | cut -c1-110)" || bad "log: $(cat $D/progress.jsonl 2>&1 | head -2)"
echo; [ $fail = 0 ] && echo "PASS: progress can be measured by plain prompts and expected words - the model is asked nothing special" || { echo "FAIL"; exit 1; }
