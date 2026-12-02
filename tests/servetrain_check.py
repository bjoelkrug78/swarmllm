#!/usr/bin/env python3
# Analysis for tests/servetrain_demo.sh: what the request streams saw while the swarm was being trained.
#   usage: servetrain_check.py DIR TAG "VERSIONS THAT MAY BE SERVED" [monotone]
# Every request line is: start time, end time, prompt number, HTTP status, JSON response (with "swarm": {"version", "moved"}).
# Prompt 3 is the LONG request: it runs across several snapshots and must finish on the version it started on.
import glob, json, os, sys

D, tag, pub = sys.argv[1], sys.argv[2], {int(x) for x in sys.argv[3].split()}
mono = len(sys.argv) > 4 and sys.argv[4] == "monotone"

def read(path):
    return open(path, newline="", encoding="utf-8")

refs = {}
for f in glob.glob(D + "/ref.*.txt"):
    _, e, p, _ = os.path.basename(f).split(".")
    refs[(int(e), int(p))] = read(f).read()

samples = []   # (time, version): what the master said it was serving
try:
    for line in read("%s/%s.modes.log" % (D, tag)):
        t, _, rest = line.strip().partition(" ")
        if rest.startswith('"serving"'):
            try: samples.append((float(t), json.loads("{" + rest + "}")["serving"]["version"]))
            except Exception: pass
except OSError:
    pass

def serving_at(t):
    v = None
    for ts, ver in samples:
        if ts <= t: v = ver
        else: break
    return v

n = good = moved = nonmono = long_n = long_pinned = 0
errs, mism, versions, long_moved = [], [], [], []
for f in sorted(glob.glob("%s/%s.stream*.log" % (D, tag))):
    last = -1
    for line in read(f):
        t0, t1, p, code, body = line.rstrip("\n").split("\t", 4); n += 1; p = int(p)
        if code != "200":
            errs.append((code, body[:100])); continue
        d = json.loads(body); v = d["swarm"]["version"]; mv = d["swarm"]["moved"]; txt = d["content"][0]["text"]; good += 1; versions.append(v)
        if p == 3:
            long_n += 1
            if mv: long_moved.append(v)
            now_v = serving_at(float(t1))
            if now_v is not None and now_v > v: long_pinned += 1
        if mv:
            moved += 1; continue
        if v not in pub: errs.append(("version", "served version %d is not a published one" % v))
        elif txt != refs[(v, p)]: mism.append((v, p, txt[:50], refs[(v, p)][:50]))
        if mono and v < last: nonmono += 1
        last = max(last, v)

seen = sorted(set(versions)); fail = 0
def ok(m): print("  " + m)
def bad(m):
    global fail
    fail = 1; print("  FAIL: " + m)

ok("%d requests, %d answered, versions served: %s%s" % (n, good, seen if len(seen) < 14 else seen[:14] + ["..."], ", %d moved to a newer version while running" % moved if moved else ""))
if errs: bad("%d requests failed, e.g. %s" % (len(errs), errs[:2]))
else: ok("no request failed")
if mism: bad("%d answers differ from the single-process model of that version, e.g. %s" % (len(mism), mism[:2]))
else: ok("every answer is exactly the answer of the version that served it (%d checked bit for bit)" % (good - moved))
if long_moved: bad("%d long requests were moved to another version while running (%s)" % (len(long_moved), long_moved[:4]))
elif long_n: ok("%d long requests (%d tokens each) finished on the version they started on%s" % (long_n, 400, "; %d of them finished after a NEWER version was already being served to new requests" % long_pinned if long_pinned else ""))
if mono:
    if len(seen) < 3: bad("fewer than 3 versions were served (%s): new snapshots were not picked up" % seen)
    else: ok("new snapshots were picked up while training ran (%d different versions served)" % len(seen))
    if nonmono: bad("%d times a stream got an OLDER version than before" % nonmono)
    else: ok("the served version never went back")
    if long_n and not long_pinned: print("  NOTE: no long request happened to straddle a new version this time (pinning is checked only when one does)")
sys.exit(fail)
