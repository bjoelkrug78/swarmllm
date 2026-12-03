#!/bin/bash
# Fair use: only a NODE may use the model (there are no guests), up to a share of what the swarm can serve, in proportion to what the node contributes, and the shares add up to LESS
# than the swarm's compute (a part is reserved for training). Four nodes with 4, 2, 2 and 1 threads (their speed fixed, so only the thread counts differ):
#   1) the budgets: entitlements 4:2:2:1 of the whole serving capacity (nobody else has a pool), and the sum never above (1 - training reserve) x capacity; the owner changes the policy
#   2) who is asking: a request through a node's own API port is charged to that node; a node token too, from anywhere, but only while that node runs; forged / foreign / expired
#      tokens are refused (401); a dummy token such as Claude Code's `ANTHROPIC_AUTH_TOKEN=x` is simply ignored; a request from a machine that runs no node is refused (403) however it
#      is dressed up - a forged node header, a claim to be local, headers sent in a second packet to get past the node's API port
#   3) under load: a hog is throttled (429 + Retry-After) while a light node still gets everything within its share; a request beyond a node's bucket is only
#      served while the swarm has idle capacity (borrowing), and refused when it is busy
export SYNCZERO_BEACON_PORT=${SYNCZERO_BEACON_PORT:-47316}   # a private beacon port
export SYNCZERO_BENCH_GFLOPS=1                               # every node measures the same speed: shares follow the thread counts exactly
HERE=$(cd "$(dirname "$0")/.." && pwd); T=${T:-$HERE/build/synczero}; D=${D:-/tmp/swarm_fairuse}
DIMS="--d 64 --heads 4 --layers 3 --ctx 32"; fail=0; NP=()
ok() { echo "  $1"; }; bad() { echo "  FAIL: $1"; fail=1; }
rm -rf "$D"; mkdir -p "$D"
cleanup() { kill ${NP[@]} $FLOOD_PIDS 2>/dev/null; sleep 0.3; for p in $(pgrep -f "[s]ynczero master --dir $D.*--child"); do kill -9 $p 2>/dev/null; done; for d in /dev/shm/synczero-*; do case "$(head -1 "$d/owner" 2>/dev/null)" in "$D"/*) rm -rf "$d";; esac; done; }
trap cleanup EXIT; FLOOD_PIDS=""
LANIP=$(hostname -I 2>/dev/null | tr ' ' '\n' | grep -v '^127\.' | grep -E '^[0-9]+\.[0-9]+\.[0-9]+\.[0-9]+$' | head -1)
HOSTFLAG=""; [ -n "$LANIP" ] && HOSTFLAG="--host $LANIP --api-host 0.0.0.0"
node() { $T node --dir $D/n$1 --disk 1G --ram 256M --threads $2 $HOSTFLAG "${@:3}" > $D/n$1.log 2>&1 & NP[$1]=$!; }
port() { for i in $(seq 1 100); do [ -s $D/n$1/api.port ] && { cat $D/n$1/api.port; return; }; sleep 0.1; done; }
jget() { python3 -I -c "import sys,json; d=json.load(sys.stdin); print($1)" 2>/dev/null; }
status() { curl -s -m 5 http://127.0.0.1:$P1/status; }
nodeid() { cat $D/n$1/worker.id; }
brow() { status | jget "[x for x in d['budget']['nodes'] if x['node']=='$(nodeid $1)'][0]['$2']"; }
body() { echo "{\"max_tokens\":$1,\"temperature\":0,\"messages\":[{\"role\":\"user\",\"content\":\"hello swarm\"}]}"; }
post() {  # post URL MAXTOKENS [header...]: HTTP status (the response is in $D/resp, the headers in $D/hdr)
  local u=$1 n=$2 a=(); shift 2; for h in "$@"; do a+=(-H "$h"); done; curl -s -m 60 -D $D/hdr -o $D/resp -w '%{http_code}' "${a[@]}" http://$u/v1/messages -d "$(body $n)"; }
rpost() {  # like post, but as a client on ANOTHER machine, as far as one machine can pretend: the request comes FROM this machine's network address, so it is neither loopback nor to its own address
  local u=$1 n=$2 a=(); shift 2; for h in "$@"; do a+=(-H "$h"); done; curl -s -m 60 --interface $LANIP -D $D/hdr -o $D/resp -w '%{http_code}' "${a[@]}" http://$u/v1/messages -d "$(body $n)"; }

echo "== four nodes (4, 2, 2 and 1 threads), created by one command"
node 1 4 --new $DIMS --replication 2; P1=$(port 1); node 2 2; node 3 2; node 4 1
for i in 2 3 4; do port $i > /dev/null; done
for i in $(seq 1 90); do [ "$($T ctl 127.0.0.1:$P1 health 2>/dev/null)" = green ] && break; sleep 1; done
[ "$($T ctl 127.0.0.1:$P1 health)" = green ] && ok "green with 4 nodes" || { bad "not green"; exit 1; }
LEADER=$(status | jget 'd["master"]["address"]'); export SYNCZERO_OWNER_KEY=$D/n1/owner.key

echo; echo "== 1) the budgets: shares follow contribution and add up to less than the compute"
$T ctl $LEADER budget capacity 200 train-reserve 0.25 burst 20 ramp 1 > /dev/null 2>&1 && ok "the owner set the policy: capacity 200 tokens/s, 25% reserved for training, bucket = 20 s, ramp-up 1 s" || bad "ctl budget failed"
OUT=$($T ctl $LEADER budget guest-reserve 0.1 2>&1); echo "$OUT" | grep -q "unknown budget setting" && ok "there is no guest pool to set any more: '$OUT'" || bad "ctl budget guest-reserve: '$OUT'"
sleep 4
python3 -I - $D/status.json <<PY && ok "$(cat $D/budget.txt)" || bad "$(cat $D/budget.txt)"
import sys, json, urllib.request
d = json.load(urllib.request.urlopen("http://127.0.0.1:$P1/status"))["budget"]; open("$D/status.json", "w").write(json.dumps(d))
r = {x["label"]: x["rate"] for x in d["nodes"]}; rates = sorted(r.values(), reverse=True)
ok = True; msg = []
msg.append("capacity %.0f, serving %.0f (= 75%%), nodes %s, sum %.2f" % (d["capacity"], d["serve_capacity"], ["%.1f" % v for v in rates], d["sum_of_budgets"]))
ok &= "guest_pool" not in d and "public" not in d
ok &= abs(d["serve_capacity"] - 150) < 1e-6 and abs(d["sum_of_budgets"] - 150) < 1e-6 and d["sum_of_budgets"] <= (1 - d["train_reserve"]) * d["capacity"] + 1e-6
ok &= len(rates) == 4 and abs(rates[0] / rates[1] - 2) < 0.02 and abs(rates[1] / rates[2] - 1) < 0.02 and abs(rates[2] / rates[3] - 2) < 0.02
ok &= abs(d["capacity"] - 200) < 1e-6 and not d["capacity_estimated"]
open("$D/budget.txt", "w").write("; ".join(msg) + ("  -> entitlements 4:2:2:1, sum = 75%% of the capacity" if ok else "  <- WRONG"))
sys.exit(0 if ok else 1)
PY
$T ctl 127.0.0.1:$P1 status | grep -A6 "^BUDGET" | cut -c1-170 | sed 's/^/    /'
C=$(curl -s -o /dev/null -w '%{http_code}' -X POST http://$LEADER/admin/budget -d '{"capacity":5}'); [ "$C" = 401 ] && ok "changing the policy needs the owner's signature (HTTP $C without it)" || bad "budget change without credential: HTTP $C"

echo; echo "== 2) who is asking: the node's own gateway, node tokens, forgeries"
BEFORE=$(brow 2 spent); C=$(post 127.0.0.1:$(port 2) 20); AFTER=$(brow 2 spent)
[ "$C" = 200 ] && python3 -I -c "import sys; sys.exit(0 if $AFTER > $BEFORE else 1)" && ok "a request through node 2's own gateway is charged to node 2 (used $BEFORE -> $AFTER), the others untouched: $(brow 1 spent) / $(brow 3 spent) / $(brow 4 spent)" || bad "gateway attribution: HTTP $C, $BEFORE -> $AFTER"
grep -qi "^x-ratelimit-rate-tokens-per-second" $D/hdr && ok "the response says what the node's rate is and what is left: $(grep -i '^x-ratelimit' $D/hdr | tr -d '\r' | tr '\n' ' ')" || bad "no rate-limit headers"
TOK3=$($T token --dir $D/n3); B3=$(brow 3 spent); C=$(post $LEADER 20 "Authorization: Bearer $TOK3")
[ "$C" = 200 ] && python3 -I -c "import sys; sys.exit(0 if $(brow 3 spent) > $B3 else 1)" && ok "node 3's token (synczero token) sent straight to the leader is charged to node 3" || bad "token attribution: HTTP $C"
C=$(post $LEADER 20 "x-api-key: ${TOK3:0:60}ffff${TOK3:66}"); [ "$C" = 401 ] && ok "a forged token: HTTP $C - $(jget 'd["error"]["message"][:70]' < $D/resp)" || bad "forged token: HTTP $C"
mkdir -p $D/fake; cp $D/n3/worker.id $D/fake/; $T owner init --out $D/fake/node.key > /dev/null 2>&1; FAKE=$($T token --dir $D/fake); C=$(post $LEADER 20 "Authorization: Bearer $FAKE")
[ "$C" = 401 ] && ok "node 3's ID with somebody else's key: HTTP $C - $(jget 'd["error"]["message"][:70]' < $D/resp)" || bad "foreign key: HTTP $C"
EXPIRED=$($T token --dir $D/n3 --days -1); C=$(post $LEADER 20 "Authorization: Bearer $EXPIRED"); [ "$C" = 401 ] && ok "an expired token: HTTP $C" || bad "expired token: HTTP $C"
C=$(post 127.0.0.1:$(port 2) 20 "Authorization: Bearer x"); [ "$C" = 200 ] && ok "a dummy token (ANTHROPIC_AUTH_TOKEN=x, as Claude Code is set up against a local swarm) is ignored: node 2's API answers (HTTP $C)" || bad "dummy token: HTTP $C"
OWNERLEASE=$(python3 -I - $D/n1/owner.key <<PY
import sys, time; sys.path.insert(0, "$HERE/tests"); import ed25519_ref as e
seed = bytes.fromhex(open(sys.argv[1]).read().split()[0]); exp = int(time.time()) + 300
print("L1.%d.%s" % (exp, e.sign(seed, ("synczero-lease-v1\n%d" % exp).encode()).hex()))
PY
)
C=$(post $LEADER 20 "Authorization: Bearer $OWNERLEASE"); [ "$C" = 200 ] && ok "the owner's lease works as an API token too (the owner is not limited by a budget)" || bad "owner lease: HTTP $C"
C=$(post $LEADER 20 "X-Swarm-Client: 10.9.8.7"); [ "$C" = 403 ] && ok "a request that a node's API port forwards for a client on ANOTHER machine (as the leader sees it: X-Swarm-Client says where it came from) is refused: HTTP $C - $(jget 'd["error"]["message"][:80]' < $D/resp)" || bad "a request from another machine, sent to the leader: HTTP $C"
C=$(post $LEADER 20 "X-Swarm-Client: 10.9.8.7" "X-Swarm-Node: $(nodeid 2).$(date +%s).$(printf 'ab%.0s' $(seq 1 64))"); [ "$C" = 403 ] && ok "a forged 'X-Swarm-Node' header does not make anybody a node: still HTTP $C" || bad "forged node header: HTTP $C"
C=$(post $LEADER 20 "X-Swarm-Client: 10.9.8.7" "Authorization: Bearer x"); [ "$C" = 403 ] && ok "and a dummy token is no credential from a machine that is not part of the swarm: HTTP $C" || bad "dummy token from another machine: HTTP $C"
if [ -n "$LANIP" ]; then
  B1=$(brow 1 spent); B2=$(brow 2 spent); B3=$(brow 3 spent); B4=$(brow 4 spent)
  C=$(rpost 127.0.0.1:$(port 3) 20); [ "$C" = 403 ] && ok "a client on a machine with no node ($LANIP, not loopback) that reaches node 3's open API port: HTTP $C - $(jget 'd["error"]["message"][:100]' < $D/resp)" || bad "an outsider through node 3's API port: HTTP $C"
  C=$(rpost 127.0.0.1:$(port 3) 20 "X-Swarm-Client: 127.0.0.1" "X-Swarm-Node: $(nodeid 3).$(date +%s).$(printf 'cd%.0s' $(seq 1 64))"); [ "$C" = 403 ] && ok "claiming to be local, and to be node 3, makes no difference: the API port drops those headers (HTTP $C)" || bad "forged headers through the API port: HTTP $C"
  OUT=$(python3 -I - $LANIP 127.0.0.1 $(port 3) <<'PY'
import socket, sys, time
src, host, port = sys.argv[1], sys.argv[2], int(sys.argv[3])
body = b'{"max_tokens":8,"temperature":0,"messages":[{"role":"user","content":"hi"}]}'
s = socket.socket(); s.bind((src, 0)); s.settimeout(15); s.connect((host, port))
s.sendall(b"POST /v1/messages HTTP/1.1\r\n"); time.sleep(0.5)   # the request line alone, then the headers in a second packet: a gateway that filtered only what it had read by then would pass these on
s.sendall(b"Host: x\r\nX-Swarm-Client: 127.0.0.1\r\nX-Swarm-Node: forged\r\nContent-Type: application/json\r\nContent-Length: %d\r\n\r\n" % len(body) + body)
buf = b""
try:
    while True:
        c = s.recv(65536)
        if not c: break
        buf += c
except socket.timeout: pass
print(buf.split(b"\r\n")[0].decode())
PY
)
  [ "$OUT" = "HTTP/1.1 403 Forbidden" ] && ok "the same with the headers sent in a second packet, after the request line: '$OUT' (the API port reads the whole head before it filters anything)" || bad "headers in a second packet: '$OUT'"
  C=$(rpost 127.0.0.1:$(port 3) 20 "Authorization: Bearer $TOK3"); [ "$C" = 200 ] && ok "but node 3's token works from there: its operator on another machine (HTTP $C)" || bad "node token from another machine: HTTP $C"
  [ "$(brow 1 spent)" = "$B1" ] && [ "$(brow 2 spent)" = "$B2" ] && [ "$(brow 4 spent)" = "$B4" ] && python3 -I -c "import sys; sys.exit(0 if $(brow 3 spent) > $B3 else 1)" && ok "nothing the outsiders asked was charged to anybody; the one request with node 3's token was charged to node 3" || bad "budgets after the outsider requests: $B1 $B2 $B3 $B4 -> $(brow 1 spent) $(brow 2 spent) $(brow 3 spent) $(brow 4 spent)"
else echo "  (no non-loopback address on this machine: the checks as a client from another machine are skipped)"; fi

echo; echo "== 3) under load: the hog is throttled, the light node is not; borrowing only while idle"
sleep 3
C=$(post 127.0.0.1:$(port 2) 700); [ "$C" = 200 ] && ok "idle swarm: node 2 may use more than its bucket holds (700 tokens against 667): HTTP $C - the swarm has capacity to spare" || bad "borrowing while idle: HTTP $C $(cat $D/resp | cut -c1-120)"
TOK4=$($T token --dir $D/n4); : > $D/hog.codes; : > $D/light.codes
flood() { local end=$(( $(date +%s) + 12 )); while [ $(date +%s) -lt $end ]; do curl -s -m 30 -o /dev/null -D $D/hogh.$1 -w '%{http_code}\n' -H "Authorization: Bearer $TOK4" http://$LEADER/v1/messages -d "$(body 64)" >> $D/hog.codes; done; }
for i in 1 2 3 4 5 6 7 8; do flood $i & FLOOD_PIDS="$FLOOD_PIDS $!"; done
sleep 4
LOAD=$(status | jget "'%.0f' % (100 * d['budget']['load'] / d['budget']['serve_capacity'])"); echo "  the hog (node 4: entitled to 16.7 tokens/s) has been flooding for 4 s: the swarm is at $LOAD% of its serving capacity"
for i in 1 2 3 4 5; do post 127.0.0.1:$(port 3) 20 >> $D/light.codes; echo >> $D/light.codes; sleep 1; done   # node 3 has not borrowed: its share is intact
C=$(post 127.0.0.1:$(port 2) 700); BIG=$C; RA=$(grep -i '^retry-after' $D/hdr | tr -d '\r' | awk '{print $2}')
wait $FLOOD_PIDS 2>/dev/null; FLOOD_PIDS=""
H429=$(grep -c 429 $D/hog.codes); H200=$(grep -c 200 $D/hog.codes); L200=$(grep -c 200 $D/light.codes); LBAD=$(grep -v '^$' $D/light.codes | grep -vc 200)
[ "$H429" -gt 0 ] && ok "the hog was throttled: $H200 requests served, then $H429 refused with HTTP 429 (Retry-After: $(grep -i '^retry-after' $D/hogh.1 | tr -d '\r' | awk '{print $2}') s)" || bad "the hog was never throttled ($H200 served, $H429 refused)"
[ "$L200" = 5 ] && [ "$LBAD" = 0 ] && ok "the light node (node 3: 20 tokens a second against 33 entitled) was served every time while the hog flooded: $L200 of 5" || bad "the light node was refused: $(tr '\n' ' ' < $D/light.codes)"
[ "$BIG" = 429 ] && ok "a request beyond node 2's bucket (700 tokens) is refused while the swarm is busy: HTTP $BIG, Retry-After $RA s - borrowing is only for idle capacity" || bad "the big request during the flood: HTTP $BIG"
SPENT4=$(brow 4 spent); REJ4=$(brow 4 rejected)
python3 -I -c "import sys; sys.exit(0 if $SPENT4 < 3000 else 1)" && ok "the hog was charged $SPENT4 tokens in total (its bucket held 333, it may borrow while the swarm is idle and then waits for its 16.7 tokens/s); $REJ4 requests refused" || bad "the hog used $SPENT4 tokens"
sleep 14
C=$(post $LEADER 150 "Authorization: Bearer $TOK4"); [ "$C" = 200 ] && ok "after the flood the load fades and the hog is served again (even beyond its bucket: the swarm is idle): HTTP $C" || bad "the hog after the flood: HTTP $C $(cat $D/resp | cut -c1-140)"
echo; echo "== a node's token only works while the node is part of the swarm"
kill -9 ${NP[4]} 2>/dev/null; wait ${NP[4]} 2>/dev/null
for i in $(seq 1 30); do [ "$(status | jget "[x['state'] for x in d['nodes'] if x['name'] == '$(nodeid 4)' or x.get('node') == '$(nodeid 4)'] or ['gone']" )" != "['alive']" ] && break; sleep 1; done; sleep 5
C=$(post $LEADER 20 "Authorization: Bearer $TOK4"); [ "$C" = 401 ] && ok "node 4 is gone, and so is what its token was good for: HTTP $C - $(jget 'd["error"]["message"][:110]' < $D/resp)" || bad "the token of a node that is not running: HTTP $C"
C=$(post $LEADER 20 "Authorization: Bearer $TOK3"); [ "$C" = 200 ] && ok "node 3's token still works (HTTP $C)" || bad "node 3's token after node 4 left: HTTP $C"

echo; echo "== 4) a flood must not take the leader down (limits that need no budget)"
python3 -I - ${LEADER%:*} ${LEADER#*:} <<PY
import socket, sys, time
host, port = sys.argv[1], int(sys.argv[2])
# (a) a request that claims a 50 GB body is refused at once, nothing is read
s = socket.create_connection((host, port), timeout=5); s.sendall(b"POST /v1/messages HTTP/1.1\r\nHost: x\r\nContent-Length: 50000000000\r\n\r\n"); r = s.recv(300).decode(errors="replace"); s.close()
a = r.startswith("HTTP/1.1 413"); print("  a request body of 50 GB: %s" % r.split("\r\n")[0])
# (b) 300 idle connections from one address: the leader serves what its limits allow and tells the rest to come back (503)
socks = []; refused = 0
for i in range(300):
    try: x = socket.create_connection((host, port), timeout=3); x.setblocking(False); socks.append(x)
    except Exception: refused += 1
time.sleep(0.7)
for x in socks:
    try:
        if b"503" in x.recv(100): refused += 1
    except BlockingIOError: pass
    except Exception: pass
for x in socks: x.close()
print("  300 idle connections from one address: %d were turned away with 503" % refused)
sys.exit(0 if a and refused >= 20 else 1)
PY
[ $? = 0 ] && ok "oversize requests are refused (413) and an address that opens too many connections is turned away (503), the leader keeps answering" || bad "the limits did not hold"
sleep 16; C=$(post $LEADER 20); [ "$C" = 200 ] && ok "and right afterwards the leader answers normally (HTTP $C)" || bad "the leader after the flood: HTTP $C"
[ $fail = 0 ] && echo "PASS: budgets follow contribution and stay below the compute" || { echo "FAIL"; exit 1; }
