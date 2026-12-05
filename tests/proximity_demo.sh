#!/bin/bash
# Experts in group shards are placed near the rest of their block (docs/DESIGN.md, "Mixture of experts"): when a copy has to be made and two nodes could take it, the one that is NEARER to the holders of the block's other
# shards gets it. A swarm of three nodes with experts in group shards (replication 2), then two more join - one is made FAR (every answer to a ping is delayed by 80 ms, SYNCZERO_TEST_PING_DELAY_MS), one is near - and the
# replication goes up to 3: every shard needs one more copy, and the near node should get clearly more of them than the far one.
export SYNCZERO_BEACON=off SYNCZERO_NO_UPNP=1 SYNCZERO_NO_INT8=1
HERE=$(cd "$(dirname "$0")/.." && pwd); T=${T:-$HERE/build/synczero}; D=${D:-/tmp/swarm_proximity}; M=127.0.0.1:${SYNCZERO_HTTP_PORT:-7080}; CPIDS=""; fail=0
ok() { echo "  $1"; }; bad() { echo "  FAIL: $1"; fail=1; }
wipe_ram() { for d in /dev/shm/synczero-*; do case "$(head -1 "$d/owner" 2>/dev/null)" in "$D"/*) rm -rf "$d";; esac; done; }
rm -rf "$D"; mkdir -p "$D"; wipe_ram; trap 'kill $CPIDS 2>/dev/null; wipe_ram' EXIT
$T cluster-init --dir $D/master --d 64 --heads 4 --layers 3 --ctx 32 --experts 4 --topk 2 --expert-group 1 --replication 2 --seed 1 > /dev/null; export SYNCZERO_OWNER_KEY=$D/master/owner.key
$T master --dir $D/master --port ${SYNCZERO_CTL_PORT:-7000} --http ${SYNCZERO_HTTP_PORT:-7080} > $D/master.log 2>&1 & CPIDS="$CPIDS $!"; sleep 0.4
worker() { env $3 $T worker --name $1 --dir $D/$1 --port $2 --master 127.0.0.1:${SYNCZERO_CTL_PORT:-7000} --threads 2 > $D/$1.log 2>&1 & CPIDS="$CPIDS $!"; }
worker w01 7101 X=1; worker w02 7102 X=1; worker w03 7103 X=1
green() { for i in $(seq 1 150); do [ "$($T ctl $M health 2>/dev/null)" = green ] && return 0; sleep 1; done; return 1; }
green || { bad "three nodes did not become green"; exit 1; }; ok "three nodes, experts in group shards, green: $($T ctl $M status | grep '^cluster' | cut -c1-70)"
worker w04 7104 SYNCZERO_TEST_PING_DELAY_MS=80; worker w05 7105 X=1
for i in $(seq 1 60); do [ "$(curl -s http://$M/status | python3 -I -c "import sys,json; print(sum(1 for x in json.load(sys.stdin)['nodes'] if x['state']=='alive'))" 2>/dev/null)" = 5 ] && break; sleep 1; done
sleep 25   # (the nodes measure each other during their heartbeats)
RT=$(curl -s http://$M/status | python3 -I -c "
import sys,json
d=json.load(sys.stdin)
for n in d['nodes']:
    if n['name'].startswith('w05') or True: pass
print('ok')" 2>/dev/null); 
$T ctl $M replication 3 > $D/repl.out 2>&1; cat $D/repl.out | head -2 | cut -c1-120
for i in $(seq 1 120); do c=$(curl -s http://$M/status | python3 -I -c "
import sys,json
d=json.load(sys.stdin); print(min(len(s['copies']) for s in d['shards']))" 2>/dev/null); [ "$c" = 3 ] && break; sleep 1; done
curl -s http://$M/status | python3 -I -c "
import sys,json
d=json.load(sys.stdin); cnt={}
for n in d['nodes']: cnt[n['name']]=len(n['shards'])
print(' '.join('%s=%d' % (k, cnt[k]) for k in sorted(cnt)))
near=cnt.get('w05',0); far=cnt.get('w04',0)
sys.exit(0 if near > far + 2 else 1)" > $D/dist.out 2>&1 && ok "the near node took clearly more of the new copies than the far one: $(cat $D/dist.out)" || bad "no preference for the near node: $(cat $D/dist.out)"
echo; [ $fail = 0 ] && echo "PASS: expert shards are placed near their block" || { echo "FAIL"; exit 1; }
