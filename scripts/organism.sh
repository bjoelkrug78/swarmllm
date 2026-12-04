#!/bin/bash
# The organism on ONE big machine: a swarm of several nodes on this computer that trains itself on text from the Hugging Face Hub (docs/DESIGN.md, "Where the training text comes from").
# Every step is a command; each can be repeated, and none uses more than you say:
#
#   scripts/organism.sh setup          fetch the text (TinyStories), learn a tokenizer from it and from some web text (so that the model can read web text one day without starting over)
#   scripts/organism.sh start          start the nodes (the first creates the swarm), wait until it is whole
#   scripts/organism.sh data           put the text into the swarm (once)
#   scripts/organism.sh train [ARGS]   switch the swarm's own training on (ARGS: ctl train on's: --batch 384 --lr 1e-3 --dp 6 ...)
#   scripts/organism.sh status         where it stands: step, loss, speed, nodes
#   scripts/organism.sh probe          the model's progress as one number: data/probes/general.jsonl (facts, language, the plain chat shape, questions after a context), each prompt continued as plain text
#   scripts/organism.sh sample [TEXT]  ask the model for a story
#   scripts/organism.sh eval           bits per byte of the model on text it never saw (the TinyStories validation file)
#   scripts/organism.sh monitor [S]    every S seconds (default 600) append step, loss, a story and now and then the held-out score to progress.log   (run it with nohup ... &)
#   scripts/organism.sh backup [DIR]   a backup of the model (weights, Adam state, tokenizer: ~0.25 GB) into a new dated directory under $ORG_BACKUP;  backup-all [DIR]: with the corpus (~2 GB) - what you copy to another server and `synczero restore`
#   scripts/organism.sh restore DIR    on ANOTHER computer: a new swarm of the shape the backup in DIR holds (it may have grown), the backup put into it, training on from the stored step
#   scripts/organism.sh install        keep a copy of the current program in $ORG_DIR/bin: the organism runs THAT, so that rebuilding the project does not touch it (run it again to upgrade, then stop and start)
#   scripts/organism.sh stop           stop the nodes cleanly, the trainer with a final snapshot (the model sleeps on the disks; `start` wakes it, and it goes on training by itself, where it stopped)
#
# Settings, by environment (the defaults suit a big shared server where other things run too: the nodes run at a low priority, 4 nodes x 2 threads = 8 threads):
#   ORG_DIR=/scratch/$USER/organism   where everything lives (NOT /tmp: it is cleaned)       ORG_NODES=4      nodes on this machine = data-parallel groups
#   ORG_THREADS=2                     CPU threads per node                                  ORG_RAM=16G      RAM quota per node          ORG_DISK=100G  disk quota per node
#   ORG_BEACON=47100                  the private announcement port (so that no other swarm on this network is joined)
#   ORG_DATASET=roneneldan/TinyStories   ORG_TEXT_MB=0 (all of it; or e.g. 300)   ORG_VOCAB=8192   (the vocabulary is fixed when the swarm is created)
#   ORG_TOK_WEB=HuggingFaceFW/fineweb-edu  ORG_TOK_WEB_FILE=sample/10BT/000_00000.parquet  ORG_TOK_WEB_MB=64  ORG_TOK_STORY_MB=150: what the tokenizer learns from (the web text is NOT added to the swarm);  ORG_TOK_WEB= (empty): stories only
#   ORG_SHAPE="--d 384 --layers 8 --heads 6 --ff 1536 --ctx 256"                     the model at the start (it grows by itself when more training no longer helps)
#   ORG_BACKUP=/fpga_linux_home/$USER/organism-backup
set -u
HERE=$(cd "$(dirname "$0")/.." && pwd)
ORG_DIR=${ORG_DIR:-/scratch/sjo-sv-cad17/$(id -un)/organism}; ORG_NODES=${ORG_NODES:-4}; ORG_THREADS=${ORG_THREADS:-2}; ORG_RAM=${ORG_RAM:-16G}; ORG_DISK=${ORG_DISK:-100G}
ORG_BEACON=${ORG_BEACON:-47100}; ORG_DATASET=${ORG_DATASET:-roneneldan/TinyStories}; ORG_TEXT_MB=${ORG_TEXT_MB:-0}; ORG_VOCAB=${ORG_VOCAB:-8192}
ORG_TOK_WEB=${ORG_TOK_WEB-HuggingFaceFW/fineweb-edu}; ORG_TOK_WEB_FILE=${ORG_TOK_WEB_FILE:-sample/10BT/000_00000.parquet}; ORG_TOK_WEB_MB=${ORG_TOK_WEB_MB:-64}; ORG_TOK_STORY_MB=${ORG_TOK_STORY_MB:-150}
ORG_SHAPE=${ORG_SHAPE:---d 384 --layers 8 --heads 6 --ff 1536 --ctx 256}; ORG_BACKUP=${ORG_BACKUP:-/fpga_linux_home/$(id -un)/organism-backup}
export SYNCZERO_BEACON_PORT=$ORG_BEACON
# the program the organism runs: its own copy (scripts/organism.sh install), else the project's build
if [ -z "${T:-}" ]; then if [ -x "$ORG_DIR/bin/synczero" ]; then T=$ORG_DIR/bin/synczero; else T=$HERE/build/synczero; fi; fi
[ -x "$T" ] || { echo "no synczero program at $T (build it: cmake -S . -B build && cmake --build build)"; exit 1; }
mkdir -p "$ORG_DIR/logs"; [ -f "$ORG_DIR/n1/owner.key" ] && export SYNCZERO_OWNER_KEY=$ORG_DIR/n1/owner.key
say() { echo "[organism] $*"; }
alive_pids() { for i in $(seq 1 "$ORG_NODES"); do p=$(cat "$ORG_DIR/n$i.pid" 2>/dev/null) && kill -0 "$p" 2>/dev/null && echo "$p"; done; }
health() { $T ctl health 2>/dev/null; }
port_busy() { ss -ltn 2>/dev/null | awk 'NR > 1 {print $4}' | grep -qE "[:.]$1\$"; }
api1() { echo "127.0.0.1:$(cat "$ORG_DIR/n1/api.port" 2>/dev/null)"; }
trainline() { $T ctl status 2>/dev/null | grep -E '^TRAINING' | head -1; }

cmd=${1:-help}; shift || true
case "$cmd" in
install)
  mkdir -p "$ORG_DIR/bin"; src=$HERE/build/synczero; [ -x "$src" ] || { say "build first: $src is missing"; exit 1; }
  cp "$src" "$ORG_DIR/bin/synczero.new" && mv "$ORG_DIR/bin/synczero.new" "$ORG_DIR/bin/synczero"; say "installed: $("$ORG_DIR/bin/synczero" version | tr '\n' ' ')"; say "(a running organism keeps its old program until it is stopped and started)";;
setup)
  mkdir -p "$ORG_DIR/text"
  if [ -f "$ORG_DIR/text/train/.source.json" ]; then say "the text is already in $ORG_DIR/text/train ($(du -sh "$ORG_DIR/text/train" | cut -f1))"; else
    say "fetching $ORG_DATASET ..."; mb=""; [ "$ORG_TEXT_MB" != 0 ] && mb="--max-bytes ${ORG_TEXT_MB}M"
    python3 "$HERE/scripts/hf_fetch.py" "$ORG_DATASET" $mb --out "$ORG_DIR/text/train" || exit 1; fi
  if [ ! -f "$ORG_DIR/text/valid/.source.json" ]; then say "fetching the validation text (never added to the swarm: it is for measuring) ..."
    python3 "$HERE/scripts/hf_fetch.py" "$ORG_DATASET" --file "$(python3 "$HERE/scripts/hf_fetch.py" "$ORG_DATASET" --list 2>/dev/null | awk '/valid.*\.txt$/ {print $NF; exit}')" --out "$ORG_DIR/text/valid" || say "(no validation file found: eval will need --data)"; fi
  if [ -f "$ORG_DIR/tokenizer.bpe" ]; then say "the tokenizer exists: $($T tokenizer stats "$ORG_DIR/tokenizer.bpe" "$ORG_DIR/text/valid" 2>/dev/null | head -1 | cut -c1-120)"; else
    if [ -n "$ORG_TOK_WEB" ]; then
      web="$ORG_DIR/tokenizer-text/web"; mix="$ORG_DIR/tokenizer-text/mix"; mkdir -p "$mix"
      say "learning a tokenizer with $ORG_VOCAB symbols from ${ORG_TOK_STORY_MB} MB of the stories and ${ORG_TOK_WEB_MB} MB of web text ($ORG_TOK_WEB): the web text only teaches the tokenizer the words of the web, it is not added to the swarm"
      if [ ! -f "$web/.source.json" ]; then python3 "$HERE/scripts/hf_fetch.py" "$ORG_TOK_WEB" --file "$ORG_TOK_WEB_FILE" --max-bytes "${ORG_TOK_WEB_MB}M" --out "$web" > "$ORG_DIR/logs/fetch-web.log" 2>&1 || { cat "$ORG_DIR/logs/fetch-web.log"; exit 1; }; grep '^done' "$ORG_DIR/logs/fetch-web.log"; fi
      python3 "$HERE/scripts/mix_text.py" --out "$mix/mix.txt" "$ORG_DIR/text/train:${ORG_TOK_STORY_MB}M" "$web:${ORG_TOK_WEB_MB}M" || exit 1
      $T tokenizer train "$mix" --vocab "$ORG_VOCAB" --out "$ORG_DIR/tokenizer.bpe" --max-bytes 400M 2>&1 | tail -1
    else
      say "learning a tokenizer with $ORG_VOCAB symbols from the first 200 MB of the stories ..."; $T tokenizer train "$ORG_DIR/text/train" --vocab "$ORG_VOCAB" --out "$ORG_DIR/tokenizer.bpe" --max-bytes 200M 2>&1 | tail -1
    fi; fi
  say "done. Next: scripts/organism.sh start";;
start)
  [ -f "$ORG_DIR/tokenizer.bpe" ] || { say "run setup first"; exit 1; }
  if [ -z "$(alive_pids)" ]; then for pt in 7000 7080; do   # (the leader of a swarm listens on 7000 and 7080: a test swarm or another organism that still runs there would break this one)
    port_busy $pt && { say "port $pt is already in use on this machine - by a test swarm, or another organism? The swarm's leader needs 7000 and 7080. See what: ss -ltnp | grep :$pt"; exit 1; }; done; fi
  have=0; [ -f "$ORG_DIR/n1/master-state/master.txt" ] && have=1
  for i in $(seq 1 "$ORG_NODES"); do
    p=$(cat "$ORG_DIR/n$i.pid" 2>/dev/null); if [ -n "$p" ] && kill -0 "$p" 2>/dev/null; then say "node $i runs (pid $p)"; continue; fi
    args="--dir $ORG_DIR/n$i --disk $ORG_DISK --ram $ORG_RAM --threads $ORG_THREADS --nice 10"
    if [ "$i" = 1 ]; then args="$args --always-on"; [ $have = 0 ] && args="$args --new $ORG_SHAPE --replication $ORG_NODES --tokenizer $ORG_DIR/tokenizer.bpe"; fi
    nohup $T node $args >> "$ORG_DIR/logs/n$i.log" 2>&1 &
    echo $! > "$ORG_DIR/n$i.pid"; say "node $i started (pid $!)"
    if [ "$i" = 1 ]; then for k in $(seq 1 60); do [ -s "$ORG_DIR/n1/api.port" ] && break; sleep 1; done; sleep 8; fi
  done
  [ -f "$ORG_DIR/n1/owner.key" ] && export SYNCZERO_OWNER_KEY=$ORG_DIR/n1/owner.key
  say "waiting until the swarm is whole ..."; for k in $(seq 1 180); do [ "$(health)" = green ] && break; sleep 2; done
  say "health: $(health)  (the owner key is $ORG_DIR/n1/owner.key: keep a copy somewhere safe)";;
data)
  [ "$(health)" = green ] || { say "start the swarm first (health: $(health))"; exit 1; }
  if $T data list 2>/dev/null | grep -q "^corpus in the swarm"; then say "the swarm already holds a corpus:"; $T data list | head -1; else
    say "putting the text into the swarm (the owner's key signs it) ..."; $T data add "$ORG_DIR/text/train" --chunk 4M 2>&1 | tail -3; fi
  $T data sources;;
train)
  args=${*:-"--batch $((ORG_NODES * 32)) --lr 1e-3 --dp $ORG_NODES --snapshot-every 50 --log-every 10"}   # (32 sequences of 256 tokens per node and step)
  say "ctl train on $args"; $T ctl train on $args; sleep 5; $T ctl status | grep -E '^(LIFE|TRAINING)' | cut -c1-200;;
status)
  $T ctl status 2>&1 | grep -E '^(cluster|MASTER|LIFE|TRAINING|TOKENS|DATA|SOURCES|NETWORK)' | cut -c1-220;;
probe)   # how far has the model come? plain prompts (facts, language, the chat shape, questions after a context) and the words a good continuation contains; one number, appended to $ORG_DIR/probes.jsonl
  $T probe "$HERE/data/probes/general.jsonl" --node "$(api1)" --log "$ORG_DIR/probes.jsonl" "$@";;
sample)
  $T ask "${1:-Once upon a time}" --max-tokens 120 --temperature 0.7 --node "$(api1)";;
eval)
  rm -rf "$ORG_DIR/pulled"; ok=0; for k in 1 2 3 4 5 6; do $T pull "$ORG_DIR/pulled" > /dev/null 2>&1 && { ok=1; break; }; sleep 10; done
  [ $ok = 1 ] || { say "could not pull a consistent model (a snapshot is being published: try again in a minute)"; exit 1; }
  $T eval "$ORG_DIR/pulled" --data "$ORG_DIR/text/valid" --windows 300 --threads 16;;
monitor)
  every=${1:-600}; n=0; say "logging to $ORG_DIR/progress.log every $every s"
  while true; do
    $T logrotate "$ORG_DIR"/logs/*.log "$ORG_DIR/progress.log" >/dev/null 2>&1   # (SYNCZERO_LOG_MAX, default 64M each)
    ts=$(date '+%F %T'); tl=$(trainline | sed 's/^TRAINING *//' | cut -c1-110); story=$($T ask "Once upon a time" --max-tokens 50 --temperature 0.7 --node "$(api1)" 2>/dev/null | tr '\n' ' ' | cut -c1-200)
    { echo "$ts  $tl"; echo "    story: $story"; } >> "$ORG_DIR/progress.log"
    n=$((n + 1)); if [ $((n % 6)) = 1 ]; then ev=$("$0" eval 2>/dev/null | tail -1 | cut -c1-200); echo "    held-out: $ev" >> "$ORG_DIR/progress.log"; fi
    if [ $((n % 6)) = 1 ]; then pr=$("$0" probe --quiet 2>/dev/null | tail -1 | cut -c1-200); echo "    probes: $pr" >> "$ORG_DIR/progress.log"; fi
    sleep "$every"; done;;
backup|backup-all)
  d=${1:-$ORG_BACKUP/$(date +%F-%H%M)}; mkdir -p "$d"; extra=""; [ "$cmd" = backup-all ] && extra="--corpus"
  say "backing up to $d (the swarm's training pauses while the model is copied) ..."; $T backup "$d" $extra 2>&1 | tail -3; du -sh "$d" | cut -f1;;
restore)
  src=${1:-}; [ -n "$src" ] || { say "usage: scripts/organism.sh restore BACKUP_DIR   (the directory that backup / backup-all made, copied to this computer: it holds synczero-backup/)"; exit 1; }
  vol="$src/synczero-backup"; [ -f "$vol/volume.txt" ] || { say "$src holds no backup (no synczero-backup/volume.txt)"; exit 1; }
  [ -f "$ORG_DIR/n1/master-state/master.txt" ] && { say "$ORG_DIR already holds an organism: restore into a new directory (ORG_DIR=...)"; exit 1; }
  read -r _ V D L H C F <<< "$(grep -m1 '^config ' "$vol/volume.txt")"; st=$(grep -m1 '^step ' "$vol/volume.txt" | cut -d' ' -f2); tk="$vol/meta/tokenizer.bpe"
  [ -f "$tk" ] || { say "the backup has no tokenizer: it is not a backup of a model that reads tokens"; exit 1; }
  mkdir -p "$ORG_DIR"; cp "$tk" "$ORG_DIR/tokenizer.bpe"
  say "the backup holds a model of $L layers (d=$D, $H heads, ff=$F, context $C, $V symbols) at optimizer step $st: starting a swarm of that shape ..."
  ORG_SHAPE="--d $D --layers $L --heads $H --ff $F --ctx $C" "$0" start || exit 1
  export SYNCZERO_OWNER_KEY=$ORG_DIR/n1/owner.key
  say "restoring (weights, Adam state, and the corpus if the backup has it) ..."; $T restore "$src" 2>&1 | grep -v "^  \(l[0-9]\|emb\|head\)" | tail -8
  if $T data list 2>/dev/null | grep -q "^corpus in the swarm"; then say "the corpus came with the backup; switching training on, from step $st"; "$0" train
  else say "the backup has no text: scripts/organism.sh setup && scripts/organism.sh data, then scripts/organism.sh train (it goes on from step $st)"; fi;;
stop)
  say "stopping the nodes (SIGTERM: the trainer ends with a final snapshot and every node finishes cleanly; the swarm's intent to train stays on, so start wakes it training) ..."
  for i in $(seq 1 "$ORG_NODES"); do p=$(cat "$ORG_DIR/n$i.pid" 2>/dev/null) && kill "$p" 2>/dev/null; done
  for k in $(seq 1 120); do [ -z "$(alive_pids)" ] && break; sleep 1; done; [ -z "$(alive_pids)" ] && say "all stopped" || say "still running: $(alive_pids | tr '\n' ' ')";;
*) sed -n '2,25p' "$0" | sed 's/^# \{0,1\}//';;
esac
