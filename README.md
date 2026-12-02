# swarmllm

A language model that is stored, served and trained across a **swarm of machines** instead of one big computer. The model is cut
into pieces ("shards"), every piece is kept on several machines, and a request flows through the machines like an assembly line.
Machines can join and leave while it runs; the swarm repairs itself. Everything is written from scratch in C++20 - no ML frameworks,
no pretrained weights, no dependencies beyond the standard library and POSIX.

> **Status: experimental research prototype.** The model is a tiny byte-level transformer, so do not expect useful answers yet;
> the point is the distributed system around it. Goal: thousands of machines with terabytes of disk training and serving one giant
> model together. See [docs/DESIGN.md](docs/DESIGN.md) for the design, measurements and what is still missing.

| | state |
|---|---|
| distributed inference (pipeline over workers, KV cache, failover mid-request) | works |
| replicated storage, self-healing, joining/leaving nodes, per-worker disk and RAM quotas | works |
| load a trained model into the running swarm (`push`) | works |
| monitoring: terminal view, browser dashboard, JSON | works |
| API compatible with Anthropic Messages / OpenAI chat and completions (e.g. for Claude Code); `swarmllm ask` / `chat` on the command line | works |
| one kind of node: any node creates, joins or leads a swarm, shows the dashboard and answers the API; no node is special | works |
| distributed training: the model is split across the workers, which run forward and backward on the layers they hold and keep the gradients and replicated optimizer state | works on the small model, tested with all processes on one machine. Bit-identical to single-machine training; survives a killed worker and a killed trainer. It spreads the *model*, it is **not faster** (see [what "distributed" means here](#training)) |
| sparse/giant models (mixture of experts), thousands of nodes, data-parallel training, authentication/encryption | not yet |

## Contents
[Build](#build) | [Quick start](#quick-start-a-swarm-on-one-machine) | [Several machines](#running-on-several-machines) |
[Adding and removing workers](#adding-and-removing-workers) | [Training](#training) |
[Using the API](#using-the-api) | [Monitoring](#monitoring) | [Screenshots](#screenshots) | [Command reference](#command-reference) | [Quotas](#quotas) |
[Tests](#tests) | [Troubleshooting](#troubleshooting) | [Security](#security) | [Layout](#project-layout)

## Build
Requirements: Linux x86-64, CMake >= 3.20, a C++20 compiler (developed with **clang 20**; GCC 8 is too old, newer GCC is untested),
`curl` and `python3` for the examples and tests. An AVX-512 CPU makes it faster but is not required.

    git clone https://github.com/bjoelkrug78/swarmllm.git && cd swarmllm
    CXX=clang++ cmake -S . -B build
    cmake --build build -j
    ./build/test_basic && ./build/test_model        # quick self-checks, a few seconds

This produces one program, `build/swarmllm`. Every node of a swarm runs it (a node stores shards, computes, can take the master role, shows the dashboard and answers the API) and it is the command-line tool too. The build tunes for the machine
it runs on (`-march=native`): **build on every machine that will run it**, or pass `-DSWARM_NATIVE=OFF` for a portable (slower) binary.

## Quick start: a swarm on one machine
There is **one kind of node**. Every node stores shards, computes, can take over the master role, shows the dashboard and answers the API. The first node
*creates* the swarm; every other node only says what it offers and finds the swarm by itself:

    # the first node creates the swarm (model size, replication, a name) and leads it until another node takes over
    ./build/swarmllm node --new demo --d 128 --heads 4 --layers 8 --ctx 128 --replication 2 --disk 2G --ram 512M --threads 2 --dir /tmp/swarm/n1
    # every other node: its quotas, nothing else - it finds the swarm on the network. (Several nodes on ONE machine each need their own --dir.)
    ./build/swarmllm node --disk 2G --ram 512M --threads 2 --dir /tmp/swarm/n2
    ./build/swarmllm node --disk 2G --ram 512M --threads 2 --dir /tmp/swarm/n3
    # look at it - through ANY node. A node prints its address when it starts ("API gateway on http://127.0.0.1:PORT") and keeps that port across restarts.
    ./build/swarmllm ctl 127.0.0.1:PORT status          # or open http://127.0.0.1:PORT/ui in a browser
    # use the model from the command line (it finds a node on this machine, or the swarm on the network)
    ./build/swarmllm ask "The history of the "
    ./build/swarmllm chat

`worker` is the same command as `node`. A fresh swarm holds randomly initialised weights, so its answers are gibberish until it is trained; see
[Training](#training). On other machines the commands are the same: nodes find the swarm on the local network (UDP announcement), or you give `--master HOST:PORT`.
Stop everything and start one node again, any node, and it resumes the swarm from the state it holds.

`scripts/local-cluster.sh up 4` does the same with a *dedicated* master (a process that coordinates and stores nothing) and four workers; that is the older way to start a
swarm and is still supported:

    # 1. define the cluster once (model size, replication, a name). Creates the master's state directory.
    ./build/swarmllm cluster-init --dir /tmp/swarm/master --d 128 --heads 4 --layers 8 --ctx 128 --replication 2 --cluster-name demo
    # 2. start the master (leave it running)
    ./build/swarmllm master --dir /tmp/swarm/master --port 7000 --http 7080
    # 3. start workers (leave them running): the master's address and what this machine offers, nothing else.
    ./build/swarmllm worker --master 127.0.0.1:7000 --disk 2G --ram 512M --threads 2 --dir /tmp/swarm/w01
    ./build/swarmllm worker --master 127.0.0.1:7000 --disk 2G --ram 512M --threads 2 --dir /tmp/swarm/w02
    # 4. look at it
    ./build/swarmllm ctl 127.0.0.1:7080 status

What happens: each node registers with the leader under its ID and starts sending a heartbeat every second. As soon as a worker is up the
master asks it to create the model's shards and then copies every shard to a second worker (replication 2). When the health line
says `GREEN`, every shard exists on 2 different workers and requests are served.

## Running on several machines
    clients / dashboard / ctl / push ---HTTP :7080---> MASTER <---TCP :7000--- every worker (heartbeat)
                                                        |  ^
                                                        v  |       workers also talk to each other
                                    every worker  (its own port, e.g. :7101)   (to copy shards)

Every machine needs the `swarmllm` binary (build it there). **Master machine** (say `10.0.0.1`):

    ./build/swarmllm cluster-init --dir /data/swarm/master --d 128 --heads 4 --layers 8 --ctx 128 --replication 2 --cluster-name prod
    ./build/swarmllm master --dir /data/swarm/master --host 0.0.0.0 --port 7000 --http 7080

The master prints the exact line to run on a worker when it starts. **Each worker machine** (say `10.0.0.11`, `10.0.0.12`, ...):

    ./build/swarmllm worker --master 10.0.0.1:7000 --disk 500G --ram 16G --threads 16 --force-quota

**On one local network you can leave `--master` out**: the leader announces itself every 2 seconds (UDP multicast and broadcast, port 47099), and
a worker without `--master` waits for that announcement and joins the swarm it announces. If two swarms announce themselves, say which with
`--swarm NAME`; a directory that already belongs to a swarm only follows that swarm. `swarmllm leader` prints what is announced; `ctl`, `push`,
`pull` and `dtrain` find the leader the same way when `--master` is missing or does not answer. Set `SWARMLLM_BEACON=off` to switch announcing
and listening off, or `SWARMLLM_BEACON_PORT=N` to use another UDP port (two independent swarms on one network, tests). The announcement stays
inside one network segment; across networks give `--master`.

That is the whole interface: where the master is and what this machine offers. Everything else is automatic:

- **Identity**: the first time it starts, a worker makes a random 128-bit ID and keeps it in its data directory (`~/.swarmllm/worker/worker.id`).
  A restart with the same directory is the same node and rejoins with the shards it still holds. Tables show the first 8 characters of the ID.
  Two workers cannot share a data directory (the second refuses to start); a second worker on the same machine needs its own `--dir`.
- **Address and port**: the worker picks a free port and tells the master the address its operating system uses to reach the master.
- **Politeness**: the worker runs at low CPU priority (`--nice 10`; `--nice 0` turns that off).
- `--no-master` keeps this worker out of elections (see [No fixed master](#no-fixed-master)), for example on a laptop that sleeps.
- Optional overrides, mostly for simulations: `--dir D` (data directory), `--port P`, `--host H` (listen and advertise this address),
  `--advertise A` (tell the master another address, for containers), `--name LABEL` (a readable label instead of the random ID; it must be
  unique among live workers), `--ram-policy`, `--prefetch`, `--kv-max`.
- `--force-quota` is needed for `--disk` above 8G or `--ram` above 1G while the swarm is in its test phase (see [Quotas](#quotas)).
- Network: the master must be able to connect to every worker, and workers to each other (shard copies, pipeline hops); the ports are
  chosen automatically, so allow the machines to reach each other, or pin them with `--port`. The machine on which you run `swarmllm push`
  must reach the workers too. **A worker behind a home router (NAT) is not supported yet** - see "The volunteer worker" in
  [docs/DESIGN.md](docs/DESIGN.md).
- The master's `--host` controls where it listens: the default `127.0.0.1` accepts local connections only; `0.0.0.0` listens on all
  interfaces, or give one interface address. **There is no authentication or encryption - read [Security](#security).**

Check from anywhere that can reach the master: `./build/swarmllm ctl 10.0.0.1:7080 status`, or open `http://10.0.0.1:7080/ui`.

## Adding and removing workers
- **Add**: start another `swarmllm node ...` (on the same machine: with its own `--dir`). It registers within a second and the
  master starts putting shards on it (preferring nodes with the most free quota). With fewer workers than the replication factor the
  cluster stays yellow (shards readable but not fully replicated); you need at least as many workers as copies.
- **Remove / crash**: stop the process. After ~4 seconds without heartbeats the master calls it `dead` and rebuilds the missing
  copies on the remaining workers (peer to peer). There is no graceful "drain" command yet: to retire a node safely, add its
  replacement first, wait for `GREEN`, then stop the old one.
- **Restart**: start a worker again with the **same directory** (that is where its identity is kept) and it rejoins with the shards it still has (stale copies
  are refreshed or dropped). The master restarts the same way: same `--dir`, it picks up its state and re-learns the nodes from heartbeats.
- **Change redundancy live**: `./build/swarmllm ctl HOST:7080 replication 3` (copies are added or dropped in the background).

`scripts/local-cluster.sh add [NAME]` does the "add" step on a local test cluster.

## No fixed master
The master is a **role, not a machine**. The node that creates the swarm (`node --new`; or a dedicated `swarmllm master`) leads at term 1, and every node keeps a copy of the master's
small durable state (model shape, replication, which shards exist) that it receives with its heartbeat replies. If the leader falls silent for
5-9 seconds, an eligible node stands for election: one vote per node per term, a majority of the electable nodes wins, a node that heard the
leader a moment ago refuses, and a candidate whose copy of the state is behind cannot win. The winner starts the master role as a child process
(`swarmllm master --term N --child`, which ends with its worker); within about a second it has re-learned the swarm from the heartbeats, and it
announces itself on the network. Every command a master sends carries its term and workers refuse an older one; a master that hears of a newer
term (from a worker's heartbeat, or a `DEPOSE` message when it wakes up from being frozen) exits. A leader that sees fewer than half of its
electable nodes stops repairing, in case it is the one that is cut off.

What you notice: `ctl status` shows `term N` on the MASTER line; after a failover `swarmllm leader` shows where the API is now (the same port
if the new leader's machine has it free, otherwise another one); starting the original `swarmllm master` again while a leader exists exits
with a message instead of deposing it. The trainer's commands carry the term too, so a trainer that outlived a failover is refused by the workers - it then asks the workers who leads now, waits for
the new leader and goes on from the shards' own state, without being restarted (`tests/failover_train_demo.sh`); clients that must not notice a failover use a [gateway](#a-stable-address-for-the-model-gateways). Not covered yet:
the swarm needs a majority of its electable nodes alive for an election - with two nodes both must be up. A node that holds the state of a swarm (it created or led it) and finds nobody
leading resumes it on its own after the usual silence, so after everything was stopped any one node can bring the swarm back (`tests/node_demo.sh`). See [docs/DESIGN.md](docs/DESIGN.md#without-a-central-master---options-design-not-built).

## Training
There are two ways, and they give **the same result bit for bit** (the tests check this).

**1. On one machine, then deploy.** Train a local model and push it into the running swarm:

    # a local model with the SAME dimensions as the cluster (push refuses a mismatch)
    ./build/swarmllm init  /tmp/swarm/local --nodes 1 --d 128 --heads 4 --layers 8 --ctx 128 --seed 1
    ./build/swarmllm train /tmp/swarm/local --data corpus.txt --steps 2000 --batch 8 --lr 3e-3
    ./build/swarmllm sample /tmp/swarm/local --prompt "The " --n 200            # try it locally
    ./build/swarmllm push  /tmp/swarm/local --master 127.0.0.1:7080            # deploy to the running swarm

For a long run add `--ckpt DIR --ckpt-every 1000 --val-every 1000`: every 1000 steps the weights, the Adam state and the step are written to
`DIR/ckpt.bin` (atomically, with a checksum), a bits-per-byte score on fixed held-out windows (the last 5% of the data) is printed, and a
text sample is logged. If the run dies, **run the same command again**: it resumes from the checkpoint and ends with exactly the weights an
uninterrupted run would have (`tests/resume_demo.sh`). A checkpoint that is damaged or belongs to a differently sized model is refused, never
silently ignored. `--threads N` sets the number of compute threads; the result does not depend on it.

Training keeps the weights **in RAM** and writes them to the model directory only at checkpoints and at the end (atomically). Mapping the
weight file instead (`--mmap-weights`, for a model larger than RAM) lets the operating system write the whole model back every few seconds,
which wears an SSD for no benefit: it measured about 3 MB/s for a 44 MB model. The log shows how much the process has written to disk.

**2. Across the swarm.** The workers do the forward and backward passes on the shards they hold:

    ./build/swarmllm dtrain --master 127.0.0.1:7080 --data corpus.txt --steps 2000 --batch 8 --lr 3e-3
    ./build/swarmllm pull   /tmp/swarm/exported --master 127.0.0.1:7080        # copy the trained weights into a local model directory

**Training state lives in the workers' RAM.** Overwriting the weights and the Adam state at every step would wear the workers' SSDs (about 3x the
model per replica per step), so `dtrain` keeps the working state in a RAM-backed directory on each worker and writes snapshots to disk every
`--snapshot-every N` steps (default 100) and at the end. A restarted worker keeps its state; after a reboot the trainer goes back to the newest snapshot
every shard has and replays the lost steps, so the result is still bit-identical (`tests/ramstate_demo.sh`: 20x fewer bytes written, and a reboot of
all or most workers changes nothing in the end). `--no-ram` commits every step to disk instead; a worker without tmpfs makes the whole run do that.

**Publishing.** Every snapshot is also made the live copy on disk - by hard links, so nothing is written - and the master serves it (see "the model keeps answering while it
trains" below). So a worker that restarts, or a leader that has just been elected, sees the latest published version, never the version the run started from.

**A standing run** (`dtrain --steps 0`) has no end, which is how a swarm that is *always* improving its model runs: a warm-up and then a constant learning rate, `--data` may be a
directory whose files are picked up when new ones are added (`--rescan`, checked at every snapshot), a step that cannot be completed (too few workers for a while, three of four
rebooted) is waited out - the run goes back to the newest snapshot every shard has and replays, bit-identically - and SIGTERM / SIGINT end it cleanly: the step in progress finishes, a final
snapshot is written and becomes the live model. **A change of leader does not end a run** either: the trainer asks the workers who leads now, waits for the new leader and goes on from the
shards' own state (`--reattach 300` seconds at most). `swarmllm train --lr-schedule constant` is the single-machine reference (`tests/standing_demo.sh`, `tests/failover_train_demo.sh`).

**A standing run can grow the model by itself** when the swarm has room (`--grow --grow-max-layers N --grow-every 500 --grow-free 0.35`): at a publish, if enough steps have passed
since the last growth, the model has fewer than N layers and at least that share of the disks' quota would still be free after storing a new block everywhere (live copy plus the
previous snapshot, on every replica), the trainer publishes the model, the master grows it by one block - function-preserving, so the grown model computes exactly what it did - and
training goes on with the new shape. New nodes joining raise the free quota, so a swarm that gains machines gains layers. The model is out of service for the moments the master commits the
growth. With too little room it says so (`not growing: ...`). The result is bit-identical to training on one machine, growing the model and its checkpoint at the same steps (`tests/autogrow_demo.sh`).

**What "distributed" means here.** The model is split across the workers: each one runs the forward and backward pass for the layers it holds
and keeps their gradients and optimizer state, replicated on other workers. That is *model (pipeline) parallelism*: it is what lets a model
larger than one machine be trained. Two options make the workers compute at the same time, and neither changes the result's exactness:
- `--microbatches N` cuts the batch into N groups of sequences that flow through the hops one behind the other, so while hop 2 works on group 1, hop 1 already
  works on group 2. Gradients are still summed on every worker in the order single-process training uses, so the weights are **bit-identical for any N**. The
  update phase (norm, staging the new weights, commit) runs on the workers in parallel too.
- `--dp G` is data parallelism across replicas: the batch is cut into G groups, each computed over its *own* replica of every shard (so it needs
  `--replication >= G`), and the group gradients are added in group order. That sum order is a different (equally exact) computation from plain training, so
  the weights differ from `--dp 1` in the last bits; `swarmllm train --dp-groups G` computes the same order on one machine, and the distributed result is
  bit-identical to it (`tests/dp_demo.sh`).

One trainer process still drives each step (it samples the batch and sends the tokens to the first hop). **Activations travel from worker to worker**: each hop
hands its output to the next one itself and keeps its own input for the backward pass, so the trainer's network traffic is only tokens, targets and losses
(`--no-chain` makes the trainer relay every activation instead; `tests/chain_demo.sh`). So far everything has been tested with all processes on one machine and models up
to 4.9M parameters.

`corpus.txt` is any text file (the model is byte-level: no tokenizer, 256 symbols) of at least 4 x (ctx+1) bytes. Notes:
- **The model keeps answering while it trains.** With the working state in the workers' RAM (the default) the disk copies do not change during the run, so
  the master serves the version the run started from and then each snapshot as it is published (`--snapshot-every`); a request is answered entirely by
  the version it started on, and API responses say which one (`"swarm": {"version": 100, "moved": 0}`; `ctl status` and the dashboard show the version
  being served). Only a run that cannot keep its state in RAM (`--no-ram`) takes the model out of service (MAINTENANCE badge, HTTP 503) until it ends
  (`tests/servetrain_demo.sh`). `--steps` is the length of the whole run (the learning-rate schedule covers it); `--stop-after N` pauses after step N.
- **Resuming**: run the same command again. Every shard's optimizer state records the step it was left at, so training continues there, also
  after a crash of the trainer or of the whole swarm. A worker that dies mid-step makes the trainer redo that step on the remaining workers.
- Each worker needs room for the weights, the optimizer state (2x the weights) and, briefly, a staged copy of the next version. The optimizer
  state travels with the shard to every replica, so repairs and failover keep it.
- It is slower per step than training on one machine (every step crosses the network several times), which does not matter for the goal of
  scale and robustness; micro-batches and data parallelism win part of that back (measured on one machine: see `docs/DESIGN.md`). Progress is shown in `ctl status`, in `ctl watch` and in the dashboard (step, loss curve, gradient norm).
- `push` writes the new weights to every worker holding a copy as a new version while the master briefly refuses requests (HTTP 503); it resumes
  only when all shards are consistent. Weights survive restarts of the whole swarm. `swarmllm sum DIR` prints a fingerprint of a model's
  weights and `swarmllm diff DIR_A DIR_B` compares two models element by element.

## Growing a model
A model can get bigger without starting over: `swarmllm grow SRC NEW_DIR --add-layers 2 --at 1 --ff 384` writes a **new** model directory with two
more blocks (starting at layer 1) and a wider MLP that computes **exactly** what `SRC` computes: the new blocks start with zero output projections and
the new MLP neurons start with zero outgoing weights, so they add exactly nothing until training moves them (`tests/test_growth.cpp` checks logits, KV
cache path, loss and every old gradient bit for bit). Add `--ckpt DIR --out-ckpt DIR2` to grow a training checkpoint as well (weights, Adam moments, step);
then `train NEW_DIR --ckpt DIR2 ...` continues the run on the grown model. **A running swarm grows too**: `swarmllm ctl grow --add-layers 2 --ff 384` (optionally with the master's address, `--seed S`) appends blocks and widens the MLP
while the swarm stays up (it is out of service for a moment). The grown swarm answers exactly as before, its replicas are repaired automatically, and training
continues from where it was (`tests/swarmgrow_demo.sh`). Details and limits: [docs/DESIGN.md](docs/DESIGN.md#growing-the-model-as-resources-arrive-design-not-built).

## Using the API
The master's HTTP port serves an Anthropic-compatible and an OpenAI-compatible API (the model is a base model: messages are
formatted as `User: ...` / `Assistant:` text).

    # Anthropic Messages API (add "stream": true for server-sent events)
    curl -s localhost:7080/v1/messages -H 'content-type: application/json' \
         -d '{"max_tokens":100,"temperature":0.8,"messages":[{"role":"user","content":"Hello"}]}'
    # OpenAI chat completions
    curl -s localhost:7080/v1/chat/completions -d '{"max_tokens":100,"messages":[{"role":"user","content":"Hello"}]}'
    # OpenAI raw completions: the prompt is continued exactly as given - what a BASE model is for
    curl -s localhost:7080/v1/completions -d '{"prompt":"The history of the ","max_tokens":100,"temperature":0.7}'
    # also: GET /v1/models, POST /v1/messages/count_tokens, GET /status, GET /health

Every node serves this API (the port a node prints when it starts; not only the leader's 7080), so you can use whichever node is closest.

**From the command line** (no server to start, no client to configure):

    ./build/swarmllm ask "The history of the "          # streams the continuation; finds a node on this machine, else the swarm announced on the network
    ./build/swarmllm ask "Hello" --chat                 # the same text framed as a conversation turn ("User: ... Assistant:")
    ./build/swarmllm chat                               # a conversation in the terminal: /quit  /reset  /temp 0.5  /max 300
    ./build/swarmllm ask "..." --node 192.168.1.20:41233   # through a particular node

The model is a **base model**: it continues text, it does not follow instructions, so `ask` with a text to continue is the natural way to use it (a model trained on
Wikipedia, for instance, answers `"In 1905, Albert Einstein "` with fluent, confidently wrong Wikipedia-style text). A model you trained on one machine can be tried without a swarm:
`swarmllm sample MODEL_DIR --prompt "..." --n 300 --temp 0.8`, or `swarmllm serve MODEL_DIR` (the same API on one process, so `ask --node` works against it).

A non-streaming response from a swarm also carries `"swarm": {"version": N, "moved": M}`: the model version that computed the answer (the number of
optimizer steps it has been trained for) and how often the request was moved to another version while it ran (normally 0).

To point Claude Code at it: `ANTHROPIC_BASE_URL=http://127.0.0.1:7080 ANTHROPIC_AUTH_TOKEN=x ANTHROPIC_MODEL=swarmllm-0 claude`
(the model name is set by `master --name`). The interface works; the tiny model will not be a useful coding agent.

## Monitoring
- `swarmllm ctl HOST:7080 status` - one-shot text view; `... watch` refreshes every second. Shows the master (name, uptime, load), network
  totals (nodes, machines, threads, disk quota used/total, RAM quota, free space on the nodes' disks, how full the swarm is), every node
  (state, disk and RAM use against quota, RAM hit rate, sessions, CPU load, shards), the pipeline route, latency, running and recent
  requests, and the health of every shard.
- `http://HOST:7080/ui` - the same as a browser dashboard with a prompt box. **Every node serves it**: a node opens a gateway to the swarm's current leader (on a free port that
  it remembers; `--api-port P` to choose, `--no-api` to switch it off) and listens where the node itself listens - on this machine only when the swarm is local, on the network when the node
  is reachable there. Each node's row in the dashboard links to that node's own dashboard.
- `GET http://HOST:7080/status` - everything as JSON; `swarmllm ctl HOST:7080 health` prints `green`, `yellow` or `red`.
  Health: green = every shard has the configured number of fresh copies; yellow = readable but degraded; red = a shard has no live copy.

## Screenshots
Taken from a real run (one master, five workers, small model); `scripts/make-screenshots.sh` makes them again.

**Serving under load** - four clients at once, about 1,600 tokens per second in total:

![dashboard while serving](docs/screenshots/dashboard-serving.png)

**Terminal view** (`swarmllm ctl HOST:7080 status`):

![terminal status](docs/screenshots/terminal-status.png)

<details><summary>Distributed training in progress, and a worker that was killed</summary>

![dashboard during training](docs/screenshots/dashboard-training.png)

![dashboard after a worker died](docs/screenshots/dashboard-worker-failure.png)
</details>

## Command reference
`swarmllm` takes a command first. Sizes accept `K M G T` (decimal: `1G` = 10^9 bytes).

| command | purpose and options (defaults in brackets) |
|---|---|
| `cluster-init` | `--dir D` `--d 64` `--layers 4` `--heads 4` `--ctx 64` `--ff 4*d` `--replication 2` `--seed 1` `--cluster-name swarm`. Writes the master's state. The model dimensions are fixed here. `--heads` must divide `--d`. |
| `master` | `--dir D` `--host 127.0.0.1` `--port 7000` (workers) `--http 7080` (clients) `--name swarmllm-0` (API model name) `--batch` (continuous batching, off) |
| `gateway` | `--port 8080` `--host 127.0.0.1` `--master HOST:HTTP` `--swarm NAME` `--allow-admin` - a stable address that forwards to the current leader |
| `leader` | print the swarm(s) announcing themselves on this network: name, term, API and control address |
| `node` (alias `worker`) | `--new NAME` (create the swarm if none is found; with `--d 64` `--layers 4` `--heads 4` `--ctx 64` `--ff 4*d` `--replication 2` `--seed 1` `--http-port 7080`) `--master HOST[:7000]` (optional on a LAN) `--swarm NAME` `--no-master` `--disk 8G` (alias `--quota`) `--ram 1G` `--threads 2`; optional: `--dir ~/.swarmllm/worker` `--port` (0 = any free port) `--host` `--advertise` `--name LABEL` `--nice 10` `--write-budget auto` `--api-port P` `--api-host H` `--api-admin` `--no-api` `--ram-dir D` `--ram-idle 600` `--ram-policy scan\|lru` `--prefetch` `--kv-max 0.5` `--force-quota` |
| `ask "TEXT"` | continue TEXT with the swarm's model, streamed (`--chat` frames it as a conversation turn; `--max-tokens 200` `--temperature 0.8`; no TEXT: read stdin); `--node HOST:PORT` (default: the node on this machine, else the swarm announced on the network) |
| `chat` | a conversation in the terminal (`/quit` `/reset` `/temp T` `/max N`); same options |
| `ctl HOST:HTTP` | `status` `watch` `health` `replication N` |
| `push LOCAL_DIR` | `--master 127.0.0.1:7080` - deploy a locally trained model into the swarm |
| `pull LOCAL_DIR` | `--master 127.0.0.1:7080` - copy the swarm's current weights into a local model directory (created if missing) |
| `dtrain` | `--master 127.0.0.1:7080` `--data FILE` `--steps 100` `--batch 8` `--lr 3e-3` `--seed 42` `--log-every 1` `--retries 6` `--stop-after N` `--snapshot-every 100` `--no-ram` `--no-chain` `--microbatches 1` `--dp 1` `--lr-schedule cosine\|constant` `--rescan 60` `--reattach 300` `--grow` `--grow-max-layers N` `--grow-every 500` `--grow-free 0.35`; `--steps 0` = a standing run with no end (SIGTERM stops it cleanly); `--data` may be a directory - train across the swarm; run again to resume |
| `init DIR` | local model: `--nodes 1` `--d 64` `--layers 4` `--heads 4` `--ctx 64` `--ff 4*d` `--seed 1` `--quota` |
| `train DIR` | `--data FILE` `--steps 500` `--batch 8` `--lr 3e-3` `--seed 42` `--log-every 25` `--threads N` `--dp-groups 1` `--ckpt DIR` `--ckpt-every 200` `--val-every N` `--val-windows 64` `--prompt "The "` `--mmap-weights` `--stop-after N` (resumable, RAM-resident weights, see Training) |
| `grow SRC NEW` | `--add-layers N` `--at POS` `--ff NEW_FF` `--ckpt DIR` `--out-ckpt DIR` `--seed 1` - a bigger model that computes the same function (see Growing a model) |
| `ctl ... grow` | `--add-layers N` `--ff NEW_FF` `--seed 1` - grow the running swarm (see Growing a model) |
| `sample DIR` | `--prompt "The "` `--n 200` `--temp 0.8` |
| `serve DIR` | serve a local model with the same API: `--host 127.0.0.1` `--port 8080` `--name swarmllm-0` |
| `status DIR` | show a local model directory |
| `sum DIR` / `diff A B` | fingerprint of a model's weights / element-by-element comparison of two models |

## Quotas
Every worker has two budgets, plus a guard for its flash storage. The budgets are: **disk** (`--disk`, the shard files it stores) and **RAM** (`--ram`, resident weights plus KV caches;
split dynamically - KV may use at most `--kv-max` of it). The defaults (8 GB disk, 1 GB RAM) are deliberately small *caps*: a bigger value
is clamped to the cap with a warning unless you add `--force-quota`. A worker never stores or caches more than its quotas; the master
only places shards where they fit. The model needs `size x replication` bytes of total quota, shared across the workers.

**Write budget** (`--write-budget SIZE|auto|0`, default auto): training can write a lot, and flash storage wears out. Every worker counts the bytes it writes
to its data directory over a rolling 24 hours (kept across restarts) and refuses *deferrable* writes - the periodic training snapshots - once the budget is
used up; the trainer then snapshots less often (up to 8x) and relaxes again afterwards, and the result does not change. *Essential* writes (repairing a
replica, the final snapshot, restoring after a reboot, growth) always happen and are counted, because losing data to save wear is the worse trade. `auto`
looks at the media type of the data directory (`/sys/dev/block/.../queue/rotational`): 50 GB per day on an SSD or when unknown, 500 GB on a hard disk; `0`
means unlimited. `ctl status` shows `WRITES 24h/budget` per worker (`tests/budget_demo.sh`).

## A stable address for the model: gateways
The leader can move to another machine, so its API address can change. A **gateway** keeps one address: `swarmllm gateway --port 8080` (finds the swarm on the
network, or `--master HOST:HTTP`) forwards every connection to the current leader, streaming included, and a new connection after a failover simply reaches
the new leader. Point a client at it, for example Claude Code with `ANTHROPIC_BASE_URL=http://127.0.0.1:8080`. A gateway refuses `/admin/` (HTTP 403) unless
started with `--allow-admin`, because it is meant to be the public address of the *model*. Every node is one already: its dashboard and API address is a gateway to the leader it tracks (`--api-port 8080` to pick the port,
`--api-host 0.0.0.0` to reach it from other machines, `--api-admin` to allow `/admin/`, `--no-api` to turn it off). There is still no
authentication; see [Security](#security).

## Tests
`build/test_basic`, `build/test_model`, `build/test_kernels` and `build/test_growth` are unit tests (GEMM, GELU, attention backward, gradients, KV cache, batching,
UTF-8; the kernel tests also check that results do not depend on the number of threads). `tests/determinism_demo.sh` and
`tests/resume_demo.sh` need no ports (training gives the same weights for any thread count; an interrupted run resumes exactly). The other
scripts in `tests/` start real clusters on localhost (they use ports 7000, 7080, 7101-7110 and 18081, write under `/tmp`, and need `python3` and `curl`; do not
run them next to a real swarm on the same ports):

| script | what it checks |
|---|---|
| `tests/autogrow_demo.sh` | a standing run grows the model twice by itself (the weights match the same operations on one machine bit for bit), the grown swarm answers like the grown model, and with too little room it does not grow and says why |
| `tests/node_demo.sh` | one kind of node: a swarm created by `node --new` alone (no `cluster-init`, no `master`), every node shows the dashboard and gives the same answers, `ask` / `chat` through any node, the creating node killed and restarted, everything stopped and ONE other node resuming the swarm |
| `tests/standing_demo.sh` | a standing run (`--steps 0`): stops cleanly on SIGTERM with weights identical to single-process training, picks up files added to the corpus directory, survives three of four workers being rebooted |
| `tests/failover_train_demo.sh` | the trainer survives the death of the master and an election without being restarted; weights identical; the new leader sees the latest published version as the live one |
| `tests/chain_demo.sh` | chained steps (workers pass activations on themselves): weights bit-identical to single-process training for 1, 2 and 4 micro-batches and with `--dp 2`; the trainer's network traffic is several times smaller than with relaying; a worker killed mid-run still ends identical |
| `tests/servetrain_demo.sh` | serving while training: request streams run for a whole distributed run without one failing; every answer is bit-identical to the single-process model of the version that served it; long requests stay on the version they started on; a killed trainer leaves the swarm serving and a restart completes the run identically |
| `tests/election_demo.sh` | workers find the swarm with no `--master`; the master is killed and a worker takes over (identical answers); the old master does not depose it; a gateway keeps its address across the failover; a worker refuses a stale-term command; a frozen leader is replaced and steps down; a worker away during training comes back and its outdated shards are repaired automatically |
| `tests/microbatch_demo.sh` | micro-batch pipelining: weights bit-identical for 1, 2, 4 micro-batches and to single-process training; faster |
| `tests/dp_demo.sh` | data parallelism (`--dp 2`): bit-identical to single-process `train --dp-groups 2`; refused without enough replicas; faster |
| `tests/budget_demo.sh` | the write budget: snapshots are deferred when a worker's budget is used up, the trainer backs off, the result stays bit-identical, the count survives a restart |
| `tests/ramstate_demo.sh` | RAM-resident training state: far fewer bytes written to disk than per-step commits, and a reboot of every worker (or of most of them) still ends with weights identical to single-process training |
| `tests/join_demo.sh` | workers started with only `--master` and quotas: random IDs, free ports, identity survives a restart, a shared data directory is refused |
| `tests/swarmgrow_demo.sh` | grow a running swarm (2 blocks, wider MLP): identical answers, replicas repaired, training continues and ends bit-identical to the same operations on one machine |
| `tests/growth_demo.sh` | grow a model and its checkpoint: identical generation, the grown run resumes and its next loss is bit-for-bit the old model's, it keeps training; the source is untouched |
| `tests/determinism_demo.sh` | training at 1, 3 and 16 threads gives identical weights (and fails on a crash or an untouched model) |
| `tests/resume_demo.sh` | a training run killed between checkpoints resumes and ends with identical weights; damaged / mismatching checkpoints are refused |
| `tests/dtrain_demo.sh` | distributed training equals single-machine training bit for bit (loss curve and a fingerprint of all weights); every replica identical incl. optimizer state; also with a worker killed mid-training and with the trainer killed and restarted |
| `tests/pipeline_demo.sh` | the swarm answers exactly like one process; a worker is killed in the middle of a 3,000-token generation and the answer is unchanged |
| `tests/cluster_demo.sh` | 1 master + 10 workers: kill workers, watch self-healing, restart one, change the replication factor live |
| `tests/import_demo.sh` | train locally, `push`, identical answers; maintenance gate; worker kill; full restart |
| `tests/ramsplit_demo.sh` | dynamic RAM split under 8 and 24 concurrent sessions, quota never exceeded |
| `tests/tier_demo.sh` | RAM tier versus disk tier on a 455 MB model (about 2 minutes, ~1 GB under `/tmp`) |
| `tests/batch_demo.sh` | continuous batching (opt-in): correctness and throughput |

## Troubleshooting
- **`pipeline unavailable: no live node holds a fresh copy of shard ...`** - not enough live workers, or the shards are not created/replicated yet.
  Check `ctl ... status`: wait for `GREEN`, or start more workers (you need at least as many as the replication factor).
- **A worker shows address `127.0.0.1` and requests fail** - you forgot `--host <its real address>` on a multi-machine setup.
- **`master refused: name '...' is already in use`** - another live worker already uses that identity (a data directory copied to a second machine, or the same `--name`). Give the second worker a fresh `--dir`.
- **`another worker is already using DIR`** - a worker is running on that directory; a second one on this machine needs its own `--dir`.
- **HTTP 503 `model update in progress`** - a `push`, a growth or a training run that could not keep its state in RAM (`--no-ram`) is in progress (or was
  interrupted). It clears when the run ends. After a crash, run the same `dtrain` command again (it resumes and finishes cleanly), or run `push` again.
- **`training stopped: ...`** - the trainer gave up after its retries (for example too few live workers). The model is consistent at the last
  committed step; fix the cause and run the same `dtrain` command again.
- **`cannot start: shards are at different optimizer steps`** - a previous run was killed in the very middle of its commit and the staged
  update is gone. Restore a saved model with `push` (see `pull`) and train again.
- **`quota exceeded`** - raise `--disk` (add `--force-quota` above 8G) or add workers; the model needs `size x replication` in total.
- **`bind/listen` or `Address already in use`** - another process uses that port; choose different `--port` / `--http` values.
- **`model config mismatch` on push** - the local model's dimensions differ from the cluster's; recreate one of them with the same `--d --layers --heads --ctx --ff`.

## Security
**There is no authentication and no encryption** on the master's API, the control port or the worker ports; anyone who can reach a
port can read the model, replace its weights or stop the service. By default everything listens on `127.0.0.1` only. Use a trusted private
network, a VPN or SSH tunnels, firewall the ports, and never expose them to the internet in this state. The LAN announcement lets anyone on
the network find a master and join it as a worker; switch it off with `SWARMLLM_BEACON=off` where that is not what you want.
Every node also opens the model's API (a gateway; `/admin/` is refused) where the node listens: on a node that listens on the network, anyone who can reach that port can use the model.
The API is the one thing meant to be open; it is not yet rate limited (see the fair-use budget in the roadmap).

## Project layout
    src/            header-only implementation
      model.hpp       transformer, forward/backward, KV cache, AdamW        gemm.hpp / parallel.hpp   AVX-512 kernels, thread pool
      master.hpp      registry, placement, self-healing, routing, status    worker.hpp                shards, sessions, quotas, compute
      ramtier.hpp     RAM tier (eviction policy, prefetch)                  weight_store.hpp          shard file format
      server.hpp      HTTP API (Anthropic + OpenAI)   dashboard.hpp  /ui   net.hpp, json.hpp         networking, JSON
    tools/main.cpp  the `swarmllm` command-line program
    tests/          unit tests and cluster scenario scripts
    scripts/        local-cluster.sh (a swarm on one machine)
    docs/DESIGN.md  design, measurements, roadmap

## License
MIT. See [LICENSE](LICENSE).
