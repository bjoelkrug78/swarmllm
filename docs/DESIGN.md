# swarmllm - design, measurements and roadmap

This document is the "why and how well" companion to the [README](../README.md) (which is about setting things up).

## Goal
Thousands of machines, each with terabytes of disk, cooperating on ONE giant model over LAN or internet - **training and
inference both distributed**, the model able to grow by adding nodes. It does not have to be fast; it has to scale, survive
nodes coming and going, and be able to train itself.

## Architecture
- **Master** (one per cluster): registry, shard placement, self-healing, pipeline routing, public HTTP API, dashboard. It holds
  no weights. Its state is one small file (`master.txt`: model config, replication factor, seed, which shards exist, cluster
  name); node membership is rebuilt from heartbeats.
- **Workers** (many, joinable/removable): own a directory standing in for their disk, with a disk quota and a RAM quota. They
  heartbeat their shard inventory and tier statistics once a second, copy shards peer to peer, and execute layers.
- **Shard** = unit of storage, replication and compute: one transformer layer (`l<i>`), the embeddings (`emb`) or the output head
  (`head`). On disk a shard is one self-describing file (header, tensor table, page-aligned fp32 tensors) plus a version.
- **Replication** (RAID-1 style, R=2 default, changeable on a live cluster): the master keeps R *fresh* copies of every shard on
  distinct nodes. A reconciler loop issues `INIT` (create a shard), `FETCH` (peer-to-peer copy from a fresh holder) and `DROP`
  (surplus) to converge. Health: green (every shard has R fresh copies), yellow (degraded but readable), red (a shard has none).
- **Inference**: each generation is a *session*. The master plans a route (a node per run of consecutive shards - one network hop
  per run) and keeps it for the session. Workers keep the **KV cache** of their layers per session, so decoding sends one token and
  each layer computes one row. If a hop fails the master re-plans onto other replicas; their caches are cold, so the step restarts
  as a full prefill - nothing is lost and the answer is unchanged. Absolute position embeddings cannot slide, so a full window keeps
  its newest ctx/2 tokens and re-prefills (the local model and the cluster use the same policy and therefore agree exactly).
- **Versions and weight updates**: every shard has a version. `push` writes a new version to every node holding a copy while the
  master keeps the model out of service (HTTP 503). It resumes only when every shard has a live copy and ALL shards are at one
  version, judged on heartbeats received *after* the update (a stale view would make the check meaningless). A training run that keeps its
  state in RAM needs no such gate: the model is served at published versions meanwhile (see "Training and serving at the same time").
- **Numerics contract**: every matrix element is one sequential fma chain over k, independent of the kernel, the thread count and the
  batching. So cached == recomputed == pipelined == batched, bit for bit (all tested).
- **Observability**: `ctl status|watch`, `/status` JSON, browser dashboard `/ui`, per-request log.

## Compute hierarchy
1. *Cores in a CPU*: one persistent thread pool per process, AVX-512 kernels (packed 8x32 register-tiled GEMM for prefill/training,
   streaming kernel for decode), attention heads in parallel. A scalar fma fallback gives the same bits without AVX-512.
2. *Worker nodes*: pipeline parallelism over layers; replicas also spread concurrent sessions.
3. *Dedicated hardware as workers* (future): anything that speaks the worker protocol (`HELLO RUN RUNB GET PUT FETCH DROP END INIT`)
   is a worker. Still needed: capability advertisement (device type, dtypes, measured speed) for placement, quantized shard formats,
   and tolerance-based equivalence tests across different hardware.

## Memory hierarchy (per worker, each tier with its own quota)
- **Disk** (`--quota`): the complete set of shard files this node stores.
- **RAM** (`--ram`): resident shard weights + KV caches. The split is dynamic: weight capacity = RAM quota - scratch reserve - KV in
  use; KV may use at most `--kv-max` (50%) of the quota. When KV space is short, sessions wait briefly (backpressure) or the least
  recently used idle session is dropped and re-prefilled on demand.
- A miss reads the whole shard from disk into owned memory and drops the kernel page-cache copy, so RAM use is exactly what is
  accounted and a miss really costs a disk read.
- Eviction policy `scan` (default) evicts the shard whose next use is farthest away in the cyclic layer order (Belady for cyclic
  scans); `lru` is the worst case for that pattern (every access misses once the working set exceeds RAM). Look-ahead prefetch
  (`--prefetch`) is opt-in because it did not help (see below).

## Distributed training
`swarmllm dtrain` trains the model across the workers and produces **exactly the weights single-machine training produces** with the same
data and seed.

Scope of the claim. What is distributed is the *model and its state*: layers, gradients and optimizer state live on different nodes, are
computed where they live, and are replicated. That is model (pipeline) parallelism and is what allows training a model larger than one
machine. Throughput: a step used to visit the hops one after another, so one worker computed at a time. Now **micro-batch pipelining** (`--microbatches N`)
cuts the batch into groups of sequences that enter each hop in order, one behind the other, so the hops overlap; every worker still sums its gradients over
sequences in the single-process order (forward passes are stateless and each hop's backward calls pass through a per-hop turnstile), so the weights are
bit-identical for any N. **Data parallelism** (`--dp G`) gives each of G groups of sequences its own route over *different* replicas of every shard; their
partial gradients are added in group order (`TGRADGET` / `TGRADADD`). That order is the canonical definition of data-parallel training and
`swarmllm train --dp-groups G` computes it on one machine, so the distributed result stays bit-identical to a single-process reference (a different sum
order than plain training, hence different last bits from `--dp 1`). The norm, stage and commit phases run on all workers at once (stage calls must not hold
a worker's training lock while they send to replicas: two primaries that replicate each other's shards would deadlock). What remains: the trainer is a
*central coordinator* that holds the data and samples the batch (activations no longer pass through it: **chained steps**, below), every step ships
each shard's *gradient* (1x the weights) to every replica, which runs the same deterministic AdamW update itself - it used to ship the complete new state
(weights plus both moments, 3x), and both the primary and the replicas now call one function, so they cannot differ (`TSTAGEGRAD`) - and everything has been run with all processes on one machine on models up to 4.9M parameters. Making
the claim stronger still means running it on real machines and a model that does not fit one machine. A step that fails is redone and gives the same result. (Tested: `tests/dtrain_demo.sh`.)

One optimizer step (steps 2-4 as the trainer-driven relay does them, `--no-chain`; the default chained form follows below):
1. The trainer samples the batch as a pure function of (seed, step), so any step can be repeated or resumed.
2. **Forward** through the route's hops (`TFWD`); the trainer keeps each hop's input.
3. **Last hop** (`TSTEP`): head forward, cross-entropy, head backward, then backward through its own layers. It returns the losses and
   the gradient at its input.
4. **Earlier hops** (`TBWD`) recompute their forward pass from the stored input (activation checkpointing: workers keep nothing per
   batch), run backward, and accumulate gradients in a local buffer.
   **Chained steps (the default).** The trainer sends a micro-batch's tokens and targets to the *first* hop only (`TCHAIN`) and gets the per-sequence losses
   back. Each hop runs its forward pass, hands the activation to the next hop itself (a nested call; no lock is held while it waits), keeps its own input (it
   lives in the call's frame, so nothing is re-sent for the backward pass) and, when the answer comes back - the losses and the gradient at the next hop's
   input - recomputes and runs its backward pass; its own reply is again "losses + gradient at my input". So one call per micro-batch carries the whole
   forward and backward through all hops, and the trainer relays nothing. The order of the micro-batches is kept by turnstiles that now live on the workers
   (per data-parallel group and hop: forward entries in micro-batch order, backward entries in micro-batch order), which is what keeps every gradient sum in the
   single-process order, so the weights stay bit-identical for any number of hops, micro-batches and groups. Failures: an error comes back as `@node: reason`
   (the node that actually failed, however deep in the chain), so the trainer blames the right worker; the first chain to fail declares the attempt dead on
   every worker (`TABORT`), because a chain parked at a turnstile behind the failed one would otherwise wait forever; and every chain carries an attempt
   number (`TZERO <attempt>`), so a chain that outlives its attempt cannot add to the gradients of the next one.
   Measured (`tests/chain_demo.sh`, 4 workers = 4 hops on one machine, d=64, 40 steps of batch 8 x ctx 32): the trainer's network traffic over the run drops
   from 37.0 MB to 0.24 MB (**153x less**; what is left is the tokens and targets, the losses and the small control calls: zero, norm, stage, commit); the
   weights are bit-identical to single-process training for 1, 2 and 4 micro-batches and with `--dp 2`; the speed on one machine is the same or slightly
   better (10.4k / 11.6k / 12.5k tok/s for 1 / 2 / 4 micro-batches against 11.1k with relaying, 2 micro-batches), since loopback bandwidth is no
   bottleneck - the point is that the trainer's link no longer is one when the workers are on other machines. A worker killed in the first or in the last hop
   (the failure has to travel up the whole chain) costs one retried step, the right worker is blamed, and the final weights are identical.
5. **Gradient norm**: every worker reports the sum of squares of each of its gradient tensors (`TNORM`); the trainer adds them in
   tensor-name order and derives the clipping scale.
6. **Update**: each shard's primary computes the AdamW update and *stages* it (`TSTAGE`) as `*.next` files on itself and, as one bundle
   (weights + optimizer state), on every replica (`TSTAGEPUT`). When everybody has it, all nodes *commit* (`TCOMMIT`): a rename and a version
   bump. Nothing is visible before the commit.

Safety rules:
- Every training call names the shard versions it expects; a stale replica refuses instead of computing with old weights.
- A node never installs an older or equal version over what it has, and a staged update is only committed on top of the version it was
  based on. (Without these, the master's repair `FETCH` of a replica it believed stale overwrote newer weights, found by the first test run.)
- While a weight update (training or `push`) runs, the master does not repair existing shards: the updater owns the versions.
- The optimizer state (AdamW moments and the step number) is stored next to each shard and travels with it, so replicas, repairs and
  failover keep it. Its step number is what a restarted trainer resumes from.
- Failure before the commit: abort everywhere (`TABORT`), re-plan on other replicas, redo the step with the same data. Failure during the
  commit leaves some nodes one version ahead; those are the only copies the next plan uses, the others are refreshed from them. A trainer
  killed in the middle of the commit loop is detected at the next start: if the staged updates still exist the commit is finished, otherwise
  the trainer refuses to continue on a torn model.

Determinism (what makes "identical" true): every matrix element is one sequential fma chain; gradients accumulate per tensor in sequence
order; the global norm adds per-tensor sums in name order; and every numeric helper both paths use exists as ONE compiled function. The last
point was learned the hard way: the learning-rate function was inlined at two call sites, `-ffast-math` rounded the two copies differently by
one bit, and single-machine and distributed training drifted apart after step 47. Bisecting by fingerprint (identical gradients through step
47, different weights after the update) found it.

Limits: forward passes are computed twice (recompute); every hop holds its input for the micro-batch in flight (with `--no-chain` the trainer holds all of
them); data parallelism needs as many replicas as groups (otherwise the replicas are just for redundancy); the model is out of service while training only
for a run that cannot keep its state in RAM (see "Training and serving at the same time"); a replica costs about
3x the weights on disk (weights + AdamW state) plus a staged copy in flight; the toy model trains at ~1,600 tokens/s across the swarm versus
~15,000 on one machine because each step crosses the network several times; all workers are assumed to run the same build.

Measured (4 workers, replication 2, 183k-parameter model, 200 steps, batch 4 x 32): all 200 loss/gradient-norm/learning-rate lines and the
final weights are identical to single-machine training; every replica holds identical weights and optimizer state; the trained swarm
answers like the trained local model. A worker killed with `kill -9` at step 39 cost one retried step and the same final weights. A trainer
killed after step 52 resumed at 53 and ended with the same weights.

## Measured
Simulation on one shared 144-core machine; absolute numbers are not representative of a real cluster.
- GEMM: 140-167 GFLOP/s on one thread (the old OpenMP kernel: 123 on 144 threads); 900-990 on 8 threads; decode shapes are
  memory-bandwidth bound (~20 GB/s per thread, ~85 GB/s on 8).
- Serving an 8-layer d=128 model: cluster ~650 tok/s, single process ~1,900; one pipeline hop 0.25 ms of which 0.11 ms is worker
  compute. Training the 234k-parameter model: ~10,000 tok/s.
- Single-process training of a 4.9M-parameter model (d=256, 6 layers, 8 heads, ctx 256, batch 8, 16 threads): **1,284 -> 10,819 tok/s** (8.4x)
  after a profile-driven pass; the loss curve is unchanged to the printed digits and the trained weights are identical for any number of
  threads (`tests/determinism_demo.sh`). Where the 1,284 tok/s went: attention backward 44% of a step (serial inner loops, 8 of 16 threads),
  transposed operand copies in the GEMM wrappers 22%, scalar GELU a third of the forward+backward elementwise time, fresh multi-MB
  activation allocations that page-fault and serialise the pool, then Adam / RMSNorm / residuals on one thread. Single-thread speed is 1,890
  tok/s, so 16 threads give 5.7x. What is left per step is mostly GEMM time (about 35% at ~40% of peak) and attention (about 20%).
- Distributed training speed (the same 4.9M-parameter model, d=256, 6 layers, ctx 64; 4 workers, R = 2, all on this one machine, 4 threads each). A step of
  a batch of 8 took ~570 ms (876 tok/s) while every phase visited the workers one after another. Running the update phases (norm, staging with replication,
  commit) on all workers at once: 1,531 tok/s. Micro-batch pipelining on top (4 micro-batches entering each hop in order): ~1,680 tok/s at batch 8 and ~3,300
  tok/s at batch 32, where the fixed update phase (about 90-180 ms) is amortized; forward+backward alone got ~1.5x faster. Data parallelism needs workers beyond
  what one pipeline already keeps busy: with 4 workers two groups gave +10% at batch 32, with 8 workers they raised ~4,000 to ~5,300 tok/s (1.33x). Shipping the
  gradient (1x) instead of the new state (3x) to the replicas cut the stage phase from about 130 to about 100 ms and lifted two data-parallel groups to ~5,700 vs
  ~4,000 tok/s (1.42x) with 8 workers; the update phase is still the largest fixed cost of a step. All results are bit-identical to
  single-process training (`tests/microbatch_demo.sh`, `tests/dp_demo.sh`). Single-machine numbers: real machines add network latency and bandwidth.
- Killing a worker in the middle of a 3,000-token generation gives byte-identical output (one recovery).
- `push`: the cluster answers exactly like the trained local model, also after killing a worker and after a full restart.
- Dynamic RAM split (100 MB quota, 12-layer d=512): weight capacity 87.5 MB idle (a fixed 3/4 split would give 62.5), 37.7 MB with 24
  concurrent sessions (KV 49.8 MB), back to 87.5 MB afterwards; capacity == quota - reserve - KV in every sample; weights + KV
  peaked at 87% of the quota; all 32 answers identical to a single process even through 87 forced re-prefills.
- RAM tier (455 MB model, 4 workers, disk quota 1280 MB each, 40 tokens):

| worker RAM quota | tok/s | RAM hit | disk read / token |
|---|---|---|---|
| 1 GB (everything fits) | 18.1 | 100% | 0 |
| 160 MB (disk:RAM 8:1), `scan` | 2.8 | 43% | 259 MB |
| 160 MB, `scan` + prefetch | 2.8 | 63%* | 304 MB |
| 160 MB, `lru` | 1.8 | 0% | 455 MB (the whole model, every token) |

  An 8:1 ratio costs ~6x throughput because every token scans more weights than fit. (*prefetched hits count as hits.)
- Continuous batching (`--batch`, opt-in): answers are bit-identical but it is NOT a win here - model in RAM: 73 vs 97 tok/s
  aggregate (batches run in lockstep and lose the free overlap between workers); disk-bound: identical (concurrent sessions
  already share each disk load through the RAM cache). It only engages when a hop costs >= 0.6 ms of worker compute.

## Training and serving at the same time (built for one pool of replicas; separate pools are not)
Without this, `dtrain` would have to put the master into maintenance (HTTP 503): a step rewrites the shards one after another, so a request that ran
through the pipeline at that moment would pass layers of two different versions, and every KV cache computed on the old weights would be wrong. What is
built instead uses the RAM-resident training state ("Write endurance"): while a run keeps its working state in the workers' RAM, **the files on disk do
not change**, so they can be served, and the trainer publishes new versions by writing snapshot sets.

- **Epoch = a model version.** Every shard's version goes up by one per optimizer step, so a version names one consistent model. A worker can serve
  shard S at version E if its live disk copy has exactly that version or it holds the snapshot set of it. Workers report both in their heartbeat
  (`shard version` for the live copy, `shard@version` for each complete set), and the cache of weights is keyed `shard@E`: a given key never changes
  its content, so a training step does not throw the served model out of the cache (the training state has its own key, `shard#t`).
- **Publish.** A snapshot (every `--snapshot-every` steps, and the final one) *is* the publication: each replica writes its own set, so every replica of
  every shard can serve it and nothing has to be copied. The master computes the **served epoch**: the newest version for which every shard has a live
  node that can serve it. New sessions start there; the first one is the version the run started from, so the model never stops answering.
- **Pinning.** A session is pinned to the epoch it started on: its route consists of nodes that can serve that version, the epoch is sent with every
  `RUN`/`RUNB` (sessions on different epochs are never batched together) and the worker refuses a step at another epoch than its KV caches belong to.
  A long generation therefore finishes on the version it began with while new requests already get the next one. If its version vanishes (a node
  died, a set was deleted) the master re-plans onto the current epoch and re-prefills, the same recovery as for a failed hop.
- **Retention.** The trainer keeps the previous snapshot as well (`TSNAPGC`), a set younger than 30 s is never deleted (the master's view of a worker is
  a heartbeat old, and snapshots can come faster than that), and a worker never deletes a set that one of its sessions is pinned to; such leftovers go as
  soon as the sessions end. A worker asked for a version it no longer holds answers `noepoch <shard> <version>`: the master corrects its view and plans
  around it (it is not a failure of the node).
- **Switch back.** At the end of the run the final snapshot is restored as the live copy (`TRESTORE`), then the master leaves training mode (it waits
  for a heartbeat from every node and checks that all shards are at one version, like leaving maintenance) and only then are the sets deleted.
- **What the master does meanwhile.** Repair (copying replicas, dropping surplus ones) is paused: a copy would read a worker's RAM state. Growing is
  refused. If the trainer stops reporting for 10 minutes (it died) the master leaves training mode by itself and serves the disk copies - the version the
  run started from - until a new run starts or the workers settle their RAM state to disk.
- **Visible.** `/status` has a `serving` block (`mode`: live, training or maintenance, and the `version` being served; the dashboard shows it), each node
  lists its `snapshot_sets`, the recent requests show the version they were computed with, and every non-streaming API response carries
  `"swarm": {"version": V, "moved": n}` (n > 0: the request had to be moved to another version while it ran).
- **Not covered / limits.** A run that cannot keep its state in RAM (`--no-ram`, a worker without tmpfs) still takes the model out of service. The
  served version lags the training step by up to one snapshot interval plus a second or two. Serving and training run on the SAME workers, so on one
  machine this shows correctness, not a speed benefit. A node that holds neither the live copy nor a set of the epoch is not used for it, so while a
  node is down its shards have one replica fewer for new epochs.

What it costs in disk space per replica during a run: the live copy (3W: weights and optimizer state) plus up to two sets (3W each; more when snapshots come
faster than every 30 s) = 9W, instead of the 6W of an ordinary RAM-resident run; in RAM the training state (3W) as before.

**Tested** (`tests/servetrain_demo.sh`, all on one machine): three request streams and a stream of 400-token requests run against a 4-worker swarm for a
whole 200-step run with a snapshot every 25 steps. No request fails or gets a 503; the master is never in maintenance mode; **every answer is bit-identical
to the answer of a single-process model trained for exactly as many steps as the version that served it** (1,600+ answers checked); long requests finish
on the version they started on, also when a newer one is already served; the served version never goes back; the final weights are identical to
single-process training; the snapshot sets are cleaned up. Second scenario: the trainer is killed (`kill -9`) in the middle - the swarm keeps serving the
last published version, then falls back to the disk copies after the silence timeout, a restarted trainer completes the run and the weights are again
identical; no request fails on the way.

**The fuller idea (not built): separate pools.** Part of the swarm trains while the rest serves a frozen snapshot, and finished results are published to
the serving part. It would use two replica roles per shard: a *serve* replica holds weights only (W) and never changes within an epoch; a *train*
replica holds the working weights plus the Adam state (3W), each role repaired within its own pool and a node able to change role. Publishing means
serve replicas `FETCH` the weights-only image of each shard peer to peer (a replica that has it seeds the others) and the master routes new sessions to
the epoch only when every shard has R_serve fresh copies of it. Failures stay in their pool (losing training nodes does not touch serving). 2 serve + 2
train copies is "4x redundancy" in copies but 2W + 2 x 3W = **8W** in bytes against 2W today; cheaper variants: one train replica plus a periodic
checkpoint (5W), or the optimizer state on the primary train replica only (6W; losing it restarts Adam's moments from zero, a hiccup rather than a loss).
`(R_serve, R_train)` would be a policy knob. The second train copy is not wasted: with R_train = 2 the replicas can be **data-parallel workers** (built:
`dtrain --dp`). A **gate** would evaluate a candidate epoch on validation data before publishing, so a run that diverges never reaches users, and
rolling back would mean re-publishing an older epoch that is still kept. What is built is the epoch machinery (versions, pinning, publication by
snapshot, switch); pools, the gate and weights-only serve replicas are the missing part.

## The volunteer worker (SETI@home style) - design, partly built
Target: someone installs the worker and runs
`swarmllm worker --master HOST[:PORT] --disk 500G --ram 16G --threads 8`
and that is all. The master has every knob and tells the worker the rest when it connects (model shape, which shards, cache policy, batching,
heartbeat rate).

- **Identity is a random 128-bit ID**, generated on the first start and stored in the worker's data directory (a restart keeps the identity and
  therefore its shards). There is no name to choose; the dashboard shows a short prefix, and the master can attach a label to an ID. Later the ID
  can be the hash of a public key the worker generates on first start: the worker signs its hello, so the same value is also its login and nobody
  can impersonate it.
- **Automatic**: data directory (`~/.swarmllm/<id prefix>`), listen port (the OS picks, the worker advertises it), advertised address (the one the
  OS used to reach the master), reconnect with backoff, resuming with the shards already on disk, low CPU priority so a volunteer's machine stays
  responsive, a free-space floor so the quota can never fill the disk, and a clear refusal when a quota is too small to be useful. The master
  prints the exact join command (with its own address) when it starts.
- **Built** (`tests/join_demo.sh`): `swarmllm worker --master HOST --disk .. --ram .. --threads ..` is the whole interface. The worker makes a random
  128-bit ID on first start and keeps it in its data directory (`~/.swarmllm/worker` by default; a restart is the same node), picks a free port,
  advertises the address its OS uses towards the master, runs at low priority (`--nice 10`), and refuses to share a data directory with another
  worker. Tables show the first 8 characters of the ID. The master prints the exact join command and the dashboard URL when it starts.
  `--name` still exists as an optional readable label for simulations. **Not yet**: the master pushing settings to the worker when it
  connects (the cache policy and the 8 GB / 1 GB test-phase caps are still worker flags), a free-space floor so a quota can never fill the
  disk, the ID as a public-key hash, outbound-only connections.
- **The real obstacle is reachability.** Today the master dials the workers (and workers dial each other for replication and pipeline hops), so a
  worker must be reachable. That works on a LAN and fails behind a home router. The fix is *outbound-only workers*: the worker keeps one
  outgoing connection to the master and all requests to it ride that connection; worker-to-worker copies go direct when both ends are
  reachable and through a relay (a reachable worker, or the master) otherwise; the master classifies nodes with a connect-back probe. This is
  the next big step, and needs a real multi-machine test.
- **Also needed for volunteers** (shelved, in this order): admission (a join token inside one "join link", so it is still one argument),
  placement that accounts for uptime (volunteers disappear every day: R = 2 is too thin, erasure coding for cold shards), auto-update and
  running as a service, and verifying results from machines nobody controls (redundant compute).

## Without a central master - options (design, not built)
What the master does today: (1) membership, learned from heartbeats; (2) placement and repair (the reconciler); (3) routing of requests through
the pipeline; (4) the public API and dashboard; (5) the model's few durable facts (config, replication factor, seed, which shards exist) and the
version gate while weights are written. Two things make removing it cheaper than it looks: its durable state is one tiny file and everything
else is *soft state re-learned from heartbeats within seconds*, so a replacement can take over quickly; and **only writes need agreement** -
which model version is current and who may change it. Serving and repair can be eventually consistent.

| option | removes | what stays | volunteer setup | scale | effort |
|---|---|---|---|---|---|
| **A. Any node can be the master**: nodes hold a copy of the tiny state; when the master stops answering they elect one (term number + majority, Raft-style, for this one small state) and the winner starts the master role in-process | the fixed machine, the single point of failure | a leader, but any node | unchanged (a join link) | hundreds to ~2k nodes (then delta/hierarchical heartbeats) | small-medium: the master is already a library class |
| **B. Gateways anywhere**: any node, or a thin process on a user's laptop (`swarmllm gateway`, local API on :8080 for Claude Code), keeps a membership view, plans its own routes and pins its sessions | the API and routing bottleneck | placement and versions stay with the leader | none | - | small |
| **C. Gossip + deterministic placement**: SWIM-style gossip for liveness; every node computes who holds shard S by weighted rendezvous hashing of (S, node ID); each node repairs its own duties | the repair leader, the registry | agreement on versions (D) | a join link or a LAN beacon | 10k+ | large (reconciler rewrite; views are only eventually equal, so transient over/under-replication) |
| **D. Authority is a key, not a server**: shards named by content hash; a model version is a manifest of shard hashes plus the step, signed by the owner's key (or a trainer the owner certified); peers verify every shard by hash even from strangers; "current" = the highest valid signature | trust in a central authority; makes untrusted peers safe to copy from; replaces the maintenance gate by immutable epochs (the same objects as the train/serve epochs) | an offline key | the link carries the swarm ID (hash of config + owner key) | - | medium |
| **E. Bootstrap without a server**: a LAN beacon (multicast) so a node on the same network finds the swarm with no argument; a join link with a few peer addresses; volunteer "seed" nodes with stable names that only introduce and relay for nodes behind a NAT | the need to know a master's address | seeds are replaceable and hold no authority (BitTorrent trackers, Bitcoin DNS seeds) | none on a LAN | - | small (LAN) to medium (relays) |
| **F. Leaderless training**: today's trainer is already a client whose state (optimizer step, versions) lives in the shards, so a crashed trainer is replaced by running it anywhere. It needs mutual exclusion: a lease with a fencing token that shards check before accepting a commit (on top of the existing version guards). Asynchronous algorithms (local SGD / DiLoCo-style, gossip averaging) would remove even the synchronous trainer but give up bit-exact reproducibility | the coordinator | - | - | internet-scale training | lease: small; async: research |

What cannot go away, whatever the design: *agreement on who may change the model* (an owner key or a lease), a *way to find the first peer*
(a link, a LAN beacon, seeds) and, for nodes behind a router, *some reachable relay*. These shrink to a key, a link and volunteer relays -
nothing you have to keep running yourself.

Suggested path: **A + B + the LAN beacon first** ("no special machine": `swarmllm start` on any machine creates a swarm and prints a join link,
every node runs the same executable, a leader is elected automatically, a gateway runs anywhere), then **D** together with security, then
**C** when node counts or churn demand it. Tested on one machine with a swarm of 10 processes: kill or `SIGSTOP` the leader repeatedly while
serving and training; answers and trained weights must stay identical (the existing fingerprints), the stopped leader must step down on
seeing a higher term, and no two leaders may ever both accept a write (fencing by term).

**Built so far: A (elected master) and the LAN part of E (beacon)** - `tests/election_demo.sh`.
- Every heartbeat reply carries the leader's term and address, a roster (who is in the swarm, who is electable, who is alive) and, when the worker is
  behind, the master's durable state (`master.txt`, a few KB; every save is a new `seq`). Workers keep it in `<dir>/master-state`.
- A worker whose leader has been silent for 5-9 s (randomised, so nodes do not stand at once) becomes a candidate: term + 1, a vote request to every
  electable, alive node of the roster. One vote per node per term; a node that heard the leader in the last 3 s refuses (so a candidate with a
  hiccup cannot depose a healthy leader); a candidate whose state is older than the voter's cannot win. A majority of the roster's electable,
  alive nodes wins and starts `swarmllm master --term N --child` as a child process that dies with its worker. It re-learns the registry from
  the next heartbeats, announces itself (beacon and a `LEADER` message) and tells the previous leader to step down (`DEPOSE`, which a frozen process
  reads when it wakes).
- **Fencing**: every master-to-worker command is prefixed `@term`; a worker refuses a term older than the leader it follows. A master that sees a
  newer term in a heartbeat, or a `DEPOSE`, exits. A restarted master first looks for a live leader (beacon, then the peers it saved) and exits if
  there is one. A leader that sees fewer than half of its electable nodes alive issues no repair commands (it may be the isolated one).
- **Discovery**: the leader multicasts/broadcasts `SWARMLLM1 <swarm id> <name> <term> <control> <http>` every 2 s. A worker without `--master`
  joins the swarm it hears (only its recorded swarm if its directory has one); `ctl`, `push`, `pull`, `dtrain` and `swarmllm leader` use it too.
  Swarms are told apart by a random swarm ID made at `cluster-init`.
- **Built since**: trainer commands carry the term (a trainer that outlived a failover is refused and stops with a message; running it again resumes), and
  **gateways** (option B): `swarmllm gateway` and `worker --api-port` forward every connection to the current leader at the TCP level (streaming works, `/admin/`
  is refused by default), so clients keep one address across failovers (`tests/election_demo.sh`).
- **Not yet**: a trainer that survives a failover without being restarted (it would have to find the new leader and refresh its term); a majority of the electable workers must be alive for an election; no authentication (anyone on the network may join);
  the beacon stays in one network segment (internet: join link, seeds, relays are option E's other half); the durable state's `seq` increments
  on every save, including version bumps while training, which is more replication traffic than needed (versions are soft state and could be
  left out of it).

## One executable, one kind of node (built, except the portable build)
The principle (the user's): there is no difference between "worker nodes" and "the master". One executable, and every node is the same: it stores shards and computes, it can take
the master role, it shows the dashboard and it answers the API, so every node can be used to use the model. Built:
- **The master is a role.** Any eligible node can be elected leader and runs the master as a child of itself (`/proc/self/exe master --child`); there is no master machine.
- **The first node creates the swarm.** `swarmllm node --new NAME --d .. --layers ..` (the model flags of `cluster-init`) finds no swarm on the network, writes the swarm's state into its
  own directory and starts the master role at term 1, then takes part as a worker like any other. Every other node is `swarmllm node --disk .. --ram .. --threads ..` and finds the swarm
  by itself. No `cluster-init`, no `master` command (both remain for a dedicated coordinator). A random pause and a second look before creating keep two nodes started together from
  both creating a swarm; start the first one alone to be sure.
- **A node that holds a swarm's state resumes it.** Every node keeps the replicated state; one that finds nobody leading takes over after the usual silence (an election of one). After
  everything was stopped, any one node brings the swarm back and the others rejoin (`tests/node_demo.sh`).
- **Every node shows the dashboard and answers the API**: a gateway to the current leader on every node (on a free port the node remembers in its data directory, listening where the node
  listens: on this machine only when the swarm is local, on the network otherwise); the dashboard lists each node's own address. It is the same page everywhere and survives a failover.
  The one open question is policy, not mechanism: an API open on every node needs rate limits and, for training and administration, credentials (see "Fair use" and the roadmap).
- **Every node can use the model from the command line**: `swarmllm ask TEXT` (a raw continuation, streamed; `--chat` for a conversation turn) and `swarmllm chat`; they find a node on
  the machine or the swarm on the network. `/v1/completions` is the raw OpenAI-style endpoint a base model wants.

Still the goal: download one file, run it, and it adds itself to the swarm as a node. There is one binary (`swarmllm`: node, master role, trainer, CLI). What is missing:
1. **Zero arguments means "join"**: find the swarm (LAN beacon; a join link embedded in the download, in a file next to the binary or in
   `SWARMLLM_JOIN`), pick default quotas from the machine (a fraction of the free disk and of the RAM, half the cores), print them and ask
   nothing. Flags only override. Roles (storage, gateway, trainer, leader) are assigned by the swarm, not chosen by the user.
2. **A portable build with runtime CPU dispatch.** Today the build uses `-march=native`: this binary dies with an illegal instruction on a CPU
   without AVX-512. A distributable binary needs each kernel in AVX-512, AVX2+FMA and baseline versions, chosen at start. The numerics contract
   makes this delicate: results are bit-identical across instruction sets only if every kernel fixes its summation order independently of
   the vector width. The GEMM does (one fma chain per element). The newer GELU, attention and reduction kernels have portable fallbacks that are
   only *numerically close*, so a mixed swarm would give answers that differ in the last bits between nodes. Either rewrite those reductions
   with a fixed tree, or accept last-bit differences for inference and require one instruction set within a training pool.
3. Static linking so one file runs on any Linux distribution (macOS / Windows would need ports of the POSIX parts: mmap, flock, /proc).
4. Running as a service, restart after a crash, signed auto-update.
5. The identity (and later the key pair) is already created on first start; nothing to configure.

## Write endurance: keep the working state of training in RAM (built; the daily write budget is not)
Overwriting weights over and over wears SSDs, so the working state of training belongs in RAM and the disk should only receive snapshots.
- **Measured** on the enwik8 run (10.9M parameters, 44 MB of weights, weights memory-mapped): the OS wrote the weights back about every 14
  seconds, **~3 MB/s = ~270 GB/day** for a model that fits in a few MB of changes per step. The write volume is "model size / flush interval"
  regardless of how little changed, so it grows with the model. Single-process `train` now keeps the weights in RAM and writes them only at
  checkpoints and at the end: 0.04 GB instead of 0.22 GB in a 70-second test, the same weights bit for bit (`--mmap-weights` keeps the old,
  disk-backed behaviour for models larger than RAM). The log reports how much the process has written to disk.
- **Distributed training had the real problem** (fixed, see "Built" below). A committed step stages the bundle (weights + Adam m and v = 3W per shard) on disk on every
  replica and then renames it: R x 3W written per step. For a 1B-parameter model (W = 4 GB), R = 2 that is 24 GB per step, about 200 TB/day at
  one step per 10 s - an SSD would be dead within days. Nothing is lost for the small demo model; it has to change before real scale.
- **Built for distributed training** (`dtrain` default; `--no-ram` gives the old per-step disk commits; `tests/ramstate_demo.sh`):
  - A worker moves the shards it trains into a RAM-backed directory (`/dev/shm/swarmllm-<hash of its data directory>`, tmpfs only; if any worker cannot,
    none does and the run commits every step to disk, with a note). All file access goes through one `path()` function, so stage, commit, versions,
    replication and the heartbeat inventory work unchanged but write nothing to disk per step.
  - Every `--snapshot-every N` steps (default 100) and at the end, every worker writes its shards to disk as a **snapshot set**
    (`<shard>.s<step>.bin/.opt/.meta`, the meta written last: a set is complete only with it). Older sets are deleted only after every worker has written
    the new one. There is no two-phase commit to recover: a torn snapshot is just an incomplete set.
  - A restarted worker keeps its RAM state (tmpfs outlives the process; the RAM directory is keyed by the data directory and carries an owner marker, so
    it can only be adopted by the directory it belongs to). After a reboot the trainer **restores the newest snapshot every shard has** when the disk is
    behind it or some shard has no surviving copy of the newest step, and replays: the batch is a pure function of (seed, step), so the replay is
    bit-identical. If the survivors still cover every shard it simply continues from their RAM and heals the rebooted replicas.
  - A worker that sees no training for `--ram-idle` seconds (600) writes its RAM state to disk and goes back to ordinary files, so a worker that missed the
    end of a run cannot keep a stale RAM state.
  - Measured (demo model, 100 steps, 4 workers, R = 2): **459 MB written with per-step commits, 22 MB with the state in RAM and a snapshot every 25 steps:
    20x less.** The write volume is now (steps / snapshot interval) x 3W per replica instead of steps x 3W. Reboot of every worker and reboot of three
    of four workers (kill -9 and delete the RAM directory) both end with weights bit-identical to single-process training.
  - Costs and limits: the working set in RAM is about 6W per shard replica (live plus the staged update), so the trainable model size is bounded by the
    training nodes' RAM (at most 60% of a worker's `--ram` quota is used for it); while snapshotting the disk needs room for the baseline and two sets
    (about 9W); a total loss of RAM costs up to one snapshot interval of recomputation; Linux (tmpfs) only. **Also built**: the write budget below.
- **Design: disk for resting state, RAM for working state.**
  1. A *train* replica keeps weights, gradients, Adam state and activations in RAM; a step commit is an in-memory version change.
  2. Durability comes from **RAM replication** (R_train >= 2 on different machines) plus **periodic consistent snapshots**: after a committed
     step the trainer asks every worker to write its bundle for step S next to the live one, and only when every shard has acknowledged does it
     tell them to activate it - the staged-commit protocol that exists today, run every N steps (or T minutes) instead of every step. One machine
     failing loses nothing (its peer's RAM has the state); everything failing at once loses the steps since the last snapshot.
  3. **A write budget as a fourth quota** (built: `--write-budget`, `tests/budget_demo.sh`; the text below is the design, what is built follows it) next to threads, RAM and disk: each worker counts the bytes it writes per day and defers snapshots
     beyond its budget. The default comes from the media type (`/sys/block/<dev>/queue/rotational`): conservative on an SSD (for example 50 GB/day,
     under 3% a year of a 600 TBW consumer drive), generous on a hard disk. It is shown in the status. "Never wear out my SSD" is then a default,
     not something a volunteer has to configure.
  4. **Consequences for the roles** (see "Training and serving at the same time"): the trainable model size is bounded by the training pool's *RAM*
     (about 4W per shard: weights, gradients, m, v, plus activations), not by its disk; RAM-poor, disk-rich volunteers are better serve/storage
     replicas, which are written once per published epoch. The write budget also bounds how fast serving can follow training: refreshing a 500 GB
     share every hour would be 12 TB/day, so on an SSD node the publish interval is at least (share size / budget) - hard-disk nodes suit the big,
     rarely refreshed shards.
- **Built (the write budget)**: every worker counts the bytes it writes to its data directory in hourly buckets over a rolling 24 hours, persisted in
  `<dir>/writes.txt` (so a restart does not reset it). Deferrable writes (the periodic snapshots) are refused once the budget is reached; essential ones
  (repair copies, init, the final snapshot, restore, settling idle RAM state, growth) always happen and are counted. The default comes from the media type
  of the data directory (SSD or unknown 50 GB/day, HDD 500 GB/day, `0` = unlimited). The trainer reacts to a deferral by doubling its snapshot interval (up to
  8x) and halving it back after successes. Reported in the heartbeat and shown by `ctl status` and `/status` (`writes_24h_bytes`, `write_budget_bytes`).
  Not built: counting writes of other programs, and per-day budgets that follow a wear indicator (SMART) instead of a fixed number.
- Never written to disk, today or later: activations, gradients, KV caches. Other levers: larger batches (fewer optimizer steps per token),
  8-bit or bf16 optimizer moments, adapter-only fine-tuning (only megabytes change).

## Growing the model as resources arrive (design, not built)
The aim is a live model that starts small, trains from scratch inside the swarm, improves continuously and gets bigger as nodes join. (Loading a
model trained elsewhere with `push` stays as built but is no longer a goal; the swarm builds its own.) The size does **not** have to be fixed:
a transformer can be grown with *function-preserving operators*: the bigger model computes exactly what the smaller one did, and training then
puts the new capacity to use. The literature has the same idea under several names (Net2Net, progressive stacking, bert2BERT, LiGO; FLM-101B was
grown from 16B to 51B to 101B this way; LLaMA Pro adds identity-initialised blocks to a trained model; sparse upcycling turns a dense MLP into
experts).

| growth | what is added | why the function is unchanged | rolled out | exact in our numerics |
|---|---|---|---|---|
| **deeper**: a residual block anywhere | a layer shard with `wo` and `w2` = 0, norm gains = 1, `wqkv` and `w1` random, Adam state 0 | the block returns `x + 0` | one new shard, no pause | **bit-exact** (`x + 0` is exact) |
| **wider MLP** | extra rows of `w1`, extra columns of `w2` = 0 | the new neurons are multiplied by 0 | shard by shard | **bit-exact**: zero terms appended to the end of a fixed-order fma chain |
| **more heads** | needs an attention width separate from `d` (extra q/k/v columns, extra rows of `wo` = 0): **not available**, because here heads x head size = `d`, so more heads means a wider residual stream | - | - | - |
| **more experts** (mixture of experts, not built) | new expert shards (copies of an existing expert plus noise, or random) and router inputs; the router bias keeps them unused at first | no token is routed to them | new shards only | bit-exact while unrouted |
| **wider residual stream** (`d_model`) | zero-padded embeddings, extra rows and columns in every matrix, RMSNorm gains scaled by sqrt(d_new/d_old) | the padded dimensions stay 0 | **every shard at once** (one epoch switch) | ~1e-7, not bit-equal (the norm statistic is divided by a different d) |
| **longer context** | more position rows (absolute embeddings), or RoPE | old positions untouched | embeddings only | yes for old positions |

**Built (`swarmllm grow`, `src/grow.hpp`, `tests/test_growth.cpp`, `tests/growth_demo.sh`)**: deeper (new blocks anywhere, `--add-layers N --at POS`) and
wider MLP (`--ff NEW`), for a model directory and, with `--ckpt`, for a training checkpoint (weights, Adam moments, step), writing a NEW directory so the
source is never touched. The tests check that for every case the logits (full forward and KV-cache path), the loss and the gradient of every old
parameter are **bit-identical**, that the new blocks' output projections receive gradient at the first step while the weights behind them have exactly
zero gradient until those move, that Adam's moments are carried over, and end to end that a grown run resumes from its grown checkpoint and its loss at
the next step is bit-for-bit the old model's.

**Built for a running swarm** (`swarmllm ctl grow --add-layers N --ff NEW`, `Master::grow`, `tests/swarmgrow_demo.sh`): blocks are appended on top as new
shards created by the ordinary `INIT`, which now carries a version, a zero-projection flag and the optimizer step (so the new blocks have zero Adam
moments at the swarm's step and the trainer sees a consistent model); a wider MLP rewrites every block shard. The model is out of service (503) while it
runs. One fresh copy of each existing shard is prepared next to the live one (`GROWSTAGE`: grown weights and moments in `*.grow` files), and only when ALL
are ready are they committed (`GROWCOMMIT`, idempotent), so a failure before that changes nothing (`GROWABORT`). Every shard goes up one version (emb and
head only get the new number), the other replicas fall one version behind and the ordinary reconciler repairs them with `FETCH`: the same machinery that
repairs a worker that was away. The master's configuration and the grown-block flags are part of the replicated state, so an elected successor
continues correctly. Workers refuse to compute with a shard whose shape does not match the model (a replica that has not been repaired yet). The
test trains 10 steps on live workers, grows the swarm, and checks that it answers exactly as before, that every shard has its replicas again, and that
after 5 more steps the weights are **bit-identical** to the same operations on one machine (train, grow model and checkpoint, train on). Limits: blocks
can only be appended on top (shard names encode the position; inserting in the middle would need renamed shards), growth needs a finished training run (the
RAM state must have been settled), and a leader change or a worker crash in the middle of the commit phase needs the command run again.

Properties that make this fit the swarm:
- Depth, MLP and head growth are function-preserving **per layer**, so an old and a new version of a layer give identical outputs and growth can
  roll out shard by shard while the model serves; mixed versions are harmless. Only `d_model` growth needs a coordinated switch (with published
  epochs, see "Training and serving at the same time", it is just the next epoch).
- The zero-initialised output projections receive gradient immediately (the block's output feeds the loss), so the new capacity starts learning
  at the first step; the block's other weights follow one step later. New parameters get zero Adam moments, old ones keep theirs (copied into the
  new layout), and a short learning-rate re-warmup for the new parameters is sensible.
- Shards are self-describing (a file carries its tensor shapes) and every compute request already carries the model configuration, so workers are
  not tied to one shape. What is fixed today is the master's copy of the configuration, `shard_names()`, the trainer's plan and the KV-cache layout.
- The test is simple and strict: grow, then compare the logits with the old model bit for bit (depth, MLP, heads) or to 1e-6 (`d_model`), then
  continue training and check that the loss continues from the same value.

**What to decide early so growth stays cheap**: a fixed head size (say 64), so growth adds heads and never changes the attention kernels; a fixed
tokenizer (bytes today; a larger vocabulary would add embedding rows); a position scheme that does not cap the context (RoPE instead of absolute
embeddings); shard names that do not encode position (a layer list in the configuration, so a block can be inserted in the middle); and a
versioned architecture (an *architecture epoch* next to the weight version) in the master's replicated state.

**Which growth fits a swarm.** Storage grows with the number of disks that join, compute with the number of CPUs, and volunteer swarms have far more
of the first. Dense growth (deeper, wider) raises the compute per token as well; **mixture of experts adds parameters without adding per-token
compute**, so it is the axis for "more disks arrived". A sensible path: start with a small dense model (cheap, trains from scratch, and a small
model is also cheaper early in training), grow depth and MLP width in steps as compute allows (e.g. when tokens seen per parameter passes a target
of about 20, or the loss plateaus while resources are idle), and add expert layers for capacity-only growth. The leader can propose a growth step from
`/status` facts it already has (usable capacity against model size, idle nodes, loss history); it becomes a new architecture epoch.

Growing from scratch also needs **data that arrives continuously**: the corpus has to live in the swarm as replicated shards like the weights
(a data shard is just another shard), and every training worker has to sample from it deterministically (the batch is already a pure function of
seed and step).

## Fair use: a usage budget per node (design, not built)
Anyone who connects a node should be able to use the swarm's model for their own purposes, and **how much** should follow from **how much the node
gives**. Because the network's capacity is measurable, it can be divided: each node gets a budget of LLM tokens (prompt + generated) per unit of
time that is its share of what the whole swarm can serve. (Called a *budget* here, not "token bucket", to keep it apart from LLM tokens.)

- **Capacity C** = what the serving side can sustain, in tokens per second at the current model size and an acceptable latency. The master already
  records tokens per second over time, hops per second and the worker compute per hop, and each heartbeat reports threads, cores and load; what is
  missing is a short benchmark when a node joins (GFLOP/s, memory bandwidth), and the observed peak throughput to calibrate the estimate. With train/serve
  pools, C counts the serving pool only. A bigger model costs more per token, so C in tokens shrinks when the model grows (unless compute grows with it).
- **A part of the swarm's compute is reserved for training, so the budgets must add up to *less* than what the swarm can do.** Let K be the compute of
  the whole swarm and `f_train` the fraction reserved for training (a knob on the leader: high while the model is young, lower later, and bounded so
  that serving always keeps a floor). The serving capacity is then `C = (1 - f_train) * K`, and everything below - shares, welcome budgets, the guest
  reserve - is carved out of C, never out of K. Seen from one node it is a tax: a fraction `f_train` of what it contributes goes into training the
  shared model that everybody then uses, and the rest becomes its entitlement. Both sides are work-conserving: idle serving capacity flows to
  training (training is elastic and yields at a step boundary when requests arrive), and a pause in training lets the best-effort class use
  its share. With the train/serve pool split the reserve is simply a set of nodes (assigned until their verified compute adds up to about
  `f_train * K`); on a pool that both trains and serves it is a scheduling weight for training steps.
- **Contribution w_i** = the node's *verified* work, averaged over a window (a decaying average, in the spirit of BOINC's recent average credit): compute
  actually delivered, plus weights for storage held (per replica, since the model has to live somewhere), RAM and bandwidth. The weights are knobs on
  the leader. A storage-only volunteer with a big disk and a weak CPU still earns a share.
- **Share and budget**: `share_i = w_i / sum(w)`; entitlement `r_i = share_i * C * (1 - guest reserve)` tokens per second, as a budget that refills at
  `r_i` and may accumulate up to a cap (say a day's worth) so a node can burst. A small part of C (the guest reserve) belongs to guests and new nodes.
- **Guaranteed share, not a hard wall.** While the swarm is not saturated, a node may use more than its entitlement at low priority (idle capacity is
  wasted otherwise); when it is contended, requests are admitted by weighted fair queueing with the budgets as weights. A node over budget gets
  `429` with `retry-after` and rate-limit headers, which Claude Code and the SDKs already know how to back off on.
- **New nodes**: a small welcome budget so the node can try the model at once; its share then grows with verified contribution. This is also the
  answer to cheap identities: a random ID costs nothing, so an ID's share must come from verified work, never from the ID itself.
- **Verification is cheap here.** The numerics contract makes a hop's result bit-identical on every honest node of the same instruction set, so the
  leader can re-run a sample of hops on a second replica and compare bits: a node that claims work it did not do, or computes wrongly, is caught
  by a mismatch. Audits are the basis for crediting work from machines nobody controls.
- **Where it is enforced**: at the entry (the leader today, any gateway later), which needs to know *who* is asking: the node's identity, hence
  authenticated requests (the ID as a public-key hash, the key signs; see the security items). Gateways would hold short leases of a node's budget
  so the leader is not asked per request. Balances are slow state, replicated to the followers every few seconds; after a leader change a few seconds
  of usage may be forgiven or counted twice, which is fine. Who may *train* is a separate, privileged question (see the next section of the design
  on privileges): using the current model is open to every contributing node.
- **Visible**: `/status` and the dashboard would show per node its share, entitlement, used and remaining; responses carry the remaining budget.
- **Alternatives** considered: a credit ledger (earn by serving, spend by using, saved over time) is more flexible but needs a trusted, replicated
  ledger and invites inflation tricks, so start with shares; a flat limit per node is simpler but ignores contribution, which is the point.
- **Open choices**: tokens or compute units as the currency (prompt tokens are cheaper to compute than generated ones; a cost per token that
  depends on the model size and context keeps it honest), the averaging window, the size of the welcome budget and of the guest reserve, the
  weights for storage versus compute, and per-subnet limits against many cheap nodes.

## What breaks at scale (thousands of nodes, TB disks) - not built
1. **Control plane**: one master process, a full shard inventory in every one-second heartbeat, a sequential O(shards x nodes) repair
   loop, per-shard tables. Needs delta heartbeats, sharded + replicated coordination, deterministic placement (hash/CRUSH-style),
   failure domains, rate-limited repair and rebalancing. Options for removing the single master: see "Without a central master".
2. **Shard granularity**: a shard is a whole layer; at TB scale layers/experts must be split across nodes (tensor / expert
   parallelism) or paged below shard size.
3. **Sparse models** (only part of the weights active): MoE layers (router, experts as shards, top-k routing, load-balancing loss),
   data-dependent routing per layer, a frequency-aware cache policy (`scan` assumes every shard is used every token), per-shard
   replication by popularity, erasure coding for cold shards.
4. **Wide area**: latency per hop (pipelined micro-batches or asynchronous training), NAT traversal, bandwidth heterogeneity.
5. **Trust**: authentication/TLS, nodes you do not control (verify by redundant compute).
6. **Training** at scale: built for the small model (see above). It writes 3W per shard and replica on every step (see "Write endurance"). Missing: data parallelism across replicas, asynchronous or stale-tolerant variants for slow links, a sharded optimizer, activation storage for large batches, checkpoints to cold storage, and speed.

## Roadmap
Built so far (each with a test): vectorized training kernels, resumable training, distributed training with RAM-resident state, snapshots and a write budget,
serving the model at published versions while it trains, micro-batch pipelining, data parallelism and worker-to-worker activations, an elected master with a LAN beacon, gateways and fenced trainer commands, growth of models, checkpoints and a
running swarm, **one kind of node** (any node creates, joins or leads a swarm, shows the dashboard and answers the API; `ask` / `chat`), and the pieces of a swarm that trains itself: a trainer that survives
a change of leader, every published snapshot also made the live copy (hard links), standing runs (`--steps 0`: constant learning rate, a corpus directory, patience, clean stop). Next, roughly in the order they pay off:
0. **Autopilot** is complete as a mechanism: a standing run (`dtrain --steps 0 --grow`) trains for ever, survives a change of leader and the reboot of most workers, publishes every snapshot as the live version, picks up new corpus files and grows the model by a block whenever the disks have room (`tests/autogrow_demo.sh`). What it does not do yet: choose *what* to grow (depth only; a wider MLP or more heads are other policies), grow in the middle of the stack, or weigh the compute cost of a deeper model against the capacity it adds.
1. Distributed training that scales further: the data (not only the activations) fetched by the first hop instead of sent by the trainer, asynchronous variants for slow links.
2. Separate replica pools for training and serving (weights-only serve replicas, a validation gate before publishing); the fair-use budget per node with its training reserve.
3. Volunteer workers beyond a LAN: outbound-only connections, a portable binary with CPU dispatch, a free-space floor, master-pushed settings.
4. Scale-out control plane (gossip + deterministic placement), failure domains, rebalancing, checksums; signed content-addressed model versions.
5. Growth beyond depth and MLP width: blocks inserted in the middle (shard names must stop encoding position), then sparse (MoE) models and sub-layer sharding for capacity-only growth.
6. Privileges (using the model open to all contributing nodes; training, pushing and administration need an owner credential), security and WAN transport; dedicated-hardware workers.

The file signature inside weight files still reads "TINYLLM1" (the project's original name) so existing files stay readable.
