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
  version, judged on heartbeats received *after* the update (a stale view would make the check meaningless).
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
machine. What is not: the *work is not parallel* (a step visits the hops one after another, so only one worker computes at a time, and
steps are about 10x slower than on one machine); there is *no data parallelism* (replicas exist for redundancy, not throughput); the trainer
is a *central coordinator* that holds the data, samples the batch and relays every activation between the workers; and it has only been run
with all processes on one machine, on a 183k-parameter model. Making the claim stronger means: running it on real machines, micro-batch
pipelining so the workers overlap, data parallelism across replicas, worker-to-worker activation transfer, and a model that does not fit one
machine. A step that fails is redone and gives the same result. (Tested: `tests/dtrain_demo.sh`.)

One optimizer step:
1. The trainer samples the batch as a pure function of (seed, step), so any step can be repeated or resumed.
2. **Forward** through the route's hops (`TFWD`); the trainer keeps each hop's input.
3. **Last hop** (`TSTEP`): head forward, cross-entropy, head backward, then backward through its own layers. It returns the losses and
   the gradient at its input.
4. **Earlier hops** (`TBWD`) recompute their forward pass from the stored input (activation checkpointing: workers keep nothing per
   batch), run backward, and accumulate gradients in a local buffer.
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

Limits: forward passes are computed twice (recompute); the trainer holds every hop's input for the batch; there is no data parallelism (the
replicas are for redundancy, one primary does each shard's work in a step); the model is out of service while training; a replica costs about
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

## Training and serving at the same time - design, not built
Today they exclude each other: `dtrain` puts the master into maintenance (HTTP 503) because a step rewrites the shards one after another, so a
request that ran through the pipeline at that moment would pass layers of two different versions, and every KV cache computed on the old
weights would be wrong. The idea is to use the redundancy instead: **part of the pool trains while the other part serves a frozen snapshot, and
finished training results are published to the serving part.**

- **Two replica roles per shard.** A *serve* replica holds weights only (W bytes) and never changes within an epoch. A *train* replica holds the
  working weights plus the Adam state (3W bytes: weights, m, v). Placement keeps R_serve copies and R_train copies on distinct nodes, each role
  repaired within its own pool by the same reconciler. A node can change role (drop the optimizer state / fetch it).
- **Epoch** = a published model version: every shard at the same optimizer step. Training already produces these at step boundaries
  (`find_start` detects a torn commit), so the trainer only has to say "step S is committed and consistent: publish".
- **Publish.** The master numbers the epoch; serve replicas `FETCH` the weights-only image of each shard (peer to peer; a replica that already
  has the new epoch seeds the others, so the training pool is not the bottleneck) and stage it next to the live one. Nothing is routed to it yet.
- **Switch.** Only when every shard has R_serve fresh copies of epoch E does the master route *new* sessions to E. A session is pinned to the
  epoch it started on (its KV cache is only valid there); sessions in flight finish on E-1, then E-1's files are deleted. A worker therefore holds
  two epochs only transiently, and serving never pauses.
- **Gate.** The trainer evaluates the candidate epoch on validation data before publishing (every N steps, or only when it improved), so a run
  that diverges never reaches users; rolling back means re-publishing an older epoch that is still kept.
- **Failures stay in their pool.** Losing training nodes does not touch serving and the other way round. Training can also stop and restart
  freely.
- **Visible staleness.** `/status` shows the training step and the served epoch; answers can carry the epoch they were computed from, so a
  test can check "answer == local model at that epoch".

Cost, honestly. 2 serve + 2 train copies is "4x redundancy" in copies, but in bytes it is 2W + 2 x 3W = **8W** against 2W today, because train
replicas carry the optimizer state. Cheaper variants: one train replica plus a periodic checkpoint (5W), or optimizer state on the primary train
replica only (6W; losing it restarts Adam's moments from zero, a hiccup rather than a loss). On a capacity-bound cluster that is the price of
never pausing, so `(R_serve, R_train)` is a policy knob, and a cluster can run all-serve and flip nodes to training when a run starts.

The second train copy is not wasted: with R_train = 2 the two replicas can be **data-parallel workers** (roadmap item 1), each taking part of the
batch, with the gradients reduced in a fixed order so the result never depends on timing.

How it would be tested (all on one machine, where the pools share cores, so it shows correctness, not the speed benefit): (1) while training
runs, a poller sends requests continuously; none gets a 503 and every answer equals the local model at the epoch the answer names, never a
mixture; (2) a train node and a serve node are killed in the middle of a publish; serving is unaffected and the publish completes; (3) the last
epoch's weights are identical to single-process training.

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

## One executable (design, partly built)
The goal: download one file, run it, and it adds itself to the swarm as a node. There is already one binary (`swarmllm`: master, worker,
trainer, CLI). What is missing:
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

## Write endurance: keep the working state of training in RAM (partly built)
Overwriting weights over and over wears SSDs, so the working state of training belongs in RAM and the disk should only receive snapshots.
- **Measured** on the enwik8 run (10.9M parameters, 44 MB of weights, weights memory-mapped): the OS wrote the weights back about every 14
  seconds, **~3 MB/s = ~270 GB/day** for a model that fits in a few MB of changes per step. The write volume is "model size / flush interval"
  regardless of how little changed, so it grows with the model. Single-process `train` now keeps the weights in RAM and writes them only at
  checkpoints and at the end: 0.04 GB instead of 0.22 GB in a 70-second test, the same weights bit for bit (`--mmap-weights` keeps the old,
  disk-backed behaviour for models larger than RAM). The log reports how much the process has written to disk.
- **Distributed training has the real problem.** A committed step stages the bundle (weights + Adam m and v = 3W per shard) on disk on every
  replica and then renames it: R x 3W written per step. For a 1B-parameter model (W = 4 GB), R = 2 that is 24 GB per step, about 200 TB/day at
  one step per 10 s - an SSD would be dead within days. Nothing is lost for the small demo model; it has to change before real scale.
- **Design: disk for resting state, RAM for working state.**
  1. A *train* replica keeps weights, gradients, Adam state and activations in RAM; a step commit is an in-memory version change.
  2. Durability comes from **RAM replication** (R_train >= 2 on different machines) plus **periodic consistent snapshots**: after a committed
     step the trainer asks every worker to write its bundle for step S next to the live one, and only when every shard has acknowledged does it
     tell them to activate it - the staged-commit protocol that exists today, run every N steps (or T minutes) instead of every step. One machine
     failing loses nothing (its peer's RAM has the state); everything failing at once loses the steps since the last snapshot.
  3. **A write budget as a fourth quota** next to threads, RAM and disk: each worker counts the bytes it writes per day and defers snapshots
     beyond its budget. The default comes from the media type (`/sys/block/<dev>/queue/rotational`): conservative on an SSD (for example 50 GB/day,
     under 3% a year of a 600 TBW consumer drive), generous on a hard disk. It is shown in the status. "Never wear out my SSD" is then a default,
     not something a volunteer has to configure.
  4. **Consequences for the roles** (see "Training and serving at the same time"): the trainable model size is bounded by the training pool's *RAM*
     (about 4W per shard: weights, gradients, m, v, plus activations), not by its disk; RAM-poor, disk-rich volunteers are better serve/storage
     replicas, which are written once per published epoch. The write budget also bounds how fast serving can follow training: refreshing a 500 GB
     share every hour would be 12 TB/day, so on an SSD node the publish interval is at least (share size / budget) - hard-disk nodes suit the big,
     rarely refreshed shards.
- Never written to disk, today or later: activations, gradients, KV caches. Other levers: larger batches (fewer optimizer steps per token),
  8-bit or bf16 optimizer moments, adapter-only fine-tuning (only megabytes change).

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
1. Make distributed training scale: data parallelism across replicas, fewer round trips per step (micro-batch pipelining, worker-to-worker activations), asynchronous variants for slow links, checkpoints.
2. Train and serve at the same time (published epochs, separate replica pools); RAM-resident training state with periodic snapshots and a write budget (before any large model is trained across workers).
3. Volunteer workers: one-line join and random persistent identity are built; next: LAN beacon, zero-argument start, outbound-only connections, a portable binary with CPU dispatch.
4. No fixed master (elected leader, gateways anywhere), then scale-out control plane, failure domains, rebalancing, checksums.
5. Sub-layer sharding and sparse (MoE) models.
6. Security and WAN transport; dedicated-hardware workers.

The file signature inside weight files still reads "TINYLLM1" (the project's original name) so existing files stay readable.
