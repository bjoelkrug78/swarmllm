# synczero - design, measurements and roadmap

This document is the "why and how well" companion to the [README](../README.md) (which is about setting things up).

## Goal
**One swarm, one model** (the user's imperative). There is exactly one swarm, and its nodes share a single model that keeps training; parallel swarms and parallel models would only eat each other's
resources, so nothing manages several: no swarm names, no choosing between swarms, no `--new NAME`, and a second swarm is refused. A node belongs to the one swarm and there is nothing to choose between. What the
swarm keeps is an *identity* (a random ID, so that a node's directory never joins a different swarm by mistake and a restarted leader recognises its own), not a name to choose by. Mixture of experts, later,
is inside this rule: the experts are parts of the one network, trained together, one mind - never separate models.

**You are in the swarm or you do not use it** (the user's imperative). Using the model means running a node of the swarm: there are no guests, no anonymous pool, no stand-alone gateway or client that talks to a swarm it is not part of. A node's own API port serves its operator
(no credential needed on that machine); another device of the same operator uses a **token of a running node**; a machine that runs no node is refused (`HTTP 403`, with the way in in the message). The model is for those who feed it - which is also what keeps the budgets honest (below, "Fair use").

Thousands of machines, each with terabytes of disk, cooperating on ONE giant model over LAN or internet - **training and
inference both distributed**, the model able to grow by adding nodes. It does not have to be fast; it has to scale, survive
nodes coming and going, and be able to train itself.

## Architecture
- **Node**: the one kind of machine in a swarm (joinable and removable while it runs). It owns a directory standing in for its disk, with a disk quota and a RAM quota, a random ID and a key pair
  of its own. It heartbeats its shard inventory and tier statistics once a second, copies shards peer to peer, executes layers, shows the dashboard and answers the API (a gateway to the
  current leader), can take the master role, and - if it holds the owner's key - keeps the swarm's trainer running ("A living model that hibernates"). (`synczero worker` is the same program as `synczero node`; a dedicated `synczero master` runs the master role alone.)
- **Master** (the leader: a *role*, one at a time, taken by a node - see "Without a central master"): registry, shard placement, self-healing, pipeline routing, public HTTP API, dashboard,
  fair-use accounting. It holds no weights. Its state is one small file (`master.txt`: model config, replication factor, seed, which shards exist, the owner's public key, the budget
  policy, which key each node ID is bound to), a copy of which every node keeps; node membership is rebuilt from heartbeats.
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
  state in RAM needs no such gate: the model is served at published versions meanwhile (see "Training and serving at the same time"). The repository ships a small pre-trained model, `models/demo`, to try `push` with.
- **Numerics contract**: every matrix element is one sequential fma chain over k, independent of the kernel, the thread count and the
  batching. So cached == recomputed == pipelined == batched, bit for bit (all tested).
- **Privileges and fair use**: a swarm has an owner key (its public half is in the replicated state). Using the model is open; changing it - training, `push`, growth, replication, the budget
  policy - needs the owner's signature (HTTP) or lease (worker commands). Every node has a token budget that follows what it contributes and that adds up to less than the swarm's compute.
  See "Privileges and identities" and "Fair use".
- **Observability**: `ctl status|watch`, `/status` JSON, browser dashboard `/ui` (on every node), per-request log, per-node token budgets.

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
`synczero dtrain` trains the model across the workers and produces **exactly the weights single-machine training produces** with the same
data and seed.

Scope of the claim. What is distributed is the *model and its state*: layers, gradients and optimizer state live on different nodes, are
computed where they live, and are replicated. That is model (pipeline) parallelism and is what allows training a model larger than one
machine. Throughput: a step used to visit the hops one after another, so one worker computed at a time. Now **micro-batch pipelining** (`--microbatches N`)
cuts the batch into groups of sequences that enter each hop in order, one behind the other, so the hops overlap; every worker still sums its gradients over
sequences in the single-process order (forward passes are stateless and each hop's backward calls pass through a per-hop turnstile), so the weights are
bit-identical for any N. **Data parallelism** (`--dp G`) gives each of G groups of sequences its own route over *different* replicas of every shard; their
partial gradients are added in group order (`TGRADGET` / `TGRADADD`). That order is the canonical definition of data-parallel training and
`synczero train --dp-groups G` computes it on one machine, so the distributed result stays bit-identical to a single-process reference (a different sum
order than plain training, hence different last bits from `--dp 1`). The norm, stage and commit phases run on all workers at once (stage calls must not hold
a worker's training lock while they send to replicas: two primaries that replicate each other's shards would deadlock). What remains: the trainer is a
*central coordinator* that samples the batch (activations no longer pass through it: **chained steps**, below - and with the corpus in the swarm it need not hold the text either: "The corpus lives in the swarm"), every step ships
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
6. **Update**: each shard's primary computes the AdamW update and *stages* it (`TSTAGE`) as `*.next` files on itself and ships the shard's *gradient* (1x the weights) to every replica
   (`TSTAGEGRAD`), which runs the same deterministic update function and stages the same bytes. (An earlier version shipped the complete new bundle, weights plus both moments: 3x.)
   When everybody has it, all nodes *commit* (`TCOMMIT`): a rename and a version bump. Nothing is visible before the commit.

Safety rules:
- Every training call names the shard versions it expects; a stale replica refuses instead of computing with old weights.
- A node never installs an older or equal version over what it has, and a staged update is only committed on top of the version it was
  based on. (Without these, the master's repair `FETCH` of a replica it believed stale overwrote newer weights, found by the first test run.)
- While a weight update (training or `push`) runs, the master does not repair existing shards: the updater owns the versions.
- Only the owner may change weights: `PUT` and every `T*` command must carry the owner's lease (`~lease` in front of the command), which every hop of a chained step and every
  primary's gradient shipment to its replicas passes on; a worker refuses without it (see "Privileges and identities").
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
3x the weights on disk (weights + AdamW state) plus a staged copy in flight; the toy model first trained at ~1,600 tokens/s across the swarm against
~15,000 on one machine because every step crossed the network several times - chained steps, micro-batches, parallel update phases and data parallelism have won a good part of
that back (see "Measured": 876 to ~5,700 tok/s for the 4.9M model on 8 workers, against 10,800 on one machine with 16 threads); all workers are assumed to run the same build.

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
  node that can serve it. New sessions start there; the first one is the version the run started from, so the model never stops answering. Each snapshot is also **promoted**
  (`TPROMOTE`): its files are hard-linked over the live copy on every node (nothing is written), so the version that a worker that restarts - or a leader that has just been
  elected - sees is the latest published one, never the version the run started from.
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
- **What the master does meanwhile.** Repair (copying replicas, dropping surplus ones) is paused: a copy would read a worker's RAM state. `ctl grow` is
  refused (a standing run grows the model itself, at a publish: see "Growing the model"). If the trainer stops reporting for 10 minutes (it died) the master leaves training mode by itself
  and serves the disk copies - which are the last *published* version, since every snapshot was promoted - until a new run starts or the workers settle their RAM state to disk.
- **Visible.** `/status` has a `serving` block (`mode`: live, training or maintenance, and the `version` being served; the dashboard shows it), each node
  lists its `snapshot_sets`, the recent requests show the version they were computed with, and every non-streaming API response carries
  `"swarm": {"version": V, "moved": n}` (n > 0: the request had to be moved to another version while it ran).
- **Not covered / limits.** A run that cannot keep its state in RAM (`--no-ram`, a worker without tmpfs) still takes the model out of service. The
  served version lags the training step by up to one snapshot interval plus a second or two. Serving and training run on the SAME workers, so on one
  machine this shows correctness, not a speed benefit. A node that holds neither the live copy nor a set of the epoch is not used for it, so while a
  node is down its shards have one replica fewer for new epochs.

What it costs in disk space per replica during a run: two snapshot sets (3W each: weights and optimizer state) = 6W - the newest set *is* the live copy, a hard link - and a third set (9W) for
up to 30 s after a snapshot, or longer when snapshots come faster than that; in RAM the training state (3W) as before.

**Tested** (`tests/servetrain_demo.sh`, all on one machine): three request streams and a stream of 400-token requests run against a 4-worker swarm for a
whole 200-step run with a snapshot every 25 steps. No request fails or gets a 503; the master is never in maintenance mode; **every answer is bit-identical
to the answer of a single-process model trained for exactly as many steps as the version that served it** (1,600+ answers checked); long requests finish
on the version they started on, also when a newer one is already served; the served version never goes back; the final weights are identical to
single-process training; the snapshot sets are cleaned up. Second scenario: the trainer is killed (`kill -9`) in the middle - the swarm keeps serving the
last published version, then after the silence timeout leaves training mode and serves the disk copies, which are that same published version (every snapshot was promoted); a restarted trainer completes
the run and the weights are again identical; no request fails on the way.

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
`synczero worker --master HOST[:PORT] --disk 500G --ram 16G --threads 8`
and that is all. The master has every knob and tells the worker the rest when it connects (model shape, which shards, cache policy, batching,
heartbeat rate).

- **Identity is a random 128-bit ID**, generated on the first start and stored in the worker's data directory (a restart keeps the identity and
  therefore its shards). There is no name to choose; the dashboard shows a short prefix, and the master can attach a label to an ID. **Built since**: the worker also makes a key pair
  of its own on its first start (`node.key`) and reports the public key in its HELLO; the leader binds it to the ID the first time it sees the ID (first use wins; another key under that ID
  is refused until the owner releases it with `ctl unbind`), so requests that the node vouches for - and tokens it signs - are attributed to it and to nobody else (see "Privileges and
  identities"). Making the ID itself the hash of the key would remove the first-use window (somebody who announces an unused ID first owns it) and the need to unbind.
- **Automatic**: data directory (`~/.synczero/<id prefix>`), listen port (the OS picks, the worker advertises it), advertised address (the one the
  OS used to reach the master), reconnect with backoff, resuming with the shards already on disk, low CPU priority so a volunteer's machine stays
  responsive, a free-space floor so the quota can never fill the disk, and a clear refusal when a quota is too small to be useful. The master
  prints the exact join command (with its own address) when it starts.
- **Built** (`tests/join_demo.sh`): `synczero worker --master HOST --disk .. --ram .. --threads ..` is the whole interface. The worker makes a random
  128-bit ID on first start and keeps it in its data directory (`~/.synczero/worker` by default; a restart is the same node), picks a free port,
  advertises the address its OS uses towards the master, runs at low priority (`--nice 10`), and refuses to share a data directory with another
  worker. Tables show the first 8 characters of the ID. The master prints the exact join command and the dashboard URL when it starts (`synczero node` is the same program: see
  "One executable, one kind of node"). `--name` still exists as an optional readable label for simulations. **Not yet**: the master pushing settings to the worker when it
  connects (the cache policy and the 8 GB / 1 GB test-phase caps are still worker flags), a free-space floor so a quota can never fill the
  disk, the ID as a public-key hash (the key is bound to the random ID at first use instead), outbound-only connections.
- **The real obstacle is reachability.** Today the master dials the workers (and workers dial each other for replication and pipeline hops), so a
  worker must be reachable. That works on a LAN and fails behind a home router. The fix is *outbound-only workers*: the worker keeps one
  outgoing connection to the master and all requests to it ride that connection; worker-to-worker copies go direct when both ends are
  reachable and through a relay (a reachable worker, or the master) otherwise; the master classifies nodes with a connect-back probe. This is
  the next big step, and needs a real multi-machine test.
- **Also needed for volunteers** (shelved, in this order): admission (a join token inside one "join link", so it is still one argument; today anyone who can reach the leader may join),
  placement that accounts for uptime (volunteers disappear every day: R = 2 is too thin, erasure coding for cold shards), auto-update and
  running as a service, and verifying results from machines nobody controls (redundant compute).

## Without a central master
**Status**: built - option A (an elected master), option B (gateways), the LAN beacon of option E and the trainer part of option F (commands fenced by term; a trainer that outlives a failover);
not built - C, D, the rest of E and asynchronous training. The options table is kept as the analysis the choice was made from.

What the master does: (1) membership, learned from heartbeats; (2) placement and repair (the reconciler); (3) routing of requests through
the pipeline; (4) the public API and dashboard; (5) the model's few durable facts (config, replication factor, seed, which shards exist) and the
version gate while weights are written. Two things make removing it cheaper than it looks: its durable state is one tiny file and everything
else is *soft state re-learned from heartbeats within seconds*, so a replacement can take over quickly; and **only writes need agreement** -
which model version is current and who may change it. Serving and repair can be eventually consistent.

| option | removes | what stays | volunteer setup | scale | effort |
|---|---|---|---|---|---|
| **A. Any node can be the master**: nodes hold a copy of the tiny state; when the master stops answering they elect one (term number + majority, Raft-style, for this one small state) and the winner starts the master role in-process | the fixed machine, the single point of failure | a leader, but any node | unchanged (a join link) | hundreds to ~2k nodes (then delta/hierarchical heartbeats) | small-medium: the master is already a library class |
| **B. Gateways anywhere**: any node (its API port; a thin stand-alone gateway on a laptop was built and dropped again: using the swarm means running a node), keeps a membership view, plans its own routes and pins its sessions | the API and routing bottleneck | placement and versions stay with the leader | none | - | small |
| **C. Gossip + deterministic placement**: SWIM-style gossip for liveness; every node computes who holds shard S by weighted rendezvous hashing of (S, node ID); each node repairs its own duties | the repair leader, the registry | agreement on versions (D) | a join link or a LAN beacon | 10k+ | large (reconciler rewrite; views are only eventually equal, so transient over/under-replication) |
| **D. Authority is a key, not a server**: shards named by content hash; a model version is a manifest of shard hashes plus the step, signed by the owner's key (or a trainer the owner certified); peers verify every shard by hash even from strangers; "current" = the highest valid signature | trust in a central authority; makes untrusted peers safe to copy from; replaces the maintenance gate by immutable epochs (the same objects as the train/serve epochs) | an offline key | the link carries the swarm ID (hash of config + owner key) | - | medium |
| **E. Bootstrap without a server**: a LAN beacon (multicast) so a node on the same network finds the swarm with no argument; a join link with a few peer addresses; volunteer "seed" nodes with stable names that only introduce and relay for nodes behind a NAT | the need to know a master's address | seeds are replaceable and hold no authority (BitTorrent trackers, Bitcoin DNS seeds) | none on a LAN | - | small (LAN) to medium (relays) |
| **F. Leaderless training**: today's trainer is already a client whose state (optimizer step, versions) lives in the shards, so a crashed trainer is replaced by running it anywhere. It needs mutual exclusion: a lease with a fencing token that shards check before accepting a commit (on top of the existing version guards). Asynchronous algorithms (local SGD / DiLoCo-style, gossip averaging) would remove even the synchronous trainer but give up bit-exact reproducibility | the coordinator | - | - | internet-scale training | lease: small; async: research |

What cannot go away, whatever the design: *agreement on who may change the model* (an owner key or a lease), a *way to find the first peer*
(a link, a LAN beacon, seeds) and, for nodes behind a router, *some reachable relay*. These shrink to a key, a link and volunteer relays -
nothing you have to keep running yourself.

Suggested path: **A + B + the LAN beacon first** ("no special machine": `synczero start` on any machine creates a swarm and prints a join link,
every node runs the same executable, a leader is elected automatically, every node has a gateway), then **D** together with security, then
**C** when node counts or churn demand it. Tested on one machine with a swarm of 10 processes: kill or `SIGSTOP` the leader repeatedly while
serving and training; answers and trained weights must stay identical (the existing fingerprints), the stopped leader must step down on
seeing a higher term, and no two leaders may ever both accept a write (fencing by term).

**Built so far: A (elected master) and the LAN part of E (beacon)** - `tests/election_demo.sh`.
- Every heartbeat reply carries the leader's term and address, a roster (who is in the swarm, who is electable, who is alive) and, when the worker is
  behind, the master's durable state (`master.txt`, a few KB; every save is a new `seq`). Workers keep it in `<dir>/master-state`.
- A worker whose leader has been silent for 5-9 s (randomised, so nodes do not stand at once) becomes a candidate: term + 1, a vote request to every
  electable, alive node of the roster. One vote per node per term; a node that heard the leader in the last 3 s refuses (so a candidate with a
  hiccup cannot depose a healthy leader); a candidate whose state is older than the voter's cannot win. A majority of the roster's electable,
  alive nodes wins and starts `synczero master --term N --child` as a child process that dies with its worker. It re-learns the registry from
  the next heartbeats, announces itself (beacon and a `LEADER` message) and tells the previous leader to step down (`DEPOSE`, which a frozen process
  reads when it wakes).
- **Fencing**: every master-to-worker command is prefixed `@term`; a worker refuses a term older than the leader it follows. A master that sees a
  newer term in a heartbeat, or a `DEPOSE`, exits. A restarted master first looks for a live leader (beacon, then the peers it saved) and exits if
  there is one. A leader that sees fewer than half of its electable nodes alive issues no repair commands (it may be the isolated one).
- **Discovery**: the leader multicasts/broadcasts `SYNCZERO2 <swarm id> <term> <control> <http>` every 2 s. A worker without `--master`
  joins the swarm it hears; `ctl`, `push`, `pull`, `dtrain` and `synczero leader` use it too. There is ONE swarm: a node that hears two announcing (a forgotten test swarm) refuses to choose and says so, `--new`
  refuses to create a swarm where one announces itself, a node directory remembers the swarm it first joined and will not join another (a foreign leader would overwrite its shards), and a restarted master
  recognises its own swarm by the random ID made at creation. A node waits the whole announcement period (2 s) before deciding, so that a second swarm is heard; clients that only look for the leader take the first answer.
- **Built since**: trainer commands carry the term (a trainer that outlived a failover is refused and stops with a message; running it again resumes), and
  **gateways** (option B): every node's API port (`node --api-port`) forwards every connection to the current leader at the TCP level (streaming works, `/admin/`
  is refused by default), so clients keep one address across failovers (`tests/election_demo.sh`). (A stand-alone `synczero gateway` existed for a while and was removed: it was a way to use the swarm without being in it.)
- **Also built**: a trainer that survives a failover without being restarted (a worker answering with a newer term makes it ask the workers `WHO` leads now, wait for the new leader and go on from the shards' own
  state: `tests/failover_train_demo.sh`), and the **owner key** (see "Privileges and identities"): who may change the model does not depend on who leads.
- **Two leaders of one term** (found by `tests/sources_demo.sh`, which restarts two nodes at the same moment; fixed): a node that finds nobody leading but holds the swarm's state takes the lead by itself - an election of one - so two nodes started together each win the SAME term, each with its own copy of the state, and for as long as that lasted a command went to one and a read came from the other (a `data clear` that did not seem to clear). The masters announce themselves on the beacon every two seconds and the nodes also tell each other (`LEADER`): a node that hosts a master and hears of another master of the same term - or of a higher one - applies one rule, **the smaller control port stays, the others end their master role and follow it** (`check_rival` in the node's loop; a lower term always yields). Edits made in the seconds of the split are lost with the loser's state: the price of an election that needs no majority, which is what lets one node wake a hibernating swarm. (On the internet, with nodes far apart, announcements will not reach everyone: the same rule has to travel with the heartbeats - a reason for a leader's certificate signed by the owner, see "Over the internet".)
- **Not yet**: a majority of the electable workers must be alive for an election; no admission (anyone who can reach the leader's control port may join) and no proof that a leader is the leader - a node that wins an election is believed about the term and
  the owner key (leader certificates signed by the owner would close that, see "Privileges and identities");
  the beacon stays in one network segment (internet: join link, seeds, relays are option E's other half); the durable state's `seq` increments
  on every save, including version bumps while training, which is more replication traffic than needed (versions are soft state and could be
  left out of it).

## One executable, one kind of node (built)
The principle (the user's): there is no difference between "worker nodes" and "the master". One executable, and every node is the same: it stores shards and computes, it can take
the master role, it shows the dashboard and it answers the API, so every node can be used to use the model. Built:
- **The master is a role.** Any eligible node can be elected leader and runs the master as a child of itself (`/proc/self/exe master --child`); there is no master machine.
- **The first node creates the swarm.** `synczero node --new --d .. --layers ..` (the model flags of `cluster-init`) finds no swarm on the network, writes the swarm's state into its
  own directory and starts the master role at term 1, then takes part as a worker like any other. Every other node is `synczero node --disk .. --ram .. --threads ..` and finds the swarm
  by itself. No `cluster-init`, no `master` command (both remain for a dedicated coordinator). A random pause and a second look before creating keep two nodes started together from
  both creating the swarm: the second one finds the first one's announcement and is refused - there is only one swarm; start the first one alone to be sure.
- **A node that holds a swarm's state resumes it.** Every node keeps the replicated state; one that finds nobody leading takes over after the usual silence (an election of one). After
  everything was stopped, any one node brings the swarm back and the others rejoin (`tests/node_demo.sh`).
- **Every node shows the dashboard and answers the API**: a gateway to the current leader on every node (on a free port the node remembers in its data directory, listening where the node
  listens: on this machine only when the swarm is local, on the network otherwise); the dashboard lists each node's own address. It is the same page everywhere and survives a failover.
  The policy for an API that every node serves is built: only a node may use the model, every request is charged to a node's token budget (a machine that runs no node is refused), and training and administration need the owner's key (see "Privileges and identities" and "Fair use").
- **Every node can use the model from the command line**: `synczero ask TEXT` (a raw continuation, streamed; `--chat` for a conversation turn) and `synczero chat`; they talk to the
  node on this machine (or the API address of a node given with `--node`; there is no other way in). `/v1/completions` is the raw OpenAI-style endpoint a base model wants.

Still the goal: download one file, run it, and it adds itself to the swarm as a node. There is one binary (`synczero`: node, master role, trainer, CLI). What is missing:
1. **Zero arguments means "join"**: find the swarm (LAN beacon; a join link embedded in the download, in a file next to the binary or in
   `SYNCZERO_JOIN`), pick default quotas from the machine (a fraction of the free disk and of the RAM, half the cores), print them and ask
   nothing. Flags only override. Roles (storage, gateway, trainer, leader) are assigned by the swarm, not chosen by the user.
2. **A portable build with runtime CPU dispatch - built** ("Releases and portable numerics"): a launcher runs the AVX-512, AVX2 or baseline build that suits the CPU, and all three compute the same bits - the arithmetic was rewritten so that it does not depend on the instruction set (a fixed tree for every sum, explicit fma, no libm).
3. Static linking so one file runs on any Linux distribution - built (libstdc++ linked in; glibc 2.25 or later). macOS / Windows would need ports of the POSIX parts: mmap, flock, /proc.
4. Running as a service, restart after a crash, signed auto-update.
5. The identity (a random ID and the node's key pair) is already created on first start, and the swarm's owner key with the first node; nothing to configure.

## Write endurance: keep the working state of training in RAM (built, with a daily write budget)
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
  - A worker moves the shards it trains into a RAM-backed directory (`/dev/shm/synczero-<hash of its data directory>`, tmpfs only; if any worker cannot,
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
  - Measured (demo model, 100 steps, 4 workers, R = 2): **459 MB written with per-step commits, 18-22 MB with the state in RAM and a snapshot every 25 steps:
    20x less or better.** The write volume is now (steps / snapshot interval) x 3W per replica instead of steps x 3W. Reboot of every worker and reboot of three
    of four workers (kill -9 and delete the RAM directory) both end with weights bit-identical to single-process training.
  - Costs and limits: the working set in RAM is about 6W per shard replica (live plus the staged update), so the trainable model size is bounded by the
    training nodes' RAM (at most 60% of a worker's `--ram` quota is used for it); the disk needs room for two snapshot sets (about 6W: the newest set is also the live copy, a hard link)
    and, for up to 30 s after a snapshot, a third (9W); a total loss of RAM costs up to one snapshot interval of recomputation; Linux (tmpfs) only. **Also built**: the write budget below.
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

## Space: what is stored, what it costs, what could be saved
**Formats.** Everything that is big is binary. A shard's `.bin` is a small binary header (`TINYLLM1`, a tensor table) followed by the tensors as raw little-endian float32, each page-aligned (4.04 bytes per parameter for the toy models, 4.00 at scale); `.opt` is `SWOPT001`, a step number and the two Adam moments as raw
float32 (8 bytes per parameter); a corpus chunk is the raw bytes of the text. Only bookkeeping is text (`.ver`, `master.txt`, `cluster.txt`: a few hundred bytes).

**Compression does not pay.** Measured on the trained enwik8 weights (10.9M parameters), the demo model, randomly initialised weights of the enwik8 shape and the Adam moments after 40 steps: run-length encoding makes the files *bigger* (100.6%: a trained float almost never repeats - 0.1% of the values are exactly
zero - and there are no runs); xz, bz2 and zstd -19 reach 92-95%; moving the four bytes of every float into separate planes first and then compressing reaches 83-85%; and the Shannon entropy of the byte planes says that no byte-wise lossless coder can beat 83.4%: the three low bytes of a float (the mantissa) are
pure noise (8.0 bits per byte), only the sign-and-exponent byte has structure (2.7 bits). So the best case is a saving of 15-17% for a decode step on every load and the loss of page-aligned tensors that are read as they are. The zeros that do exist (fresh Adam moments, the zero projections of a grown
block) are transient. The real savings are not in how the numbers are written but in *which* numbers are kept (below).

**Precision: should the weights be float32?** (the user's question: most models out there are quantized to 8 bit at most.) float32 is the usual format of a *training master copy* and almost never of anything *stored or served*:

| use | what is common | bytes per parameter |
|---|---|---|
| training, "mixed precision" (PyTorch AMP, Megatron-LM, DeepSpeed) | a float32 master copy of the weights and float32 Adam moments; matrix multiplications in bf16 (DeepSeek-V3: fp8); gradients in bf16 | 16 in all (2 + 2 bf16 weights and gradients, 4 + 4 + 4 master and moments) |
| published checkpoints (Llama, Qwen, SmolLM2) | bfloat16 | 2 |
| deployment | 8 bit (int8, fp8: practically lossless), 4 bit (GPTQ, AWQ, llama.cpp's Q4 family: a small loss) | 1 and 0.5 |
| the research frontier | ternary weights, trained that way from the start (BitNet b1.58) | 0.2 |

We keep float32 everywhere: 4 bytes to store or serve a parameter and 12 to train it (weights and both moments), on every replica. Why the *masters* must stay wide: a learning step moves a weight of size 0.02-0.1 by about lr (Adam's step is roughly the learning rate): 3e-3 at the start of a run, 1e-4 and less as it decays, and bfloat16 has 8 significant bits (neighbouring values are 0.4-0.8% apart, 2e-4 to 8e-4 at these sizes), so the later updates would round away to nothing;
16-bit masters need stochastic rounding or compensated sums. Why the *served* copy need not: it only has to be good enough to answer with, and that can be measured. Rounding every 2-D weight matrix of two trained models (`scripts/quantize_probe.py`; held-out loss in bits per byte, the 1-D norm gains stay float32):

| stored as | bits per weight | demo model (0.87M parameters) | enwik8 model (10.9M) |
|---|---|---|---|
| float32 (now) | 32 | 1.9496 | 1.4659 |
| float16 | 16 | 1.9496 | 1.4659 |
| bfloat16 | 16 | 1.9494 | 1.4659 |
| 8 bit, one float16 scale per 32 weights | 8.5 | 1.9497 | 1.4658 |
| 6 bit | 6.5 | 1.9517 | 1.4682 |
| 5 bit | 5.5 | 1.9685 | 1.4740 |
| 4 bit, block of 32 | 4.5 | 2.0588 | 1.4917 |
| 4 bit, block of 128 | 4.1 | 2.1623 | 1.5286 |
| 3 bit | 3.5 | 2.9494 | 1.6213 |
| 2 bit | 2.5 | 6.63 | 5.12 |

bfloat16 and 8 bit cost nothing measurable (differences of 0.0003 are noise), 6 and 5 bit a few thousandths; 4 bit costs 1.8% on the larger model and 5.6% on the tiny one (small models suffer more, the large published ones less); 3 bit is a real loss and 2 bit destroys the model. This is rounding after training; training with the rounding in the loop
does better, which is what the 1.58-bit models do. **It fits the numerics contract**: bfloat16 to float32 is a shift and an 8-bit value times a float16 scale is exact in float32, so a node that keeps a compact copy and expands it on the fly runs the same fixed-order float32 fma chains and every node serving the same compact copy gives the same bits.
What changes is *what is served*: the deterministic rounding of the trained model, not the float32 masters; the guarantee that distributed training equals single-process training is about the masters and is untouched.

**Decision (the user, 2026-12-02): stay on float32 for now.** Compact serving copies are *tabled*, not dropped: they stay on the roadmap ("1d") and come back when disk, RAM or bandwidth becomes the limit - the measurements above say they will cost nothing in quality at bf16 and 8 bit.

*What to do when it comes back* (the first two steps are small): (1) a published version gets a **compact serving copy** derived from the masters at publish time, bfloat16 first (-50% disk, RAM and network for everything that only serves), 8 bit next (-73%), with a *gate*: the held-out loss of the compact copy must be within a tolerance of the master's or the version is published one
format wider; (2) **masters and moments stay float32 on the training replicas only** (two per shard are enough for failover); the other replicas that serve need neither; (3) serving speed: a token reads every weight once, so bfloat16 and 8 bit read two and four times fewer bytes, and expanding them costs a few vector instructions per 16 values (AVX512-BF16 and AMX multiply bfloat16 natively) - to be
measured before it is promised; (4) later: bfloat16 or blockwise 8-bit Adam moments (8-bit Adam is established practice: -1 to -1.5 W per replica), a 4-bit copy for a node with little RAM, and bfloat16/fp8 *compute* for training speed (which makes that format the definition of the model: see "Toward a model that answers questions").

**What a parameter costs.** W is the weights of a shard: 4 bytes per parameter.

| | disk, per replica | RAM, per replica |
|---|---|---|
| serving | W | the shards in use, cached whole (bounded by `--ram`), plus the KV caches of the sessions |
| a training run (RAM mode) | the live copy 3W (weights and both moments) plus the two newest snapshot sets (3W each; the newest is a hard link to the live copy): about 7W in the middle of a run | `/dev/shm` 3W (6W for the moment an update is staged next to the live state), plus in the process: the gradients (W), a micro-batch's activations and the update being staged (3W) |
| after a run | 3W: the weights and the moments, nothing else | nothing: the process gives its memory back |

Every shard exists R times. Measured (3 nodes, R = 2, the enwik8 shape: 10.9M parameters, 14 MB of weights per shard copy, 28 MB of weights on each node; batch 8 x 256): 3.0 x the weights on disk after a run and nothing in `/dev/shm`; `/dev/shm` 3.0 x during a run.

**What was wasteful and is fixed** (found by measuring a node's memory in every state):
- *Memory that never came back.* glibc gives every thread its own arena and keeps what a step freed; `malloc_trim` cannot return the top of such an arena. An idle node whose shards are 28 MB kept ~200 MB resident for ever (the allocator's statistics: 0.7 MB in use, 155-294 MB free but held). Now the worker uses one
  arena and trims after ten quiet seconds: an idle node is back to its 6 MB. (`mallopt(M_MMAP_THRESHOLD, 1 MB)`, the other way to get memory back, cost 15% of the training speed - fresh multi-megabyte buffers are page-faulted on every step - and was rejected; the single arena costs nothing measurable: training
  1,569-1,599 tok/s against 1,507-1,646 with glibc's defaults on a machine whose run-to-run noise is +-10%, 8 concurrent clients 836-873 tok/s against 844-893.)
- *Copies of the update.* Staging an update built the new weights image, the new moments and a serialised copy of each: 6x the shard before a byte was written. The new state is now computed in place and written straight to the `.next` files (the same bytes: every test that compares weights bit for bit still passes).
- *Weights nobody can ask for.* The weights cached for a published version stayed in memory after its snapshot set was deleted, so every version that was ever served stayed resident until the quota filled. The cache entry goes with the set.
- Peak process memory of a training node, measured: 346-396 MB before (13x the weights on the node), 137-159 MB now (5x).

**What could still be saved, and what each costs** (not built; most of these change what "the model" is or how a failure is survived, so they are decisions):
1. *Older snapshot sets as weights only* (-2W per replica during a run, safe): serving a published version needs its weights, only the newest set must carry the moments for a restore.
2. *Commit in place* (RAM 6W -> 4W while staging, exact): stage only the gradient (W), apply the AdamW update to the tmpfs state at commit. The protocol's safety is unchanged (an update that has not been committed everywhere is simply never applied) but the commit phase becomes compute.
3. *The moments on one replica only* (R x 3W -> (R+2)W per shard, -33% at R = 2): if that node dies, Adam restarts from zero moments for that shard - a hiccup, no longer a bit-exact resume.
4. *bf16 / 8-bit serving copies* (W -> W/2 or W/3.8 on disk and in RAM for serving; measured lossless above): the served model becomes the rounding of the trained one - deterministic and identical on every node, but not the fp32 model whose bits the tests compare.
5. *bf16 or 8-bit moments* (-1W to -1.5W per replica of training state): changes the optimizer; the single-process reference would have to round the same way to stay comparable.
6. *Erasure coding* of rarely read shards (R = 2 -> ~1.4x): worth its repair complexity only at scale.

## Growing the model as resources arrive
**Status**: built for depth and MLP width - on a model directory, on a training checkpoint, on a running swarm (`ctl grow`) and automatically by a standing run (`dtrain --steps 0 --grow`); design for the
rest (heads, experts, `d_model`, context, blocks in the middle).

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

**Built (`synczero grow`, `src/grow.hpp`, `tests/test_growth.cpp`, `tests/growth_demo.sh`)**: deeper (new blocks anywhere, `--add-layers N --at POS`) and
wider MLP (`--ff NEW`), for a model directory and, with `--ckpt`, for a training checkpoint (weights, Adam moments, step), writing a NEW directory so the
source is never touched. The tests check that for every case the logits (full forward and KV-cache path), the loss and the gradient of every old
parameter are **bit-identical**, that the new blocks' output projections receive gradient at the first step while the weights behind them have exactly
zero gradient until those move, that Adam's moments are carried over, and end to end that a grown run resumes from its grown checkpoint and its loss at
the next step is bit-for-bit the old model's.

**Built for a running swarm** (`synczero ctl grow --add-layers N --ff NEW`, `Master::grow`, `tests/swarmgrow_demo.sh`): blocks are appended on top as new
shards created by the ordinary `INIT`, which now carries a version, a zero-projection flag and the optimizer step (so the new blocks have zero Adam
moments at the swarm's step and the trainer sees a consistent model); a wider MLP rewrites every block shard. The model is out of service (503) while it
runs. One fresh copy of each existing shard is prepared next to the live one (`GROWSTAGE`: grown weights and moments in `*.grow` files), and only when ALL
are ready are they committed (`GROWCOMMIT`, idempotent), so a failure before that changes nothing (`GROWABORT`). Every shard goes up one version (emb and
head only get the new number), the other replicas fall one version behind and the ordinary reconciler repairs them with `FETCH`: the same machinery that
repairs a worker that was away. The master's configuration and the grown-block flags are part of the replicated state, so an elected successor
continues correctly. Workers refuse to compute with a shard whose shape does not match the model (a replica that has not been repaired yet). The
test trains 10 steps on live workers, grows the swarm, and checks that it answers exactly as before, that every shard has its replicas again, and that
after 5 more steps the weights are **bit-identical** to the same operations on one machine (train, grow model and checkpoint, train on). Limits: blocks
can only be appended on top (shard names encode the position; inserting in the middle would need renamed shards), a manual `ctl grow` needs the training state settled (it is refused while a run is going;
a standing run does it itself at a publish, below), and a leader change or a worker crash in the middle of the commit phase needs the command run again.

**Built (automatic growth, `tests/autogrow_demo.sh`)**: a standing run `dtrain --steps 0 --grow --grow-max-layers N --grow-every S --grow-free F` decides at a publish (every `--snapshot-every` steps):
if at least S steps have passed since the last growth, **the loss has stopped improving at this size** (the mean over the last S steps fell by less than `--grow-gain`, 1%, against the S before: `grow_plateau`), the model has fewer than N layers, and the disks - and the always-on nodes' - would still keep a share F of their quota free after a new block (the block's weights and Adam
state on every replica, in the live copy and the previous snapshot), the trainer publishes the model, asks the master to grow it by one block - function-preserving, so the grown model computes exactly what it
did - and re-enters RAM mode with the new shape. A swarm that gains machines gains free quota and so, step by step, layers. The test grows twice and the final weights are bit-identical to the same operations on one
machine (train, grow the model and its checkpoint, train on, grow, train on). **The swarm's own trainer does this by default** (`--grow` is added unless the intent says `--no-grow`); a `dtrain --steps 0` started by hand still needs `--grow`. What the policy does not do: choose *what* to grow (it adds depth; a wider MLP or more heads would be other policies), grow in the
middle of the stack, or weigh the extra compute per token against the capacity it adds.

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
(built: "The corpus lives in the swarm"), and the batch is a pure function of seed and step, so every worker can reproduce it.

## The corpus lives in the swarm
**Status**: built, version 1 (`synczero data add|list|cat|clear`, `dtrain` without `--data`; `tests/data_demo.sh`, `tests/test_data.cpp`). Not built: see the end of this section.

Until now the trainer read the corpus from its own disk and sent the tokens of every step down the pipeline. At the scale this project aims at - terabytes of text on the swarm's own disks, a trainer that may be any machine, a corpus that keeps growing - the text has to live where the
disks are, be replicated and repaired like the weights, and be read where it is needed. That is what "the data fetched by the first hop instead of sent by the trainer" (roadmap, item 1) means.

- **Data shards.** The corpus is a sequence of bytes cut into immutable **chunks** named `d000000`, `d000001`, ... (4 MB by default, `data add --chunk`). The leader's replicated state holds the **manifest**: the chunks in corpus order, each with its size and a content hash (the first 128 bits
  of SHA-512); the corpus is their concatenation. A chunk is not a shard of the model: it has its own names (only `d` and digits: they become file names), its own files (`<dir>/data/<name>.dat`), its own commands and its own repair, which share the machinery of the model's shards
  (the heartbeat inventory - `data/<name> <size>` lines -, term fencing, quotas, the idea of placement).
- **Ingest** (`data add PATH...`, the owner's). The files (a directory: its files in name order) are read as one byte sequence with a newline between files - exactly what `train --data DIRECTORY` reads - and cut into chunks. For every chunk the tool asks the leader where to put it
  (`/admin/data/place`: a fresh name, and the live node whose quota holds the least of the corpus so far and has room: the first copies spread), stores it there (`TDPUT name hash` + the bytes, carrying the owner's lease; the node checks the hash and its quota) and commits the chunks in batches of 16
  (`/admin/data/commit`), so an interrupted add leaves a corpus that ends at a chunk. A second `data add` appends (with a newline in front). `data clear` empties the manifest.
- **Repair.** Every second the leader compares the manifest with what the nodes report. A chunk with fewer than R live copies gets one more: the target is told `DFETCH name host port size hash`, pulls the bytes from a holder (`DGET`), checks the hash and its quota and stores it; a chunk with more than R copies
  loses the one on the fullest node (`DDROP`); a chunk nobody listed - an add that never finished, a cleared corpus - is dropped after a grace period (ten minutes). Repair of chunks does not wait for training: it reads files that training does not touch. At most 64 repair actions per pass keep the
  leader responsive when a node with thousands of chunks dies. Chunks count against a node's disk quota and its write budget.
- **Reading.** `DGET name offset length` returns a range of a chunk (open like `GET`; anyone who can reach a worker can read the corpus, as they can read the weights). `GET /data/manifest` and `POST /data/holders` (read-only, no signature, also through a node's gateway) give a trainer the layout
  and the live holders of the chunks one step needs. `data cat` reads the whole corpus back and checks every chunk against its hash.
- **Training without the text.** A step's windows are a pure function of (seed, step, length of the corpus): `sample_starts`, the function single-process `train` uses, now separated from the reading of the bytes. The trainer cuts each window (T+1 bytes from a random offset) into segments of chunks - a window
  may straddle a boundary -, asks the leader who holds them and sends the first hop a *description* instead of tokens: `TCHAIND`, the arguments of `TCHAIN`, and one line per sequence, `chunk/offset/length/host:port,host:port` per segment. The first hop reads from its own disk if it has the chunk, otherwise
  from the holders in turn (all sequences in parallel), builds the very tokens and targets the trainer used to send and goes on as in `TCHAIN` (the lease and the term travel as for every chained step). A holder that does not answer costs a fallback to the next copy; if none answers the step fails
  and is redone with fresh holders. So the trainer holds no text and its traffic does not grow with the batch's text; `--no-chain` makes the trainer fetch the bytes itself, the same code.
- **Exactness.** The corpus the first hop assembles is the corpus `train` would read, so the weights are bit-identical to single-process training. Checked (`tests/data_demo.sh`) with 100 chunks of 2 KB (windows straddle boundaries), with the files moved away from the trainer, with a run that starts on the swarm's corpus
  and goes on with `--data` (identical to ONE single-process run), with a node that holds chunks killed mid-run (the step is redone, the weights identical, the lost copies made again), and with a file added and read back byte for byte. `tests/test_data.cpp` cuts 12,000 random windows out of random
  chunkings (chunks of 1 to 300 bytes: two thirds of the windows straddle a boundary) and compares them to the corpus, and checks that the window descriptions survive the trip to a worker.
- **Health.** `/status` has a `data` block (chunks, bytes, the fewest copies of any chunk, chunks being copied, chunks with no live copy, unlisted chunks); `ctl status` prints a DATA line and the dashboard a tile. A corpus that is not fully replicated makes the swarm *yellow* - it can still serve; a chunk with
  no live copy stops training that draws a window from it until a node that holds it returns.
- **A growing corpus.** `data add` while a standing run goes on: the run looks at the manifest at its next publish (`--rescan`) and draws later windows from all of it. Earlier steps are not redrawn, so such a run is not comparable to one single-process `train` over the final corpus - the same as with a corpus directory.
- **Not built.** No erasure coding for cold data, no scrubbing of chunks at rest (a damaged chunk is caught when it is copied or read by `data cat`, not when it sits), no rebalancing of old chunks onto a node that joins, no placement by failure domain; no removal of single chunks (`clear` empties everything), no deduplication, no streaming ingest from
  remote sources (the files must be readable by the machine that runs `data add`, which also carries every byte once); chunks are readable by anyone who can reach a worker's port and are not encrypted (see "Privileges and identities"); the sampler draws uniformly over bytes, with no weighting of sources and no
  accounting of epochs; the trainer fetches the manifest as one JSON document (hundreds of thousands of chunks need a paged or cached form); the other half of the roadmap item - asynchronous training for slow links, which gives up bit-exactness - is not started.

## Where the training text comes from: Hugging Face datasets first, the web later
**Status (December 2026).** The user's idea, and the order below was approved. Built: step 1 - `scripts/hf_fetch.py` (license, revision, ranged and resumable downloads, parquet / jsonl / text, provenance), the swarm's *source records* (`data add` reads a directory's `.source.json` or `--source-name/--source-license`; `data sources`, the `SOURCES` status line, backups, `data clear`), and the first piece of step 2 - the BPE tokenizer (`src/bpe.hpp`, `synczero tokenizer`; 4.0 bytes per token on TinyStories, equal to an independent implementation). Not built: a model that uses tokens (its own vocabulary, Llama-style blocks), tokenizing where the window is fetched, everything after step 2.

The corpus lives in the swarm (`data add`: any file or directory, replicated chunks, the first hop fetches the windows), but so far what goes in is the project's own text. The user's idea: start from the datasets that Hugging Face hosts, and only when that works go on to more web content. What the Hub offers (checked on the dataset pages, December 2026):
- **TinyStories** (`roneneldan/TinyStories`): short stories in a simple vocabulary written by GPT-3.5/4, **plain text** (`TinyStories-train.txt`, `TinyStoriesV2-GPT4-train.txt`; the whole repository is 17 GB with its parquet copies and an archive), license **CDLA-Sharing-1.0**. Models of a million parameters or so learn fluent English from it - the right size for the current byte-level model.
- **FineWeb-Edu** (`HuggingFaceFW/fineweb-edu`): filtered educational web text, **parquet**, license **ODC-By**, 1.53 billion documents in all, with ready-made samples of about 10, 100 and 350 billion tokens (`sample-10BT`: 9.7 million documents). Far more than a swarm of small models can use for a long time.
- **Pre-tokenized shards** (for example `karpathy/fineweb-edu-100B-gpt2-token-shards`: FineWeb-Edu tokenized with the **GPT-2 tokenizer**, 200 GB, ODC-By): "tokens that can be used directly", but only by a model whose vocabulary is GPT-2's (50,257 symbols).
- Others to look at when it is time: Wikipedia (CC BY-SA), Cosmopedia (synthetic textbooks), Common Corpus (public-domain and permissively licensed text), The Stack (code). (From memory: check each card before use.)

What stands between the Hub and the swarm, in the order it matters:
1. **Fetching.** The Hub speaks HTTPS and this program has no TLS (the network layer is plain TCP; a TLS client is a project of its own, and "no dependencies" is a principle). So the first step is on the **owner's** machine - the corpus is the owner's to change anyway: a helper script (`curl` or `huggingface_hub`) downloads files, `data add` puts them into the swarm. A node that fetches shards by itself - so that the download scales with the swarm - needs a TLS client first; that is the same thing "later, more web content" needs.
2. **Format.** Most datasets are parquet (columns, compressed with zstd or snappy). The helper converts to plain text (one document after another, a separator between them) on the owner's machine; a parquet reader in C++ is possible but large. TinyStories needs no conversion at all.
3. **Tokenizer - the real decision.** The model is byte-level (vocabulary 256): web text costs about 4 bytes per BPE token, so a byte model spends 4x the compute for the same text, and path B (a model that answers questions) already plans a BPE tokenizer. Three ways: (a) stay on bytes (works today; wasteful at scale); (b) **our own BPE**, trained on the swarm's corpus (8-32 thousand symbols; the planned way: chunks keep *text*, tokenization happens where the window is fetched, so changing the tokenizer never invalidates the stored corpus); (c) adopt the **GPT-2 vocabulary** and accept pre-tokenized shards as a second chunk kind - quick to start, but it pins the model to 50,257 symbols (at d = 128 the embedding and the head alone would be 12.9 million parameters, more than 14 times the whole demo model). Recommendation: store **raw text** in the swarm, build (b), and add (c) as an optional chunk kind only if a reason appears.
4. **Compute is the limit, not data.** The swarm trains the 0.87 M-parameter model at roughly 8,000 tokens per second on a few threads: one pass over TinyStories' 2 GB as bytes is days. So the first corpus is a *slice* (the first few hundred MB), and the size of the model and the number of nodes decide how much more is useful.
5. **Provenance and licenses.** Every source gets a manifest entry in the swarm (dataset, revision hash, license, URL, which chunks), so that a source can be dropped and the model retrained without it, and the owner can see what the model was made from. The licenses differ (ODC-By asks for attribution; CDLA-Sharing and CC BY-SA have share-alike terms whose reach to trained weights is a legal question, not an engineering one): a model that is *published* should be trained on sources whose terms the owner accepts. A held-out validation set per source, and de-duplication, belong here too.
6. **The web itself, later.** Raw crawling means robots.txt, copyright, language and quality filtering, de-duplication, removing personal data: FineWeb is exactly that work done once on Common Crawl. The order is therefore: curated derivative datasets first; our own crawl only when the swarm can fetch (TLS) and filter at its own scale.

Order of work: **(1)** *(built)* `scripts/hf_fetch.py` for the owner (download a dataset's files, convert parquet to text) + a source manifest, then `data add` - TinyStories first, which already works with the byte model; **(2)** the BPE tokenizer *(the tokenizer itself is built)* and the Llama-style blocks of path B, trained on that corpus: the model gets a vocabulary of its own (the tokenizer's), the corpus chunks keep text and the first hop tokenizes the window it fetches; **(3)** a FineWeb-Edu sample and Wikipedia; **(4)** a TLS client, so that nodes fetch shards themselves, and the same client for the web.

**Which vocabulary (decided the day before the first organism started).** The vocabulary is part of the model (`vocab x d` for the embedding and again for the head) and cannot change in a living swarm - growth adds layers and width, not symbols - so it has to be chosen for the text the organism will read in the end, not only for the text it reads first. Learned from stories alone, 4096 symbols give 3.99 bytes per token on stories but only 2.80 on web text (36% more tokens, so 36% more compute and a shorter reach of the 256-token context, for every byte of web text); learned from 70% stories and 30% FineWeb-Edu, 8192 symbols give 4.10 and 3.80, 16384 give 4.17 and 4.28 (measured on text neither saw, `synczero tokenizer stats`). The price of a larger vocabulary is the output layer: 17.4 M parameters at 4096, 20.5 M at 8192, 27 M at 16384 for d=384 with 8 layers, and per token +10% / +30% compute; per byte of story text 8192 costs +7%, 16384 +25%, while per byte of web text 8192 is 19% cheaper than 4096 and 16384 15% cheaper. 8192 is the default of `scripts/organism.sh`: the cheapest that does not lock the organism into stories. (The 1,600 symbols of the vocabulary that only web text uses get no gradient from stories; they cost 2 x 1,600 x 384 parameters and wake up when web text arrives. Tied input and output embeddings, on the roadmap, would halve the price of every vocabulary.)

**How tokens reach the model (built - this is what was built; `tests/token_demo.sh`).** What exists: the tokenizer (a file, a hash) and a model whose `Config` already has a `vocab` (embedding and head are `vocab x d`; the demo model is byte-level, vocab 256). What is missing is the path in between:
- *The tokenizer belongs to the swarm*, like the model's shape: it is chosen (trained) once by the owner from the corpus (`synczero tokenizer train`) and given when the swarm is created (`--tokenizer FILE`). **As built** it is a FILE next to the replicated state (`master-state/tokenizer.bpe`), not a line in it - the state is sent to every node whenever it changes, which is every training step - and the leader's heartbeat reply advertises its hash: a node that lacks it fetches it (`GET /tokenizer`) and keeps it, so a node that becomes leader has it, and a node without it does not stand for election. The hash goes with every training command (`@tok <hash>`), so no node can tokenize with another. A swarm without a tokenizer stays byte-level (vocab 256, as now); a swarm with one has vocab = the tokenizer's (merges + 257), fixed for the life of the model (a bigger vocabulary later would be growth of the embedding, a separate step).
- *Token windows - tokenized on the fly after all.* The first design was token chunks made where the text is stored. What was built is simpler and needs no second copy of the corpus: a window is found from a byte offset - the span `[start-1, start-1+16(T+1)+64)` of the corpus, from the first byte of the span where a piece SURELY begins (decided by the byte before it and the byte itself: `bpe::sure_boundary`; the two boundaries inside the end-of-text marker are excluded), without the last piece (it may be cut) - and the first T+1 tokens of that span are the window. The text costs the first hop a few microseconds per window and the span about 16 times the bytes the tokens need. `bpe::window_tokens` is the one definition: the single-process trainer, the trainer without chaining and the first hop all call it, and a property test checks it against the tokenization of the whole corpus (random corpora, three window sizes, 4,000 starts each). A span too poor in tokens is filled with end-of-text tokens (it never happens in text). The trainer therefore describes SPANS (`layout_.cut(start-1, span)`) instead of windows of T+1 bytes.
- *Serving.* `/v1/completions`, `ask` and `chat` encode the prompt with the swarm's tokenizer and decode the stream (a token can end in the middle of a UTF-8 character: the stream holds the bytes back until the character is whole, as the byte-level path already does for its own cut).
- *Cost to watch.* Embedding and head are `vocab x d` each: at vocab 4,096 and d = 128 they are 1.0 M parameters, more than the four blocks of the demo model (0.8 M). Tied embeddings (path B's list) halve that; a small model should be given a small vocabulary (2-4 K).
- *Tests.* A token model trained in the swarm ends bit-identical to single-process training on the same tokens (the existing contract); the byte-level swarm keeps working unchanged (`tests/*`), the tokenizer survives restarts and backups.

## Privileges and identities
**Status**: built, version 1; what is not done is listed at the end of this section.

The principle (the user's): *using* the model in its current state is for the nodes of the swarm - whoever contributes a node may use it, nobody else - and *changing* it - training, pushing weights, growing, changing replication or the budget policy - needs an elevated credential. Anyone may contribute
a node and use the model; only the owner decides what the model becomes. Everything is checked by the receiver against the owner's **public** key, which is part of the swarm's replicated state, so nothing depends on the network or on which node leads.

- **Crypto without dependencies** (`src/crypto.hpp`): SHA-512 and Ed25519 (RFC 8032), written from the RFC in the style of TweetNaCl: about 1 ms to sign and 2 ms to verify. Checked against the FIPS 180-4 and RFC 8032 vectors
  (`tests/test_crypto.cpp`) and, bit for bit on random inputs, against Python's `hashlib` and an independent pure-Python implementation (`tests/crypto_demo.sh`: the same public keys and signatures, each side accepts what the other signed
  and rejects every tampering). It has not been audited, and side channels were not a goal.
- **The owner key** is made with the swarm (`node --new`, `cluster-init`): the private seed (64 hex characters) goes to `<dir>/owner.key`, mode 600, the public key into the swarm's state (`master.txt`, copied to every node). The tools look for the
  key in `--owner-key`, `$SYNCZERO_OWNER_KEY`, `~/.synczero/owner.key`, `~/.synczero/worker/owner.key`. A swarm made with `--no-owner` has none and checks nothing (an open swarm, for experiments); a swarm that has one fails closed: a worker
  that has not yet heard the state refuses the commands that change the model.
- **Two forms of the owner's credential.** (1) An **admin request**, for everything under `/admin/`: `X-Swarm-Owner: <expiry>.<nonce>.<signature>`, the signature over `synczero-admin-v1`, method, path, SHA-512 of the body, expiry and nonce -
  bound to one request, valid for a minute, accepted once (the leader remembers the nonces). (2) A **lease**, for the trainer's and `push`'s commands to workers: `L1.<expiry>.<signature>` over `synczero-lease-v1` and the expiry, valid for ten minutes
  and renewed by the tool as it runs; a bearer credential placed in front of the command (`[@term ][~lease ]command`). A worker requires a lease for `PUT` and for every `T*` command (training, its snapshots, restore, promotion), verifies it once and
  remembers it (a verification costs ~2 ms). A chained step passes the lease on to the next hop and a primary passes it on with the gradient to its replicas, so a whole run is covered by one lease without the trainer touching every call.
- **What is protected, and by what:**

  | | protected by |
  |---|---|
  | `/admin/*` on the leader (training mode, maintenance, growth, replication, budget, unbind, progress reports) | the owner's signature |
  | `PUT` and every `T*` command on a worker | the owner's lease |
  | the master's repair and growth commands to workers (`INIT FETCH DROP GROW*`) | the leader's term only: fencing against *stale* leaders, not authentication |
  | a node's heartbeat to the leader | nothing: its key is bound to its ID, but the message is not signed |
  | using the model: the API (`/v1/*`) | being a node: a request through a node's own API port, a token of a node that is running, or the loopback of the machine that runs the leader; anybody else gets 403 |
  | reading the swarm's state: `/status`, `/ui`, `pull`, `GET`/`DGET` on a worker | nothing, by design (see "Not done": the data plane is open to whoever can reach a worker) |
- **Node identity.** Every node makes a key pair of its own (`<dir>/node.key`) next to its random ID and reports the public key with its heartbeat. The leader **binds** the key to the ID the first time it sees the ID (trust on first use; the binding is
  part of the replicated state, so it survives a change of leader) and refuses the same ID with another key (`ERR identity`); the owner can release an ID (`ctl unbind`). The binding buys attribution: only the holder of the key can speak for the node,
  which is what lets a request be charged to a node and to nobody else:
  - a **node token** `N1.<id>.<expiry>.<signature>` (`synczero token`, valid for 30 days unless `--days` says otherwise): a bearer the operator puts where the client keeps its API key (`ANTHROPIC_AUTH_TOKEN`, `x-api-key`, `ask --token`); the leader checks it with
    the bound key and remembers the verdict;
  - the node's own **API port** (its gateway) vouches for a request that reaches it from the machine it runs on - over loopback or to one of the machine's own addresses - with `X-Swarm-Node: <id>.<time>.<signature>`, where the signature covers the *address of the gateway's connection to the leader*: the assertion is good for that one
    connection and for a minute. It also adds `X-Swarm-Client: <where the request really came from>` (`127.0.0.1` for this machine). The gateway reads the **whole head** of a request before it forwards anything and deletes every `X-Swarm-Node` and `X-Swarm-Client` header a client sent (a client that sends its
    request line first and its headers in a later packet gets nothing through: `tests/fairuse_demo.sh` does exactly that);
  - a request straight to the leader from the leader's own machine (loopback, or to its own address) is the operator's: charged to the node that runs the leader (to nobody - unlimited - on a dedicated master) - unless `X-Swarm-Client` says that a gateway forwarded it for a client somewhere else.
  A token or an assertion counts only while its node is **running** (alive in the leader's registry): a token is an extension of a node, not a free-standing credential. Anything else - a machine that runs no node - is refused with 403. A synczero token that does not verify is refused (401); any other bearer (a dummy `ANTHROPIC_AUTH_TOKEN=x`) is ignored.
- **Delegated trainer keys** (built, `tests/trainer_key_demo.sh`). The swarm trains by itself on a node that holds the owner's key - the owner's own machine, often off. `synczero ctl trainer allow NODE` (the owner's signature) puts that node's *own* key - the one already bound to its ID - on a list in the replicated state; `remove` takes it off again. A node on the list may run the swarm's trainer with
  that key, and for **training only**: it signs *trainer leases* (`L2.<expiry>.<public key>.<signature>`, which workers accept for the `T*` commands of a run - never for `PUT`, which would overwrite the model, nor for `TDPUT`, the corpus) and the admin calls of a run (`X-Swarm-Trainer`, accepted by the leader for `/admin/train`, `/admin/training`, `/admin/maintenance` and `/admin/grow` only - not for the policy, the intent, the corpus, the list of trainers or anything
  else the owner decides). Taking the permission away drops the key from the state, which clears every lease the workers had checked, and releases the training mode the node held; its run ends at its next command. No key file is copied anywhere: a 24/7 node trains the swarm while the owner's machine is off, and what an attacker who takes that node gets is the power to *train* (to feed the model what the corpus says and to waste compute), not to rewrite it or to run the swarm.
- **Tests**: `tests/privileges_demo.sh` (HTTP admin refused without a credential, with garbage, with another swarm's key, replayed, with a swapped body; workers refuse `TZERO`, `PUT`, `TSNAPGC` over raw TCP without a lease or with a made-up one, and accept a valid one made by the Python
  reference; `dtrain` and `push` stop at once without the key or with the wrong one, and with it a distributed run is bit-identical to single-process training - the lease travels through chained steps and replica updates), `tests/fairuse_demo.sh` for the node side.
- **Not done, and why it matters**:
  - *The data plane is open.* Using the model needs a node, but `GET` and `DGET` on a worker's port (the weights, the corpus chunks) answer anybody who can reach that port, so a stranger on the network can copy the model. Closing it needs the same authentication as the control plane (below) and, for the chunks, encryption at rest.
  - *Transport encryption.* Between nodes on different machines this is built (a Noise XX channel with the node keys, "Over the internet"): leases travel inside it. Still open: the HTTP ports - a node token (30 days) in an `Authorization` header and the prompts and answers of the API can be read and replayed by anyone on the path between a client and a node's API port. TLS in the program is the item (it is also what a node needs to fetch text from the web).
  - *An authenticated control plane.* Anyone who can reach the leader's control port may join, and heartbeats and the master's commands are not signed, so a malicious member can lie about what it holds and about its speed (and so claim a bigger budget share).
    Admission by join token, signed heartbeats and verification of volunteers' work (redundant compute on a sample of hops, signed model versions) are the items.
  - *Leader certificates.* A worker takes the owner's public key from the leader it follows, so a node that wins an election - or an attacker who can answer a node's heartbeats - could present another key. The owner would sign a certificate naming each leader's key and term;
    workers would then check it.
  - *Key management.* A lost or stolen owner key cannot be replaced or revoked and there is one owner. (Delegating "may train" IS possible, below.) A node's key cannot be revoked as such (the owner can release the ID so that a new key may bind, and take away a node's permission to train).

## Fair use
**Status**: built, version 1 - a token budget for every node; what it does not do yet is listed at the end of this section.

Whoever runs a node of the swarm may use its model for their own purposes - and nobody else may - and **how much** follows from **how much the node gives**. Because the swarm's capacity is measurable it can be divided: each node gets a budget of tokens (prompt and generated) per
second, its share of what the whole swarm can serve. (A *budget* here, so as not to confuse it with the LLM's tokens; a token is a byte in this model.) `src/budget.hpp` is the arithmetic, `tests/test_budget.cpp` and `tests/fairuse_demo.sh` check it.

**The arithmetic as built.**
- **Capacity K** (tokens per second the whole swarm could serve if all its compute served): set by the owner (`ctl budget capacity N`) or *estimated* as the larger of a guess from the nodes (for each, threads x min(200, max(0.5, 5% of one thread's measured flops / 2 flops per
  parameter)) tokens per second) and the best throughput seen while the swarm was busy, divided by `1 - f_train`. The speed of a thread is a short benchmark every node runs in the background after it starts (`SYNCZERO_BENCH_GFLOPS` overrides it). The estimate follows the best throughput seen
  with a half-life of about seven hours; when the model grows, so that a token costs more, it adapts slowly, so after a growth step the owner may want to set `capacity`.
- **A part of the swarm's compute is reserved for training, so the budgets add up to *less* than what the swarm can do.** `f_train` (`train-reserve`, default 0.25) of K is never given to requests: the serving capacity is `C = (1 - f_train) K`, and every node's share
  is carved out of C. Seen from one node it is a tax: a fraction of what it contributes goes into training the shared model that everybody then uses. The tests include random policies and node sets and check that the sum never exceeds `(1 - f_train) K`.
- **No pool for outsiders.** All of C is divided among the nodes: there are no guests, so nobody has a share without contributing (an earlier version kept `guest-reserve` of C for anonymous callers; it was removed with the nodes-only rule).
- **A node's entitlement**: `r_i = C x w_i / sum(w)` with `w_i = threads x speed x availability x ramp-up`. Availability is a six-hour moving average of "was there" (so a laptop that sleeps at night earns less than a machine that does not), and the ramp-up lets a new node's weight grow from a quarter to
  its full value over an hour (`ramp`, default 3600 s), which is the first answer to cheap identities (below). The leader recomputes it about once a second from the nodes that are alive; a node that leaves gives its share to the rest.
- **A token bucket per node** that refills at `r_i` and holds `burst` seconds of it (default 120). A request costs its `max_tokens` plus a quarter token per prompt token (`prompt-cost`: reading a prompt is parallel and cheap), reserved when it is admitted and refunded for what was not generated when it ends - however it ends:
  the reservation is released by a guard object, also when the client disconnects.
- **A guarantee, not a wall (work-conserving).** The leader measures the load it has admitted (a decaying sum, about ten seconds); while it is below 80% of C a node may spend beyond its bucket and go into debt (bounded: four buckets), which its refill pays off before it may borrow again. When the swarm is busy, a node whose bucket
  cannot cover the request gets **429** with `Retry-After` (the time its refill needs) and the `x-ratelimit-rate-tokens-per-second` and `x-ratelimit-remaining-tokens` headers; a node's own successful requests carry the headers too. Claude Code and the SDKs already back off on exactly this answer.
  The owner's lease and the operator of a dedicated master are not limited (they count towards the load). At most 256 generations run at once whoever asks (429).
- **Training is paced against serving, at step boundaries.** The reserve keeps the *admitted* serving load below C, and a standing run (which the swarm runs by itself) watches the leader's request activity: while users ask it takes only `train_reserve` of the time, otherwise everything ("A living model that hibernates", *Spare cycles*). What is still missing is the other half of a hard guarantee: workers that give a training step up *in the middle of* a request (the pacing waits for
  a step to end, so a model whose step takes minutes is slow to give way), and K being right (set `capacity` when you know it) - the elasticity argument for work-conserving both ways.

**Who is charged** is the question of identity (see "Privileges and identities"): the node whose gateway the request came through, the node whose token it carries (while that node runs), the operator on the machine of the leader; nobody else is served. **Visible**: `/status` has a `budget` block (capacity and whether it is estimated, serving capacity,
load, the sum of all budgets, and per node its rate, bucket, spending, admissions and refusals), `ctl status` prints it as the BUDGET section, the dashboard has a "Token budgets" table and a serving-capacity card. The policy is the owner's (`ctl budget capacity|train-reserve|burst|ramp|prompt-cost`),
kept in the swarm's state; availability and first-seen times are saved with it every two minutes.

**Besides budgets, limits that need no identity** (so that a flood cannot take the leader down): 512 connections at once and 64 per address (four times that from this machine), a request must arrive within 15 s (a client that dribbles it is cut off), a body is at most 4 MB (413), a gateway carries at most 512 connections (503).

**What it does not do yet.**
- **Contribution is declared, not verified.** `w_i` uses a node's own thread count and benchmark and the leader's availability measure; a node can lie. The numerics contract makes verification cheap - a hop's result is bit-identical on every honest node of the same instruction set, so the leader can re-run a sample of hops on
  a second replica and compare bits - but audits are not built. The target metric is *verified work* (compute delivered, plus weights for storage held per replica, RAM and bandwidth, averaged over a window like BOINC's recent average credit); v1 pays for declared compute only, so a storage-only volunteer with a big disk and a weak CPU earns little.
- **Cheap identities.** A random ID costs nothing. The ramp-up and the fixed pool (a new node dilutes everybody, including the other new nodes, instead of adding to the total) limit what an ID can take at once, but one person can still run many IDs on one machine, each declaring its threads. Per-machine and per-subnet limits, or verified work, are needed.
- Balances are in the leader's memory: after a change of leader every bucket starts full (at worst one extra bucket per node), and gateways do not hold leases of a node's budget (the leader is asked per request, which is one map lookup).
- The currency is the token (a quarter token per prompt token); a cost that depends on the model size and the context ("compute units") is not modelled, and there is no explicit welcome budget beyond the first bucket and the ramp-up.
- **Alternatives** considered: a credit ledger (earn by serving, spend by using, saved over time) is more flexible but needs a trusted, replicated ledger and invites inflation tricks, so shares first; a flat limit per node is simpler but ignores contribution, which is the point.

## Toward a model that answers questions
**Where we are.** A byte-level GPT-style *base* model: 256 symbols, absolute position embeddings, multi-head attention, a GELU MLP; the demo has 0.87M parameters, the enwik8 model 10.9M (1.49 bits/byte). It continues text; it has never seen a question and an answer. Three things separate that from a model that answers
questions, and they are independent: **ability** (language and knowledge: pre-training at scale), **format** (a question is followed by an answer, not by more questions: instruction tuning on a few ten thousand examples) and **facts** (what a model can *recall* grows with its size and with the data it saw; what it can *look up* does not).
Even SmolLM2-135M, trained on 2 trillion tokens, scores 4.1% on TriviaQA (HellaSwag 42.1, ARC 43.9): at this size fluency comes long before recall. Questions about *given* text (reading comprehension, retrieval) are far easier than questions about the world.

**What a CPU swarm can pay for.** Training costs about 6 x parameters x tokens floating-point operations. Measured here (one process, 16 threads on a shared machine, fp32, batch 4-16 x ctx 256, `train`): 26M parameters 2,950 tok/s, 85M 1,068 tok/s, 200M 395 tok/s - about **30 GFLOP/s per thread**, 0.45-0.55 TFLOP/s per 16
threads, a fifth of the GEMM peak (norms, attention, the optimizer and a shared machine take the rest). Planning with 25 GFLOP/s per thread, i.e. 0.2 TFLOP/s for an 8-thread node (the swarm's pipeline costs a little on top):

| target | parameters x tokens | FLOP | node-days | 100 nodes | 1,000 nodes |
|---|---|---|---|---|---|
| a story model like TinyStories' (1-33M parameters, 2.1M synthetic stories, CDLA-Sharing-1.0) | 30M x 1B | 2e17 | 10 | 2.5 hours | 15 minutes |
| a 135M base on 20B tokens of FineWeb-Edu (ODC-By; samples of 10B, 100B, 350B tokens exist) | 135M x 20B | 1.6e19 | 940 | 9 days | 22 hours |
| SmolLM2-135M's published recipe | 135M x 2T | 1.6e21 | 94,000 | 940 days | 94 days |
| a 1B model on 5T tokens (what the published instruct models of that size saw) | 1B x 5T | 3e22 | 1,700,000 | - | 4.7 years |

So a general question answerer pre-trained from random weights on volunteer CPUs is not a matter of days, and a 1,000-node swarm is about half of one H100. What the swarm *can* do is cheap per token (the swarm's strength is storage and parallelism, not FLOP/s): continue training, instruction-tune and serve a model that someone else already pre-trained, or train a small model for a narrow job.

**Three ways, with what each costs**
- **A. Start from an open pre-trained model.** The swarm hosts, fine-tunes and keeps training e.g. SmolLM2 (135M, 360M, 1.7B; the 135M card: Apache 2.0) or Qwen2.5-0.5B-Instruct (0.49B parameters, Apache 2.0). Needed: the *Llama-style* block these all use - RoPE, grouped-query attention (Qwen2.5-0.5B: 14 query heads, 2 key/value heads, 24 layers), SwiGLU, RMSNorm, tied embeddings, here also QKV bias - a BPE tokenizer (their vocabularies are 49k and 151k entries), and a loader for their weights. Answers
  from day one (a 0.5B instruct model answers simple questions, often wrongly; 1.5B better). The cost is principle: the model is somebody else's - its data, its licence, its tokenizer - not the one that "builds itself from scratch".
- **B. Small, from scratch, narrow - plus retrieval.** Train a 30-100M model on text from one domain, tune it on question-answer pairs about it, and let it *look the answer up*: the corpus already lives in the swarm as chunks, so a retrieval step (BM25 over the chunks, or embeddings later) can put the few relevant passages in the prompt. A model this small
  reads and rephrases well and recalls almost nothing, which is exactly what retrieval needs. Days of compute, a model that is the swarm's own; it answers questions about *its* documents (this project's docs, a wiki, notes), not about the world.
- **C. General, from scratch.** Needs the table's last two rows: only with thousands of nodes and months, or with far better data efficiency than the published recipes (filtered educational text, synthetic textbooks: the phi and SmolLM-Corpus lines of work report large gains per token).

**What to build, in the order it pays off** (each step is useful for A, B and C):
1. *A BPE tokenizer* (train it on the corpus, 8-32k entries; the corpus chunks would hold token IDs): a token is ~4 bytes of English, so the same FLOPs see about four times the text and attention sees sequences four times shorter. The largest single factor for any from-scratch run.
2. *Llama-style blocks* (RoPE removes the context limit, GQA shrinks the KV cache the pipeline carries, SwiGLU, tied embeddings) - modest code next to what exists (RMSNorm is there; function-preserving growth needs the new MLP's analogue) - and a weight loader, which makes path A possible.
3. *Instruction tuning*: a chat template, special tokens, and a loss mask so that only the answer is learned (the data chunks would carry token IDs and a mask), `data add --chat FILE.jsonl`. Open sets exist (SmolTalk, OpenAssistant; check each licence); the swarm's owner can also write question-answer pairs about a domain.
4. *Retrieval over the swarm's corpus* for path B: an index per chunk, a top-k lookup, a prompt that quotes it.
5. *An evaluation harness*: held-out loss exists; a fixed set of questions with answers, and a few multiple-choice benchmarks, so that "better" is a number.
6. *bf16 compute* on CPUs that have it (AVX512-BF16, AMX): a multiple of the fp32 speed; accumulation in fp32 in a fixed order keeps the numerics contract, but it makes bf16 the definition of the model - a decision (see "Space").

## Where the whole model lives: seed nodes, then nobody
**Status**: built for the first phase (`tests/seed_node_demo.sh`). The user's picture: while the swarm is young there is one node that is always on - the **seed** - and it keeps the *whole* model, while the volunteers' nodes keep some shards each. As more always-on nodes arrive and the model outgrows any single disk, no node holds the whole model any more: the always-on nodes together are its home.
It is one rule, not two modes. **Every shard has at least one copy on an always-on node** (`node --always-on` says that a node runs around the clock; the rest of the shard's R copies go wherever there is room, as before). With one always-on node whose disk holds the model, that rule *is* "the seed has the whole model"; when the model grows past that disk, or a second always-on node joins, it is
"the always-on nodes together hold every shard", with no special case and no migration. What is built:
- *Declared.* `--always-on` is a promise like a quota; the heartbeat carries it, `ctl status` prints `ALWAYS-ON <node> is up and holds 5 of 5 shards: the whole model - this node alone can wake the swarm`, the hibernation report says the same of a node directory. (The leader already measures every node's availability for fair use; holding the promise against that measurement is not built.) One kind of node: a flag, not a role.
- *Placement.* A new shard starts on the always-on node with the most room; a shard that has no always-on copy gets one (a FETCH to the always-on node, or a refresh of its outdated copy) before anything else is repaired; when a shard has one copy too many, the copy dropped is never the only always-on one. With no room on the always-on nodes the rule waits instead of failing. **The corpus follows the same rule** (found by a flaky `seed_node_demo`: chunks went to whichever node had the most free room, and the seed - the fullest node, it holds the whole model - sometimes held none of chunk 0, so a seed that woke ALONE answered but could not train): every chunk of the corpus has a copy on an always-on node, as one of its R copies, made before other repairs and never the one dropped when a chunk has a copy too many; `tests/seed_node_demo.sh` checks that the seed holds every chunk.
- *Growth.* The autopilot adds a block only while the always-on nodes can hold their copy of it with `grow_free` of their quota left (`grow_wanted`); past that it says `the model waits for another always-on node`.
- *Hibernation.* When every volunteer is off and the seed is on, the model is whole on it: it wakes the swarm alone (`tests/seed_node_demo.sh`: everything stopped, only the seed started - *awake*, answering, training from the stored step, no *waking* phase) and the volunteers join as they come.
- *Repair windows* (the part that made this work during perpetual training, and that every swarm needs): while a run holds the model the leader does not copy shards (a copy would be of a state that changes every step) - and the swarm now trains for ever, so a node that joined, a node that died, a seed that needs its copy would wait for ever. So the leader counts what it *would* do (`life.repairs_pending`), and a standing run, at a publish
  (when every replica holds the same version), lets go of the model for a moment if something is pending (`--repair-every`, at most every 5 minutes by default): it leaves RAM mode, the leader repairs until nothing is pending (two minutes at most), and the run takes the model back - with the new replicas, at the same step, bit-identical to a run that never paused (the test kills a node in the middle of training and starts a new one).
- *Not built.* More than one always-on copy (`A = 1`; two seeds that are both full copies is a policy to add); the seed is an ordinary replica, so it takes part in training: in RAM if it has the RAM (a model bigger than the seed's RAM makes it commit those shards to disk every step, which is what "separate replica pools for training and serving" would avoid); a seed that does not hold the owner's key (or an allowed trainer key) wakes the swarm but nobody trains it until a node that may train is up.
- *Backup.* The seed is the natural machine to write the external-drive backup from ("Backups to drives you can unplug").

## GPUs: the same node, a faster backend (roadmap)
The user asked for GPUs to be used for training and inference as a speed-up. The case is strong: a CPU thread does about 30 GFLOP/s here and a 1,000-node swarm is about half of one H100 (see "Toward a model that answers questions"); one consumer GPU does ten to a hundred TFLOP/s, so a single GPU node is worth hundreds of CPU nodes - and the model sizes that pay off need that.
How it fits the principles:
- **One kind of node.** A GPU is a faster *backend* a node may have, declared like a quota (`--gpu`, `--vram 8G`), measured by the same start-up benchmark that already sets a node's weight in the budgets (a GPU node earns a bigger share by measurement, not by a role). VRAM is one more tier in the memory hierarchy: disk -> RAM -> VRAM, with the hot shards of a node's segment resident there.
- **The numerics contract is the hard part.** The project's promise is bit-identical results across threads, batching, replicas and single-process training: fixed-order fma chains and our own exp/GELU polynomials. Vendor libraries (cuBLAS, tensor cores, hardware `exp`) do not follow that order, so they would make a GPU node's replica differ in the last bits. Two ways, and the first
  comes first: (a) **kernels written to the contract** - one fma chain per output element in the same order, our own polynomials with `fma` and no hardware transcendental, no contraction or reordering allowed (IEEE `fma` is exactly specified, so a GPU thread that runs the CPU's chain produces the CPU's bits). Slower than tensor cores, still orders of magnitude above a CPU node, and bit-identical to the CPU path, so
  mixed swarms and replicas keep working and the tests that compare against single-process training apply unchanged (a `tests/test_gpu.cpp` comparing every kernel with the CPU reference on random shapes). (b) **fast modes** (tensor-core bf16/fp8 matrix multiplies with fp32 accumulation) as an explicit decision later: they make the faster format the definition of the model, like bf16 compute on CPUs.
- **No frameworks, one executable.** No CUDA toolkit or ROCm at build time: the executable finds the driver at run time (`dlopen`) and carries its kernels inside - as source text for OpenCL (compiled by the driver; vendor-neutral, `fma` is correctly rounded; contraction off) or as PTX text for NVIDIA's driver API, or SPIR-V for Vulkan compute. A machine without a GPU or driver simply has no GPU backend. The first choice is OpenCL for reach, PTX when NVIDIA-only speed is needed.
- **Order of work.** (1) forward kernels for a shard's layers (matrix multiply, attention with the KV cache, softmax, layer norm, GELU) and a GPU node serving inference, checked against the CPU bit for bit; (2) the backward kernels and the optimizer step with the shard's weights and moments resident in VRAM; (3) the planner puts the heavy segments of the pipeline on GPU nodes (their measured speed
  is already the weight); (4) fast modes. Not a goal: multi-GPU collectives inside one node, or a GPU-only swarm.
- **Started: the first kernel, tested without a GPU** (`src/kernels/sgemm.cl`, `tests/test_gpu_kernels.cpp`). The matrix multiply is written to the contract (one work-item per element, one `fma` chain in k order, with the transposed forms the backward pass needs and the accumulate form) in OpenCL C that `clang -x cl` accepts. The test compiles the SAME text as C++ with a few macros, runs it work-item by work-item and compares every bit with the CPU's `sgemm` (48 shapes and modes). That checks the algorithm; what a driver's compiler does to it (contraction, flush to zero) can only be checked on a device - the first thing to do on a machine with a GPU is to run the same comparison there. Nothing here talks to a GPU yet: there is no driver loading, no buffer management and no device in the test machine.

## Surviving churn: copies that follow how often a node is there, erasure coding for the corpus (built in part)
Volunteers appear and disappear every day, and two copies on nodes that are there 60% of the time leave a shard unreachable for 16% of the time - so a model that needs *every* shard for *every* token would be down most of the day.
- **Built: availability-aware copies** (`src/avail.hpp`, `src/master.hpp`; `tests/test_avail.cpp`). The leader already measured, for every node, how much of the recent time it was there (`Node::avail`, a moving average - three days now, one for a node that has just arrived - kept in the replicated state so a new leader does not forget it). A piece of data (a shard of the model, a chunk of the corpus) now needs **R copies, or more when the nodes that hold them are not there often enough**: the chance that at least one copy is reachable, `1 - product(1 - avail)` (no node counts for more than 0.999; an always-on node for at least 0.99), has to reach 0.99; if it does not, the repair loop adds copies, at most R + 3. A surplus copy is dropped only when the rest still reach 0.99 (`may_drop`). New copies prefer nodes that are there more often (+0.2 x availability in the score). A swarm of newcomers (availability 1) behaves exactly as before: two copies of 1.0 are enough. `SYNCZERO_TEST_AVAIL_TAU_S` shortens the averaging time for tests.
- **Built: erasure coding of the corpus** (`src/erasure.hpp`, `src/master.hpp` "data_cool", `src/worker.hpp` DENCODE / DREBUILD; `tests/test_erasure.cpp`, `tests/erasure_demo.sh`). `synczero data cool --k 10 --m 4` (owner-signed) puts the chunks that are only copied into groups of K chunks and M parity chunks; one node that holds many of the group's chunks makes the parity (Reed-Solomon over GF(256), a Cauchy matrix, any K blocks give the data back); the repair loop then stores every block of a group ONCE, on different nodes (a block that shares a node with another block of its group is moved; surplus copies are dropped). A block with no live copy is REBUILT on another node from K others after a grace period (120 s; `SYNCZERO_REBUILD_GRACE_S`) - when the live nodes all hold a block of the group already, on the one that holds the fewest. Parity chunks are chunks in every respect (names, hashes, `DFETCH`) but are not part of the corpus: the trainer never reads them. Measured by the demo (6 nodes, K 4, M 2): 2.00x -> 1.56x of the corpus on the disks (1.50x with a corpus that fills whole groups), two nodes killed, 10 blocks rebuilt, the corpus reads back byte for byte. The status has an `ERASURE` line. **Not built:** automatic cooling (today the owner runs `data cool`; a policy by age or by how rarely a chunk is read would do it), reading a chunk whose block is on a dead node by decoding on the fly (today the repair loop rebuilds it first, within the grace period the trainer waits for it), erasure coding together with always-on nodes (refused: the seed keeps a copy of everything), groups across availability classes (a group should not put several blocks on the least reliable nodes).
- **The library as such** (`src/erasure.hpp`, `tests/test_erasure.cpp`). Reed-Solomon over GF(2^8) with a Cauchy matrix: K data blocks and M parity blocks (K + M <= 256), any K of them give the data back, the data blocks stay the data (systematic). 10 + 4 blocks survive the loss of ANY four nodes (the test tries all 1,001 ways) for 1.4x the disk where copies need 5x. It is meant for the part of the swarm that is mostly *disk*: the corpus (terabytes of chunks that never change and are read rarely). The model's shards are not a candidate: every token reads every shard, and a decode on the way would cost more than the copies. **Not built (the next steps):** (1) placement groups: the manifest names, for every K chunks, the M parity chunks and the K + M nodes that hold them (no two on one machine); (2) repair: when a block's node is gone for good, ANY K surviving blocks rebuild it on a new node (the master asks one node to fetch K blocks, decode, and keep the missing one); (3) reading: a chunk that is not on a near node is rebuilt from K blocks; (4) the policy: a chunk with R plain copies is *cooled* into a group when it has not been read for a while. The 0.99 target and R + 3 are guesses until a real swarm shows how nodes behave.

## A living model that hibernates
**Status**: built (`tests/hibernation_demo.sh`). The user's picture: the model the swarm works on is *one consistent thing, like a growing organism*. While nodes run it learns, by itself, with whatever the users leave of the compute; when the whole swarm is switched off it is stationary, stored and ready - **hibernating**; when the first nodes come back it wakes, and training and inference start again at once, from exactly where it stopped.
- **The states.** *Awake*: every shard has a live copy at the current version, so it can answer and train. *Waking*: some nodes are up but not every shard has a live copy (the model is spread over the nodes; with replication 2 and three nodes any two hold all of it): nothing can answer yet, `ctl status` says `LIFE waking` and the dashboard's first card says it, and the moment the missing shards come back it is awake.
  *Hibernating*: no node runs. The swarm cannot say so itself (nobody is there to say it), but nothing is lost: a node's directory holds its shards, the Adam state and the swarm's replicated state (identity, owner key, shape, versions, intent, budgets, the corpus manifest), so `synczero ctl status` on a machine with a node directory prints `HIBERNATING` and where the model stands (version, optimizer step, which shards this node keeps), and
  starting any one node resumes the swarm (an election of one) - the others rejoin as they come.
- **The swarm trains by itself, by default.** A swarm that has a corpus and a node that holds the owner's key trains, always, with no command: the replicated state carries an *intent* (`train_intent on|off [options]`, **on** unless the owner says `ctl train off`; `ctl train on --batch 16 --no-grow` sets options), and a node that holds `<dir>/owner.key` keeps ONE trainer (a child process: `synczero dtrain --steps 0 ...`, a standing run) running
  while the intent is on: it starts it when the model is whole, a corpus exists and nobody else trains; starts it again when it ends (backing off 5 s, 10 s ... 30 s when it keeps failing) or when the options change; and asks it to stop - with a final snapshot - when the intent is turned off. The trainer ends with its node (a node that is told to stop by SIGTERM / SIGINT first lets its trainer finish its final snapshot while every node still works, then exits; a node that is killed takes its trainer along, and a
  later run goes back to the newest snapshot every shard has, losing at most `--snapshot-every` steps). Nodes without the key never train; if no running node holds the key the status says so (`LIFE ... waiting - no running node holds the owner's key`) and training goes on when one is up. The options are a whitelist (`src/intent.hpp`: batch, learning rate, seed, snapshot interval, micro-batches, data parallelism, `--grow` and its limits ...): the state can never make a node run anything but a standing training run.
- **One trainer at a time.** Every run has a name (`auto-<node>` for the swarm's own); the leader gives the training mode to one name and refuses another while the first has reported within 45 s (a keepalive thread reports every five seconds, also while a step takes long): a `dtrain` started by hand while the swarm trains gets `another trainer (auto-...) is running` and touches nothing; two nodes with the owner's key do not fight (the second one's trainer is refused and tries again later); a trainer that crashed can be replaced after 45 s.
- **Spare cycles.** The users come first and training takes what they leave, always: a standing run looks at the leader's status once a second - a request running, or one that ended less than two seconds ago, means *busy* - and while the swarm is busy it takes only the share of the time that the owner's policy reserves for training (`train_reserve`, 25% by default: after a step of t seconds it waits t x 3), and when nobody asks it takes everything. Measured on three nodes with the toy model: 47.9 steps/s idle, 8.1 steps/s while three clients ask all the time (17%: it never stops, and the
  clients are served in the gaps), 48.3 steps/s again afterwards. It only changes *when* steps run, never what they compute; `--no-yield` turns it off, and a run with an end started by hand is not paced. *Not built*: workers that give a training step up in the middle of a request (the pacing works at step boundaries, so a model whose step takes minutes is slow to give way) and a per-node view (a busy node and an idle one are paced alike).
- **One organism, exactly.** A clean stop ends the run with a final snapshot that becomes the live model, the sampler draws the windows of step *n* from the step number alone, and the working state is the same bits wherever it lives - so *stop, hibernate, wake, go on* ends with weights **identical to those of one uninterrupted single-process run** of the same number of steps (the test compares fingerprints after 1,168 steps with a stop at 1,106 and one node that never came back).
  A node that missed training while it was away comes back with outdated shards and the leader repairs them (as in the election test).
- **Who trains.** A node that holds the owner's key, or one the owner has allowed to train with `ctl trainer allow NODE` ("Privileges and identities": its own node key signs a run, for training only, revocable): put the permission on the always-on node and the swarm learns around the clock while the owner's machine is off (`tests/trainer_key_demo.sh`). If no running node may train, the status says so. While the swarm is *waking* nothing trains (a missing shard stops the pipeline). **Growth is the default** (the user's decision): the standing run adds a block - a layer that at first computes exactly what the model computed before - when the swarm's disks have room *and* more training at the current size no longer helps: the loss over the last `--grow-every` steps (500) improved by less than `--grow-gain` (1%) against the `--grow-every` steps before it, so a model that is still learning fast does not grow; the always-on nodes must have room too ("Where the whole model lives"); `ctl train on --no-grow` is the opt-out (`tests/growth_default_demo.sh`; the tests that compare a swarm with a model of one size use it). A node that stops while its trainer is mid-step loses that step only (the final snapshot waits for the step to end).

## Backups to drives you can unplug
**Status**: built (`tests/backup_demo.sh`). The living model cannot go into git - it changes every second and is spread over the nodes' disks - but its owner wants a copy that can be carried to an external drive, and when the model has outgrown one drive, onto several. `synczero backup DRIVE [DRIVE...]` copies the *whole* model through the swarm: every shard's weights and its Adam state (so that training can go on exactly where it was), optionally the corpus.
- **Format** (`src/backup.hpp`). A *volume* is one directory on one drive (`DRIVE/synczero-backup/`, `--name` chooses the directory): `volume.txt` (what this volume is: backup id, volume number, the swarm, the model's shape, version and optimizer step, and every file in it with size and 128-bit SHA-512 hash), `shards/NAME.bin` and `.opt` (the nodes' own files), `data/dNNNNNN` (corpus chunks, in order). A volume is finished by writing `volume.txt` after
  its files have been flushed to the drive; the **last** volume's `volume.txt` also says `last 1`, `volumes N` and lists every file of the whole backup with its volume. A drive that is full (`--max-volume-bytes N` limits it, otherwise the free space does) ends the volume and the backup goes on on the next drive given - or, on a terminal, the next one asked for - and a backup that runs out of drives says what is missing.
- **Consistent.** A copy of the model must be taken while the weights are not changing - layers of two different versions are not a model - so a backup of a swarm that trains by itself *pauses* the swarm's training (`ctl train off` for the length of the copy: the trainer ends with its final snapshot), copies the published version, and switches it on again; a trainer started by hand is not paused, it must be stopped first; `--no-pause` copies anyway
  and fails if any shard changed meanwhile. Pausing needs the owner's key; reading shards does not. (Pinning a published snapshot set, so that training never has to stop, is the next step: the nodes keep the newest sets for a while.)
- **Checked.** `backup --verify DRIVE...` reads every file back against its hash and checks that the volumes 1..N are all there; it names a damaged or missing file and says when the last volume is not among the given drives; `--info` says what a backup is (shape, version, step, size, whether it is complete) and the `node --new ...` line for a swarm that can take it.
- **Restore.** `synczero restore DRIVE...` puts a backup into a running swarm *of the same shape* (any swarm: other nodes, other random IDs, other initial weights; owner key needed): the weights and the Adam state are written to every node holding a copy as one new version, exactly like `push` but with the optimizer, and the corpus is restored if the backup has one and the swarm has none. Training then goes on at the backup's step - **bit-identical** to a run that never stopped (`tests/backup_demo.sh` trains K more steps in the new swarm and compares with one uninterrupted single-process run of S + K steps; this only holds if the moments came back too).
  `push` pauses the swarm's own training the same way.
- **What a backup is not.** It does not contain the owner key (a secret that must not sit on an unencrypted drive: back it up on its own, it is one small file: `<dir>/owner.key`); it is not encrypted; it is a full copy every time (no increments: the weights change everywhere with every step); a single shard must fit on a volume. It keeps the swarm's *model*, not its identity: the restored swarm is a new swarm (new random ID, new owner key unless the old key file is put back) that holds the same model. The checked-in `models/demo` is a model in git because it is small; the living model is not.
- **Seed nodes** (see "Where the whole model lives") are the natural place to run it from: they hold the whole model while it is small.

## Releases and portable numerics
The user asked for programs that non-technical people can download and run, on Linux, Windows and macOS. How that works, what exists and what stands in the way:
- **The mechanism** (built): a *release* on GitHub is a git tag with files attached. `git tag v0.1.0 && git push origin v0.1.0` starts `.github/workflows/release.yml`, which builds on GitHub's machines (in an AlmaLinux 8 container: a program built on a newer distribution needs that distribution's glibc), runs the unit tests, packages (`scripts/package-release.sh`: one tar.gz with the program, `START-HERE.txt`, the README, the design and the demo model, plus a SHA-256) and attaches the files to a *draft* release that the owner looks at and publishes. "Run workflow" builds without a release. A release of a *private* repository is visible to its collaborators only: for the public, the repository (or a repository that holds only the releases) must be public. The workflow itself has not run on GitHub yet (it cannot be run from here): the script it calls has, here, with clang 20 and with GCC 14.
- **Portable numerics** (built; `src/fmath.hpp`, `tests/test_fmath.cpp`, `tests/portable_demo.sh`). The user's requirement: *any* Linux machine takes part, and machines of different kinds mix in one swarm. That needs every machine to compute the same bits - and measured on the same source and the same 60 training steps, the AVX-512 build, the same build forced scalar, an AVX2 build, an SSE4 build and a GCC 14 build ended in **five different sets of weights** (greedy answers from a given model agreed, the weights did not): the compiler fused multiply-adds and reassociated sums differently (`-ffast-math`), the vector reduce instructions add in their own order, `exp`/`tanh`/`log`/`cos` came from libm (which differs between glibc versions and from the compiler's vector libraries), and the random numbers from `std::normal_distribution`, `std::hash` and `std::discrete_distribution` (algorithms the standard leaves to the implementation). Only the matrix multiply had been written to be independent of the instruction set. Now **a result depends on IEEE-754 binary32 `+ - * / sqrt` and the fused multiply-add - each correctly rounded, so the standard fixes the bits - and on nothing else**:
  - `exp`, `log`, `tanh`, `cos` (for the learning-rate schedule) and `pow` (Adam's bias correction, by repeated squaring in double) are written out in `fmath.hpp` with fma and constants only (the Cephes polynomials the AVX-512 code already used: about 1 ulp, 0.9e-7 relative); the random numbers are `mt19937_64` (whose output the standard fixes), Marsaglia's polar method for normals and FNV-1a for the per-tensor seed; the sampler picks by its own cumulative sum with a total order on ties.
  - Every sum has ONE written order: a dot product over 16 lanes - lane l adds the terms l, l+16, l+32, ... (the first by a plain multiply, the rest by fma) - and the 16 lanes are added by a fixed tree (i + i+8, then +4, +2, +1); the sums over positions are fma chains in ascending order; the matrix multiply was one fma chain per element already. AVX-512 holds the 16 lanes in a zmm register; AVX2 would hold two, NEON four, a scalar build sixteen accumulators: the same numbers.
  - The build says `-fno-fast-math -ffp-contract=off` (and `#error`s on `-ffast-math`); the floating-point state is set to round-to-nearest without flush-to-zero at start. On a machine without an FMA instruction (x86-64 before 2013) the fused multiply-add is computed in software - the product of two floats is exact in a double, the sum is rounded *to odd* so that the second rounding, to float, is correct (Boldo and Melquiond): slower, the same bits (checked against the hardware instruction in 21 million cases, among them sums that land near the midpoint between two floats).
  - **Tests.** `test_fmath`: accuracy against libm in double; the software fma against the hardware one; **the AVX-512 kernels against the scalar definitions, bit for bit, over 8 million inputs each** (exp, tanh, gelu, gelu'); and a fingerprint of a fixed sweep through every function, the same constant in every build tried. `test_kernels`: the GEMM and the attention backward computed by the vector kernels and by the portable ones must agree exactly. `portable_demo.sh`: **seven builds of the whole program - AVX-512, the vector kernels switched off, AVX2 + FMA, SSE4.2 without FMA, plain x86-64, and GCC 14 for AVX-512 and for plain x86-64 - train the same model from the same seed, for three shapes (a head size that is a multiple of 16 and one that is not, and a wider one), and end in IDENTICAL weights and identical sampled text.**
  - **A self-test at startup** (`numerics.hpp`): a few thousand function values and two small models trained three steps in two data-parallel groups and sampled with a KV cache - about 20 ms - hashed and compared with the reference's. A build that passes is of class `portable-1`; a build that does not (a distribution's package made with `-ffp-contract=fast`, a CPU or OS that is not IEEE) says `portable-1!<hash>` in `synczero version` and **refuses to start a node, the master role or a trainer**: the swarm cannot be broken by a bad build, only a node lost. (A build with fused multiply-adds, with reassociation or with unsafe math all give other hashes: checked.) The class is a *version*: a release that changes the arithmetic - so that weights evolve differently - takes the next number and the reference hash with it.
  - **What it costs** (the same Xeon, d = 256, 4 layers, 8 threads, training): AVX-512 8,865 tokens/s (hand-written kernels), AVX2 + FMA 6,351 (a portable register tile, `gemm.hpp`: 80% of an AVX2 core's peak, the compiler does the vector code), a scalar build 5,729, SSE without an FMA instruction 120 (the fma in software; a vectorized one is open). The numbers are about speed only: the weights are the same.
  - **What is not covered**: a machine that is not little-endian and 64-bit (the weight files are raw little-endian floats), a libc other than glibc (musl: not tried), 32-bit x86. arm64 compiles from the same code (`fma` is an instruction there, the loops are vectorized by the compiler for NEON) but has never been run - there is no ARM machine here; the self-test would tell on the first start.
- **Linux x86-64: built** (the one platform that can be tested from here). `-DSWARM_RELEASE=ON` builds what a release holds: **three builds of the program** - AVX-512 (`x86-64-v4`: Intel Skylake-X 2017, AMD Zen 4 2022), AVX2 + FMA (`x86-64-v3`: Haswell 2013, Excavator 2015) and any x86-64 (SSE2) - in `libexec/`, and **a launcher** (`tools/launcher.c`, plain C, 18 KB, libc only) named `synczero` that reads the CPU (cpuid and the OS's register-state bits, not a guess from /proc/cpuinfo) and `exec`s the best build. All of them compute the same bits, so the user never has to know which one runs; machines with different CPUs are equals in a swarm. `SYNCZERO_BUILD=avx2` picks one by hand. The package is 7 MB, libstdc++ linked in, needs glibc 2.25 or later (Ubuntu 18.04, Debian 10, RHEL 8 and newer) and nothing else (`ldd`). The package script runs the unit tests and **trains a small model with every build the machine can run and refuses to package if the weights differ**. `synczero version` says which build runs and which arithmetic version it computes.
- **One swarm, one version of the arithmetic** (built, `src/numerics.hpp`, `tests/numerics_demo.sh`): every node reports its class with its heartbeat, the leader remembers the swarm's - the first node's - and refuses a node of another with a message that says so; a swarm that was stopped and started with a newer release adopts the new version once nobody of the old one is left. Since the arithmetic no longer depends on the build, "the same release" is all a volunteer has to know.
- **macOS** (a port, not started): POSIX, so smaller than Windows. What is Linux-only: `/proc/self/exe` and `/proc/self/statm` (use `_NSGetExecutablePath`, `task_info`), `/dev/shm` (macOS has no tmpfs: the RAM-resident training state needs an in-process store or a RAM disk), `malloc_trim` / `mallopt` (glibc), `prctl(PR_SET_PDEATHSIG)` (poll the parent), `sys/sysmacros.h`, `sys/vfs.h` / `statfs` fields, `MSG_NOSIGNAL` (`SO_NOSIGPIPE`), `sigwait` details; the AVX-512 kernels have a portable fallback, so Apple silicon compiles. The workflow has a manual macOS job to try the port on a real runner.
- **Windows** (a bigger port): Winsock instead of BSD sockets, `CreateProcess` + Job Objects instead of `fork`/`exec`/`PDEATHSIG` (the master role and the trainer are child processes), `LockFileEx` for the directory lock, `MapViewOfFile` for `mmap`, console control handlers for the stop signals, Win32 calls for memory, disk and load. Until then Windows users can run the Linux package in **WSL2** (it needs no change, but WSL2's NAT hides the node from other machines unless mirrored networking is on).
- **What a download would still not be** for someone who is not technical: (1) it is a command-line program with explicit quotas - a first-run page in the browser that asks "how much disk, memory and CPU do you give?" and starts the node would make it a double-click; (2) a node cannot join across the internet: there is no NAT traversal (outbound-only connections and relays are on the roadmap), so a volunteer behind a home router cannot take part yet; (3) the binaries are unsigned (macOS Gatekeeper and Windows SmartScreen warn: Apple's notarization and a Windows code-signing certificate cost money and need an identity); (4) there is no auto-update, and nodes of one swarm must run one class of build.

## Updates (built)
The user: "the nodes should always use the latest version of the software ... build this into the node code so that it checks and, in case there is something new, updates". Decisions: signed by the **owner key** (no second secret), and **installed automatically**.

**Why the nodes do not look at GitHub.** An update is code that every node runs, so whoever can publish it can run code on every volunteer's machine: "it came from GitHub" would make the security of the whole swarm the security of one GitHub account and one token. And a node has no TLS (the network layer is plain TCP, with the secure channel between nodes), while GitHub speaks HTTPS only. So the swarm distributes the update itself, and what makes a release valid is the owner's signature on a manifest.

**What is built** (`src/update.hpp`, `src/master.hpp`, `src/worker.hpp`; `tests/update_demo.sh`, `tests/test_update.cpp`):
- *The manifest.* `update VERSION PLATFORM NUMERICS SIZE SHA512 SIGNATURE`: the owner key's Ed25519 signature over `synczero-update-v1` and the five fields (so no field can be changed, and the hash binds the package). `synczero release push PACKAGE` signs it (the arithmetic class is read from the package's own program, `synczero version`) and posts manifest and package to the leader (`POST /admin/update`, owner-signed like every admin request; the body limit of that one route is 64 MB). `scripts/release-push.sh VERSION` first downloads the package from the Releases page and checks its SHA-256.
- *Spreading.* The leader keeps the manifest as a line of the replicated state (every node has it, so a new leader has it) and the package as `update.pkg` next to it; the heartbeat reply carries the release's hash and a `go` word. A node whose manifest is newer than its own version, for its platform and its arithmetic class, **checks the signature against the owner key it pinned** (`owner.pin`, the first key it ever saw: a node that wins an election and presents another owner cannot push code), fetches the package from the leader (`GET /update`, which the node also keeps in its state directory so that it could serve it as a leader), and checks size and SHA-512.
- *Turns.* HELLO now carries the node's version and whether it holds the package. The leader grants **one node at a time** (a grant lasts 150 s; a node that is still on its way blocks the others), and the node that hosts the leader **last**: after the others that hold the package, and not in the first 30 s (so that the others have fetched it); a node that opted out, that does not hold the package, or that has been granted three times without success is not waited for.
- *Installing.* The granted node unpacks the package next to its installed folder (a release install: `synczero` launcher, `libexec/`, `START-HERE.txt`; a build in a source tree never updates itself), runs the new program's `version` and checks that it says the manifest's version and arithmetic class, swaps the folders (the old one remains as `<folder>.old`), stops its trainer (final snapshot) and the leader role if it hosts it, closes every descriptor (the directory lock) and `exec`s the launcher of the new folder with the same arguments. Several nodes on one machine may share a folder: the first takes a lock and installs, the others find the marker file `.installed` and only restart. After that the node reports the new version, the leader gives the next node its turn, and a restarted leader's node means an election (a few seconds without a leader, as in `failover_train_demo`).
- *What is never automatic.* A release whose **arithmetic class differs** from the swarm's: the swarm would split in two classes (the leader refuses a node of another class while nodes of the old one live), so the leader does not grant turns and the nodes do not install it; `ctl status` says "NOT installed by itself". A downgrade (an older number) is ignored. A package for another platform is ignored.
- *Visible.* `ctl status`: `UPDATE  release v0.9.9 (linux-x86_64, arithmetic portable-1) is in the swarm: 2 of 3 nodes run it | still on an older one: ...`; `/status` has the release and, for each node, its version; the dashboard has a *release* column.
- *What the test shows* (`tests/update_demo.sh`): the turns in the leader's log are node 2, then node 1 (the leader's); node 3 (`--no-autoupdate`) keeps its folder; a release signed by another key is refused with HTTP 401; a release of another arithmetic class is in the swarm and installed by nobody; the swarm is green again after the leader's node restarted and the model answers.

**Rollback by the node itself (built, `tests/update_rollback_demo.sh`).** Before it restarts, a node writes a probation file (release, hash, start count, on Windows the files it swapped). The new program must hear the leader's heartbeat replies steadily (30 s, or half the limit) within the limit (180 s; `SYNCZERO_UPDATE_PROBATION_S`) - a node that hosts the leader needs its restart, the search for a leader and an election inside it - and then deletes the file ("works here: kept"). If it is not healthy in time, or has been started three times without ever being healthy (a crash loop that something restarts), the previous program is put back (folder: `ROOT.old` becomes `ROOT`, the new one stays as `ROOT.bad`; Windows: the swapped files, new ones renamed `.bad`), the hash goes to the node's `update/bad` (never tried again there), and the node starts again. The node then tells the leader with its heartbeat (the staged flag of the HELLO tail is 2: "rejected"): the leader PAUSES the rollout of that release - nobody else installs it, `ctl status` says so - until the owner puts another release into the swarm. **Not built yet:** a program that is healthy but computes wrongly (the arithmetic class is checked before the swap, not the quality of the model), a staged rollout by percentages, a staged rollout that stops when the first node reports a problem, release channels, and updates for platforms other than Linux (Windows: the running program cannot be replaced, the folder swap would be done by renaming, which Windows allows for a running executable).

## Windows (built)
The user: "add Windows support ... a single executable that I can launch ... in a command terminal". Decisions: native (not WSL), clang (the arithmetic is defined by IEEE operations and `src/fmath.hpp`, so the compiler is not what makes it identical - but the startup self-test proves it), statically linked, one file.

**What was found.** The POSIX surface was about 20 files and small in lines: sockets, child processes, file locks, memory mapping, a few `/proc` reads. The arithmetic needed nothing: on the first run on a Windows runner `test_fmath` printed the reference hash (`7060ff500bfe52c6`, class `portable-1`) and the kernel, growth and crypto tests passed unchanged (the X25519 field arithmetic uses `unsigned __int128`, which clang for Windows has).

**The portability layer** (every function is the POSIX call it wraps on Linux - behavior unchanged, checked by the whole regression - and the native one on Windows):
- `src/os.hpp`: random bytes (BCryptGenRandom), file size / resize / sync / positional read and write, aligned memory, **memory-mapped files** (CreateFileMapping; a directory with a mapped file cannot be removed on Windows, so objects that map files end before their directory is removed), executable path, home directory, resident memory, total memory, process priority, an exclusive file lock (LockFileEx), `localtime`, hard links, and **child programs**: `spawn` (a job object makes children end with their parent, and only the handles that are named are inherited - not the node's sockets and directory lock), `reap`, `stop` (Ctrl+Break to the child's process group, which its stop handler takes like SIGTERM: the trainer ends with a final snapshot), `kill_hard`. Files are opened in binary mode by default (`_set_fmode`), so no line end is translated and hashed files are the same on every system.
- `src/sock.hpp`: Winsock behind the same calls (a socket is closed with `closesocket`, options take char pointers and milliseconds, there is no `MSG_NOSIGNAL` or `SO_REUSEPORT`, poll is `WSAPoll`, a connect in progress is `WSAEWOULDBLOCK`). Windows' `SO_REUSEADDR` lets another program take a listening port, so a listener does not ask for it there.
- `src/signals.hpp`: console control events (Ctrl+C, Ctrl+Break, closing the window) instead of signals.
- Smaller things: `std::filesystem::space` instead of `statvfs`, `generic_string()` for corpus paths, the JSON class for the integer types of Windows (`size_t` is `unsigned long long` there), no `st_blocks`.

**One file** (`tools/launcher_win.c`, `scripts/package-windows.sh`): three builds - the same flags as the Linux release - are embedded in a small launcher with `.incbin`; it picks the build by CPUID, unpacks it once under `%LOCALAPPDATA%\synczero\bin` (named by a hash of its bytes), and runs it with the command line, the console and the exit code of the caller (a job object ends it with the launcher; Ctrl+C is left to the child). The package script runs every build the machine can run and **refuses to package** if one trains other weights than the Linux reference, and then checks the same through the launcher.

**What was found when the first Windows run with two nodes stalled** (and how: the CI turns its logs into public annotations, one experiment per push). The real cause was one line. `net::set_timeout` passed `SO_RCVTIMEO` a `struct timeval` - seconds and microseconds, which is what Linux wants - and Windows reads the first four bytes of the option as a number of MILLISECONDS: 10 s became 10 ms, 60 s became 60 ms, 600 s 600 ms. Every request that needed longer than that to be answered (a training step, the leader's mode switch that waits for the heartbeats, any slow machine) failed with `WSAETIMEDOUT` after a few tens of milliseconds and was retried. A first attempt to replace the option by explicit waiting did not help because the old function was still in use - an edit that had silently not applied; the experiment that found it was `tests/test_httpwait.cpp` (a server that answers after 2 s, and three clients: a raw Winsock one that worked, `dial()` plus a plain `recv` that failed at once, `dial()` plus `WSAPoll` that worked). Now `net::set_timeout` is `sock::set_timeout_ms`, a DWORD of milliseconds on Windows, and the test runs on every Windows build. Two more differences between Windows and POSIX, both about files, were found on the way and are handled: (1) *a file that is open, or a view of which is mapped, cannot be replaced or removed* - every rename goes through `os::rename`, which tries again for a moment, and the worker lets go of the mappings of a shard before it replaces or removes the shard's files; a handler that throws on a refused rename drops its connection, which the caller sees as an empty answer. (2) *a flush can be slow* - the first suspect for the stalls, which turned out to be the timeouts making slow answers fail; `SYNCZERO_LAZY_FLUSH=1` still flushes in the background (a second after the file is in place) for disks on which it matters, at the price of weaker durability after a power failure; the default flushes before the rename, as Linux does.

**Still open.** The first Windows hours: two Windows computers in one swarm, long runs, and the demo scripts of `tests/` on the Windows runner. What was verified on a Windows machine: the same weights as Linux, a node, `ctl`, `ask`, data, training on two nodes without a failed request, kill and restart with training resuming by itself within seconds.

**Self-update on Windows (built, `scripts/windows-update-test.sh` in the CI).** The release is a zip with one folder; `tar.exe` (Windows 10+) unpacks it, the new `synczero.exe version` must say the manifest's version and arithmetic class, then every file is swapped by renaming: an existing file becomes `NAME.old` (a running executable can be renamed, not overwritten) and the new one is moved in; `models/` is the user's and stays; any failure puts the renamed files back. The launcher passes its own path to the build in `SYNCZERO_LAUNCHER` (that is the folder that is updated; a build run directly never updates itself); the node ends with exit code 75, and the launcher - still running from the renamed file - starts the NEW `synczero.exe` with the same command line and `SYNCZERO_AFTER_UPDATE=1` and waits for it (a chain of launchers grows by one per update; the `.old` files are deleted at the next start where nothing runs from them). `release push` takes the `.zip` and, for a package it cannot run (another platform), takes the arithmetic class of its own program - the release build has checked the weights against Linux's. **Not on Windows yet.** *The RAM-resident training state*: there is no tmpfs; it needs `--ram-dir` on a RAM disk. *Signing*: an unsigned executable that unpacks and runs another executable is the pattern antivirus programs look at; code signing needs a certificate. *Tests*: the `tests/*.sh` demos are bash scripts for Linux; the Windows job runs the unit tests, a training run compared with Linux's weights, and a node smoke test. *Windows on ARM*: untried.

## Over the internet (the user: "we have to decide how the whole swarm works over the internet"; decided in December 2026: relay-first, our own secure channel, the owner's PC as the first public node, open admission; step 1, the secure channel, is built)
Everything so far runs on one network: nodes find each other by a LAN beacon, every node can open a TCP connection to every other, and nobody listens in. On the internet none of the three holds. What breaks, what the options are, and what is proposed:

**What breaks**
1. **Finding the swarm.** Multicast and broadcast stop at the router. A new node needs an address to start from.
2. **Being reached.** A home computer sits behind a NAT or a firewall: nobody can connect *to* it. But the design needs nodes to connect to each other (shard copies, pipeline hops, the leader's commands, the API). Carrier-grade NAT (many mobile and some home lines) cannot even be port-forwarded.
3. **Trust and secrecy.** The connections are plain TCP and the control plane trusts what it hears (the owner's key protects *changes to the model*; it does not protect the wire). On the open internet every port is probed within hours. Anyone could read the activations, forge a heartbeat, or join with a thousand fake identities. A volunteer may also be faulty or hostile and return wrong numbers.
4. **Latency and bandwidth.** A LAN round trip is 0.2 ms, an internet one 20-200 ms; a home uplink is 10-50 Mbit/s. A pipeline of three hops costs six round trips per token or per step; a 4 GB shard copy takes minutes. The request path and the planner were built for a LAN.

**The options, and the proposal**
- *Reachability.* (a) Only machines with a public address take part - simple, but it leaves out the home computers that hold the terabytes. (b) UPnP / NAT-PMP port mappings - automatic on many home routers, never behind carrier-grade NAT. (c) **A relay**: a node with a public address forwards the bytes between two nodes that can only connect outwards (like TURN); costs bandwidth on the relay; works everywhere. (d) Hole punching (STUN/ICE) - direct and cheap when it works, but needs a UDP transport of our own and fails for symmetric NATs. **Proposal: layers - try a direct connection (public address or UPnP), else go through a relay; hole punching later as an optimization.** The always-on seed nodes of "Where the whole model lives" are the natural relays and bootstrap points: a public, always-on node is *the* role the swarm needs one of first. A test needs no router: a node started with `--no-inbound` (it never accepts a connection) must work through a relay on the same machine.
- *Finding the swarm.* A **join link** (`swarm://host:port/<fingerprint of the owner's key>`) in the release, in `synczero setup` and in a file next to the program, plus a list of bootstrap nodes the swarm keeps current (nodes learn peers from the leader and from each other). The fingerprint makes sure a node joins THE swarm and not an imitation. The LAN beacon stays for local networks.
- *The wire.* **One secure channel for everything between nodes**: mutually authenticated by the nodes' own keys (the key pair every node already has, bound to its ID) and encrypted - a Noise-style handshake (X25519 key exchange, ChaCha20-Poly1305, the nodes' Ed25519 keys sign the transcript). The pieces are small and have published test vectors (RFC 7748, RFC 8439); the project already has SHA-512 and Ed25519, written the same way and cross-checked against an independent reference. The alternative, TLS from a library (OpenSSL), is the standard and is better reviewed, but it is the project's first dependency and its certificate machinery does not fit "identity = a node's key". **Proposal: write the channel (about 600 lines, `src/secure.hpp`), check it against every published vector and against an independent implementation, and put it under `net::rpc` and the accept loops so nothing above it changes.** A relay then sees only ciphertext.
- *Who may join.* First phase: **invite-only** - the join link carries a signed invitation (the owner's key signs "this swarm, valid until ..."), and the leader rate-limits. Open admission needs verification of what a node does first (next point).
- *Wrong answers.* The arithmetic is now the same on every machine (portable numerics), so **two nodes that compute the same thing must produce the same bits**: a spot check is a comparison of hashes. Replicas of a shard can be audited against each other, a training step can be repeated on another node, and a node that is ever wrong is dropped. This is a property most distributed systems do not have; it makes verification by redundancy cheap.
- *Where the nodes are (the user: "info on where the nodes are located ... later used for most efficient routing, listed in the UI, and maybe a graphical map").* **Built:** a node may declare its place (`--location LAT,LON[,NAME]`, rounded to 0.1 degree = 11 km; opt-in, nothing is derived from the address, so no address is sent to a lookup service); it travels in the heartbeat, and `ctl status` (`PLACES`), `/status` and the dashboard (a *where* column) show it. **Also built (the second step):** the round trip between nodes is *measured*, because a declared place can be wrong or missing: every node sends `PING` to one peer per second (round robin; a request on a new connection, so a secure channel's handshake is in the time, which is what a request to that peer costs) and keeps an exponential average (0.7 old + 0.3 new); the averages travel to the leader in the heartbeat's payload (`rtt/<peer> <microseconds>`), where they show in `/status` (`rtt_ms` per node) and `ctl status` (`LATENCY`). **The planner uses them**, exactly (`src/route.hpp`; the first version chose hop by hop and was wrong where a long run sat on a far node): the row of shards is cut into runs, each given to a node that holds it, to minimise the sum of the round trips of the route (the leader's node -> first node -> ... -> last node -> the leader's node) plus 0.3 ms for every hop and the nodes' load (which only separates equal routes); dynamic programming over the boundaries of the row, where only the nodes that hold a shard are candidates for it, so the cost does not grow with the size of the swarm (`tests/test_route.cpp`: a far node that holds everything loses to two near nodes that hold halves; with nothing measured one hop beats two; 3,000 nodes x 60 shards in 170 ms). A pair that nobody has measured counts as the LARGEST round trip known (a first version took 0.5 ms, and a detour over unmeasured links then beat a measured direct link). Per-region seeds and a training pipeline that stays in one region are not built. The node's place can be given as a city name (`src/places.hpp`, about 90 large cities) and the setup wizard asks for it. The dashboard's **map** draws the nodes at their declared places on a world outline (Natural Earth 1:110m land, public domain, simplified to 12 KB and embedded), the measured links coloured by their round trip, and the route of a request. `tests/latency_demo.sh` checks the whole chain with a node that answers 40 ms late (`SYNCZERO_TEST_PING_DELAY_MS`).
- *Speed.* The router should know how far apart nodes are (round-trip times in the heartbeats) and **keep a request or a training pipeline inside one region** when a full set of pieces lives there, with the other regions holding copies for safety: every region gets its own seed. For training: **synchronous and exact first** (it works over the internet for small models, and a larger batch amortizes the latency: the batch size is the knob), then **regional data parallelism with an exact all-reduce every K micro-steps** (`--dp` already defines such a step bit for bit); rounding what crosses the wire (bf16 gradients and activations) is allowed if it is part of the *definition* of the step, because then it is still the same on every machine. Local-update methods (DiLoCo and friends: many local steps, rare synchronization) give up exactness and with it the verification above; they come only if bandwidth leaves no choice.
- *Testing on one machine.* Loopback plus an injected delay (an environment variable in the network layer), `--no-inbound`, a relay node, and the existing kill/restart tests.

**The secure channel, as built** (`src/secure.hpp`; `src/net.hpp` puts it under every connection)
- *Handshake.* `Noise_XX_25519_ChaChaPoly_SHA512`: three messages (`-> e`, `<- e, ee, s, es`, `-> s, se`); the static keys travel encrypted, both ends get fresh session keys (forward secrecy) and the same handshake hash. Each end's payload is its Ed25519 identity key and a **certificate**: that key's signature over the X25519 static public key, made once when the process starts. Whoever completes the handshake holds the static private key (the Diffie-Hellmans prove it) and, through the certificate, speaks for the identity key: `Conn::peer` is that key. A certificate that was verified is remembered, so a new connection to a known peer costs no signature at all. (The first version signed the handshake transcript on every connection - two signatures and two verifications - and used the compact X25519: 12 ms per handshake, which made a swarm test four times slower. The certificate and the fast X25519 brought it to 0.4 ms and lose nothing: a replayed certificate is useless without the static private key, and `tests/test_secure.cpp` tries exactly that.)
- *Records.* After the handshake every byte travels as `[u16 length][ChaCha20-Poly1305 ciphertext + tag]`; the length is authenticated as associated data and the nonce is a counter per direction, so a flipped bit, a dropped, reordered, repeated or truncated record ends the connection. At most 65,000 bytes of data per record; a bigger write is cut into several.
- *Policy.* A connection to or from a loopback address is plain text (the same machine: nothing travels a wire, and encrypting would only cost CPU); every other connection is secure. The caller starts with the 8 bytes `SWRMSEC1` and message 1; the accepting side peeks at the first bytes: the magic means a handshake, anything else is plain text, which it serves only from loopback (anyone else gets one line, `ERR secure: ...`, and is disconnected). `SYNCZERO_SECURE=always` makes loopback secure as well (the tests do that), `never` switches the channel off, `auto` is the default. A node speaks with its `node.key`; a process that has none (a command, a test) with a fresh key of its own.
- *Who the master talks to.* A node's HELLO names its key; the master compares it with the key the channel authenticated and refuses a mismatch, so an ID cannot be claimed by a connection that does not hold its key.
- *Cost* (one core, scalar code): one X25519 37 microseconds (5 limbs of 51 bits; the compact 16-limb version of `crypto.hpp` took 0.5 ms and stays in the tests as the reference), a whole handshake of both ends 0.4 ms, a one-shot request on a new connection 0.5 ms against 0.08 ms plain, bulk data 237 MB/s encrypted against 577 MB/s plain. A swarm test run with `SYNCZERO_SECURE=always` takes as long as without (`dtrain_demo`: 34 s, 32 s plain). SIMD ChaCha20 would roughly double the bulk speed; connection reuse is not needed yet.
- *Tests.* `tests/test_secure.cpp`: the published RFC 7748 and RFC 8439 vectors; a handshake in memory with a bit flipped anywhere in any of the three messages, replayed and reordered records, impersonation three ways (B's identity with another static key, B's whole public identity without its static private key, B's certificate on another key), the fast X25519 against the compact one on 1,600 random and edge inputs (zero, one, near p, top bit set, points of small order, scalars of all ones and zeros). `tests/secure_demo.sh`: an independent pure-Python implementation of X25519, ChaCha20, Poly1305, the AEAD, HMAC-SHA512, HKDF and three whole handshakes with fixed keys must agree on every byte, for six random seeds. `tests/test_netsec.cpp`: real sockets - plain and secure clients and servers, a man in the middle that flips one bit at ten positions in each direction, truncated and garbage handshakes, 24 clients at once, speeds. And the swarm tests, run with `SYNCZERO_SECURE=always` (all but four: `election_demo`, `trainer_key_demo`, `data_demo` and `privileges_demo` also speak raw plain text to a node to check what it refuses, and with the channel forced a node refuses that text - with `ERR secure: ...` - before it can answer; they pass in the ordinary run).
- *Not covered.* The HTTP ports (a node's API, the master's admin and status) are plain HTTP; the sizes of messages are visible and nothing is padded; and an authenticated key is not yet a MEMBER - any key may connect and join (open admission, below, comes with its own safeguards).

**Order of work (proposal)**
1. **Built:** the secure channel with its vector tests, under every node-to-node connection (an opt-out for the tests that read the wire): next section.
2. Reachability: **built** (December 2026, `src/relay.hpp`, `tests/test_relay.cpp`, `tests/relay_demo.sh`): relay nodes, `--relay`, `--no-inbound`, `--join HOST:PORT`, a fixed `--control-port`, and the leader announcing its `--advertise`d address. A relayed node is known by `r!<relay host>!<relay port>!<its key>`; whoever dials such an address (every rpc goes through `net::dial`) asks the relay for the key, the relay asks the node over the node's registered secure connection to open a connection OUT to it, and the two connections are copied into each other; the secure channel runs end to end through the copy and the caller checks the key it reaches (so the relay can neither read, change nor impersonate). A relayed node never leads. The demo (three nodes that refuse every direct connection, one more that joins with a single address) trains, copies the corpus from relayed node to relayed node and answers; it needed about 3,700 relay streams for that: **every rpc is a new stream** (a relay round trip plus a new secure handshake), so connection reuse is the first optimisation. **Not built:** UPnP / NAT-PMP, hole punching, several relays and the choice of the nearest, the join link with the owner's fingerprint (a joiner trusts whoever answers at the address), invitations.
3. Join links, bootstrap list, invitations.
4. Latency-aware planning and per-region seeds; the WAN training mode.
5. Verification by redundancy; open admission.

**Decisions for the owner - made in December 2026**
1. Reachability: **relay-first** as above (not "only machines that can open a port").
2. The secure channel: **written here** (not a TLS library).
3. The first public, always-on node (bootstrap, relay, seed): **the owner's own PC** (a 320 GB disk now, to be expanded), reached from outside through a port the owner opens; it is the seed server at the start. (Later the owner will move the organism to their own server with direct internet access: `scripts/organism.sh backup-all` and `restore` carry the model, the optimizer state and the corpus over.)
4. Admission: **open from the start** - so the safeguards of "Wrong answers" (verification by redundancy), per-address rate limits and a probation for new nodes have to come with it, not after.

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
5. **Trust**: built - the owner key and leases, node keys, token budgets, limits (see "Privileges and identities"). Built since: the encrypted, mutually authenticated channel between machines ("Over the internet"). Missing: TLS for the HTTP ports, admission of nodes, signed heartbeats and leader certificates, and verification of nodes you do not control (redundant compute on a sample, signed content-addressed model versions).
6. **Training** at scale: built for the small model (see above); with the working state in RAM it writes 3W per replica per snapshot instead of per step (see "Write endurance"). Missing: asynchronous or stale-tolerant variants for slow links, a sharded optimizer, activation storage for large batches, checkpoints to cold storage, and speed.

## Roadmap
Built so far (each with a test): vectorized training kernels, resumable training, distributed training with RAM-resident state, snapshots and a write budget,
serving the model at published versions while it trains, micro-batch pipelining, data parallelism and worker-to-worker activations, an elected master with a LAN beacon, gateways and fenced trainer commands, growth of models, checkpoints and a
running swarm, **one kind of node** (any node creates, joins or leads a swarm, shows the dashboard and answers the API; `ask` / `chat`), the pieces of a swarm that trains itself: a trainer that survives
a change of leader, every published snapshot also made the live copy (hard links), standing runs (`--steps 0`: constant learning rate, a corpus directory, patience, clean stop), and **privileges and fair use**
(version 1: an owner key with signed requests and leases, node keys bound to IDs, node tokens, token budgets that add up to less than the compute, 429 with `Retry-After`, connection and body limits), and the corpus in the swarm (replicated chunks, fetched by the first hop), **only nodes use the swarm** (no guests), and **the model as one organism**: the swarm trains by itself with the cycles the users leave, hibernates when everything is off and wakes where it stopped, and can be backed up to drives you can unplug and restored into any swarm of the same shape. Next, roughly in the order they pay off:
0. **Autopilot** is complete as a mechanism: a standing run (`dtrain --steps 0 --grow`) trains for ever, survives a change of leader and the reboot of most workers, publishes every snapshot as the live version, picks up new corpus files and grows the model by a block whenever the disks have room (`tests/autogrow_demo.sh`). What it does not do yet: choose *what* to grow (depth only; a wider MLP or more heads are other policies), grow in the middle of the stack, or weigh the compute cost of a deeper model against the capacity it adds.
1. Distributed training that scales further. **Done**: the data (not only the activations) fetched by the first hop instead of sent by the trainer - the corpus lives in the swarm (`data add`, `dtrain` without `--data`). **Still open**: asynchronous or stale-tolerant variants for slow links (local SGD, DiLoCo-style: they give up bit-exact reproducibility), and the corpus' own scale-out (paged manifest, erasure-coded cold chunks).
1b. **A model that answers questions** - *the user chose path B* (a small model of the swarm's own, trained from scratch on a narrow domain, plus retrieval over the swarm's corpus; C - general, from scratch - when GPUs make it affordable). Order of work: a BPE tokenizer (the corpus chunks would hold token IDs), Llama-style blocks (RoPE, grouped-query attention, SwiGLU, tied embeddings), instruction tuning with a loss mask (`data add --chat`), retrieval over the chunks (BM25), an evaluation harness; see "Toward a model that answers questions".
2. Separate replica pools for training and serving (weights-only serve replicas, a validation gate before publishing); fair use, version 2: contribution measured by *verified* work and storage instead of declared threads, audits, per-machine and per-subnet limits, a training reserve the workers enforce
   by giving training steps priority, replicated balances.
3. Volunteer workers beyond a LAN: outbound-only connections (a portable binary with CPU dispatch is built), a free-space floor, master-pushed settings.
4. Scale-out control plane (gossip + deterministic placement), failure domains, rebalancing, checksums; signed content-addressed model versions.
1c. **A living model** (the user's) - *built*: one consistent organism that trains by itself (on by default, in the gaps of the users' requests, and it grows by default when more training at its size no longer helps), *hibernates* when the whole swarm is off and wakes - training and inference at once - when the first nodes return, **backups to drives you can unplug**, **seed nodes** (`--always-on`: a copy of every shard, with one such node the whole model), **repair windows** so that a swarm that trains for ever still heals, and **delegated trainer keys** (`ctl trainer allow NODE`: a 24/7 node trains without the owner's key). *Open*: pinning a published snapshot so that a backup need not pause training; separate replica pools for training and serving (so that a seed need not hold the training state of everything); holding an always-on node to its promise by its measured availability.
1d. **GPUs** for training and inference, as a faster backend of the same node ("GPUs: the same node, a faster backend"); **compact serving copies** (bf16, then 8 bit) of published versions - *tabled by the user for now: stay on float32* ("Space", "Precision"); **releases**: portable numerics - built, Linux releases of any x86-64 CPU - built ("Releases and portable numerics"); then macOS, a first-run page, NAT traversal, signing; Windows after.
1f. **The internet** (the user, December 2026; a proposal to decide: "Over the internet"): secure channel under every node connection, relays and `--no-inbound`, join links and invitations, latency-aware planning, verification by redundancy.
1e. **Training text from Hugging Face, then the web** (the user's idea, December 2026; the order was approved: "Where the training text comes from"): the owner-side fetch helper and the source records are *built*, so is the BPE tokenizer; next the model that uses tokens (vocabulary of its own, tokenizing at the first hop, Llama-style blocks), then a FineWeb-Edu sample, and a TLS client so that nodes fetch shards (and later web pages) themselves.
5. Growth beyond depth and MLP width: blocks inserted in the middle (shard names must stop encoding position), then sparse (MoE) models and sub-layer sharding for capacity-only growth.
6. Security, step two (version 1 of privileges is built): transport security (TLS or a Noise-style handshake with the node keys for the API, control and worker connections), an authenticated control plane (admission of nodes by join token, signed
   heartbeats, leader certificates signed by the owner), key management (owner key rotation and recovery, delegated trainer keys, revoking a node's key and tokens), verification of volunteers' work (redundant compute, signed model versions), and WAN transport (NAT, relays);
   dedicated-hardware workers.

The file signature inside weight files still reads "TINYLLM1" (the project's original name) so existing files stay readable.
