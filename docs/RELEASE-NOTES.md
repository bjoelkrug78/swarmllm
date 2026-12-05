## synczero v0.7.0

The release in which the network can **grow in every direction**: deeper (as before), **wider**, and with **mixture of experts**. A killed trainer no longer leaves the model torn.

**Growing the model**
- **Wider (`ctl grow --widen K`):** the residual stream `d`, the number of heads and the key/value heads are multiplied by 2..8 in the *running* swarm (Net2Net-style: every channel and head is duplicated, the weights that read the stream are divided by K). The grown model answers like the old one to rounding (about 1e-7 in the logits) plus 1% noise that lets the copies learn different things; the loss goes on from where it was (4.35 to 4.28 in the demo) and training improves from there. Also offline: `synczero grow SRC DST --widen K`.
- **Mixture of experts (`ctl grow --experts N --topk K`, or a new swarm with `--experts N --topk K`):** every block's MLP becomes N parallel MLPs of which each token uses the best K, chosen by a small router with a load-balancing term. A dense swarm is upcycled exactly (every expert starts as a copy of the dense MLP), also in the running swarm. `ctl experts` shows how evenly the experts are used. The experts' matrices are also served in int8; the router stays float32. Capacity grows with N, compute per token with K only.
- **Experts on other nodes (`--expert-group G`, new swarms):** a block's experts are spread over shards of their own, placed like every other shard, so the capacity of a block is no longer limited by one node's disk. They need no new communication pattern: the experts' shards are simply further hops of the chain (the block's partial result travels with the activations). Distributed training over such shards is bit-identical to single-process training - also after a worker is killed and after the trainer is killed and resumed - and the trained swarm answers like the single-process model.
- Honest note: at small sizes a mixture of experts shows little or no benefit; the point is to have it ready for when the network and the data are bigger.

**Reliability**
- **A killed trainer is repaired.** v0.6.0's known gap (a trainer killed at the instant of a commit left the shards one step apart, and the new trainer refused to start) is closed: the next trainer sends the missing commit to the nodes that still hold the step staged and carries on. Tested by killing the trainer at random instants, again and again (`tests/kill_demo.sh`): the finished run has the weights of an uninterrupted one, bit for bit.
- The arithmetic self-test at start-up covers the experts too; seven builds (AVX-512, scalar, AVX2, SSE4.2 without FMA, plain x86-64, clang and GCC) compute identical weights and text for every model shape, experts included.

**Known limits**
- A swarm with experts in group shards must be created that way (`--expert-group`); an existing swarm cannot be converted, and one with group shards cannot yet grow in depth, MLP width or `d`. Serving visits a block's groups one after another (one more hop per block).
- Experts, widening and the new protocol have been run on x86-64 Linux; the ARM64 and Windows packages are built and tested by CI, but nobody has run experts on a Raspberry Pi or a phone.
- UPnP, hole punching and islands are as in v0.6.0 (experimental, not tried on real routers by the author).

**Upgrading from v0.6.0:** the update system installs it node by node (`synczero release push`). The wire protocol is now 2 and the state format 3, but a swarm without experts is written in the formats v0.6.0 reads, so v0.6.0 and v0.7.0 nodes work in one swarm during the update. A swarm that has been grown into experts is in state format 3: v0.6.0 programs refuse it (and the leader refuses `grow --experts` while a node of protocol 1 is alive), so update everything first. Going back to v0.6.0 afterwards needs a backup from before the growth.
