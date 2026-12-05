## synczero v0.8.0

v0.7.0 let the model grow in every direction and gave it a mixture of experts. v0.8.0 finishes that story for **experts spread over many nodes**, and takes islands to their intended end state: **the outer step is applied by the nodes that hold the shards**.

**Experts on many nodes, complete**
- **Grow a swarm that has group shards** (`--expert-group`): a new block, a wider MLP (`--ff`) or a wider residual stream (`--widen`) now work on it, in the running swarm; the loss goes on from where it was. (v0.7.0 could create such a swarm but not grow it.)
- **Convert a swarm whose experts are inside its blocks** into group shards: `synczero ctl grow --expert-group G`. The node that holds a block stages the block's front and its new group shards side by side from the same numbers, the leader commits them all, the new shards are replicated like any other - the model computes the same bits afterwards.
- **A block's groups are computed at the same time** when the model is served (fan-out): the leader sends the block's record to every group node at once and adds their answers in the fixed expert order - the same bits as the sequential chain, with the nodes working in parallel. Only when every node speaks protocol 3 (a swarm in the middle of a rolling update keeps the chain); `SYNCZERO_NO_FANOUT=1` turns it off.
- **Expert shards are placed near their block:** a new copy goes, other things equal, to the node with the shortest measured round trip to the holders of the block's other shards (with a near and a far node joining, the near one took 13 of the new shards and the far one 2).

**Islands: the outer step where the shards live** (experimental)
- `synczero islands serve --at-holders`: the coordinator keeps **no model and no momentum**. It queues the islands' arrivals and runs the swarm's trainer in a new outer mode: the shard holders apply their slice of each pseudo-gradient (Nesterov momentum next to the optimizer state, replicas doing the same step) and commit it like a training step - with the trainer's lease, RAM state, snapshots, repair of a torn commit and recovery after a change of leader. **The model stays in service throughout** (it is served at the last snapshot, every `--publish-every` arrivals).
- `--max-stale N` (both modes): an arrival that started more than N outer steps ago is refused; the island pulls again.
- `synczero islands replay`: applies the arrivals a coordinator kept (`--keep-deltas`) to the model the run started from; the result is the swarm's model **bit for bit**, for the coordinator-side and the holder-side run alike (one outer-step function does both).

**Also**
- The README shows everything that works; the design document covers all of the above.
- Tests: group-shard growth and conversion (`test_grow_groups`), fan-out (`test_moe_shards`), islands outer step per shard and replay (`test_islands`), and swarm demos `islands_holders_demo`, `proximity_demo`, and `widen_demo` / `dtrain_demo` variants for group shards. The three model tests no longer run at the same time (they shared a directory).

**Known limits**
- An island still pulls the **whole model** from the coordinator (which reads it from the swarm once per snapshot); the momentum of the outer step starts from zero whenever a coordinator starts. How old an island's weights are depends on `--publish-every`.
- Training still passes a block's record from group to group (only serving fans out); a block's groups cost one more round trip per token than experts inside the block's shard.
- The proximity bonus is modest and does not move shards that are already placed.
- The rare stuck commit of v0.7.0 has not been seen again; if it does come back, the nodes' logs now say why.
- UPnP, hole punching, islands over real networks and the ARM64 and Windows packages have been run by CI and on one machine, not on real routers or boards.

**Upgrading from v0.7.0:** the update system installs it node by node. The wire protocol is now 3 (v0.7.0's is understood); a swarm without group shards is unaffected, and a swarm with group shards keeps the sequential chain until every node runs v0.8.0.
