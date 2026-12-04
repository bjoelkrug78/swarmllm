## synczero v0.6.0

The first release for the **internet**: nodes behind home routers, ARM computers, a leader that copes with a very large swarm, and a first (experimental) way to train over slow links.

**Reaching nodes**
- **UPnP and NAT-PMP, on by default:** a node that is meant to be reached from outside (`--advertise`, `--relay`, `--join`) asks the router to forward its port, says so in its log, renews the mapping and removes it when it stops. `--no-upnp` turns it off. Tested against fake routers only; never through a real one.
- **Several relays:** `--relay HOST:PORT,HOST:PORT` registers a node with all of them; if the one it is known by dies, its address moves to the next within seconds.
- **Hole punching (opt-in, `--punch`):** two nodes behind routers can try a direct connection with the relay as go-between. Tried on one machine only, not through real routers, which is why it is off by default.

**Running it**
- **ARM:** NEON kernels for the matrix product and the int8 serving kernel (measured on a real ARM machine: ~30 GFLOP/s per core on a Neoverse-N2, all tests pass, trains the same weights as x86). The release has a static ARM64 package (Raspberry Pi 3/4/5/Zero 2 with a 64-bit OS; Termux needs `/etc/resolv.conf`).
- **Windows** is back in the release (v0.5.0 had no Windows package), and the Windows CI now fails when something does not compile.
- **Waves for updates:** a new release spreads 1, 1, 2, 4, 8 ... nodes at a time (capped at a share of the swarm), always-on nodes first, the leader's own node last; any rollback still pauses everything.
- **Cooling by itself:** when the corpus fills more than 60% of the swarm's disks, the oldest chunks go into erasure groups; `ctl cool off|on`.
- **A leader at 100,000 nodes:** `/status` no longer takes 3 seconds and 97 MB; it lists a few hundred nodes (`/status/full`, `ctl status --all` list every one): 0.35 s and 0.1 MB.

**Experimental: islands**
Training over slow links: `synczero islands serve` (the coordinator, on the owner's machine) and `synczero island` (a machine that trains a full copy for 25 steps and sends only the change, int8-compressed): 25 to 100 times less traffic than synchronous training for about 0.2 nats per byte more loss on the small test model. Allow-list by key, the coordinator pinned by the owner's key, every arrival logged. Not tried over a real wide-area link; the outer step runs at the coordinator, not at the shard holders.

**Known limits**
- **A trainer killed at the very instant of a commit** (a power loss or `kill -9` in the middle of a step) can leave the model's shards one step apart; a new trainer then refuses to start ("shards are at different versions") and `ctl restore` from a snapshot or backup is needed. The window is a few milliseconds per step; a repair that finishes the half-made commit is planned for v0.6.1.
- UPnP, hole punching and the NEON speed on small ARM computers have not been tried on real hardware by the author.
- The int8 serving copy and the Llama-style blocks are as in v0.5.0 (see its notes).
- Islands, hole punching and `--punch` are experimental; use them on machines you trust.

**Upgrading from v0.5.0:** the update system installs it node by node (`synczero release push`); the state format and the wire protocol are unchanged, so v0.5.0 and v0.6.0 nodes work in one swarm during the rollout. One thing to know: v0.6.0 moved the flag that marks an int8 serving copy (bit 40 became bit 30, so that Windows can run it), so while the two versions are mixed the leader cannot use the other version's int8 copies and serves in float32 or retries (`noepoch`) - answers stay correct. To avoid even that, run `synczero ctl serve int8 off` before the rollout and `on` after it.
