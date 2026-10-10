This is a prospective CPU-only control of patched MSCCL++ TcpBootstrap. It uses
b61p3g78rkw9xyzgmcf53zbildc44gcc, whose derivation lists the existing host-memory
patch, traffic-class environment patch, POLLERR/SO_ERROR correction and retry
nonblocking correction. The old v2 control remains failed and immutable. Its
POLLERR evidence does not establish the initiating SO_ERROR.

The two bootstrap instances, allgather/direct-send payloads, ports 58621/58622,
300-second rank bound, 350-second phase bound, 3000-second parent bound, actual
EX lease, gated ownership and before/after production identity, exact42/stop and
seven-zero idle gates are retained. The executable forwards the library's
getsockopt exactly once; it records the returned SO_ERROR without clearing it
with another read. Thread-local retry diagnostics observe the subsequent close
and socket recreation. They do not attest fcntl flags (the separate 0004 CPU
fixture checks those). A predetermined 4096-record bound exits 93 on exhaustion;
missing, duplicate, malformed or dropped numeric records cannot complete.

A nonzero launcher or phase deadline first closes all four owned launchers and
attempts every guardian stop/evidence fetch independently, then reports the
original failure. Partial typed diagnostics and hashed unknown output are saved
without making a failed rank pass. A failed stop remains a failure even when its
archive was successfully fetched.

Only root runs the fleet stage. Local preparation and the host compile do not
execute TcpBootstrap, initialize GPU/HSA, query peers or acquire a lease:

```
python3 -B lib/bench/glm53-msar-one-shot/bootstrap-v3/freeze-local.py
```

After root source review, `--freeze` creates the fresh
`G/codex/msar-tcp-bootstrap-arm-v3`; it never runs children. Root's eventual
entrypoint is the pinned d64 Python in a dedicated `setsid --fork --wait`
invocation of `bootstrap-supervisor-v3.py --run --manifest-sha256 <exact hash>`.
The parent owns the EX lease and inherits the same descriptor into its children.
No service or NIC settings are changed. CPU_TCP success would support these
payload/bootstrap paths only; GPU/RDMA correctness, model quality, performance,
and the original async socket-error cause remain unassessed.
