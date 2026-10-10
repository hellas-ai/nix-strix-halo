The stream-only benchmark is a fresh, counter-free useful-byte reference. Its
default action prints a local plan and imports neither Torch nor Triton. Root
owns any GPU launch, deadline, idle checks and health checks under the campaign
lease. This script does not acquire a lease or issue model requests.

The launchable adapter reuses the BF16 parent and its guardian. Guardian bytes
remain identical (`aafb9156…`); the parent adds a required `--host` and changes
only fixture/inventory bindings. Its ownership, inherited EX attestation,
authoritative idle gates, four-rank PID/birth/boot/dropin snapshots and independent
final health checks are retained. The supervisor runs hosts sequentially under
one EX lease and verifies the exact untrimmed `42` response with finish `stop`,
seven integer-zero loads, unchanged identities across all lanes and owned cleanup.

Root reviewed and froze the source, then completed the four sequential lanes
on 2026-10-10. The preparation and launch interface is:

```sh
TASK_ROOT=/mnt/Home/src/nix-strix-halo-glm53-roofline
TASK_FIXTURE=/mnt/Home/src/nixos-config/artifacts/glm53-campaign/codex/stream-reference-fixture-v1
TASK_PYTHON=/nix/store/d64q19q1xjdwfhqx6czvrjgrhq0n3lcc-python3-3.14.7/bin/python3
$TASK_PYTHON -B "$TASK_ROOT/lib/bench/glm53-stream-only.py" prepare --out "$TASK_FIXTURE"
# Use the manifest SHA printed by prepare; all five source pins are rechecked.
$TASK_PYTHON -B "$TASK_ROOT/lib/bench/stream-reference-wrapper/supervisor.py" \
  --fixture "$TASK_FIXTURE" --manifest-sha MANIFEST_SHA --label codex-stream-reference-v1 --run
```

The guardian invokes `remote-helper.py run --campaign-lock-held --plan PLAN
--out GPU_JSON`; the helper rejects a different plan before importing Torch.
Without an action it prints a local plan and creates no children or lease.
`cpu` reports exact CPU pattern/hash/checksum references and leaves native status
`NOT_RUN`. The supervisor accepts six unique groups and all 120 positive finite
raw samples per rank only after exact checks and both measured memory gates pass.
Its `--report GPU_JSON` option validates a saved report locally against the same
explicit pinned fixture. The fixture has five files plus its manifest; the
wrapper and focused check remain source files outside it.

Default add arrays are 256 MiB each (768 MiB total); the read-heavy input is 512 MiB.
The process must report both peak Torch allocated and reserved memory below
1 GiB. Context/driver allocations and the model in another process are excluded.
Add arrays are freed and the private allocator cache released before the read
control. Root must run this with the resident model idle and coordinate all four
ranks; no physical fleet exclusivity is implied.

Three fresh binary-fraction patterns vary values and positions. The read kernel
checks every 8192-element block against independent CPU sums, with two alternating
nonzero checksums. Add checks the full 16384-element pattern, distributed samples
and the last element. Fresh NaN outputs must be overwritten before warmup. Five
warmups precede 20 individually completed event samples per case; all raw samples
are retained. Eager event intervals include possible enqueue gaps and device
scheduling. Completion waits can alter cache state. The read-heavy control has
reduction arithmetic; its native code/cache policy is not yet qualified.

These arrays are smaller than the historical three 1 GiB arrays used for 228 GB/s.
The result is useful-byte throughput, not physical DRAM traffic or a hardware
ceiling. No perf event, GPU PMC, profiler, reset, collective or full model runs.

The completed archive is
`lib/bench/results/glm53-stream-reference-native-2026-10-10.json`, SHA
`616f90be51f3c938132cad896ac7ea69ad31fa95a64f7efdb0367f3fc307b812`.
It retains all 480 raw event times, exact reference checks, independent
validation and original parent/supervisor hashes. Per-variant useful GB/s:

| Host | Read/read/write, three variants | Read-heavy, three variants |
| --- | --- | --- |
| strix-1 | 226.89 / 227.23 / 226.37 | 235.43 / 236.77 / 236.37 |
| strix-2 | 229.37 / 229.32 / 229.22 | 239.10 / 239.00 / 238.78 |
| strix-3 | 229.52 / 229.38 / 229.74 | 239.65 / 239.32 / 239.55 |
| strix-4 | 229.20 / 229.00 / 229.15 | 238.32 / 237.99 / 238.05 |

Every lane remained below 1 GiB peak Torch allocated/reserved memory
(805516288/807403520 bytes). All four production PID/birth/boot identities
were unchanged throughout the entire sequence; each parent returned exact
`42`/`stop`, seven integer-zero idle fields, and local/remote owned-zero
cleanup. One actual EX file description was retained through aggregate
cleanup and closed afterward. These results refresh the conditional
useful-byte reference; they do not turn it into a physical memory ceiling.

For an OMP graph-span measurement, reuse the existing session parent's lifecycle
and exact measurement argv. Its source still pins old h3; minimally update SERVE
and the environment fixture to current jf8 while retaining exact ixij, set forced
reference/geometry/cache-depth diagnostics 0, and keep adaptive 0/1 plus cadence 4
and graph buckets 1/2/3/4. The numeric parent's current jf8 pin/binding already
provides the corresponding source example. Removal only removes 99 and restarts
the current declarative production unit (y217/nsr2); no restoration rewrite is
needed and no 50 dropin should be introduced.

The graph hook is already ON every 32 steps/eight slots. Before restoration, add
four bounded owned journal reads using the existing node-side numeric graph
filter in pm4_redaction.py. Bind trusted journal PID, current boot and node-local
measurement bounds; keep only numeric records and hash unknown lines before
persistence. Preserve their original capture steps/times. Summarize using
glm53-graph-timing-summary.py, grouping actual batch/context/attention geometry.
No installed runtime change is needed. Pending samples are not drained, phases
are not inferred by that summarizer, ranks must not be summed, and graph spans
cannot establish kernel-family busy time, physical bytes or actual PM4 replay.
