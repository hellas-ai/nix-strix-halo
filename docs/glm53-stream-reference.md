The stream-only benchmark is a fresh, counter-free useful-byte reference. Its
default action prints a local plan and imports neither Torch nor Triton. Root
owns any GPU launch, deadline, idle checks and health checks under the campaign
lease. This script does not acquire a lease or issue model requests.

```sh
/nix/store/ixij0z28hx9j656rk2vw6l71aj4hi94d-sglang-rocm-gfx1151-0.5.20/bin/sglang-python \
  /mnt/Home/src/nix-strix-halo-glm53-roofline/lib/bench/glm53-stream-only.py \
  --run --out /tmp/NEW-stream-reference.json
```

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
