# Saved normal/forced bridge graph spans

`extract.py` reads completed archives and the existing pinned package source.
It imports no serving package and runs no subprocess, network request, profiler,
GPU operation or service action. Its first run read is the final restored
receipt. Missing or incomplete restoration fails before journals or
configuration are read. Numerical `FAIL_NORMAL_FORCED_BRIDGE` is accepted only
with completed restoration and independent outer qualification; that numerical
status remains in the report and yields no quality claim.

The exact immutable source contract is normal-forced-bridge-arm-v1 bundle
`27a96f41aa1ebb6164424efaf82535850c86ea7bf132641ece27c8ab7e9a44b8`
with all 59 files verified. Its outer parent is
`5f968c8ffa902cf387ea4a3f8cb119242ef1f26e15311c12268644c5f59653f4`.
The source pins, archived launch settings and before/after configuration bind
zm7d/fz2, sampling every 32 runner executes, eight event slots, target TP ranks,
PID/birth identities and the exact per-node NORMAL-score clock brackets. The
extractor checks sealed run inventories, unchanged four boots and benign
drop-ins, absent99, cleanup owner/receipt bijections, strict final idle and
production chat42. It attests saved whitelisted environment/library mapping
receipts; it does not establish tensor immutability or currently loaded Python
byte identity independently.

Only target `DECODE` records with four live requests/four live tokens and the
four-request capture are selected. Selection uses the inclusive node-local
`host_submit_end_monotonic_ns` interval between NORMAL-score marks. Delayed
event polling does not move a sample into its collection step's phase. Samples
from prescribed A/B replay, different identities or other geometries are
excluded. Reports preserve separate ranks, actual attention variant counts,
context maximum ranges, quantiles, sample-step gaps, poll delays and observed
cumulative busy-ring drop counters. Quantiles use linear interpolation at
`(n-1)*q`; no durations are summed across ranks.

These are diagnostic graph spans from a numerical bridge, **not normal
performance measurements**. The score collector includes warmups, logprob
work and an enabled reference hook. A selected ordinary request lacks the
prescribed custom key, but neither flag-off equivalence nor older-package
performance is established. Forced replay timings are excluded rather than
relabelled as ordinary performance. No per-request, output-position, kernel
family or collective attribution is available.

In the pinned runner, `load_batch` precedes `begin`, and markers surround
`backend.replay`; `end` precedes `host_done`. `graph_gpu_elapsed_ms` measures
the launch-stream HIP start/end interval including device dependencies/TP
waits and the ending marker. `host_graph_submit_ms` is the host backend replay
call span. `host_runner_submit_ms` is the broader runner load/submit span.
Graph events exclude pre-replay metadata/read-done and post-forward sampling.
They are not kernel busy time or a synchronized cross-rank critical path.
`GLM_PM4=1` and mapped retained libraries show the requested/loaded setting,
**not positive retained-PM4 replay attestation**. Hardware counters are absent.

Cadence applies to the runner, not each request/group. Selected step gaps
cannot distinguish other batch sizes, sparse sampling, missing records or
busy-ring drops. Drop counters are cumulative observations at later polls,
not precise phase-boundary counters. There is no final ring drain, so a
sampled event may never produce a saved record. The bracket is based on host
submission end and does not establish that both GPU markers lie inside it.
The collector's numeric PID is hook-emitted; trusted journal `_PID` was not
retained. Unknown or malformed timing fields are rejected without echoing
saved content.

After the root has completed restoration, run locally with a fresh report
path, outside the sealed input run:

```sh
python3 lib/bench/glm53-saved-graph-spans/extract.py \
  --bundle "$G/codex/normal-forced-bridge-arm-v1" \
  --run "$G/runs/COMPLETED_BRIDGE_LABEL" \
  --checks "$G/runs/COMPLETED_BRIDGE_LABEL-root-checks" \
  --out /tmp/bridge-graph-spans.json
```

`test-extract.py` exercises synthetic saved data only. Its negative controls
cover uncompleted receipts, changed boots, duplicate/cadence errors, nonfinite
or missing fields, identity/geometry filtering, symlinks/extra inventory files
and secret-bearing unknown records. Its field contract is compared with the
actual frozen collector AST. It does not qualify live graph performance.
