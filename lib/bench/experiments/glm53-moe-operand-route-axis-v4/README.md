This fresh v4 measures 16 sequential identical gate/up launches in each captured
A/B graph, using the same captured packets, reconstruction-v3 dependencies,
original 288 expert slots and byte-identical kernels as conditional v3. All
bindings remain `None`; `component.py` refuses before importing Torch/Triton.
Historical v3 sources and the failed replay-parent result remain unchanged.

Each rank first compares all48 eager baseline outputs with captured C, then
all48 baseline graphs. Candidate mode requires a new all-four-rank baseline
gate, repeats those local gates, and compares all48 eager candidate outputs and
all48 candidate graphs before timing. Graph checks fill C with NaN and require
the replay's final C to match captured bytes. Intermediate outputs from the16
launches are unobserved. Actual HIP graph inspection must show the retained
start event, exactly16 kernel nodes, and retained end event in one linear chain;
the empty graph has only its two event nodes. A different graph/runtime/event
contract fails rather than producing a timing report.

For each packet, A/B/empty graphs remain resident together; they are reset
before any operands or reconstructed B slots change. All graph warmups precede
timing. The fixed policy retains16 alternating A/B warmup replays, eight ABBA
quartets, four AA pairs and four empty controls per warm/256MiB-flush condition.
Every sample consumes its external-event timestamps before reuse and saves
whole-graph microseconds. A/B additionally report `kernel_average_microseconds`
as the whole span divided by16; empty controls use `null`. No empty-control
subtraction or speedup-based selection occurs. Numerical losses and raw paired
samples remain in the output/progress receipts.

The256MiB write is outside the event nodes, once before each whole graph, so a
flush condition does **not** make every one of its16 kernels cold. Inter-replay
CPU output checks may affect later power/cache state. Graph/event scheduling
and device effects remain inside the span; divided durations are not isolated
kernel busy time, physical-DRAM bandwidth, model/graph equivalence, OMP latency
or a whole-model roofline. Online reload and loaded-object identity remain
UNATTESTED under the preserved conditional reconstruction contract.

CPU qualification is focused on new graph bookkeeping, exact18/2-node
linear topology, event consumption/reset, final-output sentinel semantics,
new all-rank graph gates and arithmetic/source deltas. It traps Torch/Triton
imports and library loading. It does not repeat the old full writer/reader or
192-packet synthetic suite:

```
python -B test-graph-delta.py --out /absolute/fresh-cpu-receipt.json
```

Root must explicitly rebase the corrected positive-controller parent-v3, not
reuse the failed parent-v2 aggregate. The CLI/API remains
`component.py --plan /absolute/bound.json --plan-sha256 SHA --rank 0 --mode
baseline|candidate --out /absolute/fresh-output --run`, with `preflight` and
`baseline_gate(ref,input_id,all_packets)` unchanged as API names. The parent
must publish `GLM53_MOE_BASELINE_ALL_RANKS_V2`, validate baseline/candidate report
schemas ending `_V2`, require both graph cohorts, and accept only final candidate
status `PASS_REPEAT16_CAPTURED_ROUTE_AXIS_COMPONENT`. Source-policy changes
produce a fresh input_id: old eager baseline receipts cannot qualify v4.

The2GiB Torch-allocated working cap and450s native deadline remain unchanged;
the root-owned parent must retain its450s hard child bound, ownership/EX/health
and restoration gates. There is no launcher, parent freeze, lease or live run
in this source-only proposal. Native graph support, timestamps and numerical
outputs remain untested until root executes the bound experiment.
