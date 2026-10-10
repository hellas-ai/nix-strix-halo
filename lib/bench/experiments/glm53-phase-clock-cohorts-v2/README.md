This is an unapplied, default-OFF observer proposal for the exact h6 runtime.
`prepare_patch.py` generates `phase-clock.patch` from hash-bound installed source;
it never edits a runtime, package patch list or frozen fixture. Removing only its
imports, decorators and three runner hook blocks restores the entire original
AST of all 16 changed modules. The existing numerical capture calls and guards
remain intact. A different runtime needs an explicit source rebase and review.

Set `SGLANG_GLM53_PHASE_CLOCK=1` only in a future root-owned arm. The fixed
`SGLANG_GLM53_PHASE_CLOCK_COHORT` is one of `whole` (default), `kda`, `dsa`, `moe`.
The default disabled decorators return their original callables exactly;
`make_phase_clock` returns before Torch import or native allocation. Enabled
hooks reject draft/speculative workers, non-TP4/PP1, non-DECODE/full graphs,
TBO/PDMUX/compile, different dimensions or graph buckets. Source-visible guards
bind hidden4096, 45 layers, mHC4, KDA layer24 (16 local heads, head128, conv4),
DSA layer23 and ordinary target C1/2/3/4 graphs with one token per request.
No forced-reference, quality, row-capture or routing flag is enabled here.

| Cohort | Fixed source calls, besides full_forward | Maximum pairs/nodes per complete forward |
| --- | --- | --- |
| whole | None | 1 / 2 |
| kda | Layer24 projection group; core total; separate conv/recurrence or fused conv-state; checkpoint call; norm/gate; output-projection quant method | 10 / 20 |
| dsa | Layer23 MLA preparation/core; indexer; paged logits/top-k; top-k transform; sparse attention | 7 / 14 |
| moe | Layer24 joined MoE; router/top-k; routed gate-up/down; activation/combine; shared branch | 9 / 18 |

These are conservative caps, not promised executed phase counts. Exclusive
branches, fused shared experts, rank-dependent indexer policy and source methods
that return early can remove work or leave a stamped no-op call. The output leaf
allows two nested quant-method entries because `apply_with_addend` can call
`apply`. Each phase limit is enforced before ordinal advancement or reservation.
An excess fails capture rather than silently dropping coverage. A numeric
`capture_inventory` records exactly invoked tags/streams, counts and loaded module
flags: selected layer kind/NextN, fused QKV path, fused shared-expert count,
MoE alternate stream and DSA indexer/skip/fusion presence. These fields do not
attest every environment option or device dispatch; the future arm must separately
bind its loaded runtime and complete fixed configuration.

Only the selected target layer installs an active layer context. Excluded
wrappers return the original body before geometry, device queries, ordinal
updates, pair reservation or stamps. Other projections, mHC, logits and
collectives are excluded. The optional all-collectives cohort is deferred; its
invocation/alias bound would expand this small experiment. Routed gate-up/down
wrap the actual installed `invoke_fused_moe_kernel`, covering per-route GEMV,
grouped and WMMA entry branches without changing routing, scales or order.

Warmups/eager calls reserve no pairs and launch no observer nodes. Across four
captured graphs the registry caps are 4/40/28/36 pairs respectively, including
stream identities. Captured marker nodes launch on **every** replay, even with
control0 or cadence64. Sampling affects clear/copy/export frequency, never the
number of captured launches. Python excluded-hook overhead can still affect eager
prefill; it is absent from steady replay of those Python bodies.

The native source is byte-identical to phase-clock-v1, SHA
`62a79d6c8ab3197fe6dcb60bf705c6d703a0250d595dbf4dd3504f326c5716ab`.
The prospective loader requires the previously compiled ELF SHA
`8aa9d28ce32b0d764512ec0db8ca7ef60f7b7b00b895ebcb719b095b11347d55`.
No new compilation or library load was performed. That ELF was compiled with
SDK53gwy; the prior standalone resolved-HIP proofs do not establish the future
model's loaded runtime or retained PM4 backend. Root must bind actual HIP APIs,
streams and loaded library identity in the eventual arm. No PM4 inference from
an environment variable is valid.

Transport/lifetime remains the original design: four slots, 4096 uint64 endpoints
per slot (128KiB device plus128KiB pinned host), 4B device control, 20B immutable
pinned selector values and four retained non-timing completion events. Per sample,
select clears32KiB and copies4B H2D before replay; end copies4B H2D control0 then
32KiB D2H on the forward stream after replay. Only the following completion event
allows host reads and slot freedom. Existing MoE fork/join waits are unchanged;
alternate-stream phases require the original joined graph dependencies before
snapshot. Buffers/events remain alive until every captured graph is destroyed.
There is no new state/input/weight copy, persistent weight duplicate, per-step
synchronization, activity profiling or GPU PMC/ioctl/reset.

Armed/complete/partial/drop records retain raw ticks and queried `clock_khz`.
Elapsed values use only `(end_tick-start_tick)*1000/queried_khz`; observed99810 is
not hardcoded and the later empirical100001.49 fit is not used to correct model
timestamps. Clock-rate qualification is explicitly `QUERIED_RATE_ONLY_NOT_CALIBRATED`.
Strict v2's containment failure remains unchanged. COMPLETE means the event-based
publication completed; it does not mean physical clock calibration or quality.
Partial endpoints, missing parts, unmatched arms and busy drops invalidate those
samples. All four cohorts fit at most one32-interval part per completed sample.

Intervals include dependencies, stalls and marker effects. KDA core contains
conv/recurrent/checkpoint calls; MLA preparation contains the indexer; MoE joined
contains routed/shared work and any collective joins. Nested intervals and
alternate streams overlap. Do not add them, subtract them into invented kernel
costs, add ranks, or infer physical busy time, DRAM bandwidth or roofline.
Actual route reuse remains unobserved by this proposal.

The first eventual model check should use **whole** only: fixed normal warmed
C1/C4 requests, matched tracing OFF/whole-ON in balanced order, existing whole-graph
HIP events and end-to-end usage/timing. Independently gate input/output/numerical
behavior with the existing reviewed model controls; do not enable a reference
path to make this observer work. Preserve original paths/configuration and collect
exact graph inventories plus forward-stream completed samples inside PID/birth/
boot and measurement brackets. Start at cadence64 and prospectively cap output
counts and collection time (for example512 outputs per cohort/control within300s,
with startup/restoration separately bounded by the existing owned machinery).
If two-node launch/copy/export perturbation is material, stop before smaller
phase attribution. Then select one justified KDA/DSA/MoE cohort, compare OFF/ON
again and require its actual phase inventory. No timing subtraction is authorized.
Root owns source freeze/build/review, native/model gates, inherited lease, typed
journal transport, production42/stop/seven-zero idle and independent restoration.
This source proposal is not a runnable fleet parent and has no live bindings.

Eight focused CPU groups cover disabled identity/no Torch/native; whole-module
AST restoration and runner event order; excluded-before-device/geometry/registry;
selected-layer cohorts/warmup/maxima; dense identity/overflow; four-slot completion
and uncorrected queried conversion; actual target/draft/dimension/bucket guards;
and installed routed GEMV/grouped/WMMA dispatch with CPU kernel stubs. They do not
qualify native execution, model arithmetic, retained replay or clock accuracy.

```
python3 -B lib/bench/experiments/glm53-phase-clock-cohorts-v2/prepare_patch.py
python3 -B lib/bench/experiments/glm53-phase-clock-cohorts-v2/test_cohorts.py
```

This v2 rebase preserves v1 bytes. All 16 decorated modules and five of six
context modules match v9qq byte-for-byte; only the existing numerical-capture
helper context changed to the typed-empty h6 version. The observer Python,
native source and native ELF are unchanged. The eight core CPU groups remain;
v2 adds an installed-source mode. The regenerated patch is byte-identical
because the changed context is unedited.
`cpu-source.json` pins the independent closure comparison and zero-fuzz
application to temporary source copies. `whole-arm-handoff.json` and
`WHOLE-ARM.md` are an unbound source-only handoff, with no executable parent.

For an experimental package, retain every original base postFixup gate before
applying this observer at the end. Then run the actual postpatch source gate:

```
python3 -B lib/bench/experiments/glm53-phase-clock-cohorts-v2/test_cohorts.py \
  --source /actual/lib/python3.13/site-packages/sglang --installed
```

This checks all 24 postpatch/context/helper/native source pins. It copies only
these files to a temporary directory, reverses the observer patch with GNU
`patch --reverse --remove-empty-files --fuzz=0`, refuses offsets, and requires all
16 restored original texts plus six unchanged h6 context texts to match exactly.
The whole-module AST and captured event-order tests then use actual installed
function text; factory/decorator/slot guards load the actual installed observer
Python with Torch/native dependencies mocked. Routed dispatch executes the
installed entry body with CPU kernel stubs. The public `model-config.json` copy
is hash-identical to the inspected checkpoint config, making the CPU gate
portable to the build sandbox without reading model tensors. No installed file
is changed, no SGLang package is imported, and no native ELF or GPU is loaded.

`rebase-cpu.json` records independent comparison of all 3,739 Python files and
forward/reverse zero-offset controls. Its installed-mode run uses a temporary
materialized h6+patch tree, **not** a built package. Actual experimental-package
qualification remains a root-owned prerequisite. Corrupt helper/native/context
pins fail before imports or reverse-patch execution. Original v1 files and strict
calibration-v2 failure bytes remain untouched.
