This is an **unapplied, default-OFF source proposal**, anchored to the exact ixij
runtime in source-pins.json. It is not in a Nix patch list and has no whole-model,
numerical, PM4, or performance qualification. The native helper was compiled
offline; the first standalone v2 calibration exited1 at2048 markers because
its predeclared containment guard failed. See the v2 calibration README and
`lib/bench/results/glm53-phase-clock-calibration-failed-v2.json`. The six
CPU groups exercise actual source bodies/dispatch with CPU stubs and the slot
protocol; they do not run HIP or import Torch. Historical OMP measurements were
HIP-event graph spans, not a full-model wall-clock ring trace.

Enablement is `SGLANG_GLM53_PHASE_CLOCK=1` with a separately built/pinned
`SGLANG_GLM53_PHASE_CLOCK_LIBRARY` and optional `..._EVERY` (default64). OFF
decorators return the original callable itself. Runner creation returns None
before Torch/native imports. The first supported scope is target-only,
non-speculative, PP1, full native HIP graphs, no two-batch overlap, PDMUX, or
Torch compilation. Draft/NextN is excluded. Eager forwards outside capture get
no stamp launches or exported phase measurements. This does not profile115K
prefill, metadata preparation before replay, deferred COW outside the model
call, or post-forward sampling.

Actual checkpoint text config is hidden4096, 45 layers (34 KDA/11 DSA), mHC
mult4, first3 dense MLPs,42 routed MLPs,288 experts/top8. These are pinned source
facts, not dynamic counts. The implementation records hidden/layer counts from
the runner's loaded config. KDA's local packed QKV width6144 is a different
dimension. Actual hidden4096 BF16 C1–4 all-reduce payloads are8192/16384/24576/
32768B; FP32 are16384/32768/49152/65536B. Each collective records its actual
captured input shape/dtype/bytes; other collective shapes need not match that
example.

| Source boundary | Exported scope |
| --- | --- |
| Glm5NextForConditionalGeneration.forward | Complete model call including embedding/layers/logits; excludes runner metadata/tail hooks |
| KDA forward_qkvbfg[_fused] | Input projection group; BF16/FP8 quant-method leaf intervals and weight geometry also retained |
| KDAAttnBackend.forward_decode/extend | Core total; separate causal_conv1d, recurrence, checkpoint copies when those calls exist |
| kda_fused_decode / aiter run | Combined fused conv/gating/recurrent/state interval; cannot divide one kernel into separate conv/state costs |
| FusedRMSNormGated + quant-method o_proj | Norm/gate and output projection |
| Indexer.forward_cuda / _get_topk_* | Indexer total / logits and top-k |
| DSATopKBackend.topk_transform | Top-k/transform including any fused selection/order work; no invented independent sort interval |
| DSA _forward_triton_decode / _forward_aiter | Sparse attention source call, distinct from indexer |
| MoEGate / TopK.forward_cuda | Router and route selection |
| invoke_fused_moe_kernel | Gate-up/down, including activation quantization inside this call and the chosen GEMV/grouped/WMMA branch |
| act_and_mul / moe_sum_reduce | Routed activation and combine when separately invoked |
| _forward_shared_experts | Shared branch, on the actual current stream |
| Quant methods apply/apply_into/apply_with_addend; batched BMM | Dense computation, excluding subsequent RowParallelLinear all-reduce; nested fallback entries remain visible |
| MHCLayerCommunicator prepare_attn/prepare_mlp/postprocess | mHC/communication source windows, with nested collectives visible |
| GroupCoordinator all-reduce/gather/scatter/fused norm | Actual group input geometry; world1/CPU bypasses are not stamped; fused norm remains combined |

All original hooked function bodies, signatures, existing decorators, arithmetic,
allocations, pointer order, scale order, and stream waits remain unchanged. The
actual ixij invoke function encloses per-route GEMV at1098, grouped at1050, and
WMMA at946. The CPU test executes that function's unedited body for all three
dispatches with stubbed tensors/kernels. The selected routing/classifier condition
is CPU metadata; no route IDs or state values are read back. Actual expert reuse
is unassessed. A later separate extension could copy at most4×8 route IDs/masks
per42 routed layers into the same selected snapshot, preserving route order.

Transport and cost are explicit. Every captured interval adds **two one-thread
stamp nodes on its source call's stream**. On unsampled replays they still launch
and load/branch on a device control word. Cadence cannot remove these launches.
Only actual capturing calls reserve keys; warmups reserve none. Cumulative
registry capacity is2048 pairs/4096 endpoints across captures and stream handles.
Each sample's marker_nodes is its exact captured inventory, not that capacity or
a guessed layer multiplier. Registry overflow aborts capture instead of dropping
phases.

Four slots own128KiB device timestamps +128KiB pinned host timestamps,4B device
control and20B immutable pinned selector constants. Four precreated non-timing
HIP event handles and the ordinary CPU registry have additional unquantified
driver/host allocation. There is no input/state copy or persistent duplicate
weight. Each selected sample clears32KiB and selects its slot with4B H2D before
replay, then resets control with4B H2D and snapshots32KiB D2H **on the actual
forward stream after replay**. The existing alternate-stream joins precede this
snapshot. A retained event is recorded afterwards; query on a later step must
complete before host reads or slot reuse. These copies remain outside existing
0038 start/replay/end events; they still affect end-to-end latency and host runner
time. No unrelated-stream append counter, per-step synchronize, wait-event,
activity profiler, GPU PMC, ioctl, or reset is introduced.

Each selected sample emits a numeric ARMED receipt; completed samples emit all
parts of at most32 intervals/issues each. Missing/reversed endpoints are
INVALID_PARTIAL, busy slots emit INVALID_BUSY_SLOTS, and unmatched ARMED or missing
parts remain incomplete in a collector. Original partial bytes must be retained.
Export latency, final undrained slots, dropped samples and cadence limit coverage.
Intervals include stream stalls/dependencies and marker effects. Parent/child
intervals overlap, collective/compute may overlap on alternate streams, and
rank clocks are not synchronized. **Do not sum intervals or ranks into physical
GPU busy time, bandwidth, or a model critical-path roofline.**

The pinned HIP header defines wall_clock64 via __ockl_steadyctr_u64 and describes
its constant frequency queried by hipDeviceAttributeWallClockRate. This source
supports the intended unit conversion; actual native timestamp/replay correctness
is still untested. PM4=1 is not backend attestation. The proposal installs no
profiling callbacks, but retained replay and identical graph topology still need
an actual bounded proof.

The next execution, owned by root only, should be a standalone production-resident
control (≤90s GPU, allocation well below1MiB). Build/pin this helper offline first.
Capture a fixed numerical kernel and empty stamped chains at0/2/128/512/2048/4096
nodes. Retain graph/event/native allocations; exercise all four slots, read only
after completion, compare untouched input/output/canary bits with control0/1, and
test missing endpoint/drop controls. Compare captured wall-clock endpoints with
completed external HIP events and inspect actual captured node inventories.
Collect raw empty-chain timing and whole-graph OFF/ON/control0/control1 timing;
do not subtract an assumed per-stamp constant. Preserve actual retained-PM4 proof
where available, or label the native HIP control honestly. No hardware counters.

Only after that gate: a separately bounded matched C1/C4 warmed14K model arm,
same runtime/settings/indexer/kernel paths, with whole-graph0038 events enabled.
Start at every64; choose a prospectively fixed smaller cadence only if the
standalone overhead and available token count justify it. Capture/replay inventories
must contain the full_forward endpoints and required actually invoked phase
families, with loaded runtime/target dimensions/PIDs/boots and exact journal time
brackets. Compare normal request timings with tracing OFF and ON in balanced order
to expose launch/export perturbation. Native calibration and model observer
correctness/quality are separate gates. Root owns the lease, commands, source
freeze, typed journal transfer, exact42+stop/idle verification and restoration.

The initial whole-model attribution should use existing0038 whole-graph events
and host submission fields first. Source review counts at least283 high-level
intervals/566 stamp launches in this full proposal, before dense/routed leaves,
DSA, collectives and checkpoint wrappers. The completed empty512 cohort's raw
medians were2.820us without stamps,877.772us with stamps/control0 and930.611us
with stamps/control1. These standalone costs do not predict model overhead, but
sampling cadence cannot remove their captured launches. A later finer observer
should filter unselected wrappers before reserving pairs or stamping, initially
selecting fixed representative KDA/routed/DSA layers in separate small cohorts
and comparing whole-request tracing OFF/ON. Representative-layer measurements
do not establish totals across the model.

C1/C4 shapes do not independently multiply registry capacity: pair keys use
phase/layer/ordinal/actual stream, and the installed runner shares one global
capture stream. Capacity is the union across shape-dependent paths and streams;
exact native model inventory is still unobserved.

Local checks:

```
python3 -B lib/bench/experiments/glm53-phase-clock-v1/prepare_patch.py
python3 -B lib/bench/experiments/glm53-phase-clock-v1/test_phase_clock.py
```

The patch is anchored to ixij only. source-pins.json also inventories corresponding
nsr2 files for comparison; an equality/missing-method audit is in cpu-source.json.
It is not permission to apply this patch to original nsr2 production. No previous
fixture, runtime, package patchlist, or completed measurement was modified.
