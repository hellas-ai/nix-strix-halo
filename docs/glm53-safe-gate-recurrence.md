# Trained safe-gate checkpoint and recurrence fixture

The new fixture is prepared and checked offline against runtime `96558ww9zkpjw9igr00m6lhabva6xjj2`. No GPU run, API request, SSH action, or service change has been performed. The [CPU receipt](../lib/bench/results/glm53-safe-gate-cpu.json) records the source checks and ownership tests. The older direct checkpoint run used `lower_bound=None`; it did not exercise GLM's trained `-5.0` safe gate or generic recurrent decode.

[The helper](../lib/bench/glm53-safe-gate-check.py) freezes exact checkpoint bytes for KDA layers 0, 22, and 44. Each layer uses rank 0 of TP4: 16 of 64 heads and 2048 of 8192 channels for each q/k/v convolution. It records full tensor and selected-slice hashes, headers, offsets, shapes, dtypes, and checkpoint/config/index hashes. The 15 selected files contain 172224 bytes. A_log and dt_bias are FP32; convolution checkpoint bytes are BF16 and cast exactly to the model's FP32 convolution-weight dtype. Synthetic fixed-seed activations are used; these are not recorded model activations.

The same-arithmetic checkpoint checks preserve the earlier geometries:

| Prefix + extension | Independent extension | Saved depth | Snapshot chunk | Raw conv history |
| --- | --- | --- | --- | --- |
| 4096 + 3484 | 3072 | 7168 | 48 | 3069–3071 |
| 576 + 1024 | 448 | 1024 | 7 | 445–447 |

The early layer has all six original contiguous/strided/packed layouts and both one-chunk/one-token shifted controls. Middle and late layers repeat both geometries in a strided packed row. Actual installed scheduler/index and FP32 copy methods provide metadata and destinations; corrected 0039 GLM static and adaptive paths both select absolute 1024/7168 depths. Canaries protect unused slots, neighboring layer envelopes, and untracked rows. A positive result requires bit-identical state, history, and suffix output. The valid but wrong shifted controls must differ; the fixture does not claim the kernels reject a valid wrong index.

Generic recurrent decode and extend receive identical post-convolution QKV bytes and cloned initial FP32 state. At every one of 192 prefixes, generic state and output are compared with a CPU FP64 direct delta-rule reference. Extend is separately evaluated at prefixes 1/64/65/192. Its QKV arguments are cloned because chunk output can reuse V storage; `return_intermediate_states=True` is explicit. Convolution update uses a separate history pool and is compared with convolution extend, so its output rounding is reported separately from the KDA comparison.

The independent reference represents state as `[V,K]`. It normalizes q/k with epsilon 1e-6, forms decay `exp(-5*sigmoid(exp(A_log)*(a+dt_bias)))`, decays along K, applies `beta*(v-Hk)` with beta sigmoid, adds the outer product with k, and projects with q and scale `128**-0.5`. It contains no chunk solve, gate cumulative sum, kernel address calculation, or snapshot selection. A non-square analytic test and a separate Python-list reference check the CPU tensor formulation.

Every 15 tokens cover all pairs of sigmoid arguments −10/−2/0/2/10 and raw beta −10/0/10. BF16 gate inputs report the achieved argument after rounding; an additional FP32 gate-input control for layer 0 separates that rounding. Raw QKV scales .125/.5/1/4 and a finite initial-state scale 32 probe a wider numerical range. Different arithmetic paths report maximum error, RMS, reference magnitude, and relative L2. They receive no tolerance-based equivalence PASS and establish no model distribution or performance claim.

The private frozen bundle and parent plan live under `G/prefill/codex/safe-gate-fixture-v2` and `safe-gate-parent-plan-v1.json`. The parent wrapper requires an inherited, actually held exclusive campaign lock. Its guardian owns a new session, records PID birth/PGID before GPU exec, reserves the leader with WNOWAIT through cleanup, and bounds the fixture at 600 seconds and guardian at 630. The SSH launch wait is 660 seconds; copying and final checks have separate limits. Typed, fsynced progress records include ordered sequence/elapsed times and UTC timestamps. Python stacks every 60 seconds diagnose stalls without dumping locals.

The declared limit is less than 1GiB of this process's measured peak Torch allocation. Startup/current/peak receipts and failure receipts are required; this excludes the HIP context, other untracked driver allocations, and production process memory. No full model is loaded. Before any future root-owned run, the exact runtime closure must exist on strix3. After cleanup, the wrapper independently checks unchanged four PID/birth/boot/drop-in records, actual production answer 42, and strict zero authoritative load counters with a bounded 15-second final wait. Eleven CPU wrapper/guardian tests cover timeout, pre-setsid failure, exit3 preservation, independent final checks, and real flock ownership; seven helper tests cover source/data tampering, pure import/freeze, and durable failure stages.

An independent source review found no contract blocker for the frozen helper. It confirmed stored state orientation, prefix1 input protection, tuple return mode, snapshot timing, and matching selector buckets. Source review performed no kernel execution. Every different-arithmetic `finite` field must be inspected: a finite=false extend report is not numerical equivalence, even if the separate same-arithmetic checkpoint result is exact.

The separate wrapper v3 supersedes the v2 process wrapper. Its numerical helper, plan, selected parameter data, and numerical CPU receipts are byte-identical to v2; the [wrapper receipt](../lib/bench/results/glm53-safe-gate-wrapper-v3-cpu.json) records every reused hash. The frozen parent plan is `safe-gate-parent-plan-v2.json`, referencing `safe-gate-fixture-v3`. The old v2 bundle remains unchanged.

The [new parent](../lib/bench/safe-gate-wrapper/parent-arm.py) reuses the reviewed corrected-cache-v4 gated owner function, adding a limit of 16 validated records. Unknown SSH/SCP output is hashed before persistence, and a bounded writer caps each log at 256KiB plus a final hash/count summary. PID/birth/PGID receipts are atomically fsynced before the actual command can execute. Snapshot consumers require one validated record.

The [guardian](../lib/bench/safe-gate-wrapper/remote-guardian.py) and dedicated local supervisor enable and verify Linux child subreaper. Birth-pinned adopted children remain owned after a child escapes into a new session and its leader exits. Identified zombie descendants are reaped while the original leader remains reserved with WNOWAIT. The supervisors run serialized owned commands and do not share unrelated child processes.

Thirteen CPU wrapper tests pass. Both local and remote success-fork controls leave a TERM-ignoring escaped-session child after leader success, then verify it is killed and reaped with zero owned descendants. The local command checks that its ownership receipt already exists before command work. Ten thousand secret-marker output lines are absent from saved logs; truncation and byte limits are checked. Existing timeout, pre-setsid failure, exit3, strict idle, actual flock ownership, and independent final-check controls remain covered. No live command or GPU fixture was run for this revision.

The first live v3 attempt stopped during `cuda-initialization`, before numerical
stages, with `RuntimeError: Invalid device argument`. The helper resets
allocator statistics before explicitly initializing the device. The
[failed-run receipt](../lib/bench/results/glm53-safe-gate-initialization-failure-2026-10-09.json)
preserves the outcome. All four production PID/birth/boot/drop-in snapshots
remained identical, exact chat42 and strict idle passed, and owned cleanup was
zero. No trained GPU numerical qualification follows from this attempt.
