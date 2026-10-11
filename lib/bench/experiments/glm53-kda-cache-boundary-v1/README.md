# Focused layer0 KDA checkpoint and suffix collection

This is a source-only, default-OFF diagnostic based on the exact installed h6
source used by the completed all-layer v4 capture. It preserves that fixture,
its failed/passing collections, and current BF16 flags. No runtime has been
built, staged or activated for this new patch. No native/model result is claimed.

The source diagnosis is
`docs/glm53-layer-capture-projection-diagnosis-v4.md` in the root worktree. Its
SHA, the old v4 plan SHA, every changed h6 source file and twenty unchanged
context files are pinned in `plan.json`. Removing only the new guarded hooks,
import and declared ForwardBatch field gives the original five module ASTs.
The patch adds no arithmetic or state-copy operation to the default path.

Set `SGLANG_GLM53_KDA_CACHE_BOUNDARY_PLAN` only for a root-bound diagnostic lane.
The old all-layer and MoE collector variables must be empty; selected preparation
refuses if either is enabled. Graphs/speculative/mixed/TBO/CP paths are excluded.
The plan's runtime, launcher, build, stage and capture root are deliberately null.

The seven exact A-scores RIDs, origin ID hashes and cache-salt hashes come from
the preserved packed1024 request helper and seal. They represent four separate
1277-token target constructions: cold, aligned1024 seed/cache, original packed
1600 seed/cache, and truncated packed1024 seed/cache. The three seed RIDs are
also selected to capture their depth1024 checkpoint. All output IDs and numerical
thresholds remain in the original request helper; this collector changes neither.

| Boundary | Exact hook and captured tensors |
| --- | --- |
| Suffix projection | `Glm5NextLinearAttention.forward`, after projection and before unsqueeze/conv: all253 QKV6144, beta16, forget2048, norm-gate2048 BF16 rows; actual GPU input IDs and absolute positions1024..1276 |
| Addressed initial state | `KDAAttnBackend.forward_extend`, after logical trimming, before conv-window track writes/causal conv: actual GPU query starts/cache indices and layer0 state16×128×128 FP32 plus history3×6144 BF16 at the addressed slot |
| Convolution output | Same extend method immediately after causal conv, before Q/K/V split: all253 local QKV6144 BF16 rows |
| Tracked checkpoint | After `_track_mamba_state_extend`, before return: actual GPU track slot/mask and its complete FP32 state/history at raw depth1024, on the consuming forward stream |
| Donor checkpoint | `MambaComponent.prepare_for_caching_req`, after cache depth calculation and before finished ownership selection or unfinished donation: actual keep-slot state/history and finished/raw/effective/key-depth metadata |
| Restored checkpoint | `ModelRunner._maybe_execute_deferred_mamba_cow_and_clear`, immediately after actual COW copy and before pending indices are cleared: actual COW src/dst and req-to-state map, complete layer0 source/destination state/history |
| Core | Extend method after recurrence/track copies and before physical padding: all253 local16×128 BF16 core rows |

The producer uses only identity-translated static FP32 state pools, excluding
int8 checkpoints and virtual-to-physical pools. It reads bounded GPU indices via
the same explicit D2H packet mechanism, checks bounds, then narrows the actual
state storage. No guessed slot, zero substitute, device-wide synchronization,
side stream or detached asynchronous transfer is introduced. Every selected
view records numeric data/storage pointers, byte offset, storage size, shape,
stride and addressed span before the contiguous byte copy. Values are frozen by
an immediate consuming-stream D2H packet before later mutation. These copies
perturb execution timing; no model/phase timing comes from this lane.

Each donor joins a retained immutable tracked invocation and actual track slot.
A later `prepare()` cannot silently replace that provenance. The scheduler-side
donor copy does not itself prove a cross-stream ordering edge: its bytes/address
must match the earlier consuming-stream tracked export. Likewise the CoW source
must join the donor and its destination must join the independently addressed
suffix initial state. Actual source/slot/byte joins remain native evidence gaps.

Per rank, the required inventory is `samples.bin` and `samples.jsonl`: source,
42 packet records and a final `capture_complete`. There are27 positive packets:
16 suffix stages, four tracked checkpoints, four donors and three restored pairs.
The other15 packets carry actual GPU indices. Missing donors/restores, duplicates,
bad bounds, unsupported dtypes/shapes or exhausted budgets refuse collection;
no reader may invent missing state. Every packet and field has byte hashes and
finite flags. Independent producer PID/birth/boot identities are required for the
saved reader; a producer's own identity record is not independent attestation.
The strict reader is being delivered separately by `verify_kernels`.

The raw budget is separate from v4's almost-full all-layer64MiB budget:

| Contribution per rank | Bytes |
| --- | ---: |
| Four253-row projection/semantic packets | 20,774,336 |
| Initial, tracked, donor and restored source/dest state/history:18copies | 19,537,920 |
| Four convolution outputs | 12,435,456 |
| Four core outputs | 4,145,152 |
| Fixed positive payload | 56,892,864 |
| Conservative index metadata allowance | 65,536 |
| Total source-derived bound | 56,958,400 |

The writer enforces actual raw bytes≤64MiB, individual packets≤8MiB and≤64
blocking transfers. Incremental device scratch is estimated below32MiB from the
selected contiguous copies plus byte concatenation; actual allocation/reservation
and cross-stream behavior remain unmeasured. Four-rank raw storage is below256MiB.
The parent must bound metadata/log/fetch storage separately; this is not an
all-process hard memory bound. No complete prefix activation archive is created.

The six focused CPU groups pass: zero-fuzz/offset patch application, original
AST preservation and installed26-file/default-OFF gate; real installed
ParallelState and exact Req array metadata; both actual EagerRunner/registry
copy bodies; actual deferred-CoW method ordering and initial hook before conv;
CPU byte-packet freeze/address/overwrite/limit controls; actual Mamba preparation
and retained tracked-invocation/donation checks. Tensor/stream operations in those
last checks are explicit CPU stand-ins. They prove no GPU equality or ordering.

Reproduce locally without native imports:

```sh
PYTHONDONTWRITEBYTECODE=1 python3 lib/bench/experiments/glm53-kda-cache-boundary-v1/test.py
```

The experimental Nix expression is
`pkgs/sglang/glm53/kda-cache-boundary-build.nix`, with the same call pattern as
the expert-pair expression. It overrides the existing plain GLM package, applies
only this extra patch, then checks all26 installed pins, restored module ASTs,
default-OFF import and both actual copy paths. Any base-source drift must fail
the build; it cannot silently rebase h6 evidence. The whole asset directory is
referenced so installed CPU checks retain their companions. No default overlay
or fleet configuration is changed. Nix parsing passed; no package build ran here.

For a future root-owned lane, reuse the existing capture-v4 parent/outer
lifecycle and exact request helper/seal. Rebind source-plan, diagnostic env,
reader and bounded archive fetch; keep original restoration, EX/Owned, identity,
idle and42/stop checks. Disable the old collector rather than appending fields.
Root must first bind actual runtime/launcher/build/stage, fresh private rank
roots, all four independent producer identities and installed/source hashes.
The parent must require complete reader coverage; a numerical mismatch remains
a finding. No new controller or live command is supplied by this artifact.

These captures close suffix-operand/state-content gaps, not the entire prefix
cause. Different prefix state alone does not prove it caused later logits.
Executed GEMM solutions and all prefix rows remain uncaptured. Replay also needs
the exact convolution/A_log/dt_bias parameters or separately pinned checkpoint
reconstruction, fixed arithmetic selectors and independent Q/K/V storage because
KDA can reuse V for output. Existing trained-gate/FP64 helpers can be adapted
after actual collection, with reference error reported separately from exact
same-arithmetic copy checks. No model-quality or causal PASS is implied.
