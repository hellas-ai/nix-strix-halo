# Bounded actual-model row localization

This diagnostic localizes the earliest sampled layer-boundary difference
in the completed packed1024 construction control. Native capture remains pending.
The Nix package now includes its default-off patch and an installed-source/import
check. It changes no launcher setting or numerical limit; activation requires a
plan in the existing owned numerical experiment.

The completed saved control is bound by independent archive SHA
`e1e6be84f5b4f2d9c706ce92446cfe26d7f43f738d017ec521a10ae444541351`.
Its aligned1024 seed exactly matched cold chosen-ID scores/full vectors; the
packed1024 seed retained score maximum error `0.09251024760305882` and full
maximum error `0.521143913269043`. The original parent/outer observer failure
remains archived. This candidate does not reinterpret those errors as KDA,
projection, routing or copied-state faults.

`lib/bench/glm53-layer-input-capture-plan.py` reads the pinned ixij installed
sources, model config, completed request helper and sealed output IDs. It emits
an unapplied patch and plan. The new helper defaults OFF unless
`SGLANG_GLM53_LAYER_INPUT_CAPTURE_PLAN` names that plan. The three modified
modules only add imports, one optional ForwardBatch field and guarded
diagnostic calls. Removing precisely those AST nodes restores the original
source AST, including every arithmetic statement and branch.

The exact A-score request RIDs and salts are reused from
`G/codex/packed1024-construction-check-v1.py` (`a307f65a…`). No salted RID is
passed through the unrelated serial geometry observer. The original output-ID
seal is `3604f9da…`; thresholds `.002/.0005` and caps `.02/.005` remain unchanged.
The capture is a localization diagnostic, not an additional quality gate.

There are eight semantic rows across seven actual requests:

| Position | Actual request rows | Comparison |
| --- | --- | --- |
| 1023 | cold target1277, original seed1600, aligned seed1024, truncated packed seed1024 | Prefix-row localization; kept separate for each actual seed construction |
| 1276 | cold target1277, original packed cached tail, aligned cached tail, truncated packed cached tail | Same final semantic target row; three independent cached constructions |

Source-derived previous chronology was cold `0→1024→1277`, original seed
`0→576→1600`, aligned seed `0→1024`, truncated seed `0→576→1024`, and cached
target `1024→1277`. The new run must record its own geometry. The mapper uses
actual CPU extend/prefix lists and concatenation offsets; it checks the sampled
GPU input IDs and positions against the sealed requests before emitting values.
An individual row match does not prove matching executed GEMM tiles or temporal
KDA inputs.

Each selected forward records its CPU peer list (hashed RIDs, lengths, origin
and salt hashes, request slots, host checkpoint depth and ping-pong index),
actual GPU request/track indices, and physical/logical token counts. Each KDA
layer additionally records its actual GPU query boundaries, cache indices,
track chunk/source/destination and convolution indices before mutation.
Host checkpoint labels are metadata, not proof of GPU state copied. Source-
verified trailing padding is retained and reported; token-sharded layouts,
mixed decode, speculation, PP/DP/DCP or TBO are rejected.

Six decoder stages capture raw BF16/FP32 row bytes: entry, normalized attention
input, attention output, normalized MLP input, MLP output, and exit. Attention
and MLP inputs also retain the widened residual and mHC mixing coefficients.
KDA adds raw projection rows (QKV, beta, forget and normalization gate) and its
pre-output-normalization recurrent result. Actual config SHA `bb8f01c4…` has
hidden4096, **hc_mult4**, widened hidden16384, 45 layers and 34 KDA layers.
TP4 KDA has 16 local heads of128: mixed QKV6144, beta16, forget/gate2048,
recurrent output `[1,T,16,128]`. The official KDA projections are BF16
exceptions. The first three MLPs are dense; subsequent layers use routed MoE.

The hard payload limit is 64MiB/rank, with at most4096 blocking D2H packets and
256KiB/packet. The source dtype contract is enforced: normalized/widened
hidden/residual and KDA projected/core rows are BF16; mHC h_res/h_post are FP32.
Beta/forget/norm_gate here are the **raw projection outputs**, before recurrent
FP32 gate computation. Layer0 projection safetensors header SHA `4727368c…`
lists b/f_a/f_b/g_a/g_b/q/k/v/o weights as BF16; the fused second projection
uses BF16 `torch.bmm`. A_log/dt_bias and conv/state FP32 tensors are not captured
by these row hooks. Unsupported dtypes or residual lifetimes refuse, without
casting or truncation.

| Worst source-sized row packet | Bytes per semantic row/layer |
| --- | ---: |
| Entry and exit, each16384 BF16, no live residual | 65,536 |
| Attention and MLP input, each4096 BF16 +16384 BF16 residual +16+4 FP32 coefficients | 82,080 |
| Attention and MLP output, each4096 BF16 | 16,384 |
| Total six stages | 164,000 |
| KDA QKV6144 +beta16 +forget2048 +gate2048 +core2048, BF16 | 24,608 |

Thus `8×45×164000 +8×34×24608 =65,733,376` bytes. With conservative GPU metadata
limits (each small tensor64 elements, each element≤8 bytes),
`8×4×64×8 +8×34×7×64×8 +8×2×8 =991,360` further bytes gives
**66,724,736 bytes (63.63MiB)**, below64MiB. Layer0 entry and final exit are
actually narrower, so this bound does not depend on that saving. At most2992
packets are needed under the previous static chronology. Exceeding a bound
refuses the diagnostic. A packet holds at most256KiB of contiguous device byte
views plus a256KiB concatenation, rather than full activation/state clones.
Allocator reservation overhead is not measured by this source bound. Four
ranks may archive up to256MiB of raw tensor payload. All tensor finite flags,
raw hashes and byte offsets are retained; nonfinite data does not become a
numerical PASS. Completion requires3536 semantic/stage fields per rank.

Each packet makes one immediate blocking `.cpu()` copy on the consuming
forward stream, before later in-place writes. Capture/compilation is rejected.
The diagnostic intentionally changes synchronization and scheduling. It cannot
support model timing, roofline, or uninstrumented execution-order claims. The
existing numerical arm must uniformly set this environment for the comparison
requests, use fresh owned output roots, and keep its existing lease, identity,
cleanup and production restoration; no new ownership controller is proposed.

## Reading differences and focused replay

Compare prefix1023 and final1276 separately, in layer order. Compare raw bits,
finite flags and numerical errors; no new tolerance grants model equivalence.
Entry-equal/attention-input-different points to the mHC split, normalization or
communication boundary. KDA-projection-different identifies projection-input
or projection arithmetic geometry; it does not implicate recurrence. Equal
sampled projected rows with different KDA output still allow different earlier
QKV/gates or initial state. Equal MLP input rows with different output localize
the dense/expert/shared/combination boundary, including route population and
tile geometry. Attention differences in DSA layers need a separate finer hook.
None of these single-row observations prove which difference caused tail
logits; the requested seed1600/seed1024 rows remain distinct.

After localization, take one additional bounded capture of the earliest
relevant operation, using actual source arguments:

* KDA: capture the complete active mixed QKV/gates/beta window, actual GPU query
  boundaries and cache indices, and the pre-conv FP32 history/state selected
  by those indices after deferred COW/clear. One1024-token window has about
  20MiB of BF16 projection inputs; state is `[slot,16,128,128]` FP32
  (1MiB/slot), history is `[slot,3,6144]` FP32 (72KiB/slot). Clone before conv
  or dispatcher mutation, then invoke the exact installed backend with cloned
  states and the original AUTO selectors. Compare actual capture against its
  own replay first. A matched full semantic prefix split control must retain
  both576/448 segments and preceding state; swapping only the sampled row
  would not test recurrence invariance.
* Dense projection/MLP: retain the complete `[physical_M,4096]` normalized input
  and original weight/scales, dispatch kwargs and output. Dense gate/up is
  local `[6144,4096]`, down `[4096,3072]` at TP4. A one-row replay changes M
  and cannot test the original quantization/reduction geometry.
* MoE: retain the full normalized M input and actual router/top8 IDs/weights,
  route placement/order, expert row counts, and original launch metadata.
  Local expert gate/up is `[1024,4096]`, down `[4096,512]`. A focused selected
  row needs at most its eight expert weight/scale slices (48MiB FP8 weights),
  while keeping *all* assigned rows for those experts. Loading all288 experts
  solely for a standalone replay would exceed1GiB and is unnecessary here.
  Router/shared-expert and final combination paths remain separate controls.

Those follow-up tensor hooks/replays are a plan, not implemented or qualified
in this patch. Native invocation/output/geometry checks remain mandatory;
source metadata and CPU tests cannot attest actual device copies or equality.

## Local review commands

```sh
python3 -B lib/bench/test-glm53-layer-input-capture.py
python3 -B lib/bench/glm53-layer-input-capture-plan.py \
  --capture-root /absolute/fresh/parent-owned/capture-root \
  --plan-out /absolute/fresh/capture-plan.json \
  --patch-out /absolute/fresh/capture.patch
```

These commands have no HTTP/SSH, lease, GPU initialization, package build or
service action. Three focused CPU tests cover disabled import/calls, actual
packed/tail row mappings and wrong width rejection, exact request binding,
arithmetic/control preservation, hook ordering and zero-fuzz patch application.
The generated patch is experimental. The package includes it with capture OFF
and checks all applied/context source hashes and disabled import/calls without
importing Torch or Triton. A successful package build does not qualify capture
on a GPU or establish model equivalence.

The newly built b61p consumer
`/nix/store/5lg1khkrmj4mvjnqvzf11hbhqmj906vs-sglang-rocm-gfx1151-0.5.20`
has byte-identical originals for all three modified files and all pinned
context files, including mHC/linear dtype sources. The generated diagnostic
can therefore be added declaratively to that consumer's existing package
patch list without rebasing these hunks. This is a local file comparison,
not a loaded-runtime or fleet attestation; the MSAR dependency is a separate
variable. No package build has been run for this diagnostic.
