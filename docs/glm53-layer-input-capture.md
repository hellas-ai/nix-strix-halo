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
variable. The subsequent diagnostic build and four-host staging are recorded
below; native collection remains a separate qualification step.

## Prepared actual-model collection

Root subsequently built the diagnostic declaratively and staged its closure on
all four ranks. The derivative uses runtime
`/nix/store/0qbajpwva5yjqrbxw0gbcsds10zwnn8d-sglang-rocm-gfx1151-0.5.20`
and launcher `/nix/store/kvrcicfar7r068ckpanx2zbjashsbv28-glm53-serve`.
Its local plan verifies all15 installed capture/context source hashes and binds
the completed staging result `37b954c42e8c5d36bfa61b72a107f1a5994d0a67eec7c8b184f234469b39837e`.
That historical staging receipt does not replace the arm's current idle and
production snapshot guards. This collection has not been executed here.

```sh
python3 -B lib/bench/test-glm53-layer-input-capture-arm.py
python3 -B lib/bench/glm53-layer-input-capture-arm.py
/nix/store/d64q19q1xjdwfhqx6czvrjgrhq0n3lcc-python3-3.14.7/bin/python3 -B \
  lib/bench/glm53-layer-input-capture-supervisor.py
```

All three commands are CPU/local-only. After review, root can add `--run` to
the supervisor command. This reuses the existing session supervisor's actual
EX lease, durable pre-exec owner, inherited descriptor, WNOWAIT cleanup and
finally lease closure. One static lane gets3600 seconds, including the existing
720/900/360/600-second startup/measurement/removal/health bounds plus bounded
archive collection. The parent execute body changes only by one setup call;
restoration removes99 and returns to the current declarative production unit.

The exact original36 requests,28 HTTP calls, A/B phases, scores32/full4,
seal `3604f9da8192d140aeb88dc16e7bf1717a1191d486e51bbcd1bd3009b9a16b0b`,
forced positive-DECODE coverage and numerical floors/caps remain unchanged.
The uniform capture environment selects only the seven exact A-scores RIDs and
salts, covering eight rows. The prospective host observer now requires
`before_insert` for a finished zero-depth filler and `skip_insert` for the
unfinished zero-depth seed. The failed original observer/run is untouched.
Reanalysis of its actual four-rank filtered logs passes this corrected observer;
an unfinished-seed wrong-stage negative still fails.

Fresh rank-owned files live below `RUN/raw-capture/rank-N`. Each owning node
copies its two files into `RUN/captures/HOST` with90 seconds maximum, fresh
outputs, source inode/size/mtime stability and independently hashed byte counts.
Limits are64MiB payload and16MiB metadata per rank; source and archive copies
together can consume640MiB shared storage. All four fetches are attempted even
if host chronology fails. The local reader has180 seconds and checks raw
offsets/hashes, finite flags, all3536 required identities, GPU input ID/position
bytes, recorded request slots, query boundaries/cache indices, actual physical
token shapes and each rank's completion marker. Field, archive and invocation
data remain separately attributable to the source-pinned parent evidence.
The reader does not authenticate a producer PID from file contents.

`capture-localization.json` reports seed-prefix position1023 and cached-target
position1276 as separate comparisons against their cold rows, with the first
sampled differing stage, per-layer deltas and invocation/cache metadata.
Matching sampled rows do not prove matching full GEMM tiles, route populations,
KDA histories or earlier inputs. Prefix differences do not establish a cause
of tail differences. Collection PASS means bounded finite evidence is complete;
the original numerical assessment remains independent, including a reproduced
packed mismatch. Instrumentation performs blocking D2H copies and may alter
ordering/timing; this arm supplies no performance or model-quality PASS.

Four focused CPU groups verify exact request/threshold identity and actual
saved host chronology, parent/outer command binding and one-call execute delta,
archive freshness/hash/offset/finite failures, and independently separated
prefix/tail localization. Small constructed tensor bytes in those tests are
explicitly CPU fixtures, never native activation evidence.

## First lane failure and topology correction

The first actual collection exited1 before creating activation files. All four
rank journals bind the exception to the installed `prepare` hook at line69:
`ParallelState` has no `moe_tp_size` attribute. The client disconnect is a
symptom of that diagnostic API error. Production restoration passed exact42
with `stop`, seven integer-zero idle counters, unchanged boots/drop-ins and
cleanup of11 parent commands plus the one outer parent, with EX retained until
cleanup. The failed run remains immutable. The independently checked receipt
is `lib/bench/results/glm53-layer-input-capture-failed-v1.json`
(`c31f586e2936247e011035d44b3217cd6a170bd56c72940df9c0be87313fd3e4`).
The corrected bounded journal collector is
`lib/bench/glm53-layer-input-failure-journal-v3.py`; its terminal run collected
all four filtered journals without changing production. No numerical or
performance conclusion follows from the failed capture.
The corrected guard uses the real slotted `ParallelState` fields:
TP4, EP1, MoE-DP1 and CP1. Installed `derive_parallel_widths` defines MoE-TP
as TP divided by EP and MoE-DP; CP1 also excludes its MoE-DP/attention-CP
group alias. No runtime import or fallback guess was introduced.
The CPU test loads the exact installed dataclass, executes the two pure
installed width functions and runs prepare with the seven original selected
A-scores request bodies and eight sample windows. It reproduces the old
missing-attribute failure, accepts the corrected shape, and rejects changed
EP/DP/CP/TP or sealed prompt identity without importing Torch/Triton.

Regenerated source pins are producer
`a2e282626c2f9139edfd27afe40ad3083c5728a80b8b97f2957c9b3b9a818b7c`,
patch `9c6e825c12f4fcf479e123bfcf7db4a4cd13ac6f25f8231fcb2edc8b244a01f4`,
and review plan `570870148396d07f58027491e218ec7912abf808aed69dde0d3fb98b98b961fa`.
The plan keeps15 producer/context pins and records two separately labeled
CPU topology-source pins. It changes no case, tensor schema, arithmetic,
capture budget or numerical threshold. Four producer/source CPU groups pass.
The old runtime, staged receipt, frozen sources and failed lane remain
unchanged. Rebuild/restage and a fresh arm's explicit runtime/launcher/plan/
stage/label bindings are required; the old arm's plan pin refuses the new
review plan. Fresh build and staging evidence are recorded below.

Root subsequently rebuilt the corrected producer with Nix (actual terminal
session13475, exit0). Installed capture/context checks passed. Comparing3739
installed Python files with the failed0qbaj runtime found only the producer
changed; its guard also uses the exact two installed topology sources. The
fresh runtime is `nn8f5jpxwwcvvrijhy41n8bxxrrzipmx-sglang-rocm-gfx1151-0.5.20`
and launcher is `2cnkjdyi0rq67h1cs59kpy61mci9885h-glm53-serve`.
The native MSAR C++ source stays identical but its rebuilt ELF differs, so no
binary identity or model qualification is inferred. The build receipt is
`lib/bench/results/glm53-layer-input-capture-build-v2.json`.

Fresh staging completed on all four hosts (terminal session66503, exit0).
Each host verified21 pins:15 producer/context files, two topology files,
launcher, native MSAR, MSCCL++ library and the controller Python. Sixteen owned
commands cleaned to zero; the four production identities stayed unchanged,
seven idle counters were zero and EX remained held until cleanup. The staged
archive is `lib/bench/results/glm53-layer-input-runtime-stage-v2.json`.
The subsequent v2 activation capture failed during its first request; the
completed attempt and identified cause are recorded below.
The v2 arm/supervisor are separate adapters over the pinned, unchanged v1
sources. They bind runtime
`/nix/store/nn8f5jpxwwcvvrijhy41n8bxxrrzipmx-sglang-rocm-gfx1151-0.5.20`
and launcher `/nix/store/2cnkjdyi0rq67h1cs59kpy61mci9885h-glm53-serve`
(bin SHA `3e5b9df618835c43028eb0ebb5b5796cf6d2fe4407ee7eb704dfff9eda3c01a4`).
Local checks cover15 producer/context files plus both topology sources; staging
requires21 verified files per rank. The completed
`codex-glm53-layer-input-runtime-stage-v2/result.json` is now bound at SHA
`5d44b964b1e1860e56d8cd10ed15f2546935abdc2a1fa8218ca1db1a64d0d6e9`;
its saved status is `PINNED_LAYER_CAPTURE_RUNTIME_STAGED`, with all four21-file
maps verified, no failures, unchanged production identities and zero owned
descendants. The supervisor's parent source hash is refreshed accordingly.
The inherited reader/check/seal/window/limits and3600-second
ownership/restoration body are unchanged; fresh v2 namespaces replace v1.

```sh
python3 -B lib/bench/test-glm53-layer-input-capture-v2.py
python3 -B lib/bench/glm53-layer-input-capture-arm-v2.py
python3 -B lib/bench/glm53-layer-input-capture-supervisor-v2.py
```

These default commands are CPU/local-only and open no lease or child. Two
focused tests cover the unbound-stage refusal, exact CLI/paths and unchanged
execute body, using explicitly constructed stage-shaped CPU data for the
positive binding and wrong-launcher/missing-topology negatives. After actual
staging is bound, root may run the v2 supervisor with the pinned standard
Python command above and `--run`; no live retry is authorized by this source
preparation alone.

The fresh `glm53-layer-input-failure-journal-v4.py` collector defaults to a
local plan. An unbound launch-through-restoration window refuses `--run`
before ownership or queries. Root subsequently bound the completed v2
attempt's actual launch-owner and terminal-parent timestamps. It
reuses the stage's owned run/identity/idle/cleanup body with no closure copy,
and saves only bounded source frames, exception/fatal classes, message hashes,
unit/PID/boot/invocation/timestamps. Binary/null journal messages and `--all`
are retained.
The journal plan checks the pinned ownership/health helpers and manifest,
without requiring mutable producer paths in the historical build receipt;
that receipt is only a legacy lifecycle pin, not build/runtime qualification.
Two focused local checks exercise unbound refusal and the actual remote
parser on binary/null/generic failures with private descriptions excluded.

The v2 capture reached candidate idle, then failed during requests (actual
outer session57555, exit1). All four bounded journals identify `prepare`
line86 and `digest` line24 followed by the same TypeError: the installed
`Req.origin_input_ids` is a CPU `array.array`, which direct JSON serialization
does not support. The exact56-byte exception digest independently matches
`ba75016e7b87d5a1a1ae6dbe178a5b9fa668b06e84d1bae7fa950f31dbdd8555`.
This is a second diagnostic representation bug before Writer creation; no
activation bytes were captured. `ForwardBatch.can_run_tbo` is an actual
property in this runtime and is not the failing guard.

Root's v4 journal collection completed (session5322, exit0), querying
epochs1791662718 through1791663343. Twelve read-only owned commands cleaned
to zero, production identities stayed unchanged and both seven-field idle
checks passed. Capture restoration separately passed the exact42/stop chat,
all four original boots/empty drop-ins and strict idle; its eleven parent
commands and one outer command cleaned to zero. The exclusive descriptor
remained held through cleanup and closed before the actual terminal return.
The preserved failure archive is
`lib/bench/results/glm53-layer-input-capture-failed-v2.json`. It does not
attribute a model arithmetic, GPU, NIC or collective fault. A representation
fix requires a fresh build, stage and v3 activation namespace.

Fresh v3 stage/arm/supervisor adapters reuse the pinned root v2 source bodies.
The prepared adapters initially left runtime, launcher and build/stage hashes
unbound and refused execution before ownership. Stage count22 comprises the unchanged15
producer/context files, two topology sources, one separately recorded
`srt/managers/schedule_batch.py` request-metadata source and four native/launcher/
Python pins. The fresh review-plan path is
`experiments/glm53-layer-input-capture-plan-v3.json`; the build receipt is
`results/glm53-layer-input-capture-build-v3.json` with schema
`GLM53_LAYER_INPUT_CAPTURE_BUILD_V3` and
`request_metadata.actual_installed_source_pins` matching the plan's
`request_metadata_source_sha256` map. The existing reader, requests, seals,
windows, thresholds, capture limits and restoration remain unchanged.

Root first fills the arm's actual build/runtime/launcher/plan bindings and
refreshes stage `ARM_SHA`, then runs staging in its existing dedicated owned
process. After successful staging, root fills `STAGE_SHA` and refreshes the
supervisor's `PARENT_SHA`. Stage and capture namespaces are fresh v3 labels;
the stage's1000-second and capture's3600-second bounds are unchanged. Historical
v1/v2 sources and failed runs remain intact. Two focused CPU tests exercise
all three unbound local plans/refusals, inherited CLI/bounds/source pins, the
stage run's sole result-schema replacement and exact stage-row file sets.
No build, staging, activation or numerical qualification is implied by these
source-only adapters.

The canonical CPU integer-sequence fix is now built by Nix (session15257,
exit0), with fresh v3 patch/plan paths preserving historical v1/v2 artifacts.
Six source CPU groups reproduce the old array failure, execute the actual
tokenizer-to-Req assignment and verify unchanged sealed IDs for array('i')
and array('q'). The installed package gate checks all18 source pins, valid
CPU arrays, malformed/device refusal and default-off imports without Torch.
Comparing3739 Python files with nn8f finds only the diagnostic producer changed;
all model arithmetic and native MSAR C++ sources remain identical. Its rebuilt
native ELF differs and is not assigned binary or model equivalence.

The fresh runtime is `v9qq6lj0i3ypcwn7hydlm1756j6470ay` and launcher
`74bpwrdqxh0f366n8rvcm3900sp7xqr7`. Actual build bindings are recorded in
`lib/bench/results/glm53-layer-input-capture-build-v3.json` at SHA
`3672668875a334e75f1c27654b4dd21d21c7fa302c9fa0c77d0f290f92dddd39`.
The staging adapter pins a frozen build-bound arm copy in campaign/codex;
later binding the capture stage result does not alter that staging source.
Four-host staging completed (session84952, exit0), with22 pins verified on
each host, sixteen zero-descendant command closures, unchanged production
identities, seven idle counters at zero and the same exclusive descriptor
retained through cleanup. The actual stage result SHA is
`41478d244d0602aab7010cf0baa49b18ddf7798d72db6c45a48cd7b1d9d6a768`;
its independently verified archive is
`lib/bench/results/glm53-layer-input-runtime-stage-v3.json`.
The capture arm bound this completed stage and ran as session60437. It reached
strict candidate idle, then failed during the first marked prefill. All four
ranks retain six records and69785 payload bytes: source, forward metadata,
semantic token/position rows, layer entry, attention input and KDA projection
rows. Root independently verified every retained field's binary payload hash.
There is no completion record and no numerical localization qualification.

Production restoration completed before the actual outer terminal exit1:
exact42/stop, seven idle integer-zero counters, unchanged four boots and empty
dropins, eleven parent command closures plus one outer closure with zero owned
descendants. The exclusive descriptor remained held through cleanup and closed
before terminal return. Production PIDs changed during the expected restart.

Fresh read-only journal-v5 session33321 exited0 over the actual completed
window1791664285..1791664911, with twelve zero-descendant closures and unchanged
restored production identities. Every rank has the same source-bound trace:
`kda_backend.forward_extend` line817, producer `cache_metadata` line292, then
`Writer.append` line181 and bare `AssertionError`. Line181 asserts positive
uint8 tensor size. An empty metadata tensor therefore reached the writer; the
specific field was not retained by the failed append. Startup import warnings
and intentional restart SIGKILL messages are separate from this exception.

The preserved archive is
`lib/bench/results/glm53-layer-input-capture-failed-v3.json` at SHA
`b9f3dcf98212c6367d5cf988047e241c0986cb1190d8d6a48b1eeb8b9feafb5a`.
A fresh default-off writer fix must distinguish present empty metadata from
absent tensors while preserving row, dtype, device and payload bounds.

The v4 producer/reader represents present empty integer or boolean metadata
separately from absent `None`. Empty fields retain dtype, original shape/stride,
zero selected shape product, an empty-payload hash and `empty=true`. Zero-byte
metadata packets leave offsets and transfer counters unchanged and perform no
concatenation or D2H copy. Empty sampled activations and empty floating-point
fields remain invalid. Positive payloads retain their byte and finite checks;
the new reader preserves required-field, semantic-ID and coverage checks.

The installed v3 trace proves the writer rejected an empty tensor, but does
not retain its field name. Actual installed `ForwardMetadata` and aligned
tracking-index construction demonstrate legitimate empty intermediate-state
selectors; this is a source possibility, not attribution of the failed field.
Three focused CPU groups reproduce the old rejection and check the actual
constructor/methods, mixed offsets, absent/empty distinction, no-copy zero
packets and rejection controls. The existing patch/source contract check also
passes. Pins and scope are recorded in
`lib/bench/results/glm53-layer-input-capture-empty-cpu-v4.json`. Fresh
`capture-plan-v4.json`, `capture-v4.patch` and reader-v4 leave historical
artifacts intact; native capture and numerical equivalence remain pending.

The actual v4 Nix runtime build is recorded in
`lib/bench/results/glm53-layer-input-capture-build-v4.json`. Four-host staging
completed in session7408 with terminal exit0:22 exact file pins per host,
sixteen zero-descendant command closures, unchanged production identities,
seven idle integer-zero counters and the same exclusive descriptor through
cleanup, closed before terminal return. The independent archive is
`lib/bench/results/glm53-layer-input-runtime-stage-v4.json`. Its completed
stage result SHA is `17026b0b6b2d55c6760a4879b2a6ad3dd387ab9036bf5a591721c1654511da67`; the fresh capture arm and outer now
bind that result. Staging changed no serving process and proves no numerical
or model equivalence. The subsequent completed capture is recorded below.

The v4 capture completed in actual session66605 with terminal exit0. The
parent's five checks passed, including exact42/stop production restoration,
seven typed integer-zero idle counters, unchanged four boots and empty
dropins. Root independently checked all24 parent command closures and the
outer command closure; each has zero remaining owned descendants. The same
exclusive descriptor remained held through cleanup and closed before the
actual terminal return. The evidence archive is
`lib/bench/results/glm53-layer-input-capture-actual-v4.json`, SHA
`fbb2b93773555b5a2ddf094e0f2e384fc323757b91c2209feafc36a8d9883fe9`.

Each rank has2994 records,65349192 payload bytes and2992 blocking D2H
transfers. All3536 required sampled fields are present within5696 observed
sampled fields. Root independently verified raw/fetched hashes, contiguous
packet offsets, field hashes, semantic token/position rows, source pins,
finite values and complete budgets. Capture collection and forced-mode
coverage passed. Blocking diagnostic transfers provide no serving performance
measurement.

On every rank, the aligned seed at position1023 and aligned cached row at
position1276 are bitexact against the corresponding cold reference for all
sampled fields. The original and packed seed comparisons first differ at
layer0 `kda_projection_rows:qkv`; packed seed and cold original shapes are
[448,6144] and[1024,6144]. The original partial seed also differs despite
matching total shape; this does not establish equal selected-row placement or
GEMM tiling. At position1276 the original and packed cached comparisons first
differ at layer0 `kda_core_rows:core`, shape[1,253,16,128]. Current-row
projections match, but prior input/state histories were not captured. Root
independently recomputed all24 first-difference summaries from raw BF16 bytes.
Neither observation assigns a component cause.

Model quality remains `FAIL_BOUNDED_CHOSEN_ID_CHECK`; full-vector and sampled
law checks fail. Static A/B controls remain exact. The packed cached score
comparison reproduces max absolute delta0.09251024760305882, and sampled raw
distribution TV reaches0.27177730552338736 with differing top-p supports.
Capture completeness therefore does not qualify packed-prefill numerical
equivalence. The candidate remains unpromoted; model performance, physical
DRAM traffic and the hardware roofline remain unassessed by this experiment.
