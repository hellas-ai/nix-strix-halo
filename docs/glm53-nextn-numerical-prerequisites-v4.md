# Native NEXTN numerical prerequisites, v4

The installed-source CPU prerequisite check passes. It is not a model numerical,
sampling-law, startup, GPU or performance qualification. The same-runtime
ordinary/forced bridge failed its fixed limits; NEXTN live collection is on hold.
Historical controls, anchors, traces and thresholds remain unchanged.

The pinned runtime is
`/nix/store/zm7d3v2fi4wn4xswc0b5pxsj8wy896gx-sglang-rocm-gfx1151-0.5.20`,
with launcher `/nix/store/fz2x8xncsh9gd9mfsld4j8mfil5p8ff1-glm53-serve`.
The [CPU receipt](../lib/bench/results/glm53-nextn-numerical-prerequisites-v4.json)
binds19 installed source files, the corrected0061 test helper and the archived
official checkpoint metadata by SHA256. It records one native MTP head after45
target layers, hidden size4096 and vocabulary154880. It makes no whole-head
storage-dtype claim and duplicates no checkpoint headers.

Reproduce locally with a fresh output path:

```sh
R=/nix/store/zm7d3v2fi4wn4xswc0b5pxsj8wy896gx-sglang-rocm-gfx1151-0.5.20
G=/mnt/Home/src/nixos-config/artifacts/glm53-campaign
env ROCR_VISIBLE_DEVICES='' HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
  PYTHONDONTWRITEBYTECODE=1 "$R/bin/sglang-python" \
  lib/bench/glm53-nextn-numerical-prerequisites.py \
  --source "$R/lib/python3.13/site-packages/sglang" \
  --legacy-test "$G/codex/forced-reference-arm-v2/fixtures/src/pkgs/sglang/glm53/tests/test-forced-decode-reference.py" \
  --checkpoint-archive "$G/codex/roofline-audit/checkpoint-headers.json.zst" \
  --out /tmp/glm53-nextn-prerequisites-fresh.json
```

With global `SGLANG_GLM53_FORCE_DECODE_REFERENCE=1`, ordinary native requests
without custom parameters produce reference metadataNone. The reference hook
returns before inspecting the speculative worker; capture and commit are noops.
A native request containing the forced key is rejected. The actual target
VERIFY worker returns its logits before ordinary worker sampling. This supports
ordinary NEXTN collection in the same hook-enabled package; flag-off equivalence
and older-package equivalence remain unassessed.

Actual installed logprob producer and scheduler consumer functions were executed
on CPU for C1/width4 and C4/width2, including nonidentity accepted-node indices,
unequal accepted lengths and padding. Chosen-ID, top3 and full-vector rows align
with the selected target logits, and padded rows do not become emitted output.
At T1 these are unfiltered target log-softmax after any enabled sanitation,
not proposal q, rejection-residual or top-p logprobs. HTTP output indexj refers
to input_ids plus output_ids[:j]. Position0 is EXTEND; positive emitted positions
come from VERIFY in this path. These tests prove the exercised CPU row mapping,
not GPU state equality, actual graph execution or per-position C4 attribution.

The prospective matched configuration keeps static capacity196608, memory.83,
context131072, chunk1024, cadence1, max running4, Mamba128, PM4=1, BF16 shadow
minimum M16, adaptive0, indexer0,0060off and overlap enabled
(`disable_overlap_schedule=false`). Graph batch sizes are1,2,3,4 and0038 timing
is enabled every32 with8 slots. WAR, sanitation and original-logprob absence,
values and pinned defaults are attested without injecting new settings. All
process identities, settings and source pins must match before/after; startup
must resolve the exact capacity and reach readiness before collection.

Native checkpoint NEXTN is the EAGLEWorkerV2 path, not a separate DFlash2 or
DSpark drafter. The only speculative arguments added to the matched arm are:

```text
--speculative-algorithm NEXTN --speculative-num-steps 3
--speculative-eagle-topk 1 --speculative-num-draft-tokens 4
--speculative-use-rejection-sampling
SGLANG_GLM53_MTP_VERIFY_WIDTHS=4,4,2,2
SGLANG_GLM53_HIP_SPEC_SAMPLING=1
SGLANG_GLM53_HIP_PARALLEL_SPEC_SAMPLING=0
SGLANG_GLM53_FORCE_DECODE_REFERENCE=1
```

Once the numerical prerequisite is qualified, freeze the existing320 score and24
full-output corpus unchanged. Collect ordinary committed NEXTN traces without
forced keys, seal IDs, restore, then replay those exact prefixes twice on plain
DECODE. Preserve310/18 positive chosen-ID comparisons and12 full-vector positions
1/3, the qualified calibrated limits and original caps. Raw/top-p TV remain
separate diagnostics; no chosen-ID-only sampling-law claim follows.

A separate predeclared sampled C4 cohort uses the same four fixed sampled
prefixes, T1/top_p.95 and96 outputs per request, bounded120s. It supplies only
coverage evidence. All four rank-specific clock brackets must contain actual
TARGET_VERIFY raw batch4/raw tokens8/width2 markers. The CPU metadata fixture
checks those exact semantics. This establishes sampled aggregate C4 presence,
not every row or round. The draft graph runner has no0038 timing marker.

Collect both accepted-draft and cap histograms with positive proposals. Check
histogram sums and weighted counts against verify/proposal/correct totals.
Width-pure2 or4 requests distinguish reject/full-accept counts directly; mixed
widths allow only marginal-count bounds, not joint width/accept attribution.
Missing branches are incomplete coverage. Do not substitute greedy, select
numeric traces by acceptance, assume independent acceptance, widen thresholds
or claim committed state-tensor equality.

Each prospective collection/reference stage needs its own real exclusive lease,
immutable private arm/rank/bootstrap pins, all-four identity and benign-dropin
snapshots, strict idle, owner/cleanup bijection, exact42 production response and
matching restored boots. External work may remain live; this is conditional
numerical evidence with no exclusive-fleet or tensor-immutability claim. A new
driver and stronger joint-law/per-round diagnostic require separate review.
