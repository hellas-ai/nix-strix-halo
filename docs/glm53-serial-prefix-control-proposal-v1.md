# Prospective serial control for the three affected prefixes

This is a source-only proposal. No runtime patch, build, deployment or live
request is included. The restored bridge remains numerically failed and NEXTN
qualification stays on hold. The source receipt binds the old runtime and failed
archive as evidence; it does not authorize or qualify a changed tracing package.

The smallest new cohort uses the three affected sampled inputs in fixed order:
`c4-sampled-1`, `c4-sampled-2`, `c4-sampled-3`, with 3788/4708/4168 input tokens.
The exact input hashes come from the sealed ordinary bridge traces, not decoded
text or re-tokenization. Run these one at a time at T1/top_p.95, ignore_eos and
the same normal sampling settings, without a seed, processor, grammar or penalty.
Collect 32 outputs per prefix for chosen-ID checks and 4 per prefix for full vectors.
This is 96/12 ordinary outputs, 93/9 positive positions per comparison and 6 full
points at positions 1/3. All ordinary IDs are sealed before their forced replay.
This prospective cohort does not replace the historical 310/18 positions or
qualify the original C4 corpus.

Keep reference flag 1 throughout. NORMAL requests contain no forced key; plain
A/B use existing 0061 with the sealed IDs. Use the same plain settings:
capacity 196608, memory .83, context 131072, chunk 1024, cadence 1, max running 4,
Mamba 128, PM4=1, shadow minimum M 16, adaptive 0, indexer 0, 0060 off, normal backends
and `disable_overlap_schedule=false`. Record actual WAR/sanitation/original-LP
absence, values and pinned defaults without injecting them. This is same-package
request-mode comparison; flag-off and older-package equivalence remain unassessed.

## Cache preparation and phases

For each corpus independently, run NORMAL then A then B. Each pass starts with
strict idle, an acknowledged cache flush and strict idle again. Installed
Scheduler.flush_cache resets the radix cache, request pool, KV allocator and
auxiliary allocator only when fully idle; a 200 acknowledgement alone does not
prove cache-state tensor contents. All four ranks must attest the reset and
subsequent clear/COW/checkpoint lifecycle through the proposed trace.

Use the original four unique warm inputs in fixed order 0,1,2,3. NORMAL collects
one ordinary unscored output per warm, including actual IDs, LPs, cache counts
and geometry. Seal those warm IDs alongside the measured trace. A/B replay the
same four warm inputs with those exact one-output IDs through 0061 after their
own flush. This removes unrecorded warm-token variation from the prospective
preparation. These forced warm requests are explicitly preparation, not ordinary
measured requests or sampling-law evidence. Require warm-prefix LP agreement
within the same fixed maximum limit and exact warm/cache/chunk alignment; any
mismatch is failed preparation, not permission to collect a replacement warm.

After warm completion and strict idle, generate the three measured prefixes
serially in the fixed order, waiting for completion and strict idle between
requests. The full corpus starts from its own fresh NORMAL/A/B reset sequence.
All IDs, request settings, cache preparations and phase order are sealed before
assessment. No prefix or position is dropped based on the result.

The original qualified limits stay fixed: maximum chosen-ID delta .002 and
absolute mean NLL delta .0005, with original caps .02/.005 unchanged. Both NORMAL
versus A/B and forced A versus B must meet the frozen limits over every 93/9
positive position. Position 0 remains a diagnostic. Full-vector normalization,
finiteness, chosen-ID/top3 alignment and exact 154880-ID order remain structural
requirements; raw/top-p TV, top1/support/cutoff changes remain diagnostics rather
than a new distribution threshold. A/B failure makes the numerical reference
inconclusive. Geometry or state-lifecycle mismatch makes the fixed-geometry claim
invalid. Do not recalibrate from this new cohort or enlarge a failed limit.

Freeze a 600s combined reset/warm/collection deadline before launch. Per-phase
caps are reset 30s, four warms 60s and serial corpus 180s, all charged to that shared
deadline. Keep startup 720s, each configuration readback 120s, journals 120s,
assessment 180s, removal 360s and production chat 600s. Timeout cannot reduce the
count or extend the deadline after results. Root owns the eventual live entry,
exclusive lease, immutable private guards/bootstrap, before/after scheduler
birth/source/settings checks, all-four boot/benign-dropin snapshots, strict idle,
exact owner/cleanup bijection and restored production 42. External activity may
remain live; extra peers or changed geometry invalidate this particular control.

## Existing hook coverage and the smallest missing trace

The [source receipt](../lib/bench/results/glm53-serial-prefix-control-proposal-v1.json)
hashes 14 installed files and executes actual 0061 CPU cases. It confirms that
intermediate EXTEND positions before the prompt end and overlap lookahead after
the prescribed budget are omitted. 0061 records only final EXTEND/positive DECODE
positions. 0038 samples decode graph replay spans. Neither hook logs all prefill
chunks, full peer identities, token M or checkpoint/slot mappings.

Reproduce this local proposal receipt with a fresh output path:

```sh
G=/mnt/Home/src/nixos-config/artifacts/glm53-campaign
R=/nix/store/zm7d3v2fi4wn4xswc0b5pxsj8wy896gx-sglang-rocm-gfx1151-0.5.20
env ROCR_VISIBLE_DEVICES='' HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
  PYTHONDONTWRITEBYTECODE=1 "$R/bin/sglang-python" \
  lib/bench/glm53-serial-prefix-control-proposal.py \
  --run "$G/runs/codex-normal-forced-bridge-v1" \
  --checks "$G/runs/codex-normal-forced-bridge-v1-root-checks" \
  --bundle "$G/codex/normal-forced-bridge-arm-v1" \
  --source "$R/lib/python3.13/site-packages/sglang" \
  --out /tmp/glm53-serial-prefix-control-fresh.json
```

| Required evidence | Available internally | Missing attestation |
| --- | --- | --- |
| Every prefill chunk and peer input hash | CPU token lists and reqs in ScheduleBatch.prepare_for_extend | Immutable per-forward chunk/peer records |
| Prefix/end lengths and token M | CPU prefix/extend/seq mirrors, extend_num_tokens | Live and actual padded input M after eager preparation |
| Matched checkpoint depth | Prefix-match result and protected/track depths | Initial cache match distinguished from later continuation prefix |
| Active/COW/track slots | Request row is a CPU integer; Mamba slots are device tensors | Completed readonly metadata copy and lifecycle mapping |
| State tensor bytes | GPU state pools | Not established by this proposed metadata trace |

Propose a separate default-off flag,
`SGLANG_GLM53_PREFILL_GEOMETRY_TRACE=0`, scoped to plain GLM and predetermined
diagnostic RIDs. It is not implemented here. Keep request parameters and the
sampler/forced hook unchanged. If any marked request is in a forward, snapshot
**all** peer rows; an unmarked peer must remain visible as a hash, not disappear
from the raw-batch count. Enforce a fixed bounded record budget and fail on a
drop, duplicate, malformed field or exhausted budget. Do not log prompts, raw
RIDs, environment, server args, pointers or unknown text.

The smallest source additions are:

1. Snapshot CPU origin/chunk hashes, per-row prefix/extend/end lengths, request
   slot, cache-match depth and checkpoint-plan depth during prepare_for_extend,
   after allocation and before deferred COW/clear metadata is consumed. Store an
   invocation-owned immutable record; do not retain mutable Req references.
2. After ModelRunner._prepare_eager_forward_batch, attest actual input tensor
   token dimension alongside live M and dispatch/padding metadata, before
   deferred COW/clear and prefill execution. Mark clear/COW as enqueued, not as
   proof of equal state bytes or completed kernel execution.
3. Preserve a small readonly snapshot of active logical/physical Mamba, source
   COW, destination and track-slot IDs. The allocator free-list is on its device;
   there is no authoritative CPU mirror to read. Copy this metadata through the
   existing result D2H/copy_done path with owned source lifetime. Never introduce
   device item/tolist, synchronization, a state-tensor copy or a new communication
   collective. Emit completed numeric records only after existing copy completion.
4. Add bounded cache-reset, prefix-match and checkpoint-donation records with
   the actual cache-key prefix hash/depth and lifecycle event ID. Bind donation
   to the completed slot snapshot, and the later COW source to that donation.
   Reuse completed CPU mapping evidence rather than reading a device scalar in
   cache callbacks. A planned track depth alone does not attest what was donated.

The trace must cover ordinary NORMAL requests and all four warms, not just
forced A/B or the last chunk. Require complete, all-rank contiguous chunk ranges
whose token hashes match the frozen prompt slices; one peer throughout every
measured forward; equal logical and executed M, padding/dispatch and checkpoint
plans across NORMAL/A/B. Record exact slot mappings and validate lifecycle roles
and depth-consistent clear/COW sources. Numeric slot labels may differ across
passes; a label difference alone is not corruption. Mapping/depth agreement
does not prove state-byte equality.

Before root approves a package, the addition needs actual-source CPU tests for
default-off noops, ordinary and forced visibility, all-peer capture, immutable
snapshots under chunk continuation/slot reuse, missing CPU mirrors, wrong
chunk/hash/depth and duplicate/missing records. Installed-source ordering tests
must prove capture before COW metadata consumption and emission after existing
D2H completion, with unchanged IDs/logits/RNG when disabled. The reviewed package
must then be pinned identically for all serial phases; no old control silently
qualifies it.

An existing-runtime serial run could supply an earlier **serial-submission
diagnostic**, but it cannot certify the above complete fixed geometry or state
lifecycle and must say those are unassessed. It is not a substitute for the
stronger gate if that gate is required.

## What a serial result establishes

A successful fixed-geometry serial control establishes numerical repeatability
and ordinary/forced agreement on these three prefixes and observed continuations
under the sealed serial preparation. A failure despite complete matching
geometry would narrow the investigation toward same-geometry arithmetic,
state/cache contents or asynchronous ordering; it would not identify which.
A serial success with historical C4 failure makes batching/chunk/history a
candidate variable, not a causal finding, because preparation has also been
made more explicit and warm IDs fixed prospectively.

It does not qualify C4, a mixed-prefix MoE geometry, native target VERIFY,
accept/reject/rollback paths, the sampled law, the old bridge or hardware roofline.
A separate prospective C4 control with fixed/attested joint prefill geometry
would still be needed before returning to NEXTN numerical qualification.
