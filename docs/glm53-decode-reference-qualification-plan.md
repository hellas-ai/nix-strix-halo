# Prospective same-prefix DECODE qualification

The historical numeric controls compared generated DECODE outputs with suffix
EXTEND rescoring. They did not repeat DECODE. Keep every failed control, failed
anchor, prescribed token ID, and restoration invalidation unchanged. A future
DECODE control is a separate experiment with its own frozen sources and receipts.

The corrected 0061 runtime is
`/nix/store/zm7d3v2fi4wn4xswc0b5pxsj8wy896gx-sglang-rocm-gfx1151-0.5.20`.
Its forced hook reads position `seq_lens_cpu - origin_input_length`, captures
untempered log-softmax before the sampler's in-place operations, then replaces
committed IDs after ordinary sampling. Position 0 is EXTEND; every positive
prescribed position is DECODE. Enabled sanitation precedes capture and must be
reported. The hook forbids speculation and forces every prescribed output, so
these requests do not sample from the model's law.

GLM's safe-gate plain DECODE and target VERIFY route through the same generic
recurrent KDA entry point. VERIFY additionally writes intermediate snapshots
without updating the committed state, then commits the accepted state. EXTEND
routes through `chunk_kda`. BF16 dense shadow selection and FP8 matrix geometry
provide further possible differences between EXTEND and DECODE. Sharing a
recurrent entry point does not prove numerical agreement of whole-model paths.

## What the immutable forced-reference v1 establishes

The v1 bundle (`f2ab4b1c3d4d09686a0d72bcebe55932b3295a7f3879f79455f9c06f29720165`)
collects one forced pass over the original 320 chosen-ID outputs and 24 full-vector
outputs, and then performs suffix EXTEND replays. Its only success status is
`PASS_STRUCTURAL_FORCED_REFERENCE`, after independent restoration checks. Its
original-versus-forced and forced-versus-EXTEND comparisons are diagnostic.
It cannot calibrate duplicate-DECODE variance or establish a sampled-law PASS.

The separately reviewed outer parent (`d9288a31e473afd3c958113c72ecd62cf0a73dab98b1bd6e3253c3e41672a55f`)
retains the actual EX lease through all four final snapshots, benign drop-in
comparison, strict idle and owned cleanup. Its restoration body is identical to
reviewed numeric parent v2. All 35 reference bundle pins and 23 safe-helper pins
were checked locally; mocked CPU checks used real flock and the actual lease
attestation. These checks do not qualify a future live arm.

## New DECODE self-control, frozen before collection

1. Preserve the original exact 320/24 ID traces. Run two forced DECODE passes A/B
   using identical prompts, IDs, sampling parameters, normal model flags,
   concurrency groups, cache preparation, and runtime. Assign distinct request
   IDs to each pass; repeated IDs would violate the existing uniqueness proof.
2. Require all-rank per-position records with exact sequence length, prescribed
   token ID, mode, scheduler identity and actual batch size. Prove batch 4 during
   both C4 chosen-ID groups. Require actual C4 for the full-vector points used in
   a C4 distribution claim; v1 reports this separately without requiring it.
3. Compare A/B only at positive positions: 310 chosen-ID score positions, 18
   chosen-ID full-trace positions, and all 12 complete vectors at positions 1/3.
   Verify all 154880 vocabulary IDs, finiteness, normalization, chosen-ID/vector
   agreement, and exact conditional prefix equality. Position 0 is a separate
   EXTEND diagnostic. Refuse missing, duplicated, misaligned or nonfinite data.
4. Keep the original chosen-ID calibration formula: maximum tolerance
   `max(.002, 2*control_max + 1e-5)`, absolute mean-NLL tolerance
   `max(.0005, 2*abs(control_mean_nll) + 1e-5)`. If either exceeds its unchanged
   cap `.02` / `.005`, declare `INCONCLUSIVE_CONTROL`. Do not widen it.
5. Report full-vocabulary TV, filtered top-p TV, top-1 agreement, support overlap,
   cutoff margin and ties separately. A distribution-equivalence gate needs
   prospectively fixed vector tolerances; chosen-ID tolerance alone is
   insufficient. Do not select those tolerances after observing the candidate.

A/B validates repeatability of the reference path on these traces. To validate
that the hook preserves ordinary generation numerics, additionally collect a
normal unforced plain trace in the same runtime/configuration and replay its
actual IDs through both forced passes. Freeze those collected IDs before any
candidate comparison. The historical original trace remains a separate control:
it also changes time, scheduler state and runtime identity. Cache/slot history
and batch geometry must be recorded; an unmatched comparison cannot isolate
arithmetic. A/B agreement with EXTEND disagreement supports a path-dependent
numerical difference on the tested inputs; it does not identify a single cause.

## Subsequent native NEXTN comparison

Native NEXTN uses the checkpoint's MTP head through `EAGLEWorkerV2`. Use sampled
draft q, HIP rejection sampling, and widths `4,4,2,2`, with the same qualified
plain settings. Collect normal candidate generation IDs and target VERIFY
logprobs, then replay those actual committed prefixes in the plain forced
DECODE reference. Freeze candidate artifacts/IDs before this replay; retain the
prospectively frozen prompt corpus and comparison policy.

The installed `compute_spec_logprobs` gathers logits and token IDs by the same
`accept_index`. The scheduler emits only the committed accepted IDs, and indexes
full vectors/top-3 with the corresponding padded per-request stride. At T1 the
reported target logprobs describe the unfiltered distribution, after enabled
sanitation. Apply the actual top-p filter separately. Validate accepted-row/ID
alignment, and require positive proposals, correct width histograms and actual
batch-4 width-2 target VERIFY evidence during the compared C4 requests. Histogram
widths from unrelated requests do not establish this coverage.

Require the same reference calibration and restoration gates. Compare target
VERIFY versus plain DECODE at each committed prefix, including subsequent
rounds after accepted-state commit. Exact rejection sampling is lossless
relative to its actual VERIFY p; equivalence to plain DECODE p is a separate
numerical question. No result here implies independent acceptance events.

## A bounded law test that needs no candidate forcing

Use normal **two-output** requests rather than one-output anchors. The first
output is EXTEND; the second exercises target VERIFY when NEXTN proposes tokens.
For each prospective anchor, obtain plain raw p0 at position 0 and plain raw
p1(v | a) at forced DECODE position 1 for a bounded set of first-token branches
`a`. Filter both with the exact T1/.95 policy. Freeze these vectors, branches,
second-token bins, geometry, all eligibility rules, fixed draw count, time bound
and statistical test before candidate draws. Old failed anchors remain frozen.

For a selected branch and second-token bin B, expected joint mass is
`p0(a) * sum(p1(v | a) for v in B)`. One additional category contains every
unselected first token and has mass `1 - sum(p0(a) for a in selected_branches)`.
This uses the autoregressive conditional-probability rule. It makes no assumption
about speculative acceptance independence. Coalesce low-count bins using a
fixed rule based only on the frozen expected masses, never candidate results.

Run identical normal plain and native NEXTN two-output draws at C1/C4, with
`ignore_eos=true`, T1/.95, and no forced IDs, grammar or penalties. Validate two
actual returned IDs per draw, positive candidate proposals and phase-specific
actual C4/width2 VERIFY evidence. Predeclare a realistic fixed budget (the prior
1024-round plan allowed 450 seconds per arm); incomplete collection remains
incomplete. The plain draw law must pass its prospective control first. This
tests a finite partition of the first two outputs on selected inputs. It does
not prove the complete autoregressive law or qualify every later prefix.

Reproduce the local reporting audit using the installed CPU launcher with
`ROCR_VISIBLE_DEVICES=''` and `lib/bench/glm53-decode-reference-source-audit.py
--source <runtime>/lib/python3.13/site-packages/sglang`. The receipt binds actual
source hashes and tests the accepted-row producer/consumer at C1 width4 and C4
width2, including nonidentity indices and padded lanes. It checks reporting
alignment only; no model numerical or sampled-law PASS is asserted.
