# Prospective KDA partition control on the existing safe-gate fixture

This is a local source audit and experiment proposal. The first target72
control has since been implemented and completed separately; its
[source, results and saved-data audit](../glm53-kda-crossover/README.md) preserve
the declared scope. All five valid target outputs/final states matched exactly,
including the observed fusion crossover and sequence/slot permutation. Extend
still differed from Generic at token 1. These synthetic observations do not
assign the model bridge's numerical cause; other lengths and partition controls
below remain prospective. This audit changes no runtime, model or frozen fixture.
The 20 source pins in reviewed safe-gate-v4
all match the current zm7 package byte for byte, including KDA/conv kernels,
metadata, schedule_batch and model code. The existing synthetic trained
parameter slices and causal reference can therefore be reused in a separately
reviewed bounded fixture. They are not captured model activations/states.

The current source contract has four separate quantities:

- KDA physical chunk size64 (`fla/kda.py:1100`), per sequence.
- Prefill caching grid: max(model/FLA chunk, page), then LCM with tree page
  (`runtime_context.py:1997–2018`, `overrides.py:1897`).
- Decode tracking interval: declared default256 (`fields/exec_.py:385`),
  additionally included in the decode checkpoint grid.
- Launcher `--max-mamba-cache-size128`: state slot capacity, not a tracking
  interval. Actual resolved page/interval is not attested by this audit.

`_select_prefill_admission` (`schedule_policy.py:1504`) tests paged length
against remaining chunk budget. It rounds **truncated** lengths by page and
`truncation_align_size`; a fitting final suffix is admitted without that
rounding. Normal gfx1151 exact-chunk-fill is source gated off by
`is_gfx95_supported()` (`schedule_policy.py:85`), independently of adaptive
prefill. Deterministic alignment is separate, and pooled index alignment is4
for this model (`scheduler.py:1738–1776`). The actual-method CPU receipt shows
797/716/612/72 each can be a fitting final suffix with budget1024, for either
page128 or1024. It does **not** say their sum2197 was forwarded together.
For a716-token suffix with budget227, page128 truncates to128 while page1024
rejects admission. These are declared synthetic page assumptions.

KDA extend packs `cu_seqlens`/`cache_indices` and uses the per-sequence initial
FP32 state; conv initial-history use is gated by prefix length>0
(`kda_backend.py:798–932`). Conv has channel-independent BF16 input/output,
FP32 trained weights, a three-token BF16 history and explicit per-sequence
slot stride. KDA uses H16/K128/V128 at TP rank0. `prepare_chunk_indices` keeps
each sequence's ceil(length/64) chunks separate. Fused diagonal/recompute is
selected by total `B*NT*H <=256`, with NT the **sum of per-sequence ceils**
(`fla/kda.py:1134–1163`). Ragged packing can cross this threshold even below
the1024 aggregate token budget.

All four observed suffix lengths individually select the fused branch:
797/716/612/72 require13/12/10/2 chunks respectively. Adding an unrelated
peer can change the target's selected arithmetic while its own bytes remain
fixed:

| Target length | Peer lengths | Aggregate tokens | Total chunks | Selector |
| --- | --- | --- | --- | --- |
| 797 | 192→193 | 989→990 | 16→17 | fused→separate |
| 716 | 256→257 | 972→973 | 16→17 | fused→separate |
| 612 | 384→385 | 996→997 | 16→17 | fused→separate |
| 72 | 896→897 | 968→969 | 16→17 | fused→separate |

These are source-derived synthetic shapes, not an attestation that any actual
forward used them. The selector changes both `fuse_diagonal` and
`fuse_recompute`. The fused diagonal anchors gate differences at the first
token of its16-token subblock and clamps to[-126,126]
(`chunk_intra.py:165–177`); the separate safe-gate diagonal uses the subblock
midpoint (or last valid token) with no explicit clamp at that stage
(`chunk_intra.py:856–881`). They are algebraically intended to compute the
same gated product, but use different FP32 exponent arguments and reduction
contexts. Recompute is also either folded into the solve CTA or reads a
stored BF16 inverse in a separate launch (`chunk_intra.py:984–1070`). Peer
changes can therefore select a different target arithmetic path without
proving state/index corruption. The completed target72 control found no target
difference across this crossover for its fixed synthetic inputs. Native effects
for other inputs, lengths and model execution remain unmeasured.

Extend normalizes Q/K then materializes BF16; default scale is128**-.5.
Raw beta becomes FP32 sigmoid, safe gate has lower_bound−5, and gate cumsum
uses exp2 units. The state recurrence keeps FP32 registers and writes final
state to the FP32 pool, but `h=k.new_empty(...)` stores chunk-entry states in
BF16 (`chunk_delta_h.py:401` and145–182). The correction dot also converts
the FP32 register state to the BF16 weight operand dtype. Readout rounds
scaled Q and gated Q to BF16, multiplies a BF16 chunk-entry state and BF16
within-chunk contributions, accumulates in FP32, then stores BF16
(`fla/kda.py:829–866`). Generic recurrent decode instead normalizes Q/K in
FP32, decays/updates state in FP32 and performs an FP32 readout reduction
before the final BF16 store (`fused_sigmoid_gating_recurrent.py:283–308`).
Near-equal final FP32 state consequently does not imply equal BF16 outputs.
This is a source-derived arithmetic distinction, not a proven explanation
of any captured model divergence.

The first proposed bounded native run is **layer0, target72 only**, using the
first72 synthetic tokens from the existing192-token input recipe, with the
same trained parameter slices, FP32 seed, BF16 gate/beta and common post-conv
QKV. Extend the unrelated peer's deterministic synthetic recipe to897
tokens. The target bytes and state remain identical in every lane; peers
have an independent seed/slot. Calls remain under1024 aggregate tokens.

1. Target72 alone provides the Extend-versus-Generic baseline, with an
   independent FP64 reference for all72 target outputs/final state.
2. Pack the unchanged target with peer895,896,897. The first two have16
   chunks and provide the **same-selector peer-change control**; the third
   has17 chunks and changes both fusion flags. Report target-only numerical
   differences separately from peer outputs.
3. Repeat the peer896 case with row order/slot placement permuted, preserving
   every sequence's inputs/seed and restoring outputs to sequence identity.
   Retain unaddressed pool slot and stride-neighbor canaries, plus a deliberate
   wrong-slot negative control. Do not combine this with the selector change.

Record actual `cu_seqlens`, prepared chunk-index row count, q physical B/H,
selected fusion flags and pool mapping before assigning the native result to
a selector. A child-fixture-local observer of the actual
`chunk_kda_fwd_intra` call can record its shape-only arguments and explicit
`fuse_diagonal`/`fuse_recompute` booleans before forwarding unchanged to the
installed function; it must restore the imported symbol in `finally` and
must not alter a server or installed file. Do not label a recomputed selector
from assumed lengths as an observed native dispatch.
Use fresh clones of **all Q/K/V operands** per call: `o=v`
overwrites V. The independent FP64 reference must consume the fixed target's
original inputs and state; a copied GPU final state is not its oracle. Use
the existing finite guardian and1GiB allocation guard, with no automatic
quality/performance PASS. The minimum run does not need another layer or all
four suffix lengths. Root owns any execution and review of a new fixture.

The following partition controls remain **prospective follow-ups**, separate
from the first crossover run. Retain v4's seed, layer0 trained A_log/dt_bias/
conv slices, BF16 gate lane, lower_bound−5, shaped strides/canaries and its
1GiB GPU-allocation guard/finite guardian. Use192 synthetic tokens per
sequence and the existing independent FP64 direct recurrence. Keep the
existing numerical cases unchanged in their old namespace; add the controls
in a new private namespace with unchanged installed kernel bodies.

| Lane | Exact input/state held fixed | Alternative | What it separates |
| --- | --- | --- | --- |
| Common post-conv KDA | Frozen BF16 full-conv QKV, raw gate/beta, FP32 seed | one192 vs128+64 and64+128 | Aligned kernel call boundaries without moving the64-token grid |
| Ragged KDA diagnostic | Same bytes and state | one192 vs65+127 or68+124 | Partial-chunk restart arithmetic; not a claim of legal cached model scheduling |
| Packed identity | Four distinct192-token sequences/seeds, same per-sequence partition | fixed row order vs permutation2,0,3,1 with slots3,0,4,1 | Batch packing/slot/index invariance; retain per-sequence outputs and slot canaries |
| Conv-only | Same raw BF16 QKV/history/FP32 weights | one192 vs the same split schedules | Conv rounding/history updates; KDA comparison still uses one common full-conv QKV |
| Readout diagnostic | Actual final FP32 state and original Q at prefixes1/64/65/128/192 | independent FP64 normalized state-readout, also its BF16 rounding | Output versus state error; no assumption that this reproduces chunk readout bitwise |

For four192-token sequences, one call has12 chunks/192 CTAs;128+64 has
8/4 chunks and128/64 CTAs. Four65+127 or68+124 sequences use8 chunks/128
CTAs in each call. All stay on the same small-grid fusion branch and below
the1024 token budget. This avoids silently confusing partition changes with
the fusion threshold. Every new call must **clone q/k/v**, gates and initial
state as appropriate: `chunk_kda_fwd` uses `o=v` and overwrites V. Reusing
common V storage would invalidate the comparison. Distinct sequence seeds
and stable hashes must also expose accidental cross-sequence state reuse.

Record each prefix's FP32 state max/RMS/relative-L2 and bit differences;
BF16 output max/RMS, bit/ULP differences and finite checks; conv-output and
three-token history exactness; selected slot/neighbor canaries; per-call
`cu_seqlens`, slot map, chunk counts, fusion predicate and input/seed hashes.
A deliberately swapped slot is a separate negative control. Do not infer
corruption from a numeric tolerance alone: structural slot/canary/input
invariants and arithmetic metrics have different scopes.

If single-sequence partition changes produce errors with correct state-slot
canaries and unchanged common QKV, arithmetic partition sensitivity is
demonstrated for the synthetic fixture. If changing only row/slot ordering
changes the same per-sequence computation, investigate indexing/layout or
fusion/launch specialization before assigning cause. Aligned-versus-ragged
results should remain separate. No synthetic result alone establishes model
cache corruption, an overlap race, sampled-law correctness or performance.

For actual ragged suffixes, a later source-identical fixture can use the
797/716/612/72 lengths independently, then scheduler-derived packed calls
with a verified page/track setting. Comparing one packed2197-token call to
budget1024 schedules would change both the fusion branch and model-policy
geometry; it is not the proposed first control.

`audit.py` performs ten actual-source admission cases, eighteen actual-source
selector cases with declared fake shapes, and four FP64 oracle
partition-carry cases using AST-extracted methods/assignments. It imports no torch,
serving module, GPU, network, subprocess or service helper. CPU oracle
equality qualifies its scheduling/axis reference only, not GPU equality.

`--out` requires a fresh path, rejects symlinks (including ancestors) and
resolved paths in the installed source or frozen safe-v4 fixture, and creates
the result exclusively. Six CPU negative/creation checks cover existing
files, both protected trees, final/parent symlinks and repeat creation.
`guarded-source-receipt.json` is the current receipt. The older
`source-receipt.json` preserves the superseded pre-guard preparation; it is
not evidence of the corrected output contract. To reproduce, use a fresh
temporary output and compare its contents/hash, rather than writing over a
committed receipt.
