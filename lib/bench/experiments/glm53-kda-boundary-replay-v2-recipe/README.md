# Current KDA replay entrypoint

This is the single current KDA replay guide. The current NSR2 case uses the
existing preparation, owned replay, recipe and saved analyzer with an explicit
packed V2 binding. Raw captures and native outputs stay in the campaign
archive. Production changes require a separate numerical and OMP qualification.

The [NSR2 source/preparation receipt](../../results/glm53-nsr2-kda-packed-replay-source-preparation-actual-v1.json)
records actual preparation session38628/exit0, the complete 53-path inventory,
final source and CPU controls, and the generated supervisor's local plan.
Native execution and numerical analysis are separate qualifications.

The [actual NSR2 replay receipt](../../results/glm53-nsr2-kda-packed-replay-actual-v1.json)
records session65902/exit0 and independent source, raw-output, production-health,
owned-process and original EX closure checks. All four shards completed: 76
snapshots and 227,180,544 bytes per shard, 304 snapshots and 908,722,176 bytes
total. The same production PID/birth/boot/dropins, exact42/stop and seven idle
zeros were preserved. The
[completed saved numerical analysis](../../results/glm53-nsr2-kda-packed-replay-saved-analysis-actual-v1.json)
records session42322/exit0. All16 isolated whole797/carried256+541 controls are
bit-exact for convolution, core output, final history and FP32 state; all152
repeat snapshot pairs have equal hashes. Full-peer convolution/history reproduce
the captures, while all24 core comparisons and44/48 final-state comparisons
retain differences. Original A/B projection operands already differ at3072.
These results narrow this observed fixed-input case without assigning the model
difference to recurrence or qualifying numerical equivalence. Original physical padding/cache bookkeeping and model
dispatch remain outside its scope. No quality or performance promotion follows.

The source follow-up found a reproduction mismatch: the original four-rank
mapper observed custom PM4 HIP/HSA presence, while this completed replay used
the wheel HIP provider. Original and replay FP32 state strides agree; a stride
cause has not been observed. The [reviewed provider-only correction](../../results/glm53-nsr2-kda-original-serving-provider-source-actual-v1.json)
adds an optional `original_serving_provider` binding to the existing packed
preparer. Five authenticated proof assets select the pinned bootstrap and
custom HIP/HSA explicitly. The existing guardian prepares their fixed launch
environment; the helper requires exclusive library mappings before explicit
CUDA initialization and after completion. Ten focused CPU controls and
independent source review passed. The [actual custom-provider replay](../../results/glm53-nsr2-kda-original-serving-provider-native-actual-v1.json)
completed in session78452/exit0 with 304 snapshots and 908,722,176 raw bytes.
Independent closure verified exclusive provider readbacks before/after,
unchanged production identities, exact42/stop, seven idle zeros and owned/EX
cleanup. The [completed saved provider comparison](../../results/glm53-nsr2-kda-provider-snapshot-comparison-actual-v1.json)
joins all 304 snapshots by rank and full semantic descriptor: every pair is
byte-exact, with zero differences across all 128 role/case/field groups. Changing
the bootstrap/HIP/HSA bundle together did not change these replay outputs or
states. The [completed full saved analysis](../../results/glm53-nsr2-kda-original-provider-saved-analysis-actual-v1.json)
also has all four numerical rank objects identical to the wheel analysis:
16/16 isolated controls and 152/152 repeats exact; core24/24 and final-state44/48
losses retained. Model numerical FAIL and causal uncertainty remain.
Grad/inference,
autocast/TF32 context and loaded gate-parameter bytes remain unobserved.

## Current NSR2 packed replay

The current focused case comes from the [NSR2 paired control](../../results/glm53-nsr2-cache-depth-matched-control-actual.json):
cache-operation ranges show a suffix of 797 tokens at positions 3072–3869 with
one span of 797 versus two spans of 256 and 541. The [completed NSR2 capture](../../results/glm53-nsr2-kda-packed-bridge-actual-v1.json)
now observes all peers in these three forwards. The existing [producer and hooks](../glm53-kda-cache-boundary-v1/README.md)
and [saved reader](../glm53-kda-cache-boundary-reader-v1/README.md) now support
an explicit V2 packed-range plan. They retain the historical prefix1024/253-row
V1 assets and add all-peer operands, addressed pre/post history and FP32 state,
GPU token/position/query/slot mappings, and invocation/range identity. Every
peer and permitted slice is bound independently to the closed OFF requests.
Unknown future geometry refuses collection.

The [source/build receipt](../../results/glm53-nsr2-kda-packed-source-build-actual-v1.json)
records the completed Nix observer build and independent installed-source gate
against the exact NSR2 OFF runtime. All1,018 kernel files and five ELFs remain
byte-identical; only five guarded Python hook files, one helper and wrapper self
paths change, with stale bytecode for patched modules removed. Default capture
is OFF. The [launcher build](../../results/glm53-nsr2-kda-packed-launcher-build-actual-v1.json)
and [four-rank stage](../../results/glm53-nsr2-kda-packed-runtime-stage-actual-v1.json)
also completed. The existing [NSR2 bridge procedure](../glm53-nsr2-forced-reference-v2/README.md)
owns fresh binding, capture, restoration and the unchanged numerical gates;
actual collection completed with numerical FAIL and independent restoration/health closure. The old focused h6 parent uses a
different request fixture and must not stand in for this case.

The existing [replay component](../glm53-kda-boundary-replay-v1/component.py)
now implements the optional packed diagnostic. Bind trained parameters and actual dispatch observations;
all twelve existing replay arithmetic-source pins match the OFF package.
First reproduce each captured convolution/core, then compare whole/split with
identical operands and initial state, carrying history/state across the split
and retaining two repeats. Selector calculations from row geometry remain
source inferences until execution is observed.

Actual layouts are 716+256, 541+448 and 797+192 rows; all three have16 per-sequence64-token chunks. Source selection predicts the same fused branch for each, with original dispatch still unobserved. The selected initial FP32 state/BF16 history match A/B exactly, and the selected A1-final→A2-initial chain is exact. QKV differs from position3072 on every rank, before convolution/recurrence. This collected NSR2 comparison therefore does not share the earlier h6 differing-initial-state explanation. Reproduce convolution and core separately from each invocation's captured inputs, then use matched A-concat/B-whole target inputs to isolate whole797 versus carried256+541 arithmetic. Foreign peers use their own captured initial snapshots; only the selected target has the required carry chain. Bulk packet bytes and CPU receipts stay in the existing campaign archive.

The completed capture is limited to three selected forwards, at most 1024
logical rows/four peers each, 128 MiB per rank, 20 MiB per packet and 32
transfers, with overflow or different target ranges refused. Reuse the existing
collector's fetch90s/host and reader180s bounds within the existing NSR2 bridge's
owned lifecycle and phase deadlines; the separate replay bounds remain below.
The existing bridge's numerical, C4, EX/Owned and restoration gates stay in
force. Row counts and matching arithmetic source alone do not assign the logits
failure or qualify a performance change.

The envelope is unchanged: native600s, guardian630s, SSH660s, checked fetch180s
and outer parent2100s. One native budget covers imports and all four shards;
there is no result-dependent extension.

Packed preparation uses `prepare.py --binding PATH --out FRESH_BUNDLE` with
schema `GLM53_KDA_PACKED_BOUNDARY_REPLAY_ROOT_BINDING_V2`. It independently
checks the closed capture and assembles the same 53-path private inventory.
The explicit original-provider option adds five proof assets, making58 paths;
omission preserves the original inventory and wheel behavior.
Per-rank snapshots derive from authenticated peer geometry; the observed case
declares 76 snapshots and 227,180,544 bytes per rank. The packed fetch envelope
is explicitly 256 MiB per rank through the parent, outer validator and analyzer.
The original fetch envelope remains the default for historical V1 inputs.

After an actual successful preparation, `recipe.py --packed --preparation PATH
--preparation-sha256 SHA --fixture FRESH_BUNDLE --label FRESH_LABEL --out
FRESH_SUPERVISOR` rebinds the existing owner. Its AST gate permits only asset
pins, the actual preparation session, count metadata, runtime description and
the packed saved-fetch bound. Lease, production health and process cleanup
bodies remain unchanged. The saved analyzer requires a closed actual replay
receipt and `--packed-owned-sha256 SHA`; native completion alone cannot assign
causality or qualify model quality/performance.

The historical convolution API correction added matching `intermediate_state_indices` to the
validated convolution update call; no intermediate window/tree flags are
introduced. Its component SHA at that correction was
`f3ff5a07dcf650a9d2a7766cbebc564bce784b9c7808bc2ac41ff44a8b949835`.
The twelve arithmetic files, reduction order, clones and native counts are
unchanged. The targeted installed-frontend evidence is
[conv API fix receipt](../../results/glm53-kda-boundary-replay-conv-api-fix-source-cpu-v1.json).

Historical h6 preparation and source emission are complete. `recipe.py` remains a
CPU-only maintenance tool: its default prints the plan, and an explicit emit
requires the actual preparation receipt. It derives the exact inventory from
the pinned original manifest. Both manifests contain 53 paths (capture12,
closed8, component3, trained20, root10), with a fresh filesystem bijection and
all hashes required. The earlier guessed57 refusal generated no source and
changed neither manifest. Historical preparation/source qualification receipts
retain their original hashes and scopes.

Three focused recipe CPU controls are recorded in the
[inventory correction receipt](../../results/glm53-kda-boundary-replay-v2-recipe-inventory-fix-cpu-v1.json):
actual saved inventory, missing/extra/substituted paths, and full-AST restoration
of supervisor bodies after reverting only the seven metadata constants and
actual preparation-session literal. No native execution is claimed by them.

## Historical h6 replay

The [completed h6 v2 replay](../../results/glm53-kda-boundary-replay-actual-v2.json)
retains session16026/exit0, all source and provider pins, 368 snapshots,
551,288,832 bytes and independent owned/EX/production-health closure. Its
[failed v1 attempt](../../results/glm53-kda-boundary-replay-actual-v1.json) and
partials remain preserved. Source components are documented in
[replay-v1](../glm53-kda-boundary-replay-v1/README.md) and the
[owned adapter](../glm53-kda-boundary-replay-owned-v1/README.md).

The [saved numerical receipt](../../results/glm53-kda-boundary-replay-saved-numerical-summary-actual-v2.json)
binds session63747/exit0, all raw/report hashes, source pins, producer FP64
reference scope and preserved reporting failures. The existing
[saved analyzer](../glm53-kda-boundary-replay-analysis-v1/README.md) owns that
procedure. Observed convolution/history and repetitions were bit-exact; the
isolated cold/packed suffix difference primarily followed already different
initial states. Extend/Generic losses against the archived FP64 reference and
the rank1 captured-core mismatch remain in the receipt. This historical case
has different incoming-state evidence from the current NSR2 packed case and
does not qualify model quality, cache policy, OMP performance or a roofline.
