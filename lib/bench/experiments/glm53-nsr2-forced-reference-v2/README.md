# NSR2 production baseline and current numerical bridge

Production remains ordinary GLM-5.3-Flash FP8 target decoding. The current-envelope patch0016 common-package WMMA OFF and ON controls both completed with real C4 coverage and numerical FAIL. Both independently restored production and closed owned/EX cleanup. The matched prefill timing gain is 49.0%, but neither candidate is qualified for promotion. The separate native cold114990 first-output vector matches original exactly with ON; OFF fails. Full-session quality remains unassessed.

Production is selected by [the NixOS serving module](/mnt/Home/src/nixos-config/machines/x86/strix-halo/glm53-serve.nix) through the separate `nix-strix-halo-glm53` input. [The NixOS flake](/mnt/Home/src/nixos-config/flake.nix) and lock pin commit `56383bb7ea650dc4494c7fc428ef271edfd1d3e6`. That commit applies GLM patches 0001–0015; its immutable runtime is `/nix/store/nsr2b0ff9ddc2zsgkgj0pyrf8i4jmz68-sglang-rocm-gfx1151-0.5.20`, bound by [profile.json](profile.json). The current development `sglang-glm53-rocm` output has later changes and is a different closure. Its separately named MoE/phase observer packages are not selected by this production input.

These are launcher/source defaults, not a new readback of running processes or mutable systemd drop-ins. The pinned `pkgs/sglang/glm53/serve.nix` and [frozen node script](/nix/store/sv4cy8imw63axx9s0kw7rkghyfmd3fqp-glm53-node.sh) establish:

| Area | Production declaration/default |
| --- | --- |
| Model and workers | Official `/models/GLM-5.3-Flash-FP8`, TP4; ranks 0/1/2/3 on strix-3/4/2/1. No speculative algorithm or draft-model arguments; source `speculative_algorithm` defaults to `None`. |
| Capacity and scheduling | Context and total-token budget 131072, static memory fraction .75, four running requests, Mamba cache 128, chunked prefill 1024, prefix cache and decode graphs enabled, graph maximum batch 4; overlap is enabled. |
| Attention and MoE | DSA prefill/decode, linear attention, MoE and FP8 GEMM use Triton; BF16 activations/KV. AITER and ROCm multistream are off. Stable grouped top-k is on; shared-expert fusion and custom all-reduce are disabled. |
| Enabled GLM paths | Triton RMSNorm, fused Q/K/V/beta/f/g projections, dense WMMA FP8 GEMV for eligible 2–8 rows, expert GEMV up to 16 rows, CPU-length KDA extend, router GEMV, dense BF16 shadow at 16 or more rows. |
| Collectives and graphs | Two-shot MSAR (reduce-scatter/all-gather) enabled with automatic proxy-core placement; retained-PM4 replay enabled with the original pinned bootstrap/HIP/HSA/wheels. No one-shot or paired-expert candidate is selected. |
| Optional source paths left off | Lossy int8 compressed-ring all-reduce, scheduler GC controls and MSAR tracing are not enabled by the launcher. Forced-reference, layer/MoE/phase observers, adaptive prefill and expert-pair experiments are absent from ordinary NSR2. |
| Fabric policy | NCCL uses `cx5fabric0`, IB and TC106. The NixOS module also emits `MSCCLPP_IB_TC` from QoS DSCP when enabled; its own comment correctly warns that the original NSR2 MSCCL++ library ignores this later knob. Patched-library component qualification does not establish production MSAR packet classification or gain. |

`NEXTN` explicitly selects native MTP through `EAGLEWorkerV2`. External DFlash2/DSpark are separate. None is enabled by production or this plain bridge.

## Isolated mHC prefill control

The existing builder now accepts `mhcPrefill = true`, default false. It adds
only patch0017 to the same NSR2+0061+admission+0016 package; patch0019 and the
single-part shortcut are omitted. The 0017 hunk header was corrected so forward
and reverse application have zero offsets, without changing applied arithmetic.

The [actual package build](../../results/glm53-nsr2-mhc-prefill-nix-build-actual-v1.json)
and [actual launcher build](../../results/glm53-nsr2-mhc-prefill-launcher-build-actual-v1.json)
passed their CPU/source gates. Seven Python sources change, two modules are
added, fourteen stale bytecode files are removed, and all five native libraries
retain their original bytes. The mHC flag defaults OFF. Its eligible path uses
three BF16 parts for contiguous inputs with more than 32 rows; changed reduction
and projection arithmetic still requires numerical qualification.

The existing launcher, stage, preparer and prefill parent own this control.
Fresh `--mhc-prefill 0`/`1` preparation binds fixed tiles `32,32,64,4`, with MoE
WMMA held at 1. Both choices use one common package and stage. The
[source and actual stage receipt](../../results/glm53-nsr2-mhc-prefill-source-and-stage-actual-v1.json)
verifies 41 file pins on every host, unchanged production identities and all
16 owned child cleanups. The stage did not activate the candidate. Actual
invocation, model quality and performance remain pending; these results do
not establish recovery of the historical 505.67 tok/s result.

## Current shared-reference WMMA control

Both lanes use the same built/staged NSR2+0061+admission+0016 package and
131072/.75/chunk1024/cadence0 envelope, eager prefill and full decode graphs
[1,2,4]. Only the WMMA flag changes. They authenticate and import the same
[original ordinary reference](../../results/glm53-nsr2-moe-wmma-quality-original-ordinary-seal-actual-v3.json),
then derive the same prescribed IDs and complete forced A/B.

| Lane | Actual result | Fixed first-token gates | Coverage and closure |
|---|---|---|---|
| WMMA OFF | Root64400 exit1: [completed numerical FAIL](../../results/glm53-nsr2-moe-wmma-quality-off-shared-actual-v1.json). | All six score/full comparisons fail. | Four-rank C4 PASS; independently restored and owned/EX closed. |
| WMMA ON | Root30303 exit1: [completed numerical FAIL](../../results/glm53-nsr2-moe-wmma-quality-on-shared-actual-v1.json). | All six score/full comparisons fail. | Four-rank C4 PASS; independently restored and owned/EX closed. |

Independent saved CPU reassessment exactly reproduces both native objects.
The [OFF review](/mnt/Home/src/nixos-config/artifacts/glm53-campaign/codex/nsr2-cache-depth-bridge-root/nsr2-moe-wmma-quality-off-shared-saved-numerical-review-v1.json)
and [ON review](/mnt/Home/src/nixos-config/artifacts/glm53-campaign/codex/nsr2-cache-depth-bridge-root/nsr2-moe-wmma-quality-on-shared-saved-numerical-review-v1.json)
retain complete deltas, unchanged thresholds and actual tool provenance.
Each lane has 688 forced/656 DECODE positions per rank, positive C4 records in
both score groups of each pass, 14 inner/8 outer owner-cleanup pairs and 23
recorded original local births absent. Independent final health returned exact42
with stop and seven integer-zero counters under a separate post-run EX lease.
That lease is distinguished from the recorded live native EX and its final absence.
Independent saved-scope reviews for
[OFF](/mnt/Home/src/nixos-config/artifacts/glm53-campaign/codex/nsr2-cache-depth-bridge-root/nsr2-moe-wmma-quality-off-shared-independent-scope-review-v1.json)
and [ON](/mnt/Home/src/nixos-config/artifacts/glm53-campaign/codex/nsr2-cache-depth-bridge-root/nsr2-moe-wmma-quality-on-shared-independent-scope-review-v1.json)
rehash all 231 closure pins per lane and preserve those distinctions.

This diagnostic compares saved original NORMAL with prescribed A/B IDs;
same-hook NORMAL/forced assessment is explicitly false. OFF also fails, so this
pair cannot assign the losses to WMMA. These short prefixes do not qualify the
114990-token native cold-prefix distribution, ordinary common-OFF sampling law,
full OMP behavior or actual WMMA kernel invocation. The
[prefill guide](../glm53-prefill-measurement-parent-v1/README.md) owns matched timing.

## Historical cache-grid control

The completed grid OFF/ON controls keep admission and cache-depth diagnostics enabled, changing only `checkpointGridFix`. Their matched diagnostic configuration is `196608/.83/chunk1024/cadence1`, graph buckets 1/2/3/4 and overlap enabled; it differs from production defaults. The [paired outcome](../../results/glm53-nsr2-cache-depth-matched-control-actual.json) retains the numerical failure and incomplete reset-B failure as distinct outcomes.

| Lane | Actual control | Saved cache metadata | Installed reader/stage pins |
| --- | --- | --- | --- |
| Grid OFF | Root 40809 exit 1: **numerical FAIL**, all-rank forced C4 PASS, restored and independently checked healthy. [Completed control](../../results/glm53-nsr2-cache-depth-grid-off-normal-forced-bridge-actual.json). | [Valid metadata, no observed mismatch](/mnt/Home/src/nixos-config/artifacts/glm53-campaign/codex/nsr2-cache-depth-bridge-root/cache-metadata-off-v1-summary.json); off-grid trigger unobserved. | 39 / 40 |
| Grid ON | Root 79668 exit 1: **FAIL_STAGE** at reset-B; four NORMAL/A traces complete, B absent. Restored and independently checked healthy; completed-control and numerical qualification remain false. [Failed-stage closure](../../results/glm53-nsr2-cache-depth-grid-on-normal-forced-bridge-actual.json). | UNASSESSED; incomplete control. | 40 / 41 |

The [OFF saved numerical summary](/mnt/Home/src/nixos-config/artifacts/glm53-campaign/codex/nsr2-cache-depth-bridge-root/numeric-off-v1/summary.json) reproduces the existing assessment and coverage exactly. Scores/full A−B maximum chosen-ID deltas are .420026839/.077664286, with absolute mean NLL deltas .002921125/.002020227. NORMAL−A also fails; NORMAL−B maxima are below 6e−7. All per-case losses, position0 diagnostics and full-vector comparisons remain in that summary. A single NORMAL→A→B sequence does not isolate an order effect or assign an arithmetic/state cause.

OFF paired A/B cache operations have raw tracked depth `null`, effective depth 0 and key floor 0. Positive unmatched operations have aligned depths 1024/2048/3072/4096 equal to their effective depth and key floor; unmatched records are retained. The [tracking-source analysis](/mnt/Home/src/nixos-config/artifacts/glm53-campaign/codex/nsr2-cache-depth-bridge-root/cache-track-scope-off-v1.json) distinguishes outgoing tracked depth from incoming cached state: the observed slices are below 1024 and generated sequences cross no next absolute 1024 boundary, so the positive off-grid donation trigger was not exercised. The [scheduling-source analysis](/mnt/Home/src/nixos-config/artifacts/glm53-campaign/codex/nsr2-cache-depth-bridge-root/scheduling-scope-off-v1.json) retains split/whole cache-operation ranges; these do not attest complete packed peers, token M, KDA fusion or state contents. Numerical causality remains unassigned.

The [ON reset-failure diagnosis](/mnt/Home/src/nixos-config/artifacts/glm53-campaign/codex/nsr2-cache-depth-bridge-root/cache-reset-failure-on-v1.json) (`912d0d384879b063303a8f8b4c9a2aa8559aaf53073b0f47f40528bddc82f47a`) identifies HTTP 400 from the existing flush request; its response body and specific rejecting predicate were not retained. ON has only A’s 344 forced/328 DECODE positions per rank and no B, assessment or completed C4 qualification. The unchanged completed-control reader rejects it; healthy closure does not complete the numerical experiment. Each lane generated its own unseeded NORMAL trace, and the incomplete pair cannot establish a grid effect.

Both CPU construction and staging chains completed before the controls:

| Lane | Bound construction provenance |
| --- | --- |
| OFF | [Runtime](../../results/glm53-nsr2-cache-depth-grid-off-nix-build-actual.json), [launcher](../../results/glm53-nsr2-cache-depth-grid-off-launcher-nix-build-actual.json), [stage](../../results/glm53-nsr2-cache-depth-grid-off-runtime-stage-actual.json), [64-file preparation](../../results/glm53-nsr2-cache-depth-grid-off-bridge-preparation-actual.json). |
| ON | [Runtime](../../results/glm53-nsr2-cache-depth-grid-on-nix-build-actual.json), [launcher](../../results/glm53-nsr2-cache-depth-grid-on-launcher-nix-build-actual.json), [stage](../../results/glm53-nsr2-cache-depth-grid-on-runtime-stage-actual.json), [64-file preparation](../../results/glm53-nsr2-cache-depth-grid-on-bridge-preparation-actual.json). |

The runtime, launcher, stage, bundle and run namespaces are consumed; both runs are closed, with their distinct numerical-failure and failed-stage outcomes retained. Preserve them. Detailed source snapshots, tool records, derivations and traces remain outside Git, pinned by the compact receipts.

## Shared construction and acceptance

The numerical sequence and acceptance gates remain unchanged:

- Ordinary NORMAL generation without custom keys, seal every generated ID, then forced A/B passes on the same scheduler. The reference flag is 1 throughout.
- 320 score and 24 full outputs; 310/18 positive chosen-ID comparisons; twelve full-vector diagnostic points at positions 1/3. Every rank must retain 688 forced/656 DECODE positions and positive real C4 DECODE coverage in both score groups of each forced pass.
- Maximum absolute chosen-ID logprob difference at most .002 and absolute mean NLL difference at most .0005; original .02/.005 caps unchanged. Ordinary sampling remains temperature 1/top-p .95/all top-k/unseeded, with the original greedy controls.
- Exact source/configuration and scheduler identities before/after; same four boots and benign drop-ins; strict idle; unconditional independent restoration with exact `42`, stop and seven integer-zero idle counters; owner/cleanup bijections and recorded-birth absence. `outer_qualified` validates completed control/restoration, never numerical PASS. Original EX is observed live and absent after exit; the legacy ledger lacks a persisted complete descendant-birth inventory.

Typed cache records and forced-record identities share the original owned journal query, trusted PID/boot, timestamps, query start and order. The [saved reader](/mnt/Home/src/nixos-config/artifacts/glm53-campaign/codex/nsr2-cache-depth-bridge-root/diagnose-cache-metadata.py) rejects missing or malformed required metadata. It observes cache-operation chronology, not every prefill chunk/peer, tensor contents or state mapping. `before_mamba_prepare` is the Mamba bound; `before_insert` is the all-component bound before the insertion result; `skip_insert` cannot prove a wrong-depth donation. The old eleven-label adaptive-cache analyzer is not this bridge validator.

[default.nix](default.nix) overlays the immutable NSR2 output, never the current h6 derivation. Its variant with all optional builder flags disabled includes the identical default-off 0061 reference helper: three hook files and twelve package-path wrappers change, one helper is added and six stale caches removed. In that variant, all other 3726 Python sources, 1018 kernel sources and five native libraries retain exact bytes. Enabled options have separately bound source deltas below. The reference flag defaults to 0; ordinary no-key requests return before the forced path even when it is 1. Live flag-0/flag-1 equivalence remains unassessed.

The four additional builder options are strictly boolean and default false:

| Option | Bound source change |
| --- | --- |
| `admissionFix` | Existing 0053 continuation-row admission correction; [actual-source regression](../../test-glm53-chunked-admission.py), [source correspondence](results/admission-source-check.json) and [CPU option receipt](results/admission-option-cpu.json). |
| `checkpointGridFix` | [NSR2-context 0039](0039-nsr2-absolute-checkpoint-grid.patch) selects absolute GLM cache boundaries without absent 0020; [actual-method CPU proof](/mnt/Home/src/nixos-config/artifacts/glm53-campaign/codex/nsr2-checkpoint-builder-cpu-v1.json). |
| `cacheDepthDiagnostic` | Exact existing 0060 typed logger/cache hooks; [CPU proof](/mnt/Home/src/nixos-config/artifacts/glm53-campaign/codex/nsr2-cache-depth-builder-cpu-v1.json). Runtime collection separately requires `SGLANG_GLM53_CACHE_DEPTH_DIAGNOSTIC=1`. |
| `moeWmma` | Exact existing 0016: two modified dispatch files, one added kernel module and four additional stale bytecode removals. The runtime flag remains default OFF; both gate/up and down have qualified CPU branch controls. [Matched cold-prefill timing](../glm53-prefill-measurement-parent-v1/README.md) is complete; actual model dispatch, numerics and full-session performance remain pending. |

Optional proofs are absent when disabled. Enabled proofs bind their patch and exact baseline/patched sources. Installed CPU gates forbid GPU initialization, selection and synchronization and verify full inventory, wrapper/module/cache identity and exact reverse correspondence. The launcher retains the original serving body and PM4 bootstrap, replacing only the runtime path; all historical proof roots are declared Nix inputs. The completed cache-grid OFF/ON variants retain every kernel and native-library byte. The WMMA option changes one existing kernel source and adds one module while retaining the other kernel sources and all five libraries; its common-package OFF/ON lanes await model qualification. The old informational `configuration.source_runtime` label is not an attestation: bound correspondence and optional proofs identify each actual variant.

For a fresh control, reuse the existing [builder](default.nix), [launcher](../glm53-nsr2-diagnostic-launcher-v1/launcher.nix), [qualifier](../glm53-nsr2-diagnostic-launcher-v1/launcher-source.py), [stage wrapper](../glm53-nsr2-self-control-prepare-v1/stage.py) and [preparer](../glm53-nsr2-self-control-prepare-v1/prepare.py). Bind actual runtime/build receipts in a fresh `sourcePlan`; bind the actual launcher in a separate stage plan. Stage `--plan/--label` defaults to a local dry check; only `--run` stages, under its own EX lease. Prepare with `--stage-plan/--stage-receipt/--stage-receipt-sha256/--bundle-name`, then use that bundle's existing outer. Fresh labels and bundle names must be unused. Model `--lock-fd FD` requires an actually held EX description, inherits it into owned children, never upgrades SH and never explicitly unlocks the caller's description. Strip unsupported launch-policy residues in a fresh matched derivative with its own source and comparison pins; the [supported-environment check](../glm53-nsr2-self-control-prepare-v1/results/supported-env-cpu.json) and manifests retain the removed values. No new controller or copied operational path is needed.

Fresh preparation now binds the reviewed [reset helper](../../glm53-forced-reference-arm-v2.py) and an explicit `cache_reset_policy`. It makes one POST with server idle-wait timeout 10 seconds, retains the 15-second client default and 30-second outer reset budget, and requires strict idle before/after plus the success acknowledgment. Rejections remain failures with bounded, fixed reason labels. The server wait bounds pending idle time; client expiry does not cancel a pending server flush. This source fix has CPU coverage and does not complete the failed ON control or establish a live success rate.

For the proven patch0016 common package, preparation accepts `--moe-wmma 0|1` independently of the completed stage plan. It requires exact same-runtime construction correspondence and seals the selected flag into the fresh bundle's source contract and expected environment; conflicting prebound selections refuse before writes. Omission preserves default OFF. The [reviewed source and CPU receipt](../../results/glm53-nsr2-moe-wmma-quality-flag-source-actual-v1.json) qualifies this binding API only. Both current-envelope controls now use the closed original ordinary reference above. Their fixed position0 gates fail; ordinary/common-OFF compatibility and native cold114990 first-output distribution coverage remain unqualified.

The same preparer accepts `--quality-envelope current-nsr2` for a fresh 131072/.75/chunk1024/cadence0 control with eager prefill and full decode graphs [1,2,4]. Its pinned configuration view checks typed, observed pool/page/TP/PP/DP/overlap and resolved graph settings plus scheduler cadence. The marker is sealed into the source contract, expected environment and manifest while the completed stage plan stays unchanged. The [source/CPU and independent review receipt](../../results/glm53-nsr2-moe-wmma-quality-current-envelope-source-actual-v1.json) qualifies this option; the completed controls above retain numerical FAIL. Omission retains the historical envelope. The [reference collection procedure](../glm53-prefill-measurement-parent-v1/README.md#original-ordinary-reference-collection) owns the completed original seal and preserved failed attempts.

Reuse that reference with paired `--ordinary-prefix-reference PATH` and `--ordinary-prefix-reference-sha256 SHA`, together with `--quality-envelope current-nsr2`. The [reviewed import and CPU receipt](../../results/glm53-nsr2-moe-wmma-quality-shared-reference-source-actual-v1.json) binds authentication before bundle writes, exact copied traces and archived source resolution by original path/hash. Original immutable campaign evidence remains a required dependency. Both lanes import the same NORMAL bytes without a model submission or owned child, then retain reset, derived fixtures, forced A/B, C4, restoration and cleanup. The reported same-hook NORMAL/forced scope is false; this control compares the saved original ordinary reference with prescribed A/B IDs. Each of NORMAL−A, NORMAL−B and A−B separately checks all ten score/six full first-token logprobs at fixed .002/.0005 limits, with six full-vector diagnostics; positive-position checks and .02/.005 caps stay unchanged. Omission preserves the historical path and completed stage pins. This source qualification does not establish ordinary common-OFF sampling compatibility or cold114990/full-session quality.

The optional NSR2 packed KDA observer has an [actual runtime build](../../results/glm53-nsr2-kda-packed-source-build-actual-v1.json), [actual launcher build](../../results/glm53-nsr2-kda-packed-launcher-build-actual-v1.json) and [successful four-rank stage](../../results/glm53-nsr2-kda-packed-runtime-stage-actual-v1.json), with 87 file pins per host and unchanged production identities. Its strict `kda_observer` marker uses the same launcher, qualifier, stage and preparer. The inherited diagnostic proof/CPU records retain their immediate-base identity; the observer has its own independently recomputed byte correspondence. Capture remains default OFF.

[Actual fresh preparation](../../results/glm53-nsr2-kda-packed-bridge-preparation-actual-v1.json) sealed 72 files, including the source plan, installed CPU proof, saved reader and existing identity/fetch sources. The bound plan selects the original target C4 score RIDs and all independently pinned peer slices; different geometry fails collection. The existing owned bridge queries all four scheduler identities before/after and fetches every rank in `finally` before restoration, retaining partials. Packed capture explicitly allows 128 MiB per rank; the fetch helper's default remains 64 MiB. Collection/state-chain joins and numerical quality remain separate gates. The root caller enforces the declared 1000-second stage and 7200-second capture envelopes; those metadata fields are not watchdogs in the Python outer.

The [actual capture](../../results/glm53-nsr2-kda-packed-bridge-actual-v1.json) completed in root session62592 with exit1, retaining numerical FAIL. Each rank has 18 packets/109,832,546 payload bytes; the independent saved reader exactly reproduces the complete state-chain report. Actual two-peer layouts are 716+256, 541+448 and 797+192 rows. Selected A/B initial state/history and A1-final→A2-initial joins are byte-exact, while projection QKV already differs at the first selected token. These operands confound a direct attribution of subsequent convolution/core differences. Existing arithmetic pins match this runtime, but original model dispatch, loaded parameters and BLAS identities remain unobserved.

Independent closure rechecks 302 pinned files, 29 inner/8 outer owner-cleanup pairs, recorded leader absence and restored production health: exact42 with stop, seven idle counters zero, unchanged PID/birth/boot/drop-ins. The original inherited EX and supervisor retention are source/terminal-attested; a separate live kernel-lock record was not persisted. This collection does not qualify model quality or performance. The [existing replay recipe](../glm53-kda-boundary-replay-v2-recipe/README.md) owns the completed four-shard identical-input whole/split collection and saved numerical analysis; no new operational controller is added. All16 isolated controls are bit-exact, but captured core/final-state reproduction retains losses and the upstream projection differences remain. The original model numerical FAIL is unchanged.

Historical admission-only control [completed with C4 coverage and numerical failure](../../results/glm53-nsr2-admission-normal-forced-bridge-actual.json); its [saved diagnosis](results/admission-bridge-saved-diagnostics.json) retains the full deltas and first-divergence evidence. Its [build](../../results/glm53-nsr2-admission-nix-build-actual.json), [launcher](../../results/glm53-nsr2-admission-launcher-nix-build-actual.json), [stage](../../results/glm53-nsr2-admission-runtime-stage-actual.json) and [preparation](../../results/glm53-nsr2-admission-bridge-preparation-actual.json) remain provenance. Earlier bridge-v2 [failed real C4 coverage](../../results/glm53-nsr2-normal-forced-bridge-actual-v2.json); [its diagnosis](results/bridge-v2-saved-diagnostics.json) and original [runtime](../../results/glm53-nsr2-forced-reference-nix-build-actual-v1.json), [launcher](../../results/glm53-nsr2-diagnostic-launcher-nix-build-actual-v1.json) and [stage](../../results/glm53-nsr2-diagnostic-runtime-stage-actual-v1.json) remain unchanged. No old failure or anchor is reclassified.

A successful bridge establishes only same-package numerical self-control. Ordinary C4 clock coverage is **UNASSESSED** because NSR2 lacks 0038; HTTP concurrency is not a substitute. Ordinary NSR2 versus common pair-OFF still needs a separately sealed matched DECODE compatibility control. Flag-0 equivalence, real C3-to-M4 padding, sampling law, NEXTN, general model quality, performance and physical roofline remain unassessed.

Promote only qualified source fixes through the existing declarative package after exact source/CPU correspondence, required numerical/model compatibility and matched performance qualification. Reference and diagnostic assets remain explicit opt-in tools. Neither CPU build/stage success, valid cache metadata nor restoration alone authorizes a production-default update. Production selection and defaults remain unchanged until those gates pass.
