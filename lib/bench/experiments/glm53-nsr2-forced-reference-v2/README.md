# NSR2 production baseline and current numerical bridge

The declarative production stack uses ordinary GLM-5.3-Flash FP8 target decoding. The opt-in admission candidate completed its model control: required real batch-4 coverage passed on all four ranks, but numerical agreement failed the unchanged limits. Production was restored and independently checked healthy; the candidate is not qualified for promotion. This is the current numerical bridge guide.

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

The diagnostic overlay uses the immutable NSR2 output, not the current h6 derivation. [default.nix](default.nix) always applies the identical default-off 0061 reference helper. Its default overlay changes three hook files and twelve package-path wrappers, adds the helper and removes six stale bytecode files; all other 3726 Python sources, 1018 kernel sources and five native libraries retain exact bytes. The reference flag defaults to 0; with flag 1, ordinary requests without prescribed IDs return before the forced path. Live flag-0/flag-1 equivalence remains unassessed.

Completed construction evidence is retained in the existing receipts:

| Completed operation | Actual artifact and receipt |
| --- | --- |
| Admission runtime CPU build, root 10502 exit 0 | `yaw7bxz9bq5x8nlc9qj602d2d1xl9315`; [actual build receipt](../../results/glm53-nsr2-admission-nix-build-actual.json). Four existing Python sources change, eight stale bytecode files are removed, 3725 other Python sources, 1018 kernel sources and five native libraries retain exact bytes. |
| Launcher CPU build, root 28137 exit 0 | `2y0awfyh7rc5q2dzij2hz8jf3cqcg2i8`; [actual launcher receipt](../../results/glm53-nsr2-admission-launcher-nix-build-actual.json). Same original serving script with only the runtime path replaced. |
| Closure stage, root 38879 exit 0 | [Actual stage audit](../../results/glm53-nsr2-admission-runtime-stage-actual.json): all 37 file pins on all four hosts, unchanged production identities, sixteen owned cleanup pairs and twenty-one original local births absent. No serving/GPU/RDMA initialization. |
| Model control, root 19914 exit 1 | [Actual completed bridge](../../results/glm53-nsr2-admission-normal-forced-bridge-actual.json): all six traces complete; real C4 coverage passed; numerical agreement failed; baseline restored and cleanup verified. |

The prior ajv2 [runtime](../../results/glm53-nsr2-forced-reference-nix-build-actual-v1.json), 694 [launcher](../../results/glm53-nsr2-diagnostic-launcher-nix-build-actual-v1.json) and 36-pin [stage](../../results/glm53-nsr2-diagnostic-runtime-stage-actual-v1.json) receipts remain the construction history for failed bridge-v2.

The source/installed gates forbid GPU initialization, selection and synchronization. They verify the complete inventory, actual wrapper/module/cache identity and exact reverse correspondence to NSR2. The launcher differs from ordinary `y217` only in its runtime path; its ten proof roots are declared Nix inputs. PM4 bootstrap, original MSAR/xfcs and all kernel/native bytes remain unchanged. Historical build failures and source snapshots stay in the existing receipts.

The completed `G/codex/nsr2-admission-normal-forced-bridge` bundle and run namespaces are consumed. [Its preparation receipt](../../results/glm53-nsr2-admission-bridge-preparation-actual.json) retains the 63-file manifest, external binding, removed unsupported flags and dry check. Use fresh build/stage/bundle identities for the next control.

The existing optional `--lock-fd FD` requires an actual held EX description and passes it to owned children; it never upgrades SH or explicitly unlocks a caller-owned description. The unchanged outer/driver retain durable PID/birth identities, bounded owned children, all-four before/after scheduler/configuration/source snapshots, same boots and benign drop-ins, strict idle checks, unconditional independent exact-42 restoration, and complete owner/cleanup closure. Restoration success cannot turn a numerical failure into PASS.

The numerical sequence is ordinary NORMAL generation without custom keys, sealing every generated ID, then two forced A/B passes on that same scheduler. It retains 320 score and 24 full outputs, 310/18 positive chosen-ID comparisons, twelve full-vector diagnostic points at positions 1/3, and each rank's 688 forced/656 DECODE records. Forced C4 score-group coverage remains mandatory. Maximum absolute chosen-ID logprob difference must be at most .002 and absolute mean NLL difference at most .0005; original .02/.005 caps remain unchanged. Sampling stays temperature 1/top-p .95/all top-k/unseeded, with the original greedy controls. The reference flag is 1 throughout NORMAL and A/B.

Root session 19914 terminated exit 1, chunk `f95bef`, with original status `FAIL_NORMAL_FORCED_BRIDGE` and `restored: true`. All six traces completed. Each rank has exactly 688 forced/656 DECODE positions, and every A/B C4 score group has 119 real batch-4 DECODE records. The admission fix therefore passes this measured coverage gate.

The [independent saved diagnosis](results/admission-bridge-saved-diagnostics.json) rehashed all 222 closure files, 81 sealed run files and 63 bundle pins, then reproduced the existing assessment and coverage exactly. These numerical failures remain:

| Corpus and comparison | Maximum absolute logprob delta | Mean NLL delta |
| --- | ---: | ---: |
| Scores NORMAL–A | .731923103 | −.008125056 |
| Scores NORMAL–B | .383268058 | −.001663857 |
| Scores A–B | .731923342 | +.006461199 |
| Full NORMAL–A | .097331524 | +.007325832 |
| Full NORMAL–B | 1.046336234 | −.088525921 |
| Full A–B | 1.046554923 | −.095851753 |

C1 forced A/B is bit-exact in both corpora. Every large C4 A/B difference already begins at position0 EXTEND. Full-vector A/B raw TV reaches .244225738 and top-p TV .252953932 across the twelve diagnostic points. Recorded first-EXTEND peer order and raw batch widths differ between A/B; reported cached-token counts are identical at 3072 or 4096 for every case. The journal does not record every chunk, token-row geometry or state contents. One NORMAL→A→B sequence cannot isolate an order effect or distinguish shape-dependent arithmetic from state corruption. The per-case losses and these limits remain in the saved receipt.

The [independent closure](../../results/glm53-nsr2-admission-normal-forced-bridge-actual.json) verifies sealed evidence and cleanup, same boots/drop-ins/restored identities, exact `42` with stop and seven zero idle counters. EX was observed live and absent after exit; the legacy outer lacks a complete descendant-birth ledger. `outer_qualified: true` validates the completed control/restoration; numerical qualification remains false.

The previous bridge-v2 remains a failed historical control: zero real C4 records, C3 peers plus a waiter, and numerical differences above the fixed limits. Its [actual archive](../../results/glm53-nsr2-normal-forced-bridge-actual-v2.json) and [saved diagnostics](results/bridge-v2-saved-diagnostics.json) retain the exact counts, per-case differences and restoration evidence. Those observations do not assign the current run's arithmetic or state cause.

The baseline admission defect counts an already-owned continuation against free pool rows and can leave `batch_is_full` set after the final chunk. [The actual-source regression](../../test-glm53-chunked-admission.py) and [0053 correspondence receipt](results/admission-source-check.json) retain its source proof. The completed admission control passes C4 coverage and fails numerical agreement.

The existing builder accepts three independent, strictly boolean, default-false options:

| Option | Source delta and qualification scope |
| --- | --- |
| `admissionFix` | Existing 0053 changes continuation-row admission; [CPU option receipt](results/admission-option-cpu.json). |
| `checkpointGridFix` | [NSR2-context 0039](0039-nsr2-absolute-checkpoint-grid.patch) selects absolute GLM cache boundaries without requiring absent 0020. Actual-method controls cover 18 insertions, six boundaries, two refusals and non-GLM preservation; [CPU receipt](/mnt/Home/src/nixos-config/artifacts/glm53-campaign/codex/nsr2-checkpoint-builder-cpu-v1.json). |
| `cacheDepthDiagnostic` | Exact existing 0060 adds a guarded cache logger and cache hooks. Thirteen synthetic cache-operation controls/four guarded sites preserve OFF behavior; [CPU receipt](/mnt/Home/src/nixos-config/artifacts/glm53-campaign/codex/nsr2-cache-depth-builder-cpu-v1.json). This is typed collection, not timing or state/numerical qualification. |

Optional proofs are absent when disabled. Enabled `cache_depth_diagnostic` binds `enabled`, `patch_sha256`, `baseline_sources_sha256` and `patched_sources_sha256`; the installed receipt also retains the actual CPU results. Collection separately requires `SGLANG_GLM53_CACHE_DEPTH_DIAGNOSTIC=1`. Logs expose raw/effective/key depths and RID chronology, not encoded track indices, GPU peer geometry or state values. Finished zero-depth fillers emit `before_insert`; unfinished requests without a tracked state emit `skip_insert`. A `skip_insert` cannot prove a wrong-depth donation.

The sealed plans retain the old informational `configuration.source_runtime` label. Exact bound package correspondence and optional proofs describe each actual variant; no controller uses that label as an attestation. Completed bundles remain immutable.

The planned matched control keeps admission and diagnostic ON in both lanes and changes only the grid option:

| Lane | `admissionFix` | `checkpointGridFix` | `cacheDepthDiagnostic` | Reader/stage pins |
| --- | --- | --- | --- | --- |
| Grid OFF | true | false | true | 39 / 40 |
| Grid ON | true | true | true | 40 / 41 |

The [OFF](../../results/glm53-nsr2-cache-depth-grid-off-launcher-nix-build-actual.json) and [ON](../../results/glm53-nsr2-cache-depth-grid-on-launcher-nix-build-actual.json) launchers completed their CPU builds and independent source checks. Both [OFF](../../results/glm53-nsr2-cache-depth-grid-off-runtime-stage-actual.json) and [ON](../../results/glm53-nsr2-cache-depth-grid-on-runtime-stage-actual.json) stages verified the full pin set on every host, retained production identities and closed all sixteen owned cleanup pairs. The [OFF](../../results/glm53-nsr2-cache-depth-grid-off-bridge-preparation-actual.json) and [ON](../../results/glm53-nsr2-cache-depth-grid-on-bridge-preparation-actual.json) 64-file bundles passed preparation and local dry checks. Those stage/bundle namespaces are consumed; model run namespaces remain unused.

Typed cache records and forced-record identity sidecars use the same journal query, with trusted PID, boot, timestamps, query start and order. Missing or malformed metadata makes the saved diagnostic invalid. This collection preserves the original numerical records and limits; metadata observations cannot establish state contents or a numerical cause.

```sh
nix build --impure --no-link --json --option builders '' --expr '
  let f = builtins.getFlake "/mnt/Home/src/nix-strix-halo-glm53-roofline";
  in f.legacyPackages.x86_64-linux.gfx1151.callPackage
    /mnt/Home/src/nix-strix-halo-glm53-roofline/lib/bench/experiments/glm53-nsr2-forced-reference-v2/default.nix
    { admissionFix = true; checkpointGridFix = false; cacheDepthDiagnostic = true; }
'
# Repeat as a separate build with checkpointGridFix = true.
```

Both diagnostic CPU Nix builds completed: [grid OFF](../../results/glm53-nsr2-cache-depth-grid-off-nix-build-actual.json), runtime `d41w9z0hjcrkklvg8vh7bip0q2shkswf`, and [grid ON](../../results/glm53-nsr2-cache-depth-grid-on-nix-build-actual.json), runtime `zfphpdj10x5xxb811q5afh323b62q09c`. Their nine/ten installed CPU groups passed; six/seven Python sources change and twelve/fourteen stale caches are removed. Kernel and native-library bytes remain identical. Actual tool records, derivation inputs/logs, detailed CPU results and source snapshots stay outside Git, pinned by compact build receipts. Model qualification remains pending. The prior [admission+grid build](../../results/glm53-nsr2-checkpoint-grid-nix-build-actual.json), runtime `kw6zd8lapzfha48dlhanq7551pvryfmv`, has no cache-depth logger. These builds do not establish a live off-grid donation.

Use the existing [launcher](../glm53-nsr2-diagnostic-launcher-v1/launcher.nix), [stdlib qualifier](../glm53-nsr2-diagnostic-launcher-v1/launcher-source.py), [stage wrapper](../glm53-nsr2-self-control-prepare-v1/stage.py) and [preparer](../glm53-nsr2-self-control-prepare-v1/prepare.py). For each lane, freeze a fresh launcher `sourcePlan` with actual runtime/build receipt, build with `diagnosticRuntime = builtins.storePath "/nix/store/ACTUAL_RUNTIME"; sourcePlan = /ABS/FRESH_PLAN.json;`, then bind a separate stage plan to the actual launcher/build receipt. Qualifier `--runtime/--launcher/--plan/--out` verifies the installed pin inventory. Staging acquires its own EX, so a separate caller holder must first release EX; the model outer can inherit the retained caller description.

```sh
W=/mnt/Home/src/nix-strix-halo-glm53-roofline
G=/mnt/Home/src/nixos-config/artifacts/glm53-campaign
P=/nix/store/d64q19q1xjdwfhqx6czvrjgrhq0n3lcc-python3-3.14.7/bin/python3
L=$W/lib/bench/experiments/glm53-nsr2-diagnostic-launcher-v1
Q=$W/lib/bench/experiments/glm53-nsr2-self-control-prepare-v1
"$P" -B "$Q/stage.py" --plan "$STAGE_PLAN" --label "$STAGE_LABEL"  # local dry
setsid --fork --wait "$P" -B "$Q/stage.py" --plan "$STAGE_PLAN" --label "$STAGE_LABEL" --run
# Only after authoritative stage exit 0 and its independent closure:
"$P" -B "$Q/prepare.py" --prepare --stage-plan "$STAGE_PLAN" \
  --stage-receipt "$STAGE_RESULT" --stage-receipt-sha256 "$STAGE_SHA" --bundle-name "$BUNDLE"
"$P" -B "$G/codex/$BUNDLE/src/lib/bench/bridge-outer.py"  # local dry
setsid --fork --wait "$P" -B "$G/codex/$BUNDLE/src/lib/bench/bridge-outer.py" --run --lock-fd "$EX_FD"
```

Fresh stage labels and `nsr2-` bundle names must be unused. Preparation binds the optional proofs/counts and retains diagnostic flag 1 uniformly; default and historical bindings remain unchanged. The bridge-specific journal collector must retain typed 0060 chronology for the sealed RID scope. The old eleven-label adaptive-cache analyzer is not a bridge validator. Missing records or geometry leave the trigger unobserved; they do not establish corrected state or explain a logprob difference.

This sealed control explicitly uses `196608/.83/chunk1024/cadence1`, graph buckets 1/2/3/4 and overlap enabled. Its [supported-environment CPU check](../glm53-nsr2-self-control-prepare-v1/results/supported-env-cpu.json) parsed all 3729 pinned Python sources and exercised dynamic environment-field and scheduler backend-key selection. The fresh derivative removes the fixed unsupported flags and records their former values in its manifest. It remains a matched diagnostic configuration requiring model qualification before any production-default update.

A successful bridge establishes only the stated same-package numerical self-control. Ordinary C4 clock coverage is **UNASSESSED** because NSR2 has no 0038 hook; HTTP concurrency is not a substitute. Ordinary NSR2 versus a common pair-OFF runtime still requires a separately sealed matched DECODE compatibility control before any model candidate. Flag-0 equivalence, real C3-to-M4 padding, sampling law, NEXTN, model quality, performance and physical roofline claims remain unassessed. Historical failed controls, anchors, source receipts and frozen bundles are preserved.
