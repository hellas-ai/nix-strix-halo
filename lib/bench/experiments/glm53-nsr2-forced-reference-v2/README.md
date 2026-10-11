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

`NEXTN`, when explicitly selected for this checkpoint, is native MTP through the EAGLE worker path (`EAGLEWorkerV2`), not an external EAGLE checkpoint. External DFlash2 and DSpark are separate algorithms. None is selected by this production launcher or by the current plain numerical bridge. The presence of generic speculative code, the target-verify compatibility patch, or an MTP-width environment variable does not enable a speculative worker.

The diagnostic overlay uses the exact immutable NSR2 store output rather than the current h6 derivation. [default.nix](default.nix) applies the historical default-off 0061 reference patch with zero fuzz/offset: three existing hook files change and the identical reference helper is added. Twelve wrappers change only their package self-path/module/cache identity; six stale hook bytecode files are removed. All other 3726 Python sources, 1018 kernel sources and five native libraries are byte-identical. The helper defaults to flag 0. With flag 1, an ordinary request without the prescribed-ID key returns before entering the forced reference path; live flag-0 versus flag-1 equivalence remains unassessed.

Completed construction evidence is retained in the existing receipts:

| Completed operation | Actual artifact and receipt |
| --- | --- |
| Admission runtime CPU build, root 10502 exit 0 | `yaw7bxz9bq5x8nlc9qj602d2d1xl9315`; [actual build receipt](../../results/glm53-nsr2-admission-nix-build-actual.json). Four existing Python sources change, eight stale bytecode files are removed, 3725 other Python sources, 1018 kernel sources and five native libraries retain exact bytes. |
| Launcher CPU build, root 28137 exit 0 | `2y0awfyh7rc5q2dzij2hz8jf3cqcg2i8`; [actual launcher receipt](../../results/glm53-nsr2-admission-launcher-nix-build-actual.json). Same original serving script with only the runtime path replaced. |
| Closure stage, root 38879 exit 0 | [Actual stage audit](../../results/glm53-nsr2-admission-runtime-stage-actual.json): all 37 file pins on all four hosts, unchanged production identities, sixteen owned cleanup pairs and twenty-one original local births absent. No serving/GPU/RDMA initialization. |
| Model control, root 19914 exit 1 | [Actual completed bridge](../../results/glm53-nsr2-admission-normal-forced-bridge-actual.json): all six traces complete; real C4 coverage passed; numerical agreement failed; baseline restored and cleanup verified. |

The prior ajv2 [runtime](../../results/glm53-nsr2-forced-reference-nix-build-actual-v1.json), 694 [launcher](../../results/glm53-nsr2-diagnostic-launcher-nix-build-actual-v1.json) and 36-pin [stage](../../results/glm53-nsr2-diagnostic-runtime-stage-actual-v1.json) receipts remain the construction history for failed bridge-v2.

The source/installed gates forbid GPU initialization, selection and synchronization. They check the complete overlay inventory and original native-library bytes, actual wrapper/module origin and cache identity, reverse the patch to exact NSR2, and execute the reviewed sampler/batch/runner CPU methods. The launcher uses the existing builder and differs from the immutable ordinary `y217` executable body only in the runtime path. Its ten historical proof roots are declared Nix inputs. The PM4 bootstrap and original MSAR/xfcs library remain unchanged. The old launcher sandbox failure and failed local bridge-v1 dry check remain historical evidence.

The current prepared bundle is `/mnt/Home/src/nixos-config/artifacts/glm53-campaign/codex/nsr2-admission-normal-forced-bridge`: 63 files, manifest SHA `a115261f81afd5246e09e7a0ff584888e4d7d9b8f21b08382e291db464c9aefb`. Its external binding SHA is `41d8d3e66d4d594f46fc85049ecd5d8875ce3347fdc310b3d0fbc18329a9e6aa`. [The actual preparation receipt](../../results/glm53-nsr2-admission-bridge-preparation-actual.json) binds the two successful builds, stage and local dry check. It records removal of exactly 22 unsupported inherited launch flags; all supported settings, original fixtures, sampling and numerical limits are retained. Previous bundles and consumed output namespaces remain unchanged.

The completed run used the following sealed entrypoint. Its output namespace is consumed; do not rerun it. The default local dry check remains source-only. A later candidate must be bound through the existing preparer to fresh build, stage and output identities.

```sh
P=/nix/store/d64q19q1xjdwfhqx6czvrjgrhq0n3lcc-python3-3.14.7/bin/python3
F=/mnt/Home/src/nixos-config/artifacts/glm53-campaign/codex/nsr2-admission-normal-forced-bridge
"$P" -B "$F/src/lib/bench/bridge-outer.py"             # local dry check; no lease or child
setsid --fork --wait "$P" -B "$F/src/lib/bench/bridge-outer.py" --run
```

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

The [root closure](../../results/glm53-nsr2-admission-normal-forced-bridge-actual.json) seals 222 files, verifies sixteen inner and eight outer owner/cleanup counterparts, and finds all 25 recorded original local leaders absent. Original restoration and the separate final health check pass: same boots, benign drop-ins and restored service identities, exact `42` followed by stop, and seven integer-zero idle counters. The original EX was observed in the kernel while live and absent after exit; the legacy outer does not persist a complete descendant-birth ledger. `outer_qualified: true` means the completed control and restoration are valid. Numerical qualification remains false.

The previous bridge-v2 remains a failed historical control: zero real C4 records, C3 peers plus a waiter, and numerical differences above the fixed limits. Its [actual archive](../../results/glm53-nsr2-normal-forced-bridge-actual-v2.json) and [saved diagnostics](results/bridge-v2-saved-diagnostics.json) retain the exact counts, per-case differences and restoration evidence. Those observations do not assign the current run's arithmetic or state cause.

The baseline NSR2/ajv2 scheduler has the continuation-row admission defect: it counts an already-owned continuation against free pool rows and can preserve `batch_is_full` after merging the final chunk. The [existing actual-source regression](../../test-glm53-chunked-admission.py) reproduces that starvation path. [The patch receipt](results/admission-source-check.json) verifies that existing [0053](../../../../pkgs/sglang/glm53/patches/0053-glm53-chunked-owned-row-admission.patch) applies and reverses with zero fuzz/offset, changing only `_get_new_batch_prefill_raw`. Its CPU controls and the current live C4 coverage pass; its numerical gate does not.

The existing builder now offers `admissionFix ? false`. The opt-in variant retains immutable NSR2 plus identical 0061 and appends only 0053: four existing Python sources change, the same helper is added, and eight stale bytecode files are removed. The twelve wrapper substitutions and all original native/kernel bytes remain under the complete inventory gate. Its installed gate additionally reverses the scheduler to exact NSR2 and runs the existing actual-source admission regression with GPU initialization/selection/synchronization forbidden. Both opt-in receipts expose `admission_fix.enabled: true`; default-off receipts retain their historical fields.

[The focused CPU receipt](results/admission-option-cpu.json) checks the default policy against the pinned historical auditor on the actual ajv2 inventory, exact forward/reverse 0053 application, actual old/new admission methods and optional-scope refusals. The actual Nix build subsequently passed the installed gate. The same opt-in build entrypoint now constructs the CPU-qualified checkpoint candidate with both explicit options:

```sh
nix build --impure --no-link --option builders '' --expr '
  let f = builtins.getFlake "/mnt/Home/src/nix-strix-halo-glm53-roofline";
  in f.legacyPackages.x86_64-linux.gfx1151.callPackage
    /mnt/Home/src/nix-strix-halo-glm53-roofline/lib/bench/experiments/glm53-nsr2-forced-reference-v2/default.nix
    { admissionFix = true; checkpointGridFix = true; }
'
```

Existing [launcher.nix](../glm53-nsr2-diagnostic-launcher-v1/launcher.nix) accepts `sourcePlan`; its [stage wrapper](../glm53-nsr2-diagnostic-launcher-v1/stage.py) accepts `--plan/--label`, and the existing [bridge preparer](../glm53-nsr2-self-control-prepare-v1/prepare.py) accepts `--stage-plan/--bundle-name`. These entrypoints produced the current bindings without another controller. Their lifecycle bodies remain unchanged. The admission fix retains NSR2's original tracking metadata; it does not include the later absolute-grid correction used by the isolated h6 KDA replay. This completed bridge establishes admission coverage and failed agreement under its measured geometry; it cannot isolate initial-state production or Extend arithmetic.

The same builder now accepts `checkpointGridFix ? false`, independently of `admissionFix`. Its [NSR2-context rebase](0039-nsr2-absolute-checkpoint-grid.patch) carries the existing 0039 correction without requiring absent 0020 adaptive-prefill code. Only GLM checkpoint selection changes: a packed continuation must name an absolute cache boundary. The source controls reproduce a depth1600 state under a depth1024 key on the old method and correct that mismatch; short boundary crossings are tracked, and non-GLM behavior is preserved. The [source CPU receipt](/mnt/Home/src/nixos-config/artifacts/glm53-campaign/codex/nsr2-checkpoint-builder-cpu-v1.json) retains independent checkpoint-only and combined controls without claiming the incompatible adaptive suite passed.

The [actual combined Nix build](../../results/glm53-nsr2-checkpoint-grid-nix-build-actual.json) completed in root session20009, exit0, runtime `kw6zd8lapzfha48dlhanq7551pvryfmv`. Its nine installed CPU groups include 18 insertion, six boundary and two refusal controls, with GPU initialization/selection/synchronization forbidden. Five existing Python files change, ten stale bytecode files are removed, and 3724 other Python sources, 1018 kernel sources and five native libraries remain byte-identical. The root audit binds every installed-test source hash to an immutable declared Nix input and archives source snapshots. The existing preparer binds both optional proofs exactly, with stage pin counts36/37/37/38; its [focused CPU receipt](/mnt/Home/src/nixos-config/artifacts/glm53-campaign/codex/nsr2-checkpoint-preparation-speculation-cpu.json) retains missing/mismatched proof and wrong-count refusals. This candidate has not been staged or model-qualified. Its correction was absent from the completed admission control, and the actual off-grid trigger in that model run remains unobserved.

This sealed control explicitly uses `196608/.83/chunk1024/cadence1`, graph buckets 1/2/3/4 and overlap enabled. Its [supported-environment CPU check](../glm53-nsr2-self-control-prepare-v1/results/supported-env-cpu.json) parsed all 3729 pinned Python sources and exercised dynamic environment-field and scheduler backend-key selection. The fresh derivative removes the fixed unsupported flags and records their former values in its manifest. It remains a matched diagnostic configuration requiring model qualification before any production-default update.

A successful bridge establishes only the stated same-package numerical self-control. Ordinary C4 clock coverage is **UNASSESSED** because NSR2 has no 0038 hook; HTTP concurrency is not a substitute. Ordinary NSR2 versus a common pair-OFF runtime still requires a separately sealed matched DECODE compatibility control before any model candidate. Flag-0 equivalence, real C3-to-M4 padding, sampling law, NEXTN, model quality, performance and physical roofline claims remain unassessed. Historical failed controls, anchors, source receipts and frozen bundles are preserved.
