# NSR2 production baseline and current numerical bridge

The declarative production stack uses ordinary GLM-5.3-Flash FP8 target decoding. It does **not** enable speculative decoding. The NSR2 diagnostic runtime and launcher passed their CPU/source gates and closure staging. Root's bridge-v2 model run completed and restored production, but failed the required real-C4 coverage gate. Its saved numerical diagnostics also exceed the unchanged limits. The bridge is **UNQUALIFIED_C4_COVERAGE**, not a model-quality or performance qualification.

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
| Runtime CPU build, root 77311 exit 0 | `ajv2h3162fr88r4cwp15hhfszk18g00l` diagnostic runtime; [actual build receipt](../../results/glm53-nsr2-forced-reference-nix-build-actual-v1.json), SHA `7f48be0c2f591a4b4ddb2b7175185a300cec6d5be82d272c845614153ca1136f`. |
| Launcher CPU build, root 28007 exit 0 | `694wk9lxhidwdndrz1h071r2phwla3pn` launcher; [actual launcher receipt](../../results/glm53-nsr2-diagnostic-launcher-nix-build-actual-v1.json), SHA `829445be4b0c56051199a6c8e0252132add8d7960f6c96d5828decbb497ea350`. |
| Closure stage, root 21039 exit 0 | Same four production identities, all 36 file pins, retained EX through cleanup and no serving/GPU/RDMA initialization; [actual stage audit](../../results/glm53-nsr2-diagnostic-runtime-stage-actual-v1.json), SHA `4ead80f637eaef816fb6abec23fdfd8a7a32fc49b505100713b6a04bf117cb43`. |

The source/installed gates forbid GPU initialization, selection and synchronization. They check the complete overlay inventory and original native-library bytes, actual wrapper/module origin and cache identity, reverse the patch to exact NSR2, and execute the reviewed sampler/batch/runner CPU methods. The launcher uses the existing builder and differs from the immutable ordinary `y217` executable body only in the runtime path. Its ten historical proof roots are declared Nix inputs. The PM4 bootstrap and original MSAR/xfcs library remain unchanged. The old launcher sandbox failure and failed local bridge-v1 dry check remain historical evidence.

The current prepared bundle is `/mnt/Home/src/nixos-config/artifacts/glm53-campaign/codex/nsr2-normal-forced-bridge-v2`: 63 files, manifest SHA `910b2b29527afd861c6c191874a18a37daaa22e9c10050ebb9a87bfa4fb73e6e`. Its external `nsr2-normal-forced-bridge-v2-bindings.json` SHA is `c3833fde2334331a6ee25add327edc4ed3781fa8b59faae8ecc66d0b1ad7dd43`. [The preparation receipt](../glm53-nsr2-self-control-prepare-v1/results/prepared-bundle-actual-v2.json) binds the actual successful local preparation and outer dry check. Preparation refuses existing namespaces; do not rerun stage or preparation into these paths.

The completed root invocation used the following entrypoint. Its output namespace is now consumed; do not repeat `--run` there. The default local dry check remains source-only.

```sh
P=/nix/store/d64q19q1xjdwfhqx6czvrjgrhq0n3lcc-python3-3.14.7/bin/python3
F=/mnt/Home/src/nixos-config/artifacts/glm53-campaign/codex/nsr2-normal-forced-bridge-v2
"$P" -B "$F/src/lib/bench/bridge-outer.py"             # local dry check; no lease or child
setsid --fork --wait "$P" -B "$F/src/lib/bench/bridge-outer.py" --run  # recorded invocation; completed, not a retry command
```

The existing optional `--lock-fd FD` requires an actual held EX description and passes it to owned children; it never upgrades SH or explicitly unlocks a caller-owned description. The unchanged outer/driver retain durable PID/birth identities, bounded owned children, all-four before/after scheduler/configuration/source snapshots, same boots and benign drop-ins, strict idle checks, unconditional independent exact-42 restoration, and complete owner/cleanup closure. Restoration success cannot turn a numerical failure into PASS.

The numerical sequence is ordinary NORMAL generation without custom keys, sealing every generated ID, then two forced A/B passes on that same scheduler. It retains 320 score and 24 full outputs, 310/18 positive chosen-ID comparisons, twelve full-vector diagnostic points at positions 1/3, and each rank's 688 forced/656 DECODE records. Forced C4 score-group coverage remains mandatory. Maximum absolute chosen-ID logprob difference must be at most .002 and absolute mean NLL difference at most .0005; original .02/.005 caps remain unchanged. Sampling stays temperature 1/top-p .95/all top-k/unseeded, with the original greedy controls. The reference flag is 1 throughout NORMAL and A/B.

Root session 86743 terminated exit 1, chunk `86401e`, with original status `FAIL_STAGE` and `restored: true`. The [saved independent diagnostic receipt](results/bridge-v2-saved-diagnostics.json) verifies all 63 frozen source files, all 76 sealed run files, 15 inner/8 outer owner-cleanup counterparts, identical before/after scheduler configuration, same four boots/benign drop-ins, strict idle and exact-42 restoration. The original outer remains `outer_qualified: false`; its failure is the rejected incomplete control receipt. No original artifact was changed.

Root's [completed independent archive](../../results/glm53-nsr2-normal-forced-bridge-actual-v2.json), SHA `d37f24a091c0688aece90fe71e4fdcb03c71001cae7e50154bf76bdbf803092b`, seals 217 files and independently verifies final health under a separate lease. Native lease evidence is the recorded live EX kernel state followed by the process/lock disappearing; it is not a persisted full-descendant aggregate proof. Final health includes exact 42 followed by stop, seven integer-zero idle fields and unchanged restored unit identities.

All four rank journals contain the exact 688 unique forced ID/mode/sequence positions, with no invalid hook records. However, **every** A/B C4 score group has zero real batch-4 DECODE records: its positive records are M1=32, M2=3, M3=89. The fourth peer decodes alone after the first three. Client concurrency and padded graph execution cannot satisfy the required four-live-request proof.

Re-executing the existing frozen numerical validators after closure gives these diagnostics, with no threshold or position changes:

| Corpus and comparison | Maximum absolute logprob delta | Mean NLL delta |
| --- | ---: | ---: |
| Scores NORMAL–A | .671133623 | −.001708869 |
| Scores NORMAL–B | .000000775 | −.000000021 |
| Scores A–B | .671133623 | +.001708849 |
| Full NORMAL–A and NORMAL–B | .353291214 | −.008369393 |
| Full A–B | 0 | 0 |

The large score deltas occur in `c4-greedy-1/2` in A; B matches their NORMAL values exactly. The full deltas occur in `c4-sampled-1/2`; forced full A/B are bit-identical, including the twelve selected full-vector points. Large differences already occur at position 0 EXTEND, before positive DECODE. NORMAL-versus-forced full raw TV reaches .067336403 and top-p TV .075858181. These are retained losses and distribution diagnostics, not a sampled-law test. The observed peer admission order differs between score A and B; the exact prefill arithmetic/state cause remains unassigned.

The exact NSR2/ajv2 scheduler still has the known continuation-row admission defect: it counts an already-owned chunk continuation against free pool rows and can preserve `batch_is_full` after merging the final chunk, leaving three decoders plus a waiter. The [existing admission regression](../../test-glm53-chunked-admission.py) reproduces that path on actual ajv2 source. [The source-only patch receipt](results/admission-source-check.json) verifies that existing [0053](../../../../pkgs/sglang/glm53/patches/0053-glm53-chunked-owned-row-admission.patch), SHA `a348a0cb678ef55e2d68c1bd06fa0b5081f7e7070166dc6d25e2e3f78b2de041`, applies and reverses with zero fuzz/offset. Only `_get_new_batch_prefill_raw` changes in the module AST. Scheduler SHA `8835e607…` becomes `8d2ca664…`; the patched actual-source CPU regression passes C3→C4 and its pool, PP, pending-beam, beam, split-prefill and full-chunk controls. This is a source-consistent explanation for starvation; the live flag origin was not directly traced.

The existing builder now offers `admissionFix ? false`. The opt-in variant retains immutable NSR2 plus identical 0061 and appends only 0053: four existing Python sources change, the same helper is added, and eight stale bytecode files are removed. The twelve wrapper substitutions and all original native/kernel bytes remain under the complete inventory gate. Its installed gate additionally reverses the scheduler to exact NSR2 and runs the existing actual-source admission regression with GPU initialization/selection/synchronization forbidden. Both opt-in receipts expose `admission_fix.enabled: true`; default-off receipts retain their historical fields.

[The focused CPU receipt](results/admission-option-cpu.json) checks the default policy against the pinned historical auditor on the actual ajv2 inventory, exact forward/reverse 0053 application, actual old/new admission methods and optional-scope refusals. No new package has been built or executed by these checks. Root's opt-in build entrypoint is:

```sh
nix build --impure --no-link --option builders '' --expr '
  let f = builtins.getFlake "/mnt/Home/src/nix-strix-halo-glm53-roofline";
  in f.legacyPackages.x86_64-linux.gfx1151.callPackage
    /mnt/Home/src/nix-strix-halo-glm53-roofline/lib/bench/experiments/glm53-nsr2-forced-reference-v2/default.nix
    { admissionFix = true; }
'
```

The changed helper/profile pins require a fresh launcher plan, successful build/stage receipts and a fresh bridge namespace; historical bindings stay unchanged. Existing [launcher.nix](../glm53-nsr2-diagnostic-launcher-v1/launcher.nix) accepts `sourcePlan`; its [stage wrapper](../glm53-nsr2-diagnostic-launcher-v1/stage.py) accepts `--plan/--label`, and the existing [bridge preparer](../glm53-nsr2-self-control-prepare-v1/prepare.py) accepts `--stage-plan/--bundle-name`. Their lifecycle bodies remain unchanged. Stage source pins increase from 36 to 37 only after the optional scheduler is proven by the package receipt. A fresh same-configuration bridge must still pass real C4 coverage, numerical limits and restoration. The optional correction is not built, deployed or model-qualified; changing client grouping alone cannot repair the scheduler's row accounting.

This sealed control explicitly uses `196608/.83/chunk1024/cadence1`, graph buckets 1/2/3/4 and overlap enabled. That is a matched diagnostic configuration requiring model qualification, not a production-default update. Copied historical environment flags such as `GRAPH_TIMING*`, `MTP_VERIFY_WIDTHS`, `HIP_*SPEC_SAMPLING`, `LIVE_ROWS`, `MHC_*`, `MOE_GROUPED/WMMA/SKIP_ZERO_ROUTES`, `SPARSE_MLA_RDNA` and the later `WMMA_*` tuning bounds have no implementation in NSR2. Their presence in `expected-env.json` is provenance, not proof of activation. Keep the sealed bundle unchanged; strip unsupported launch-policy residues in a fresh matched derivative with its own source and comparison pins.

A successful bridge establishes only the stated same-package numerical self-control. Ordinary C4 clock coverage is **UNASSESSED** because NSR2 has no 0038 hook; HTTP concurrency is not a substitute. Ordinary NSR2 versus a common pair-OFF runtime still requires a separately sealed matched DECODE compatibility control before any model candidate. Flag-0 equivalence, real C3-to-M4 padding, sampling law, NEXTN, model quality, performance and physical roofline claims remain unassessed. Historical failed controls, anchors, source receipts and frozen bundles are preserved.
