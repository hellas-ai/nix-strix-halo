# Exact NSR2 diagnostic launcher and closure stage

Root completed the NSR2-only forced-reference overlay build in session 77311, exit 0: runtime `ajv2h3162fr88r4cwp15hhfszk18g00l`, build receipt SHA `7f48be0c2f591a4b4ddb2b7175185a300cec6d5be82d272c845614153ca1136f`. This fresh plan binds that completed source/CPU evidence. Launcher, launcher-build and stage-result bindings remain null. No launcher was constructed, built, staged or activated by this preparation.

`launcher.nix` calls the existing reviewed `pkgs/sglang/glm53/serve.nix` builder, with the diagnostic runtime as an explicit required argument. It pins the old `78y0` wheel site, `f7in8` PM4 bootstrap, `gf68` HIP, `1x06` HSA, `d64` metadata Python and original shell/tool paths. It asserts the exact builder and node-script source hashes. It does not use the current h6 package, newly rebuilt PM4 runtimes or b61p MSCCL++ library. The old NSR2 MSAR ELF and its original xfcs dependency remain unchanged.

The build runs a stdlib-only gate: the complete generated script must equal the immutable ordinary NSR2 `y217` launcher byte for byte, replacing only the runtime path. The historical `l32` launcher has an empty tool PATH; `y217` adds the already-reviewed minimal systemd tool PATH while retaining the same executable body. Source receipts distinguish these two versions. The gate also requires the completed overlay's installed CPU/module/cache-identity receipts and checks bounded file pins for its twelve wrappers, three hooks/helper, five native libraries and original bootstrap/dependencies. It never imports Torch, HIP or serving.

The first root launcher build (58888, exit 1) could not open `l32` inside the Nix sandbox: proof-only JSON paths had no declared dependency. The corrected recipe retains ten explicit `builtins.storePath` proof roots in `proofInputs` and consumes them in the builder. They cover both historical launchers, the frozen node file, bootstrap, HIP/HSA, both interpreters, wheel site and old xfcs MSCCL++ dependency. Repository builder/node sources and the actual diagnostic output remain interpolated inputs. The gate, script comparison, plan and all source pins are unchanged. `results/proof-inputs-v2.json` records only the exact dependency delta and actual storePath-context evaluation; final derivation `inputSrcs` and rebuild still require root inspection. Original failed-build evidence and v1 preparation receipts remain historical.

After integration, root can build the launcher with:

```sh
nix build --impure --no-link --option builders '' --expr '
  let f = builtins.getFlake "/mnt/Home/src/nix-strix-halo-glm53-roofline";
  in f.legacyPackages.x86_64-linux.gfx1151.callPackage
    /mnt/Home/src/nix-strix-halo-glm53-roofline/lib/bench/experiments/glm53-nsr2-diagnostic-launcher-v1/launcher.nix {
      diagnosticRuntime = builtins.storePath "/nix/store/ajv2h3162fr88r4cwp15hhfszk18g00l-sglang-rocm-gfx1151-nsr2-forced-reference-0.5.20";
    }
'
```

The launcher writes `share/nsr2-forced-reference/launcher-source.json`. Root must archive actual terminal completion before binding `launcher_build_receipt`: schema `GLM53_NSR2_DIAGNOSTIC_LAUNCHER_ROOT_BUILD_ACTUAL_V1`, status `PASS_CPU_NIX_LAUNCHER_BUILD_AND_SOURCE_GATE`, integer `actual_tool_exit: 0`, exact `runtime`/`launcher`, and `launcher_source: {path, sha256}`. Source-only fixtures cannot supply that actual-build receipt. Preserve this unbound plan and bind a fresh reviewed copy.

`stage.py` reuses the exact reviewed `glm53-layer-input-runtime-stage-v2.py` run body. Only schema/status strings and the result's truthful `binding_plan_sha256` field change. Its existing durable process identity, real exclusive lease, inherited child descriptor, gated owned children, all-four before/after PID/birth/boot/dropin snapshots, strict seven-integer-zero idle checks, independent final checks and cleanup/lease closure remain unchanged. The whole binding plan is checked again before closing. Stage copies only the new launcher closure, 120 seconds per host, then verifies exact bounded file hashes; whole-root bound remains 1000 seconds. It makes no service changes or model requests. Initial source proof and completed staging are not loaded-module or numerical proof.

Once root has frozen those bindings and the current model arm has fully released its lease, the existing dedicated-process route is:

```sh
setsid --fork --wait /nix/store/d64q19q1xjdwfhqx6czvrjgrhq0n3lcc-python3-3.14.7/bin/python3 -B FROZEN_STAGE/stage.py --run
```

The stage opens its own EX description and retains it through every owned child and cleanup; an unrelated holder must not already own the lease. Default `stage.py` opens no lease/child, and current `--run` refuses before either because launcher bindings are null. After successful staging, root can bind its actual result and launcher provenance into the separate fresh NSR2 bridge bundle. No frozen historical input or old failed run is changed.

The source-pinned PM4 bootstrap runs the interpreter's Nix `sitecustomize` first, then adds the original wheel site and loads HSA, `amd_comgr`, HIP before Torch. It appends `-pm4` to the new runtime's cache numerics ID. Nix `sitecustomize` consumes and removes `NIX_PYTHONPATH`; launch it empty on both matched arms and record its expected absence rather than inventing a nonempty scheduler value. The old wheel site contains no SGLang package. Nevertheless, actual running scheduler module origin, flags and mapped HIP/HSA/MSAR/MSCCL++ identities must be independently read back on all four ranks; source pinning alone does not establish those live facts.

Ordinary NSR2 and diagnostic/common-OFF comparisons must hold PM4/bootstrap/libraries, loader and dtypes, DSA/linear-attention/MoE/FP8 backends, RMSNorm/projection/GEMV/router/MSAR flags, BF16 shadow threshold 16, AITER/multistream/tie behavior, source-pinned WAR/sanitize/original-logprob defaults, TP rank mapping, graph buckets, chunk/cadence, resolved token/Mamba pools, overlap, prefix sharing/reset/warm history, proxy placement, extra arguments and environment allowlist constant. Plan fields enumerate the exact launcher/node defaults. An explicit 196608/.83/chunk1024/cadence1 quality control is a newly qualified matched configuration, not production's 131072/.75 defaults. Keep ordinary T1/top-p .95 and original greedy controls; reference flag 1 throughout no-key NORMAL and forced A/B. No speculative worker is introduced. Diagnostics must be off/absent equally outside their stated reference scope.

Four local CPU groups validate actual source pins and the completed runtime receipt, run the real source qualifier with virtual script bytes and corruptions, preserve the actual stage body, and exercise pre-lease null and typed verification refusals. No synthetic model/numerical result is asserted. Launcher build/stage, live mapped identity, flag-0 equivalence, ordinary C4 clock coverage, model/sampling quality and performance remain pending.
