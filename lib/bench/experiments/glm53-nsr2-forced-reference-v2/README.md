# Exact NSR2 diagnostic overlay and bridge proposal

This experiment starts from the immutable production package `/nix/store/nsr2b0ff9ddc2zsgkgj0pyrf8i4jmz68-sglang-rocm-gfx1151-0.5.20`. It does not use the current h6 derivation. The recipe applies the historical default-off 0061 forced-DECODE patch with zero fuzz and zero offset: three existing hook files change and the identical reference helper is added. All other model, kernel, Python, data and native library bytes remain unchanged.

`profile.json` binds the complete 12,088-file baseline, its original derivation and interpreter. All twelve wrapper/entrypoint files replace only their old package self-path with the new output path, including their module lookup and `SGLANG_CACHE_NUMERICS_ID`. Six stale bytecode files for the three changed hooks are removed. Other bytecode remains byte-identical, including its historical source filenames. Two build receipts are the only additional non-source files allowed. No native library is recompiled, stripped or rewritten.

After integration, root can build CPU-side with:

```sh
nix build --impure --no-link --option builders '' --expr '
  let f = builtins.getFlake "/mnt/Home/src/nix-strix-halo-glm53-roofline";
  in f.legacyPackages.x86_64-linux.gfx1151.callPackage
    /mnt/Home/src/nix-strix-halo-glm53-roofline/lib/bench/experiments/glm53-nsr2-forced-reference-v2/default.nix {}
'
```

`--impure` is deliberate: `builtins.storePath` records the exact existing baseline as an input dependency. A plain store-path string would omit that dependency. The recipe builds no launcher. Root must separately bind the actual launcher, PM4 bootstrap and module provenance; an existing h6 or historical zm7 launcher is not assumed equivalent.

The build runs `test-installed.py` through the actual new wrapper. It checks the complete source/binary closure, import origin, original interpreter and new cache identity; reverses the installed patch back to exact NSR2; and executes the reviewed actual sampler/batch/runner CPU methods with GPU initialization, selection and synchronization forbidden. Real `array('i')` request origins and three-row sequence positions are included. This installed gate is pending the root-owned build. The retained local receipts cover five package policy groups and four bridge source/fake-handle groups; they do not report a built package or model result.

`bridge-rebinding.py` creates narrowly changed views of the pinned historical bridge and independent all-four-node health parent. The ordinary collector and forced-ID derivation remain their actual reviewed bodies. The complete owned/lease/restoration `finally` bodies and original API, parser and numerical policy helpers are retained. The only control changes are explicit runtime/provenance rebinding, current reference-flag source attestation, and removal of ordinary 0038 clock queries because exact NSR2 has no such hook. Ordinary graph C4 coverage is therefore **UNASSESSED**, without a replacement inference from client concurrency. All-rank forced-DECODE position and C4 coverage remain mandatory.

The source proposal refuses `--run` before a lease or child while any of its seven build/stage/runtime/launcher/package/bundle bindings is null. A future root-created bundle must preserve every historical support/helper, fixture and ordinary input file checked by `verify_bundle`. Place these adapter files together under its `src/lib/bench`; also install the exact `bridge-driver.py` bytes at the existing `src/lib/bench/glm53-normal-forced-bridge-arm.py` command path. Bind `bridge-plan-unbound.json` only in that new namespace, then invoke `bridge-outer.py --run` through the existing dedicated root process and optional inherited exclusive lock descriptor. The historical `prepare` entrypoint is refused, so it cannot silently reuse the old package's calibration or freeze.

The prospective sequence remains ordinary NORMAL generation without custom keys, seal every output ID, forced A/B replay on the same scheduler, exact configuration/coverage checks, assessment, and unconditional independent restoration. It retains 320 score outputs, 24 full outputs, 310/18 positive chosen-ID comparisons, twelve full-vector points at positions 1/3, and 688 forced/656 DECODE records per rank. Limits remain .002 maximum absolute logprob difference and .0005 absolute mean NLL difference; original .02/.005 caps are unchanged. Ordinary sampling stays temperature 1, top-p .95, all top-k and unseeded; original greedy controls are retained. The reference flag is 1 throughout ordinary no-key and forced phases.

The existing explicit 196,608-token/.83 pool, chunk 1024 and cadence 1 controls require fresh live qualification and are not current production defaults. A successful self-control would establish only this same-package numerical scope. Ordinary NSR2 versus the common pair-OFF package still needs a separately sealed, matched forced-DECODE compatibility stage before a model candidate. Flag-0 equivalence, ordinary per-position C4, real C3-to-M4 padding, sampling law, NEXTN, model quality, performance and physical roofline claims remain unassessed. Historical failed controls, anchors and frozen bundles are unchanged.
