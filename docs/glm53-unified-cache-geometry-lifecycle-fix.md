The serial v3 collection is invalid. Its bounded, node-redacted diagnostic records show all four original candidate processes raising `AssertionError` at `glm53_prefill_geometry_trace.complete:310`, with the exact message `COW source lacks a tracked cache donation`. This occurs before unit exit/restart and before the parent begins restoration. Each rank has one reset, 24 submitted forwards and 22 completions, but no cache match, donation or request-finished record. The failed completion belongs to an EXTEND of 716 tokens after a warm prefix; an overlapping DECODE was already submitted. The four one-output HTTP warms also have lookahead DECODE forwards. HTTP output count does not establish the absence of a forward.

The source integration defect is narrower than a model-state claim. In the pinned 0.5.20 package, the default cache factory constructs `UnifiedRadixCache` with FULL and MAMBA components for hybrid SSM models. The 0063 cache lifecycle hooks were placed in the legacy `MambaRadixCache`, which that default factory does not construct. The shared scheduler/worker/result hooks still trace forwards. A unified cache match can therefore select a real COW checkpoint while the observer ledger has never recorded its donation. The actual source-body CPU fixture reproduces that exact missing-donor assertion through request admission, common cache helpers, unified cache methods and the Mamba component.

Cache selection is **source-selected**, not independently observed as a concrete live Python class. The sealed configuration matches `GLM_RADIX_CACHE` and the geometry flag, but its server whitelist does not include the backend, CPP radix, LMCache/FlexKV or session switches. The pinned source defaults are `radix_cache_backend=None`, CPP radix false and the alternative cache switches false. The factory's fixed startup log can provide a separately filtered class observation in a future root-owned diagnostic. Do not infer this observation from the source fixture or silently treat the whole environment as attested.

The proposed 0064 patch adds only observer hooks to `unified_radix_cache.py`:

- Admission matches record the selected checkpoint after the actual Mamba finalizer assigns the COW source. Internal post-insert rematches carry the request but have `cow_mamba=False`; they do not overwrite the admission binding.
- Successful positive-depth MAMBA insertions record their actual key, duplicate flag and retained ping-pong index before cleanup clears metadata. A declined insertion or empty finished key donated no checkpoint and produces no invented donation.
- The finished lifecycle record follows component cleanup, including a finish without a new checkpoint or with insertion disabled.

The trace module, its complete:310 assertion, sampler, forced reference, numerical kernels, RNG and numerical thresholds are unchanged. The default-off helper returns before accessing request or cache metadata. CPU comparison produces identical baseline/proposal allocator and row effects with the flag off. Removing exactly one import, one helper, two hook calls and two gates restores the complete baseline module AST.

Qualification uses actual installed method bodies and CPU Torch tensors. The tree traversal, allocator/locks, state storage, constructor and import edges are explicit surrogates; TP decorators are removed for the body execution. The fixture checks all four rank values independently; this does not perform distributed execution. Its cold request tracks 1024/2048/3072 checkpoints, exercises the actual ping-pong donation/replacement method, completes a short untracked tail, then reuses the3072 checkpoint for a 716-token measured EXTEND. Each rank records three donations and two finishes and can complete a reset. Positive finished donation, duplicate insertion, declined insertion, insertion-disabled finish and the unchanged missing-donor refusal also pass.

The supported scope is the plain GLM serial control with radix caching enabled, no streaming/session sentinel or custom backend, static active-state mapping and two checkpoint slots. Existing session and disabled-cache early returns are not instrumented by this proposal and remain outside the qualification scope. The cohort checker must continue failing closed for missing lifecycle records; no incomplete archive becomes a quality PASS. This fix does not attest state contents, physical remapping, per-layer dispatch or model-level numerical equivalence.

Replay locally without a package build or fleet action:

```sh
PYTHONDONTWRITEBYTECODE=1 \
  /nix/store/5m3ik9zgcdfks27k2zzpjbs7nx7pdrcb-sglang-rocm-gfx1151-0.5.20/bin/sglang-python \
  pkgs/sglang/glm53/tests/test-unified-cache-geometry-lifecycle.py \
  --source /nix/store/5m3ik9zgcdfks27k2zzpjbs7nx7pdrcb-sglang-rocm-gfx1151-0.5.20/lib/python3.13/site-packages/sglang \
  --receipt /tmp/glm53-unified-lifecycle-new-receipt.json
```

The test applies 0064 with zero fuzz to a temporary source copy and refuses an existing receipt path. GPU initialization and selection are trapped. The final author receipt is [glm53-unified-cache-geometry-lifecycle-cpu-v2.json](../lib/bench/results/glm53-unified-cache-geometry-lifecycle-cpu-v2.json). This source proposal has no Nix wiring, package build, deployment or live qualification yet. Any later rebuilt package requires new full source/binary correspondence and fresh immutable bundle binding; the old v3 bundle and failed collection remain unchanged.
