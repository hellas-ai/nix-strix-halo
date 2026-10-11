# Historical NSR2 forced-DECODE source qualification

Use the [current NSR2 production and bridge guide](../glm53-nsr2-forced-reference-v2/README.md) for builds, staging, model results, current commands and acceptance gates. This directory retains the original source preparation, exact 0061 assets and CPU receipts used by that builder.

This is source and CPU qualification, not a package build or model-quality
result. The unchanged corrected0061 patch applies with zero fuzz and zero
offsets to installed production `nsr2`. Only three files change and the exact
existing reference helper is added. Reversing it reproduces every original
whole-file hash. No kernel, KDA, MoE, cache, transport, graph or arithmetic
optimization is added. The four resulting files match the historical0061
module hashes; no historical fixture or package is modified.

`prepare.py` defaults to reading pinned source and printing an unbound plan,
without Torch, child, build, lease or network work. The existing reviewed patch
and actual-method test are retained as byte-identical assets. A root-built
diagnostic package must later prove complete source correspondence: these
three changed files plus one added helper, all other source/kernel/library
identities unchanged. Runtime, launcher, build, stage and owned-parent bindings
remain null; this deliverable cannot launch a model arm.

The explicit CPU check executes actual nsr2 metadata, sampler and runner bodies,
all320/24 original frozen requests with actual SamplingParams normalization,
and an added real-row C3/array-origin position control. GPU initialization,
selection and synchronization are trapped. It tests partial chunks/lookahead,
inactive API, forced logprob gathering after ordinary RNG work and before TP
sync, unsupported modes, source drift and wrong padded-logits shape. It does
not run a GPU graph or qualify model padding. The first five-pin CPU receipt is
retained; the final receipt also pins unchanged graph/ForwardBatch/environment
context and exact expected patched hashes.

```sh
python3 -B prepare.py
PYTHONDONTWRITEBYTECODE=1 /nix/store/nsr2b0ff9ddc2zsgkgj0pyrf8i4jmz68-sglang-rocm-gfx1151-0.5.20/bin/sglang-python test.py --out /absolute/fresh-cpu-receipt.json
```

The package's `sglang-python` script accepts the script path first; passing
`-B` there is interpreted as a filename. Use the environment bytecode switch
as shown. A failed local flag-form invocation performed no qualification.
