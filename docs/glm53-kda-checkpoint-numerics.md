# GLM adaptive checkpoint numerical qualification

The isolated `codex-checkpoint-numerics-v3` run produced bit-identical FP32
KDA checkpoint state, BF16 convolution history, and identical continuation
outputs in all six tested layouts. An independent local audit verified the
frozen helper/plan and installed source hashes, all comparison fields, shifted
controls, and parent ownership receipts. The portable archive is
[the result receipt](../lib/bench/results/glm53-kda-checkpoint-numerics-v3.json).

| Prefix + full extension | Independent extension | Absolute checkpoint | Snapshot index | Relative convolution history |
| --- | --- | --- | --- | --- |
| 4096 + 3484 | 3072 | 7168 | 48 | 3069–3071 |
| 576 + 1024 | 448 | 1024 | 7 | 445–447 |

Each geometry ran with a contiguous state pool, a layer-strided pool in row 0,
and a layer-strided pool in packed row 1. The fixture invoked the actual
installed convolution, `TritonKDAKernel.extend`, scheduler/index bodies, and
checkpoint copy on identical fixed-seed inputs and cloned initial state.
Full/reference pairs used matching fused or unfused intra paths. All state,
history, common convolution prefix, destination copy, and identical suffix
comparisons had zero differing bits and zero error, with `atol=rtol=0`.
Packed 448+576 first-seed state/history also matched an independent 576 run.

All eight shifted controls produced finite differences: changing the state
snapshot by one chunk of 64 tokens changed all 262144 state elements, and moving
the convolution window by one token changed 18409–18418 history elements.
These controls demonstrate that the fixture detects a wrong valid checkpoint
or window; they do not claim that kernels reject these indices. Unused slots,
neighboring layer envelopes, and the untracked packed row retained canaries.
The three partial-prefix cases also matched the static 1K path with an explicit
branch at 1024 against the adaptive 4K allocation ceiling.

Peak allocation in this fixture's Torch allocator was 755168256 bytes, below
the declared 1GiB limit; peak reserved bytes were 832569344. The parent verified
unchanged four service PID/birth/boot records, exact production response 42,
and zero owned descendants after cleanup. Host-stage elapsed diagnostics
include compilation and validation, and supply no kernel/model speed result.

The fixture passed `lower_bound=None` and used synthetic convolution and gate
parameters. GLM's trained configuration uses `lower_bound=-5.0`, which selects
the safe-gate chunk path and generic recurrent decode. This run does not
qualify those paths or compare extend with decode.

The signed runtime was `nvfjxp4r2vkkx0pgnwalqwjyyfy2czdy`, before 0039. This
qualifies the adaptive interior KDA/conv snapshot on the tested inputs and
layouts. It does not establish full-model warm/cold distribution equivalence,
equivalence between fused and unfused arithmetic, NEXTN/DFlash2 cache
correctness, or the later 0039 source's live per-request donation geometry.
The helper's legacy `MambaRadixCache` CPU gates do not govern the actual
`UnifiedRadixCache`; the separate 0039 actual-source fixture covers that flow.

The old static source can pair a state after 1600 tokens with an ordinary key
floored to 1024 when a 576 prefix continuation extends 1024 tokens and has no explicit
branch override. Aggregate logs do not expose that request's branching depth,
so this is a source-proven possible path, not an observed fact about the old
static run. The 0039 absolute-grid correction and new diagnostic model controls
are required to resolve its actual contribution. Adaptive warm/cold logprob
deltas remain unqualified; the cold append greedy token also differs across
budget arms, which a checkpoint donation mismatch alone cannot explain.
