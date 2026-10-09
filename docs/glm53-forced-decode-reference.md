# Plain forced-DECODE reference0061

The failed plain decode-to-prefill numeric control prevents a meaningful NEXTN
probability comparison. Proposal0061 follows prescribed output IDs through
plain prefill and real DECODE, while reporting the target's unconstrained raw
logprobs for those IDs. This provides a prospective reference without replacing
the failed control's thresholds. It does not sample from the target law.

The patch is integrated in the Nix package and built into runtime
`/nix/store/zm7d3v2fi4wn4xswc0b5pxsj8wy896gx-sglang-rocm-gfx1151-0.5.20`
with launcher `/nix/store/fz2x8xncsh9gd9mfsld4j8mfil5p8ff1-glm53-serve`.
The [package build receipt](../lib/bench/results/glm53-forced-decode-package-build-2026-10-09.json)
records installed-source CPU checks and the corrected wheel-layout patch.
The restoring [forced-reference arm](glm53-forced-reference.md) is source reviewed;
it has not run on the cluster.
`SGLANG_GLM53_FORCE_DECODE_REFERENCE` defaults to0. A request selects the
diagnostic through `sampling_params.custom_params.glm53_forced_decode_ids` only
when that process flag is1. Requests without this parameter keep the existing
sampler call signature and behavior, including readiness chat42.

Active references support plain GLM text only. The actual constructor field is
`model_config.hf_text_config.model_type == 'glm5_next_text'`; the outer
`hf_config.model_type` is `glm5_next`. Request metadata construction rejects
speculative algorithms and DLLM. ModelRunner additionally rejects draft workers,
sampling observers, grammar, logit bias, penalties, custom logit processors and
sampling-mask output. The request uses T1/top_p.95/top_kALL, or its normalized
greedy control T1/top_k1, with ignoreEOS and a fixed maximum equal to the
prescribed sequence length. IDs are bounded by the vocabulary and1024outputs.

The immutable reference contains only a tuple of IDs, origin prompt length and
a SHA256 of the explicit request ID. SamplingBatchInfo constructs, filters and
merges these independently of custom logit processors. Filtering and merging
replace the list rather than mutating an earlier forward-only copy.

Output position is `forward_batch.seq_lens_cpu[row] - origin_prompt_length`.
The first final prefill output uses EXTEND position0. Subsequent outputs use
DECODE positions1 onward. Intermediate chunk samples before the full prompt
and overlap lookahead beyond the prescribed maximum consume no prescribed ID.
The hook requires an actual CPU sequence mirror and never derives position
from delayed host `Req.output_ids`. The original decode graph returns logits
trimmed to the live rows; graph attention metadata uses a separate replay view.

Sampler runs in this order:

1. Run ordinary preprocessing, with the active reference guards ensuring it
   has no grammar, bias, penalty or custom processor.
2. Save raw `F.log_softmax(logits)` before in-place temperature/softmax.
3. Run ordinary greedy or stochastic sampling and its existing RNG work.
4. Replace committed IDs with the prescribed IDs for the active rows.
5. Delegate output logprob/top3/requested-vocabulary gathering to the existing
   processor with the saved raw vector and the prescribed IDs.
6. Run the existing TP token synchronization and update ngram state with the
   committed IDs. The patch adds no collective.

This ordering preserves nonzero raw logprob for a forced low-probability token;
a mask would report probability1 instead. It also avoids reading the sampler's
mutated logits tensor after it already contains probabilities.

The frozen fixture directory is campaign `codex/forced-decode-reference-v4`.
Its manifest SHA256 is
`dcff3266df023376e21904e548bc2533e2080c02adc30c60174617a415ee00e4`.
It contains exact original prompt IDs and prescribed original generated IDs:

| Fixture | Outputs | Outputs after prefill | Fixture SHA256 |
|---|---:|---:|---|
| `scores-requests.json`, groups1,1,4,4 |320|310|`abca3d0641914914fe31a64d20100d661fb8cc073691108eb18c8cbe709ecbf0`|
| `full-requests.json`, groups1,1,4 |24|18|`9de0a83b62c998d92f66020c8b774c65cc2fc7cb206e0db5310f580b1ae4dea1`|

Original trace hashes remain score
`4383ba7aa80b5ed4bc96bb9d5867cfdbf905d8c144b82e73b479386663a4c1ab`
and full
`fb1c7edefaf4f1a2202993165257d3986dad64657422905564cfdf537848e3ac`.
Each case has a frozen explicit native `rid` and its expected SHA256, so numeric
journal records can be matched to that request without recording prompt text.
Ordinary unscored warm requests carry no forcing parameter. For full-vector
requests, the later client expands the declared `[0,154880]` range into native
`token_ids_logprob=list(range(154880))`. Full comparisons retain positions1,3,
exactly12points. Older v1/v2/v3 fixture directories remain unchanged.

CPU reproduction checks the new installed source directly. The package build
checks and fixture replay use actual installed methods without GPU access:

```sh
ROCR_VISIBLE_DEVICES='' /nix/store/zm7d3v2fi4wn4xswc0b5pxsj8wy896gx-sglang-rocm-gfx1151-0.5.20/bin/sglang-python /mnt/Home/src/nixos-config/artifacts/glm53-campaign/codex/forced-decode-reference-v4/src/pkgs/sglang/glm53/tests/test-forced-decode-reference.py --source /nix/store/zm7d3v2fi4wn4xswc0b5pxsj8wy896gx-sglang-rocm-gfx1151-0.5.20/lib/python3.13/site-packages/sglang --fixtures /mnt/Home/src/nixos-config/artifacts/glm53-campaign/codex/forced-decode-reference-v4
```

PASS uses actual SamplingBatchInfo constructor/filter/merge/forward-copy,
Sampler.forward and ModelRunner.sample methods. It tests raw-vector capture
before mutation, ordinary sampling before forcing, forced-ID gathering before
TP synchronization, CPU position selection with host outputs still empty,
partial-chunk/lookahead exclusions, and the inactive legacy sampler API. Every
frozen request passes the installed SamplingParams post-init and verification
methods, including greedy normalization and request custom-parameter transport.

Later live qualification requires the parent-reviewed runtime, its restoring
exclusive lease, exact output-ID equality and aligned finite logprob vectors.
Filtered per-rank `GLM53_FORCED_DECODE` records must cover each prescribed
position0 in EXTEND and every later position in DECODE, with positive actual
batch4 DECODE coverage for the C4 phases. The score/full phases contain344
forced outputs,328after prefill, per TP rank; ordinary warming is excluded.
Without that coverage, collection cannot qualify the reference. No finite
forced-prefix or numeric-control check proves the full sampled distribution.
