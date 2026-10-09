# GLM checkpoint depth and radix-key geometry

Patch 0039 separates checkpoint correctness from the adaptive forward-budget
option. For `ModelConfig.hf_text_config.model_type == "glm5_next_text"`, the
checkpoint mask detects an absolute radix boundary crossed by the forward,
and the saved depth is that absolute boundary. Other model types retain their
previous behavior. Existing valid branching-depth selection remains in place.
No KDA arithmetic, state-copy kernel, speculative verify/decode method, or
forward budget changes.

With a continuation prefix 576 and extend 1024, static scheduling previously
produced marker 1600 and state depth 1600. The corrected GLM path produces
marker 1025 and depth 1024, selecting the interior FP32 snapshot. A shorter
extend 448 crossing the same boundary produces marker/depth 1024 and selects
the final state. The adaptive option continues to control only its budget and
allocation policy.

The frozen static-control journal identifies `UnifiedRadixCache`, with FULL
and MAMBA components and `UnifiedTreeCore`. Its Mamba component returns the
tracked depth and clones or donates the state-slot handle; unified insertion
then floors the key to a radix page independently. The alignment assertions
in `MambaRadixCache` do not execute on this implementation. Thus successful
completion does not establish correct checkpoint/key alignment.

The portable CPU reproducer executes the installed scheduler, ModelConfig
constructor assignment, Mamba component, unified finished/unfinished cache
methods, RadixKey, empty tree-insert, and new-leaf Mamba commit bodies. It
records a finite synthetic state-slot handle and intercepts insertion before
real persistent cache operations. Its baseline and candidate receipts are
[baseline](../lib/bench/results/glm53-checkpoint-grid-cpu-baseline.json) and
[candidate](../lib/bench/results/glm53-checkpoint-grid-cpu-candidate.json).

```sh
python_runtime/bin/sglang-python lib/bench/glm53-checkpoint-grid-cpu.py \
  --runtime-root python_runtime --apply-candidate --out candidate.json
```

`--apply-candidate` copies the supplied installed source into a temporary
directory and applies 0039 there. It never edits the installed runtime. Omit
that option to reproduce the supplied source; use `--expect-corrected` to
qualify an already patched package. Assertions must be enabled. No network,
API, service, or GPU operations occur; the fixture checks GPU initialization
stays false. The 20 cache-path cases and additional boundary controls preserve
other model types, test a valid branching override, and reject unsupported
relative snapshot offsets and off-grid GLM branches.

The patch depends on the source changes in 0020 and remains separate from the
Nix patch list for parent review. Integrate it after 0020, then add the CPU check
to package qualification with `--runtime-root "$out" --expect-corrected`.
GPU snapshot numerics and live per-request metadata remain separate checks.

## EAGLE/NEXTN constructor qualification

The actual builder sets `CacheInitParams.is_eagle` from
`spec_algorithm.is_eagle()`. The actual NEXTN alias resolves to EAGLE, so that
builder field is true. However, `UnifiedTreeCore.__init__` then assigns
`self.is_eagle = params.is_eagle and ComponentType.MAMBA not in components`.
This live FULL+MAMBA cache therefore uses ordinary token keys in both plain
and NEXTN arms. The CPU fixture executes the actual alias, builder expression,
ComponentType enum and constructor assignment to qualify that fact. No
bigram behavior change is needed for this model path.

The fixture also includes manually enabled bigram+MAMBA negative controls.
That combination overrides the actual constructor and does not represent
the live GLM path. Bigram keys represent N cached positions with N+1 raw token
IDs; these controls document why a synthetic bigram flag must not be treated
as observed model metadata.

| State depth | Raw token IDs at key construction | Bigram page-aligned key length | Consequence |
| --- | --- | --- | --- |
| 1024 | 1024 | 0 | Empty tree insertion declines the new state |
| 2048 | 2048 | 1024 | New-leaf Mamba commit accepts the unchanged depth 2048 slot at key 1024 |
| 1024 | 1025 | 1024 | Positive RadixKey lookahead control |
| 2048 | 2049 | 2048 | Positive RadixKey lookahead control |

These are actual-method CPU metadata receipts, with synthetic state slots
and an explicitly unsupported constructor override. They do not establish
live state values or numerical corruption. Saved batch
logs report aggregate token counts and do not reveal each request's prefix,
branch, or raw tracked depth. The static run's successful branch cache hit
therefore cannot identify which synthetic receipt its request followed.

For this hybrid path, a future Mamba donation guard can check the raw tracked
depth against the aligned ordinary-token key length before donating a slot.
The generic case needs to respect its actual constructor's key mapping.
No new cache guard or bigram change is part of 0039.

## Optional live metadata proposal

Keep a separate diagnostic default OFF. Under an explicit
`SGLANG_GLM53_CACHE_DEPTH_DIAGNOSTIC=1`, emit one numeric record at each unified
finished/unfinished insertion decision, including the zero-depth unfinished
decision: a digest of the request ID, prefix length, extend start/end,
branching depth, raw tracked depth, effective cache depth, raw key-token
count, aligned key length, page size, bigram flag, and finished flag. Rank is
already supplied by the scheduler journal prefix.

Read only Python integers and tensor shapes already present on the host.
Do not read tensor values or call `.item()`/`.tolist()`, copy prompts, token
IDs, state tensors, environment or launch arguments. These records establish
request geometry; their instrumented run supplies no timing claim. This
diagnostic is proposed separately and is not part of 0039.
