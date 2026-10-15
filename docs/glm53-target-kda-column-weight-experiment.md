`0065-glm53-target-kda-column-weight.patch` adds the experimental flag
`SGLANG_GLM53_KDA_COLUMN_WEIGHT=1`. It is off by default. On 2026-10-15 it was
added to the current GLM package for the next model trial. The package builds
and runs the functional CPU checks against its installed source. Historical
component results below remain separate from current model qualification.

The ownership marker is assigned inside `Glm5NextDecoderLayer.__init__` only
for `glm5_next_text`, a KDA layer, `is_nextn=False`, and an existing fused
QKV/B/F/G input projection. It marks that exact `fused_qkvbfg_a_proj` module.
Shape matching alone cannot opt a module in. Full attention, `o_proj`,
F/B and G/B batched projections, routers, shared experts and the head are
excluded. The installed GLM NextN class inherits the separate Deepseek
NextN model, whose decoder is constructed with `is_nextn=True`; both that
actual constructor path and the explicit marker exclusion are CPU checked.
EAGLE/NextN draft weights are not repacked by this flag.
Each successful repack logs its actual shape, stride and byte count before
graph capture, allowing the trial to verify all 34 target projections per rank.

`UnquantizedLinearMethod.process_weights_after_loading` repacks a marked
module only on HIP, with AITER off, cuTeDSL not selected, BF16 weight shape
`[6416,4096]`, device placement on HIP/CUDA and original stride `[4096,1]`.
The operation is `weight.data = weight.data.t().contiguous().t()`, producing
stride `[1,6416]`. Forward arithmetic and dispatch remain the existing
`F.linear` path. Ineligible weights retain their existing layout.

The existing Parameter object, requires_grad, input/output dimensions and
checkpoint-loader attributes survive. No old weight or duplicate Parameter
is retained. Each transpose needs one temporary 52,559,872-byte backing
allocation while its original storage is still alive; steady weight payload
is unchanged. Allocator reserved memory can retain released blocks and is
not claimed unchanged. The actual merged six-shard loader still copies into
the strided destination. An already-column-contiguous weight is not repacked
again, preserving its pointer across a subsequent postprocess/reload. CPU
checks cover all 65,536 BF16 encodings, loader shard placement and attributes,
idempotence and exclusion/default-off paths. They use real CPU Torch storage
operations with only the is_cuda placement predicate substituted and GPU
initialization/selection trapped. They do not qualify HIP execution or
startup-overlap graph semantics.

The pinned checkpoint config SHA is
`bb8f01c42cb92a52ca72e65afb4d5bd8d11aef083cd210e8de25dfb904f23e9f`.
Its actual `is_kda_layer` method selects 34 of 45 target layers. At TP4/PP1
with the currently fused unquantized projection, local rows are
`(3*64*128 + 64)/4 + 2*128 = 6416`: 34 eligible target weights per rank,
1,787,035,648 bytes in total. This is a source/configuration expectation,
not an observation of a loaded flagged model; PP partitions, disabled
fusion, another dtype/shape or AITER can reduce the eligible count.

The completed small-M component gave 16–17% faster complete Torch-mm calls
at M1 and about 12% at M4/M16, while cross-layout BF16 outputs differed.
Changing weight stride applies at every row count and may change BLAS
kernel selection/reduction order during prefill. Root completed the separate
larger-M component on 2026-10-10; see
[the native results](../lib/bench/results/glm53-bf16-layout-prefill-native-2026-10-10.json).
Column layout was faster at M32/512/1024, but slower at M128 by 2–4% across
all four groups, with no faster pair. All tested complete calls captured one
library kernel in each layout. This is a mixed component result, requiring
workload-level measurement; it does not qualify blanket dispatch or model
quality. Rows above 1024 remain uncovered; adaptive prefill and its
cache/chunk geometry are a separate qualification scope.

After the component evidence, a model trial must toggle only this flag
against the same source/runtime/configuration and use the existing static
normal/forced numerical controls: same sealed IDs, resets/warms, chosen-ID
and complete-vector comparisons, original 0.002/0.0005 thresholds, and
observed prefix/chunk/slot lifecycle fields where the control provides
them. Include representative cached and uncached prefill lengths plus
C1/C4 decode. Attest actual target weight count/strides and draft exclusions
before graph capture. Production restoration, boot/source/configuration
and owned-cleanup checks remain required. No existing component result or
adaptive control is a model-quality PASS for this layout.

Historical CPU entrypoint at commit `27c5578f` (the wrapper takes a script path,
not Python `-B`). The failed layout patch and its test were subsequently removed
from the production-defaults integration branch:

```sh
ROCP_TOOL_LIBRARIES='' \
  /nix/store/ixij0z28hx9j656rk2vw6l71aj4hi94d-sglang-rocm-gfx1151-0.5.20/bin/sglang-python \
  lib/bench/test-glm53-kda-column-weight.py -v
```

For a newly built package, set `GLM53_KDA_INSTALLED_SOURCE` to its installed
`lib/python3.13/site-packages/sglang` directory. This runs the five functional
checks on actual packaged methods; two historical checks requiring the old
source/checkpoint snapshot are skipped in that mode. The original invocation
above keeps those historical checks.

The October 15 trial uses the fleet's uncensored checkpoint revision
`150bd5e3a957db747db1224cc4f8891bcfa7a7f0`, static 1M context/pool, PM4, MSAR
and the existing MoE settings. The prospective order is plain/KDA/plain/native
MTP/plain using one diagnostic package. MTP is a separate opt-in profile with
the existing HIP sampling, rank synchronization and width-accounting fixes.
Its CPU sampling, live-row, width-metric and forced-reference checks pass;
they do not establish model equivalence or throughput.

The current protocol and immutable build links are under `artifacts/perf-round2/`.
It reuses the original 320-score/24-vector input corpus, collects fresh current
model traces, and replays all committed IDs through actual plain DECODE. Score
limits remain 0.002 maximum positive-position logprob delta and 0.0005 absolute
mean NLL delta. Full-vector diagnostics and sampled-law qualification are
separate. No feature is promoted by throughput alone.

The October 15 KDA model trial fails the fixed score limits. All four ranks
logged exactly 34 eligible repacks with shape `(6416, 4096)`, stride `(1, 6416)`
and 52,559,872 bytes each. The two plain DECODE replays of KDA's 320-token score
corpus agree exactly at all 310 positive positions. KDA versus either reference
has maximum chosen-token logprob delta 1.421467 and mean NLL delta -0.017108.
The C1 greedy and sampled cases alone reach 1.190903 and 0.569359 respectively.
The layout remains disabled by default.

That repeatability result applies specifically to the candidate score corpus.
The shorter full-vector corpus and the normal-plain bridge have separate C4
repeatability failures: the plain score replay A/B maximum is 0.639251, and the
candidate-prefix full-vector run's chosen-score A/B maximum is 0.426606. They
do not establish a general model or distribution qualification. Neither these
control failures nor the candidate differences are used to widen the limits.

The timing corpus names are `code5k` and `code16k`; with the current GLM chat
tokenizer they contain exactly 4,627 and 14,575 input tokens. Input-ID hashes
match across arms. Intermittent execution stalls occur in both plain and KDA
runs; all measured repeats are retained. Server throughput agrees with the
streamed counts, and one slow/fast plain pair has identical output IDs, so the
observed stalls cannot be dismissed as a client token-counting error.

Compared with the mean of the adjacent plain arms, greedy timing is:

| Input tokens / concurrency | Plain tok/s/request | KDA tok/s/request | Change |
| --- | ---: | ---: | ---: |
| 4,627 / C1 | 20.59 | 21.12 | +2.6% |
| 4,627 / C4 | 9.51 | 8.14 | -14.4% |
| 14,575 / C1 | 17.36 | 17.74 | +2.2% |
| 14,575 / C4 | 8.68 | 7.67 | -11.6% |

Sampled-cell mean changes range from -5.2% to +4.5%. These small samples,
intermittent stalls and changed output paths do not isolate projection cost.
They provide no reason to override the numerical failure. Every rank's journal
matches all 1,376 forced-reference positions for the plain and KDA corpora,
including exact token IDs, sequence lengths, rank and EXTEND/DECODE mode;
positive positions use actual DECODE. No missing or duplicated records were
found. This is execution-path evidence, not a passing numerical comparison.

Raw evidence is under `artifacts/perf-round2/glm-abaca-20261015-v2/`. The first
attempt stopped after a completed warmup stream while scheduler load counters
still showed a running request; it restored the original service. The revised
driver waits for observed drain, with a 30-second deadline, between requests.
Its timing windows, inputs and numerical limits are unchanged. Those failed
attempt receipts remain separate from the matched run.

The [round-two summary](../lib/bench/results/glm53-perf-round2-2026-10-15.json)
preserves every timing cell, quality comparison, all-rank reference coverage
and restoration receipt hashes. The original GLM service was restored after
the five-arm comparison. Neither candidate is promoted.

A separate read-only clock diagnostic on restored production ran four
256-token C1 requests at 20.574, 20.597, 20.595 and 20.593 tok/s. None exceeded
the predeclared 100ms/token slow-gap threshold. It did not reproduce the trial's
stalls and cannot identify their cause. Its runtime and external-cache
integration differ from the candidate arms, so it is not an additional matched
timing control. No power or clock settings changed. Service identities stayed
unchanged; the final chat check returned exactly `42` and the scheduler drained
to idle. The summary includes the diagnostic and receipt hashes; raw records
are under `artifacts/perf-round2/glm-clock-diagnostic-20261015/`.
