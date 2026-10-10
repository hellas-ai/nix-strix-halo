# Static OMPv2 saved graph spans

The measurement produced seven successful request rows and 57 completed DECODE
samples on each rank. Replaying the frozen numeric validators and summarizer
reproduces the saved summary exactly; independent median calculations agree.
Every emitted cadence-32 sample from replay step 32 through 1824 is present,
with zero busy-ring drops. Collection occurred two replay steps later.

Per-rank median launch-stream GPU elapsed spans, in milliseconds:

| Rank / host | C1 (39 samples) | C2 (2) | C3 (2) | C4 (14) |
| --- | ---: | ---: | ---: | ---: |
| 0 / strix-3 | 42.002 | 52.595 | 64.420 | 75.883 |
| 1 / strix-4 | 41.991 | 52.591 | 64.422 | 75.882 |
| 2 / strix-2 | 41.998 | 52.588 | 64.403 | 75.884 |
| 3 / strix-1 | 41.981 | 52.554 | 64.367 | 75.842 |

All records use the sparse variant, with raw live batch size/token count equal
to captured size/token count and one token per request. Each sample has one
context above 64K; additional rows have contexts at most 16K. The max contexts
range from 115,073 to 122,560. C4 is therefore one long plus three short histories,
rather than the four equal 14K histories assumed by the older byte example.
C2/C3 have only two samples each and support descriptive reporting only.

All four node-local submit brackets validate unchanged scheduler PID/birth/boot,
cgroup hash and expected runtime environment/flags. Rank-0 boot `6644418a…`
already appears in the saved production-before snapshot. No mid-window boot
change is observed. Numeric journal counters show no invalid, unknown or
other-target records; no records fall outside their node-local submit windows.

Median CPU graph-submit times range from 0.026 to 0.083 ms; median CPU runner
submission times range from 0.432 to 1.368 ms. These host intervals overlap the
GPU intervals and must not be added. The GPU span includes dependency and TP
waits, so it does not isolate computation or collective costs. Host clocks are
not synchronized and rank durations must not be summed.

The graph samples omit eager EXTEND, cold prefill, nonsampled steps and pending
samples that were not drained at idle. The cold 115K request's TTFT was 227.424 s;
the final standalone main row's decode rate was 21.7604 tokens/s. These request
metrics and replay samples have different scopes and no RID-based phase binding.
No retained-PM4, physical DRAM, kernel-busy union, numerical or model-quality
claim follows. This analysis covers the saved measurement windows; production
restoration is qualified separately by the parent.

Exact numeric input/source pins, per-node time brackets, full distributions and
request metric projections are in
[`glm53-omp-static-graph-saved-analysis-v1.json`](../lib/bench/results/glm53-omp-static-graph-saved-analysis-v1.json).
