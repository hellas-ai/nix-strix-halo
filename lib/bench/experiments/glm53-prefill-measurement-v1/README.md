# One cold OMP prefill using existing NSR2 metrics

Source/CPU preparation only. No runtime patch, build, stage, request, lease or GPU
work was performed. `measure.py` defaults to a local source plan; its live modes
refuse while the five root binding constants are null. `source-plan.json` pins
36 actual source/evidence files. `cpu.json` records five focused CPU groups using
the pinned scheduler, timer, request-time and streaming-usage bodies. The small
fake metric examples are test inputs, never native measurement receipts.

The target is the restored NSR2/y217 production envelope: plain TP4/PP1/DP1,
131072 context/pool, memory fraction .75, page64, chunk1024, cadence0, overlap
enabled, eager prefill and full decode graphs [1,2,4]. The initial OMP request
uses the actual frozen benchmark's first-message expression and its tools,
ordinary T1/top-p .95/low reasoning, and the pinned `code115k.txt`. It is one
request and initial prompt, not the entire multi-turn OMP session. The rendered
IDs returned by the real streaming endpoint determine the token numerator.

## Existing measurements and scope

| Quantity | Actual source | Retained measurement and limit |
|---|---|---|
| Client TTFT | frozen `glm53-session-check.py:89` and `glm53-api-check.py` stream parser | first productive content/reasoning/tool SSE event; includes queue, rendering, transport and prefill |
| Whole host prefill window | NSR2 `req_time_stats.py:765,811`; scheduler `3994`; result processor `345` | delta `sglang:per_stage_req_latency_seconds_sum{stage="prefill_forward"}`, with count delta exactly1 per rank; first admission before `prepare_for_extend` to final prefill CPU result |
| Model-forward event sum | `eager_runner.py:341`; `metrics_reporter.py:271`; `device_timer.py:50` | delta `sglang:forward_execution_seconds_total{category="extend"}` per rank; model forward including logits, enqueue gaps and dependent collective waits on the measured stream |
| Actual uncached input | `schedule_batch.py:2638,2730`; `metrics_reporter.py:742`; collector `900,1299` | returned original-ID count minus cached count; independently match all-four `prefill_effective_tokens_total{mode="input"}` deltas; all cache-tier deltas must be0 |
| Actual eager prefill batches | `metrics_reporter.py:727`; collector `1266` | delta `cuda_graph_passes_total{mode="prefill_none"}` must equal ceil(N/1024), with no prefill graph passes |

The host window includes preparation, all chunk gaps, forward/sampling and the
existing result copy. It excludes queueing before first admission, tokenizer and
HTTP/SSE delivery. Do not add the separate `chunked_prefill` histogram to it.
The eager model timer excludes `load_batch`, attention planning, deferred Mamba
CoW and other work outside its context. Piecewise graphs have a broader timer
boundary in `model_runner.py:1855`, so this plan refuses that scope.

Report N/TTFT, N/whole host window and N/summed model-event span separately.
N/max(per-rank sums) is a slowest accumulated-rank diagnostic. Per-chunk maxima
are not exported, so that value does not prove the model critical path. Never
sum TP ranks to obtain model token/s. These spans are not pure GPU busy time,
physical memory traffic, roofline percentages or numerical quality evidence.

## Why the previous counters are zero

`scheduler.py:4637` is a launch-to-launch estimator. It drops the first forward,
an `after_idle_gap`, a mode change, nonconsecutive iterations, and intervals of
2s or more. It attributes the current chunk's token count to the preceding
launch interval. A cadence4 lone chunked prefill can enter no-batch idle passes
(`_should_defer_prefill:1343`, `get_next_batch_to_run:3652`, overlap loop:1997),
causing later chunks to be dropped. This is a source mechanism explaining why
zero does not mean zero work; it does not reconstruct the exact historical loop
for every saved request. The saved static/adaptive cold-rate note retains those
zeros and reports only prompt/TTFT rates.

`recent_cache_hit_rate` starts at0 and updates inside
`current_scheduler_metrics_enabled`; its disabled-metrics zero is not a cold
proof. The retraction counter's labeled child is created only on a positive
retraction (`scheduler.py:4135`). The helper retains whether that scalar was
present. Absence in both complete native exports, under a fresh stable exporter
generation, is source-derived never-incremented evidence, not a numeric sample.

## Rank exporters, completion and cache isolation

Enable `--enable-metrics --enable-metrics-for-all-schedulers` and preserve
`SGLANG_ENABLE_METRICS_DEVICE_TIMER=1` through `GLM_KEEP_ENV`. The existing node
launcher already enables cache reporting; retain `--enable-cache-report` and
require its actual server readback to be true. Use identical instrumentation in
every measured arm. Timer-off versus timer-on TTFT is a separate perturbation
control; do not correct the reported times by subtraction.

The rank0 API does not aggregate the four hosts. `engine.py:1178` launches a
dummy local health server on each nonzero node; `common.py:3364` attaches its
metrics route. Each route reads that host's local Prometheus multiprocess files
(`common.py:2630`). Source labels alone are not four-rank observation. Queries
must execute on each expected host and return exactly that native TP rank:

| Host | TP rank | Same-host configured LAN address |
|---|---:|---|
| strix-3 | 0 | 192.168.23.25 |
| strix-4 | 1 | 192.168.23.26 |
| strix-2 | 2 | 192.168.23.192 |
| strix-1 | 3 | 192.168.23.136 |

The Nix firewall opens31041 only for strix3. Reuse owned SSH for same-host HTTP,
without firewall changes or new listeners. Export failure, missing rank, wrong
model/engine/TP/PP/EP labels or ambiguous series refuses the four-rank result.
Root must independently bracket the actual scheduler and unit PID/birth/boot,
configuration and source; the labels and the helper's hostname check alone do
not attest those identities.

Use a fresh candidate process generation and ensure there is no inherited
shared `PROMETHEUS_MULTIPROC_DIR`. The default startup creates a private local
temporary directory before importing Prometheus (`engine.py:1713`,
`common.py:2611`). If an override exists, the source makes a subdirectory but
keeps the inherited environment path, so fresh counters cannot be assumed.
Do not reset live counters or clear Prometheus files. Subtract a saved native
before snapshot from saved native after snapshots within unchanged producers.

Wait for the existing strict seven-counter idle gate before and after the one
request, with no chat checks or other inference inside the counter brackets.
Then obtain two ordered, identical postrequest exports per node. The existing
result path records `copy_done` after model and sampling work on the forward
stream (`managers/utils.py:133`); `batch_result_processor.py:267` already waits
for that result before `scheduler.process_batch_result` calls
`update_device_timer:4635`. `DeviceTimer._report` queries completed end events
and drains FIFO without synchronizing. The CPU test proves that behavior with
fake events. The helper does not directly observe the runtime timer queue and
does not claim it does. The source completion path, expected batch/token/count
deltas, stable native exports and independent producer closure jointly define
the eligible interval; failure or an uncertain alternate path remains missing
measurement evidence. No new `synchronize()` or GPU marker is added.

Each request has a fresh source-bound RID and unique cache salt. No global
flush is needed or performed. With actual cache reporting enabled and n=1,
the real `UsageProcessor.calculate_streaming_usage` returns cache details only
for positive cached counts; null/omission can represent0 under that condition.
Without the observed flag, null proves nothing. `prepare_for_extend` subtracts
already-computed chunks when computing cached counts, so prior chunks of the
same cold request are not reported as cache hits. The helper corroborates this
with all-four input and cache-tier counter deltas. A hit or retraction refuses.
The real SSE sglext original IDs must exist and match final prompt usage.

For N=115002 and an output reserve of1024, page64 requires116032 tokens,
leaving15040 in the current131072 pool. The helper checks the actual rendered
count plus output reserve. This is C1; the long C4 diagnostic's137747 prompt
tokens would exceed the pool. No new model allocation or kernel workspace is
introduced; event/Prometheus overhead remains part of the instrumentation.

## Root-owned reuse and commands

Use a fresh derivative of the completed OMP parent and supervisor pinned in
`source-plan.json`, retaining their actual inherited EX, owned child cleanup,
finally removal, exact untrimmed42/stop, strict idle and original boots/dropins
checks. Replace only candidate environment/current runtime binding and the
measurement block. The historical OMP arm used ixij/jf8, cadence4 and a larger
pool: do not run it unmodified or import its old kernel opt-ins into NSR2.
Use current NSR2/y217 with its original source-bound production options, add
only the metric flags/environment, and omit the DECODE journal-harvest block.
The existing `glm_arm.sh` constructs `GLM_KEEP_ENV` from the explicit candidate
environment; metrics timer must be among those explicit names. Restoration
removes99 and starts the original declarative y217 unit, with no50 repair.

Root binds a fresh copy of `measure.py` to actual runtime/serve scope evidence,
its SHA and a fresh `codex-prefill-*` label before running. `STAGE` is the
root-reviewed completed existing-runtime/config attestation, not a new build or
staging action. Those bindings remain null in this proposal. The helper opens
no lease, child, model library or service control; the parent owns all those
operations and independently validates actual runtime scope.

Default local preparation and focused CPU checks:

```sh
python3 -B lib/bench/experiments/glm53-prefill-measurement-v1/measure.py
python3 -B lib/bench/experiments/glm53-prefill-measurement-v1/test.py
```

Measurement-block argv for the existing parent's `run_owned`, after root's
fresh source bindings and candidate readiness (the placeholder must be replaced
by the fresh copied source):

```sh
/nix/store/d64q19q1xjdwfhqx6czvrjgrhq0n3lcc-python3-3.14.7/bin/python3 -B ROOT_BOUND_MEASURE.py --request --campaign-lock-held --out FRESH_RUN/cold.json
```

For each of the four hosts, run through the existing owned SSH path on that
host, before the request and twice after completion/strict idle. The parser
retains only allowlisted scalars plus a digest of the complete metric response:

```sh
/nix/store/d64q19q1xjdwfhqx6czvrjgrhq0n3lcc-python3-3.14.7/bin/python3 -B ROOT_BOUND_MEASURE.py --query-host strix-3 --campaign-lock-held
```

Collect the four parsed packets into before/after/after-repeat maps keyed by
the exact host names, then run locally:

```sh
python3 -B ROOT_BOUND_MEASURE.py --assess --before FRESH_RUN/metrics-before.json --after FRESH_RUN/metrics-after.json --after-repeat FRESH_RUN/metrics-after-repeat.json --request-report FRESH_RUN/cold.json
```

Use a fresh outer deadline of4200s for the root derivative. Primary candidate
startup/request/removal/restoration bounds720/900/360/600 sum2580s. Five
four-host production/candidate snapshot sets at12s add240; twelve exporter
queries at10s add120; existing idle gates reserve50. At most37 owned commands
at19s cleanup grace add703, plus outer19: total3712, leaving488 for local setup
and checks. This is a declared conservative envelope for the minimal derivative
without historical graph-journal commands; the outer timeout remains the final
bound, not a universal filesystem latency guarantee. Root must account for any
extra commands before execution. Only the root-owned derivative executes; this
deliverable adds no controller or separate audit workflow.
