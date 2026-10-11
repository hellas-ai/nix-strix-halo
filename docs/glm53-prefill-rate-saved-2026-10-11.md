Current NSR2/y217 production measured **293.47 uncached input tokens/s by
TTFT**: 114,990 input tokens, zero cached tokens and 391.825842 seconds to first
productive output. The independent root archive confirms completed measurement,
restored exact42/stop, seven zero load counters, original four boots/drop-ins,
owned cleanup and EX closure. This is one cold initial OMP request, not a
multi-turn session or numerical-quality qualification.

The current configuration is plain TP4/PP1/DP1, context/pool 131072, memory .75,
page 64, chunk 1024, cadence 0, maximum 4 requests, overlap enabled, eager prefill and
full decode graphs [1,2,4]. It uses ordinary T1/top-p .95/low reasoning, the frozen
OMP messages/tools and coding context, a fresh cache salt and output reserve 1024.
The rendered input IDs determine the numerator; 13 output tokens end with a
file-tool call. Existing metrics and the device timer are enabled. Their timing
perturbation has not been measured.

The unchanged helper independently reproduces the saved metric report exactly.
All four native exports show 114990 input tokens, zero device/host/storage hits,
113 eager prefill batches and one whole host prefill window. Candidate scheduler
and unit identities, runtime/timer values and each private Prometheus directory
remain identical before and after; the two postrequest scalar maps are equal.

| TP rank / host | Host prefill window s | Input tokens/host s | Summed EXTEND model-event s | Input tokens/event s |
|---|---:|---:|---:|---:|
| 0 / strix-3 | 390.470518 | 294.490864 | 390.116849 | 294.757840 |
| 1 / strix-4 | 390.470046 | 294.491219 | 390.112497 | 294.761129 |
| 2 / strix-2 | 390.470154 | 294.491138 | 390.195364 | 294.698529 |
| 3 / strix-1 | 390.470130 | 294.491156 | 389.976013 | 294.864290 |

The host window measures first admission through the final prefill CPU result;
TTFT also includes request processing and delivery. Model-event sums cover
model/logits execution on the measured stream, including enqueue gaps and
dependent TP collective waits. They exclude load_batch and attention planning.
The slowest accumulated-rank diagnostic is 294.698529 input tokens/s. It is not
a per-chunk critical path or pure GPU busy rate, and TP ranks must not be summed
into model throughput. No raw chunk-event samples or physical byte counters were
retained. These observations do not establish a hardware roofline.

Earlier saved cold observations remain:

| Lane | Prompt tokens | TTFT s | Prompt tokens/TTFT s |
|---|---:|---:|---:|
| Static OMPv2 | 115002 | 227.424463 | 505.671195 |
| Adaptive OFF | 114999 | 242.171728 | 474.865505 |
| Adaptive ON | 115000 | 195.139880 | 589.320849 |

These are different ixij-runtime observations at pool 196608, memory .83 and
cadence 4, with decode buckets [1,2,3,4]. Static and OFF use 1024-token cold chunks;
ON selects 4096 when no decoder is present. Unlike the current result, their
separate uncached-work counters and full EXTEND event spans were unavailable:
reported cache details are null and the retained legacy prefill counters are
zero. Different rendered prompt counts remain as observed.

The historical stack also configured ixij's MoE prefill WMMA and mHC
prefill/single-part/combine-norm paths; those branches are absent from NSR2's
source, which uses FP32 F.linear for its mHC projection. Both launchers default
to BF16 shadow threshold 16, fused QKVBFG, MSAR, router GEMV, KDA no-sync, WMMA
GEMV and Triton RMSNorm, and use the same default PM4 library paths. Missing
explicit entries in the current expected-env file do not mean those defaults
are disabled. These are confirmed source/configuration differences, not a
measured attribution of the rate difference. Actual retained PM4 execution is
unattested in both scopes; this is not a matched A/B comparison.

Static OMPv2 and adaptive OFF restored successfully. Adaptive ON's workload
completed but its restoration failed during reported fleet boot activity;
subsequent numerical checks failed unchanged limits. Older static packed-prefix
numerical differences remain separately retained. None of these rates promotes
adaptive flags or establishes model-quality equivalence.

Older 14.5K instrumented EXTEND traces and standalone GPU kernel samples do not
supply current whole-model prefill throughput. Historical OMP graph samples cover
DECODE. The current native sums improve the observed timing scope while retaining
the limits above. All unrounded values, original evidence pins, completed root
receipt/closure references and source comparison pins are in
[the existing saved-rate JSON](../lib/bench/results/glm53-prefill-rate-saved-2026-10-11.json).
The [current entrypoint/status guide](../lib/bench/experiments/glm53-prefill-measurement-parent-v1/README.md)
identifies the completed run and fresh-run requirements.
