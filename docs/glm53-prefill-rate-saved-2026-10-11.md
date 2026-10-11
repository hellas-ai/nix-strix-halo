The completed static OMPv2 run delivered its first productive output after
227.424463 seconds for 115,002 prompt tokens: **505.67 input tokens/s** when
dividing prompt count by TTFT. The matched adaptive experiment recorded:

| Saved lane | First prompt tokens | TTFT seconds | Prompt tokens/TTFT second |
| --- | ---: | ---: | ---: |
| Static OMPv2 | 115002 | 227.424463 | 505.671 |
| Adaptive OFF | 114999 | 242.171728 | 474.866 |
| Adaptive ON | 115000 | 195.139880 | 589.321 |

These are one first-request observation per lane on TP4, plain sampling,
ixij runtime, 196608 pool, 131072 request context limit, .83 memory fraction,
max 4 requests and cadence 4. Static uses 1024-token chunks; the adaptive source
selects 4096 for a cold request and 1024 with decoders present. The public chunk
knob remains 1024. All use configured PM4; actual retained PM4 execution is not
attested. Later requests add agents and tool turns; those are not used in these
cold rates. Different rendered prompt counts are retained as observed.

TTFT includes request processing, scheduling, all prefill chunks, TP waits,
sampling and delivery to first productive SSE. It is not GPU-only prefill or
a per-rank bandwidth measurement. Cache details are null, and every recorded
`total_prefill_uncached_tokens` and `total_prefill_busy_us` counter is zero.
The designated cold prompts' actual total counts are retained, but a separate
uncached-token count is unavailable. The four TP ranks do not multiply the
model-level input rate.

Static OMPv2 and adaptive OFF restored production successfully. Adaptive ON's
saved workload completed, but its original restoration failed during reported
fleet boot activity. The OMP collections establish no numerical or model-quality
equivalence; subsequent adaptive numerical checks failed unchanged limits, and
the static packed partial-prefix discrepancy remains under investigation.
The 589.3 figure therefore does not qualify adaptive production promotion.

There is no separately retained whole 115K GPU-only prefill interval in these
reports. Static OMP graph samples cover DECODE, not EXTEND. Older14.5K Torch
EXTEND traces exist under campaign `p-prefill8` and `prefill-prof-c4096`, and
standalone kernels have GPU elapsed samples. Their scopes do not supply current
whole-model OMP prefill tokens/s. Current restored production has a different
runtime and 131072/.75 pool envelope; these saved rates are not a fresh live
measurement of that configuration.

Exact raw report/configuration/result pins and derived values are in
[the saved receipt](../lib/bench/results/glm53-prefill-rate-saved-2026-10-11.json).
