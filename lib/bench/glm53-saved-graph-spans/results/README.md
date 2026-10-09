# Completed diagnostic span extraction

Saved inputs were read only after the root confirmed final restoration. The
bridge's inner receipt is
`25b8054f645680cb4a86e9183229a4c9ccedac1c0e724a222b0f19600be70ef6`;
the outer completed-qualification result is
`92bdea2f49bf54e0fca636b2524e6887af8e5f80d4a18cba3270a4c5b67b072f`.
All89 sealed input files and all59 frozen bundle files match. All18 inner
and8 outer ownership/cleanup pairs pass with zero remaining descendants.
Configuration/identities stayed unchanged; restoration boots/drop-ins,
strict idle and exact42 passed. The numerical result is
**FAIL_NORMAL_FORCED_BRIDGE**. Timing extraction conveys no quality PASS.

Only two NORMAL-score target C4 DECODE samples are available on each rank.
They have raw_bs4/token4, four-request capture width1, sparse attention,
context maxima4721 and4723, sampled steps96 and128, later collection at+2
steps and observed cumulative busy-ring drops0.

| Rank / host | Graph HIP span min–max ms | Median graph ms | Median host replay call ms | Median host runner ms |
| --- | ---: | ---: | ---: | ---: |
| 0 / strix-3 | 74.572–74.754 | 74.663 | 0.0416 | 0.6588 |
| 1 / strix-4 | 74.610–74.714 | 74.662 | 0.0328 | 0.6587 |
| 2 / strix-2 | 74.632–74.705 | 74.668 | 0.0229 | 0.4370 |
| 3 / strix-1 | 74.624–74.670 | 74.647 | 0.0783 | 1.3268 |

These separate-rank diagnostic samples include device dependencies and TP
waits. They do not measure kernel busy time, normal performance, a synchronized
cross-rank critical path, subgroup costs or a hardware roofline. Durations
are not summed across ranks. Only host-submit-end lies in the exact saved
node-local NORMAL-score bracket; completion can occur later. Ordinary
requests had no prescribed custom key, but the enabled reference hook,
logprob workload and tiny sample prevent a normal performance claim.
Prescribed A/B samples are excluded. No duplicate-control timing comparison
is made; its saved traces and qualification scope are different.

Requested PM4=1, pinned bootstrap/library mapping and graph event timestamps
do not prove actual retained-PM4 replay. Positive current-model backend
attestation remains absent. No counters, GPU execution, network calls or
runtime changes were performed by this extractor.
