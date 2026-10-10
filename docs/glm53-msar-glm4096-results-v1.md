The actual GLM-5.3-Flash text hidden width is **4096**. The prior native report's
6144-wide supplemental table was incorrectly described as GLM payloads. That
width remains part of the unchanged sealed fixture and historical archive;
this saved-data analysis corrects the model interpretation.

All actual GLM C1–C4 byte sizes are already present in the completed native
run. No GPU rerun is needed: the original 8/16/32/64 KiB controls plus the
24/48 KiB supplemental entries cover all eight dtype/batch combinations.
The linear native C ABI takes bytes and dtype, rather than hidden width or
row shape. This maps isolated message sizes; it does not attest full-model
dispatch, numerical equivalence or an end-to-end performance gain.

| Actual GLM payload | Bytes | Two-shot event p50, µs | One-shot event p50, µs | Same-core gain, µs |
| --- | ---: | ---: | ---: | ---: |
| BF16 C1 | 8,192 | 24.099 | 21.239 | +2.843 |
| BF16 C2 | 16,384 | 29.199 | 29.939 | −0.760 |
| BF16 C3 | 24,576 | 34.238 | 38.776 | −4.585 |
| BF16 C4 | 32,768 | 37.639 | 46.918 | −9.258 |
| FP32 C1 | 16,384 | 29.274 | 29.947 | −0.642 |
| FP32 C2 | 32,768 | 37.714 | 46.766 | −9.128 |
| FP32 C3 | 49,152 | 47.618 | 65.338 | −17.720 |
| FP32 C4 | 65,536 | 55.591 | 84.656 | −29.066 |

The descriptive event-p50 gain for BF16 C1 is 2.725–3.040 µs across all eight
rank/core pairs. All seven other shapes regress on every pair. The two-shot
baseline remains the useful default for mixed C1–C4 traffic. A BF16 C1 selector
would still need full-model graph/quality qualification and measured workload
benefit before promotion.

Pairs match baseline sample0 with candidate sample1 on the same actual proxy
CPU, and baseline1 with candidate0 on the other CPU. The four ranks share a
collective and are not independent trials. Matching CPU does not control
measurement time/order or peer stragglers. The JSON preserves the raw per-pair
values and all five timing methods separately; eager/graph variability and
millisecond event-p99 tails remain unresolved. No timing sums are used to
claim model latency or a physical roofline.

The current local model config hash is
`bb8f01c42cb92a52ca72e65afb4d5bd8d11aef083cd210e8de25dfb904f23e9f`.
Its text config specifies hidden4096, hc_mult4 and45 target layers. This is
config/source correspondence, not a fresh attestation of loaded weight tensors.
KDA's three TP-local2048 projections produce a mixed-QKV width6144; that is
a different dimension from the model's normalized hidden width.

The [auditor](../lib/bench/glm53-msar-glm4096-saved-v1.py) reads only this config
and the pinned completed independent native archive
`b36fb4f6c7e297bc5ab1fd03e8cb8af9e640ad72967b0c4e879ca9b6fae4a3b7`.
It reselects exact byte/dtype entries from original typed records and checks
their actual core placements. Reproduce with a fresh output path:

```sh
python3 lib/bench/glm53-msar-glm4096-saved-v1.py --out /tmp/glm53-actual-payloads.json
```

The [receipt](../lib/bench/results/glm53-msar-glm4096-saved-v1.json) is
`ae235204b09828363325f56a612de8f8cfdc9348d9f870e8bd100fad6601935d`.
No historical fixture or run file changed, no fleet/GPU action occurred, and
no TC0 versus TC106 comparison follows from these timings.
