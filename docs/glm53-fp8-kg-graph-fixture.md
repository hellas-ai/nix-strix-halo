# Original FP8 expert GEMV KG16/KG8 control

The completed standalone control changes only the number of 128-element K groups held by the original per-route gate/up kernel: KG16 to KG8. Both lanes load the exact same original kernel and FN decoder; scale-gather is OFF. All 91 native comparisons match, including NaN sign/payload, but KG8 regresses for distinct-expert M2/M4/M8 in every pair under both warm and pressure conditions. Keep KG16 for distinct routing. No package, launch default, or runtime arithmetic is changed.

The completed scale-gather graph control removed VALU work without reducing loads or VGPR 102. Its shared 8-expert M4 warm median improved 515.02→429.97 µs, while distinct 32-expert M4 had no clear benefit relative to paired duplicate noise; distinct 64-expert M8 regressed in 11/16 pairs. These outcomes support testing weight-stream latency hiding rather than removing more scale instructions, but do not identify a measured hardware stall.

Official headers show separate gate/up weights [2048,4096] and down [4096,2048]. TP4 gives fused gate/up [1024,4096] and down [4096,512], matching the pinned96558/zm7 source dispatch. Small gate/up uses the per-route kernel with BLOCK_N 2, dot128, topk 8, W4/S1. With the grouped opt-in enabled, down is eligible for grouped WMMA from M1, while gate/up's default grouped threshold is M24. This control measures only per-route gate/up.

Each selected gate/up expert contains 4 MiB of FP8 weights per rank. Distinct M4/M8 select 32/64 experts, so their firm unique useful-weight numerators are 128/256 MiB. Dividing by the captured original warm intervals gives approximately 203/209 GB/s. This is useful-weight bytes per captured interval, including graph/device scheduling; it is not physical DRAM traffic. Shared 8 routing repeats work over 32 MiB of unique weights, with no measured cache-boundary proof. The synthetic 64-expert allocation is 256 MiB versus the model's 1.125 GiB gate/up table; official 288-expert route frequencies were not sampled here.

The 228 GB/s reference comes from inherited PLAN.md streaming-add evidence; its raw trace was not independently requalified in this audit. The 205/241.5 GB/s alternatives remain unqualified. A percentage versus any of these would be conditional; this proposal asserts no hardware-ceiling percentage.

CPU target compilation used explicit hip/gfx1151/wave32 with GPU initialization forbidden. The naive uint32 weight loader is discarded: VMEM instruction count remains 50, VGPR 102→130, and static VALU 1072→1093. Reinterpreting the same sparse byte-address layout does not produce the intended load packing and adds alignment/alias hazards.

The offline KG8 compilation showed this tradeoff before the completed throughput rejection:

| Saved compiler or ISA field | Original KG16 | Original KG8 |
| --- | ---: | ---: |
| VGPR count / encoded VGPRBlocks |102 /12 |93 /11 |
| Compiler static Occupancy report |12 |16 |
| Code bytes |10,168 |5,684 |
| Main-body VALU bundles × trips |1,986 |1,956 |
| Main-body SALU instructions × trips |376 |492 |
| Main-body VMEM loads × trips |100 |104 |
| Main-body LDS instructions × trips |114 |116 |

Both have zero scratch, spills and static LDS bytes. Compiler occupancy is a static limit, not measured achieved occupancy or a speedup. KG16 has two loop trips; KG8 has four. Halving the static loop body does not halve executed work.

Source and TTGIR retain the same dot128 K distribution and scalar FP32 add reducer, with serial ascending groups 0..31. ISA still contains 32 accumulator FMAs and 64 dot FMAs across the full K4096, counting dual instructions. The scale mask combines the selected value with 15 or 7 positive zeros; both normalize negative zero. The CPU interpreter passed 32 full 32-group scale cases and 12 K4096 projections, including all finite FN codes, NaNs, strided scales, route multiplication, invalid/zero routes and a cancellation control that detects changed group order. Root independently reproduced the exact receipt e9f206a814b94034407a487380c4f46444136a36f3714e54cd3f548e35a8e7f2. The completed native fixture subsequently confirms direct output-bit equality for its declared 91 cases; that does not establish equality for arbitrary inputs or full-model arithmetic mixtures.

The current frozen bundle is `artifacts/glm53-campaign/prefill/codex/fp8-kg-graph-fixture-v2`, with 40 source/receipt files plus manifest b38af5fc33a5112da31b936bd6e6141805c0c39c1c7c989d2b0cb4fa4a3239ff. Its 47 CPU checks pass: 18 parent/guardian tests executed for v2, and 29 unchanged source-bound tests retained from v1. The helper keeps the reviewed native/captured-event source bytes, owns all output/sidecar paths, and uses guarded exclusive temporary JSON writes. Its original 47 comparisons plus 44 added direct comparisons must all match non-NaN bits AND NaN positions/sign/payload before timing. Wrong-index and three cancellation-order negatives must fail. The old gather candidate file is retained solely for unmodified legacy source verification and is never loaded by the new runner.

The first KG parent attempt failed before guardian launch or GPU work: its temporary-directory prefix was `glm53-fp8-kg-`, while the reused guardian accepts `glm53-fp8-scale-`. V2 restores the supported prefix and adds an actual parent.main-to-guardian.main CPU test with launch stubbed. The test accepts the constructed namespace and rejects the old prefix before launch. Numerical helper, plan, guardian and kernel bytes are identical to v1. The sealed v1 and failed run remain unchanged: the saved parent has exit 1, unchanged four identities and exact 42, but no remote cleanup receipt and `owned_cleanup_zero=false`. That failure is not a numerical or timing result.

Only root may execute the parent, after its independent source review, under the existing exclusive lease and idle/identity gates. The reviewed WNOWAIT/subreaper ownership, bounded cleanup, explicit remote bytecode suppression, all-four-rank identities/drop-ins, strict idle and exact 42 health checks are retained. The declared deadlines are 600/630/660 seconds; allocated and reserved Torch peaks must each remain below 1 GiB. Future results must report raw AB/BA and duplicate-control noise for M1/2/4/8 shared/distinct routes, warm/256 MiB pressure, and actual external-event topology plus empty/four-launch controls without subtracting them. A component result alone does not qualify full-model accuracy, routing frequencies or serving throughput.

Root completed `codex-fp8-kg-graph-v2` with parent exit 0 and no failures. The independent saved-byte audit verifies all 177 saved files, three exact 40-file fixture inventories, 44 launch pins, 91 numerical identities, 2,043 NaN outputs with zero payload differences, three cancellation negatives, 32 actual HIP graph receipts, 114 progress records, 19 local owner/cleanup pairs and remote zero-owned cleanup. Four service PID/birth/boot/drop-in identities remain equal, strict seven-key idle checks pass, and the final untrimmed answer is exactly 42. Peak allocated/reserved fixture memory is 537,757,696/564,133,888 bytes. These are recorded completion facts, without a new live fleet check by the auditor.

Representative warm timing results retain all 16 AB/BA pairs:

| Routing / rows | KG16 median µs | KG8 median µs | Paired KG8−KG16 µs | KG8 slower pairs | AA delta range µs |
| --- | ---: | ---: | ---: | ---: | --- |
| Distinct / M2 |345.01 |372.11 |+25.78 |16/16 |−16.88 to +3.56 |
| Distinct / M4 |661.28 |706.10 |+43.54 |16/16 |−23.60 to +2.84 |
| Distinct / M8 |1,281.54 |1,356.59 |+73.74 |16/16 |−17.08 to +16.24 |
| Shared8 / M2 |264.99 |259.07 |−6.08 |0/16 |−0.88 to +0.36 |
| Shared8 / M4 |515.68 |502.14 |−13.50 |2/16 |−0.92 to +1.04 |
| Shared8 / M8 |1,041.26 |1,012.21 |−29.66 |0/16 |−1.52 to +1.04 |

The first M1 outlier remains in the raw archive and medians. Under 256 MiB pressure, distinct M2/M4/M8 again regress in all 16 pairs. Shared8 M4 has a paired +17.74 µs regression; shared8 M8 has a −5.08 µs paired delta with AA noise from −7.16 to +5.32 µs. These four sequential duplicate controls are not an interleaved noise correction. Empty and four-launch controls remain raw; no subtraction is applied. Static compiler occupancy 12→16 did not predict a distinct-route benefit, and achieved occupancy or the causal hardware stall was not measured. No physical DRAM or hardware-ceiling percentage follows from these timings.

The full [completed v2 archive](../lib/bench/results/glm53-fp8-kg-graph-v2-gpu.json) retains every numerical summary, graph receipt, raw AB/BA and AA pair, empty interval, source/data pin and health/ownership record. Ten saved-byte mutation/reproducibility tests qualify the [local auditor](../lib/bench/fp8-kg-wrapper/archive-saved-run.py). The root verification receipt is independently bound by SHA 97e230f0308c6680c42fac686c433bd185c4da5c8bef9b47c379ee8ee017796d. Full-model quality, achieved occupancy, physical bandwidth and fleet exclusivity remain unassessed.

Current preparation/source pins are in [glm53-fp8-kg-graph-fixture-v2-preparation.json](../lib/bench/results/glm53-fp8-kg-graph-fixture-v2-preparation.json). The [v1 preparation receipt](../lib/bench/results/glm53-fp8-kg-graph-fixture-v1-preparation.json), already completed graph and all earlier frozen bundles remain unchanged.

Root independently read the archived auditor and tests, ran all ten saved-byte checks, and reproduced the full archive byte-for-byte at SHA `864055730e7ce2fcb38e6ca428c08976868b2bcb6d7743b5edd9d18061e1cb33`. This review uses completed saved bytes and performs no new GPU or fleet operation.
