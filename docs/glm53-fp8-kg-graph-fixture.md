# Original FP8 expert GEMV KG16/KG8 control

The bounded next candidate changes only the number of 128-element K groups held by the original per-route gate/up kernel: KG16 to KG8. Both lanes load the exact same original kernel and FN decoder; scale-gather is OFF. No package, launch default, or runtime arithmetic is changed. Native equality and timing are still unmeasured.

The completed scale-gather graph control removed VALU work without reducing loads or VGPR 102. Its shared 8-expert M4 warm median improved 515.02→429.97 µs, while distinct 32-expert M4 had no clear benefit relative to paired duplicate noise; distinct 64-expert M8 regressed in 11/16 pairs. These outcomes support testing weight-stream latency hiding rather than removing more scale instructions, but do not identify a measured hardware stall.

Official headers show separate gate/up weights [2048,4096] and down [4096,2048]. TP4 gives fused gate/up [1024,4096] and down [4096,512], matching the pinned96558/zm7 source dispatch. Small gate/up uses the per-route kernel with BLOCK_N 2, dot128, topk 8, W4/S1. With the grouped opt-in enabled, down is eligible for grouped WMMA from M1, while gate/up's default grouped threshold is M24. This control measures only per-route gate/up.

Each selected gate/up expert contains 4 MiB of FP8 weights per rank. Distinct M4/M8 select 32/64 experts, so their firm unique useful-weight numerators are 128/256 MiB. Dividing by the captured original warm intervals gives approximately 203/209 GB/s. This is useful-weight bytes per captured interval, including graph/device scheduling; it is not physical DRAM traffic. Shared 8 routing repeats work over 32 MiB of unique weights, with no measured cache-boundary proof. The synthetic 64-expert allocation is 256 MiB versus the model's 1.125 GiB gate/up table; official 288-expert route frequencies were not sampled here.

The 228 GB/s reference comes from inherited PLAN.md streaming-add evidence; its raw trace was not independently requalified in this audit. The 205/241.5 GB/s alternatives remain unqualified. A percentage versus any of these would be conditional; this proposal asserts no hardware-ceiling percentage.

CPU target compilation used explicit hip/gfx1151/wave32 with GPU initialization forbidden. The naive uint32 weight loader is discarded: VMEM instruction count remains 50, VGPR 102→130, and static VALU 1072→1093. Reinterpreting the same sparse byte-address layout does not produce the intended load packing and adds alignment/alias hazards.

The KG8 result is more promising, with an unresolved tradeoff:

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

Source and TTGIR retain the same dot128 K distribution and scalar FP32 add reducer, with serial ascending groups 0..31. ISA still contains 32 accumulator FMAs and 64 dot FMAs across the full K4096, counting dual instructions. The scale mask combines the selected value with 15 or 7 positive zeros; both normalize negative zero. Actual compiler contraction and NaN sign/payload behavior still need native comparison. The CPU interpreter passed 32 full 32-group scale cases and 12 K4096 projections, including all finite FN codes, NaNs, strided scales, route multiplication, invalid/zero routes and a cancellation control that detects changed group order. Root independently reproduced the exact receipt e9f206a814b94034407a487380c4f46444136a36f3714e54cd3f548e35a8e7f2.

The current frozen bundle is `artifacts/glm53-campaign/prefill/codex/fp8-kg-graph-fixture-v2`, with 40 source/receipt files plus manifest b38af5fc33a5112da31b936bd6e6141805c0c39c1c7c989d2b0cb4fa4a3239ff. Its 47 CPU checks pass: 18 parent/guardian tests executed for v2, and 29 unchanged source-bound tests retained from v1. The helper keeps the reviewed native/captured-event source bytes, owns all output/sidecar paths, and uses guarded exclusive temporary JSON writes. Its original 47 comparisons plus 44 added direct comparisons must all match non-NaN bits AND NaN positions/sign/payload before timing. Wrong-index and three cancellation-order negatives must fail. The old gather candidate file is retained solely for unmodified legacy source verification and is never loaded by the new runner.

The first KG parent attempt failed before guardian launch or GPU work: its temporary-directory prefix was `glm53-fp8-kg-`, while the reused guardian accepts `glm53-fp8-scale-`. V2 restores the supported prefix and adds an actual parent.main-to-guardian.main CPU test with launch stubbed. The test accepts the constructed namespace and rejects the old prefix before launch. Numerical helper, plan, guardian and kernel bytes are identical to v1. The sealed v1 and failed run remain unchanged: the saved parent has exit 1, unchanged four identities and exact 42, but no remote cleanup receipt and `owned_cleanup_zero=false`. That failure is not a numerical or timing result.

Only root may execute the parent, after its independent source review, under the existing exclusive lease and idle/identity gates. The reviewed WNOWAIT/subreaper ownership, bounded cleanup, explicit remote bytecode suppression, all-four-rank identities/drop-ins, strict idle and exact 42 health checks are retained. The declared deadlines are 600/630/660 seconds; allocated and reserved Torch peaks must each remain below 1 GiB. Future results must report raw AB/BA and duplicate-control noise for M1/2/4/8 shared/distinct routes, warm/256 MiB pressure, and actual external-event topology plus empty/four-launch controls without subtracting them. A component result alone does not qualify full-model accuracy, routing frequencies or serving throughput.

Current preparation/source pins are in [glm53-fp8-kg-graph-fixture-v2-preparation.json](../lib/bench/results/glm53-fp8-kg-graph-fixture-v2-preparation.json). The [v1 preparation receipt](../lib/bench/results/glm53-fp8-kg-graph-fixture-v1-preparation.json), already completed graph and all earlier frozen bundles remain unchanged.
