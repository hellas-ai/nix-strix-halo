# Original gate/up BLOCK_N feasibility

BLOCK_N 4 is the first candidate for a separate native control against the current 2. Keep KG16, scale-gather OFF, the original FN decoder and FP8 scale arithmetic. This is an offline source/compiler recommendation; no live fixture, package patch or default has been changed.

The completed KG8 control matches all declared native bits but regresses for distinct routing. This sweep instead changes how many output columns a workgroup computes, keeping the full 32-group accumulation order. The TP4 gate/up geometry remains N1024/K4096/topk8, W4/S1. Each selected expert still contributes 4 MiB of useful FP8 weight bytes. Larger tiles reduce workgroup count and logical repeated activation reads, without reducing required weight bytes.

| CPU-target compiler field | BLOCK_N 1 | Current 2 | BLOCK_N 4 | BLOCK_N 8 |
| --- | ---: | ---: | ---: | ---: |
| VGPR count |88 |102 |127 |220 |
| Compiler occupancy report |16 |12 |10 |6 |
| Code bytes |6,732 |10,168 |16,492 |29,332 |
| Dynamic shared bytes |128 |128 |256 |512 |
| Workgroups per route |1,024 |512 |256 |128 |
| Static main-body VMEM loads ×2 / output |68 |50 |41 |36.5 |
| Static main-body VALU bundles ×2 / output |1,334 |993 |856.5 |797.25 |

All variants have zero VGPR/SGPR spills, scratch instructions and private bytes. The code-object fixed group-segment field is zero, while Triton's metadata requests the dynamic shared bytes shown above. Compiler occupancy is a static resource report; achieved occupancy is unmeasured. Instruction normalization includes the two K-loop trips and output tile width, but does not measure predicates, wave execution, instruction latency or physical traffic.

The byte loads still cover the same 32 K groups for every output. For BLOCK_N≥2, each loop body has 16 activation `buffer_load_u8` instructions and 16×BLOCK_N weight `global_load_u8` instructions. BLOCK_N4 amortizes activation and scalar-load overhead over four outputs; required weight-load instructions per output stay unchanged. Its logical activation reads per route fall from 2 MiB to 1 MiB before cache reuse. That is not a measured DRAM saving.

TTGIR preserves dot128's axis2 FP32-add reduction and the same K layout:32 lanes and four warps along K, with serial group0..31 accumulation. LLIR preserves seven adds per dot, DPP controls280/276/274/273 followed by354/353, and16 serial scale-multiply/dot-multiply/add updates per loop. The previous accumulator remains the left addition operand. ISA retains16 accumulator FMAs per trip and16×BLOCK_N dot FMAs. Five mutation tests reject changed reduction extent/layout, group order, LLVM masks/flags/association, scratch instructions, artifact pins and spill metadata.

These are structural checks. The LDS address mapping has not been fully symbolically proven equivalent, and native output-bit equality remains mandatory. Geometry changes may alter generated NaN payloads or instruction contraction even when the source arithmetic is preserved.

Defer BLOCK_N1 because it doubles workgroups and logical activation reads, with more normalized static work per output. Defer BLOCK_N8 as the first control because its 220 VGPRs and 29,332-byte code buy smaller additional instruction savings than BLOCK_N4. Neither is proven slower. BLOCK_N4 offers the clearer experiment: halve workgroups while increasing VGPRs 102→127, with no spills. Its timing benefit is unknown.

A future native control should change only BLOCK_N and its corresponding grid, retain the original kernel in both lanes, and require direct finite/NaN-bit equality before captured timing. Preserve fullK4096 tests, strided scales, route/skip and canary controls, changed-input graph replay, wrong-index and cancellation negatives. Use the same M1/2/4/8 shared/distinct patterns and raw paired/duplicate/empty/four-launch controls. The native launcher must honor Triton's dynamic shared allocation. Model quality, serving throughput, PM4 behavior and routing frequencies need separate qualification after any component benefit.

Compilation used an explicit `hip/gfx1151/wave32` target and prohibited Torch GPU initialization/selection. The pinned Triton compiler chooses the active driver only when target is absent; its `CompiledKernel` constructor keeps runtime handles uninitialized while exposing saved IR. The probe reads `.asm` and does not access launch/runtime handles. The initial offline-v1 serialization failure and its emitted objects are preserved; the completed receipt and artifacts are in `artifacts/glm53-campaign/prefill/codex/fp8-blockn-offline-v2`.

The [feasibility receipt](../lib/bench/results/glm53-fp8-blockn-offline-feasibility.json) pins every inspected IR/ISA and compiler metadata file. The [qualification receipt](../lib/bench/results/glm53-fp8-blockn-offline-qualification.json) binds compiler/auditor/test source and five CPU tests. There is no physical DRAM, roofline percentage, fleet isolation or full-model performance claim.

Root independently read the compiler, auditor and mutation tests, reproduced
all five CPU tests, and regenerated the complete feasibility receipt with
identical SHA256 `53ae60564425961e81ba74b1a4865aeb19858ddfa3c78203c94045542a7d523f`.
The [root source review](../lib/bench/results/glm53-fp8-blockn-root-source-review-v2.json)
has SHA256 `0422b2e67fded21a8cd3028107aaa098507b0a7c3b045b0750fd4a21708fb986`.
BLOCK_N4 remains a prospective component experiment; no native equality or
performance result follows from this review.
