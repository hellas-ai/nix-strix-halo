This source proposal remains unbound; root froze and completed a separate
native fixture on 2026-10-10. The model runtime is unchanged. The committed
result is `lib/bench/results/glm53-dense-quant-widen-native-2026-10-10.json`.
All 112 cases passed three exact quantizer/scales/output bit comparisons,
along with the exhaustive 256-code half probe. Timings improved at the large
6144x4096 shape, while several smaller pressure cases were neutral or slower.
The component is not a full-model performance or numerical qualification.

The original `_per_token_group_quant_8bit` is extracted exactly from ixij's
fp8_kernel.py. The candidate replaces only its final pointer-inferred FP8 cast
with an explicit E4M3FN cast followed by the existing dense bit-mapped
FP16(q/256) conversion. It keeps the original per128-group grid, one warp,
max/epsilon/division/reciprocal/clamp expressions, scales and rounding.
It does not use MoE quant_widen's extra ×256. dense-wmma.py is byte-identical
to ixij; its original A_F16 path, W padding, policy, K rotation/order, split
sum and unmasked partial stores remain unchanged.

```
python3 -B lib/bench/experiments/dense-quant-widen/component.py
```

This default performs source/AST checks and Python compilation without
importing Torch/Triton. Its CPU reference and source equality are not native
bit qualification. The repository parent retains UNSEALED hash placeholders
and refuses live work. Root may call prepare after review, copy the unbound
parent/byte-identical guardian, then bind the exact14-file inventory; author
has not called prepare or produced a runnable manifest.

Before timings, native mode requires all256 half bits (signed zeros, both
NaN signs/payloads and half-subnormals), and112 complete original/candidate
quantizer-half/scales/output bit comparisons: all7 shapes × rows1/4/16/32 ×
random/all-finite-FN/nonfinite/cancellation inputs. It includes canaries and
an intentionally wrong ×256 representation negative. NaN payload equality
is part of acceptance, with raw synthetic arrays reduced to hashes/counts.

Timing uses preallocated q/scales/output/partial buffers and complete
quantizer→WMMA→optional sum sequences:2 or3 kernels. It reuses original
HIP API signatures, topology/event-handle validation and replay/query/elapsed
methods. The necessary event wrapper changes capture one/four JOBS containing
2/3 kernels and permits up to14 exact linear nodes. There are28 shape/row
captures and56 warm/256MiB-pressure groups,16 alternating AB/BA pairs,
4 A/A pairs and4 empty controls. Before every group's timings, captured
replay must overwrite quant/scales/output sentinels after changed BF16 input
and match eager hashes/bits; input is then restored. No empty subtraction.

Owned parent/guardian bodies are reused; only prospective fixture/schema/
inventory pins change. Per-fixture Torch allocated/reserved peaks must stay
below1GiB, with256MiB pressure plus one shape's weights/padding/buffers live.
The source payload estimate is375,390,208 bytes and excludes allocator/graph
pool/compiler overhead; actual memory checks remain required.

M16/32 directly test the FP8 graph projection path, not eager BF16 shadows.
This proposal applies to non-prequantized BF16 input; fused prequantized
callers would keep their existing path. It makes no model, physical DRAM,
roofline, achieved occupancy or unconditional speed claim. Existing serial
control policy and original thresholds would remain the later model gate.
`offline.py` compiles both quantizers with the pinned ixij `sglang-python`, an
explicit gfx1151/wave32 target, BLOCK128/one warp/one stage, and trapped GPU
initialization/device/driver selection. The saved compile is
`G/codex/dense-quant-widen-offline-v1` (result SHA
`2fdbe7a6111a5e32cd2ac7153ec0da263b3cffc32596345c15b84c4aec403e93`).
Original→candidate code1596→1604B, VALU bundles192→196, SALU70→64
(delay48→41), VGPR19→19, SGPR19→18, compiler static occupancy16→16.
Both have zero shared/LDS/spills/scratch. Reduction and division opcode counts
are unchanged; the output store widens b32→b64. The carry uses integer
sign-extract, packed add/XOR/shift and raw integer stores; no new half arithmetic
is emitted. Quantization itself has no static speedup claim. The proposed gain
is removing repeated X conversion in WMMA, subject to the complete captured
pipeline measurement and exact native gates. These counts do not establish
executed cycles, achieved occupancy, native bit identity or physical traffic.
