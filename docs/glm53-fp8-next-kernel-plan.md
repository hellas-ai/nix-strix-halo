# Next FP8 kernel candidate

The bounded candidate is a direct activation-scale lookup in the per-route
expert gate/up vector kernel. It removes a masked reduction that extracts one
scalar without changing the 128-element FP32 dot, FP8 widening, scale-product
association, ascending group accumulation, route handling, or final BF16 cast.
It is an experiment outside the package; defaults and installed sources are
unchanged. No GPU timing or model result is claimed.

The reviewed installed packages are `96558ww9zkpjw9igr00m6lhabva6xjj2` and
`zm7d3v2fi4wn4xswc0b5pxsj8wy896gx`. The relevant dense, grouped expert,
per-route expert, quantization dispatch and FP8 utility files are identical.
The receipt records their full SHA256 values and the corresponding applied
patches 0003/0004/0012/0030/0032/0035/0037.

`fused_moe_triton_kernels.py:_gfx1151_fp8_moe_gemv` extracts each activation
scale with `sum(where(groups == g, scales_a, 0))`. Gate/up has 16 groups in
each of two K-loop iterations. The candidate gathers element `g` directly
and retains an addition of positive zero when KG > 1. That addition preserves
the masked sum's signed-zero behavior in source and the tested interpreter.
Native exceptional-value behavior still requires qualification.

The installed grouped policy starts gate/up at 24 rows, so the ordinary vector
path remains relevant to decode and shorter verify batches. The October 9
completed cold-cache output reports per-route gate/up medians of 277.5, 449.9,
672.3 and 1282.4 microseconds at M=1/2/4/8. Grouped gate/up reports 262.1,
471.5, 813.2 and 1574.9 microseconds respectively. It therefore does not
support universally lowering the grouped threshold. Those historical runs
lack a sealed execution-time source inventory; they motivate measuring this
path, rather than establish timing for the exact current package.

Small dense projections already use tuned WMMA with direct scale loads and
optional padded weights. Changing their tiling, K rotation or split count can
change reduction order. A new current-source trace is needed to rank remaining
dense cost against this expert candidate. Historical AWQ profiles and the old
205 GB/s achieved-rate calculation are not used as a hardware roofline.

## Offline evidence

Explicit-target CPU compilation with the pinned runtime produced:

| Gate/up metric | Original | Candidate |
|---|---:|---:|
| Whole-function static VALU instructions | 1072 | 990 |
| K-loop static VALU instructions | 993 | 927 |
| K-loop static SALU instructions | 187 | 202 |
| VGPRs | 102 | 102 |
| SGPRs | 54 | 38 |
| LDS instructions | 58 | 58 |
| Global/buffer load instructions | 50 | 50 |
| Private scratch bytes / spills | 0 / 0 | 0 / 0 |

The SALU increase and unchanged memory traffic matter: these counts establish
an instruction tradeoff, not a speedup or occupancy improvement. A legacy
down-vector compile also reduced VALU count, but down and grouped paths are
outside the proposed integration scope.

CPU Triton interpretation passed 37 extraction cases over KG=1/2/4/8/16,
including signed zero, FP32 subnormals, extreme finite scales, infinities and
both quiet/signaling NaN signs. All compared bits matched in this interpreter.
Nine routed projection cases at K=128/512/4096 matched BF16 bits, exercised
noncontiguous scale strides and invalid/zero routes, and reported independent
FP64 dequantized-reference error. A wrong scale index changed all 16 scalar
positions and was rejected. These are source/interpreter checks, not native
GPU or full-model equivalence.

The reproducible offline probe is
[`glm53-fp8-scale-gather.py`](../lib/bench/experiments/glm53-fp8-scale-gather.py).
Its `materialize`, `cpu` and `compile` modes forbid device initialization,
use explicit gfx1151 compilation, enforce installed-source hashes and refuse
to overwrite an output directory. The compact receipt is
[`glm53-fp8-scale-gather-candidate.json`](../lib/bench/results/glm53-fp8-scale-gather-candidate.json).

## Required qualification

1. Native extraction and projection checks must require exact non-NaN bits
   against the installed kernel, matching NaN locations and separately record
   payloads. Include all 256 FN codes, FP32 scale edge patterns, BF16 rounding
   ties, cancellation, KG boundaries, strided scales, repeated experts,
   invalid routes and graph replay after input/scale changes. Keep the FP64
   reference error separate from original/candidate equality. A deliberately
   wrong scale index must fail.
2. Warm both kernels before paired GPU-event timings. Measure M=1/2/4/8,
   then 16/23 if warranted, with uniform and repeated-expert routes and
   identical data. A first bounded fixture can densely map at most 64 selected
   experts into a 256 MiB FP8 weight allocation plus a 256 MiB read-only flush;
   generate byte weights directly, avoiding a full FP32 temporary. This
   limits memory below 1 GiB but does not reproduce the entire 288-expert
   allocation. Measure actual peak memory. Keep warm-cache and flushed trials
   distinct; do not time compilation, reference copies or flushes as kernel
   work. Report distributions and duplicate-control noise, not a predicted
   speedup from instruction counts.
3. Only after native exactness and repeatable benefit, prepare a default-off
   gate/up-only constexpr branch for N=1024/K=4096. Preserve the existing
   dispatcher, grouped threshold and generic fallback. Compare one-setting
   full-model runs using identical forced decode/prefill IDs, cache branches
   and OMP session/burst inputs. Since existing model replay differences are
   unresolved, report control noise and deltas rather than infer numerical
   quality from matching greedy tokens or component tests.

The minimum new measurement is paired unprofiled event timing of the exact
installed and candidate gate/up kernels with the native equality cases.
Ranking model impact additionally needs actual dense/expert dispatch counts
and durations from the current package. Sum interval unions within one rank;
do not add overlapped spans or infer LPDDR traffic from logical reads.
Future live work remains root-owned and must use the campaign's exclusive
slot, strict idle gates, bounded owned-child cleanup and restoration checks.
