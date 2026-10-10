The complete saved operand capture contains a real C4 gate/up reuse opportunity,
especially at14K context. The calculation independently checked all48 selected
packets on each rank with the strict reader, their file hashes and installed
source pins. All four ranks actually have identical route-ID/multiplicity
geometry; this was measured from each archive, not assumed. Their captured C
bytes remain separately bound. Scope is layers3/24/44, four steps per cohort.

| Captured cohort | Active routes | Distinct experts, min/mean/max | Route-referenced weights | Mean expert-union weights | Logical union reduction |
| --- | ---: | ---: | ---: | ---: | ---: |
|14K C1|8|8/8/8|32MiB|32MiB|0%|
|14K C4|32|19/23/26|128MiB|92MiB|28.125%|
|Long C1|8|8/8/8|32MiB|32MiB|0%|
|Long C4|32|27/29.5833/31|128MiB|118.3333MiB|7.5521%|

Each local expert contributes exactly4MiB of FP8 gate/up weights plus1KiB of
unique FP32 scales. Thus C4 route-reference useful scales total32KiB; distinct
scales average23KiB at14K and29.5833KiB atlong. Both kernels issue the same
source address multiset. Counting every CTA load expression before cache or
compiler reuse gives128MiB B plus4MiB B-scale references per C4 packet.
The4MiB scale figure repeatedly counts the same1KiB/expert and the duplicated
scale addresses of its two adjacent output rows. Neither figure is physical
DRAM traffic or cache-line traffic.

Under an explicitly hypothetical dimension0-fast launch enumeration, the
baseline visits512 output tiles for one route before the next route. The
transpose visits all routes for one output tile. At14K, each packet's median
duplicate-expert weight-tile distance falls from4096 to8 CTA slots; atlong,
the median of packet medians falls from6016 to11.75. Actual GPU scheduling,
concurrent residency and cache replacement are unobserved. The transpose
changes locality, not the number of loads or arithmetic operations.

The A tradeoff is small in useful storage but visible in that same logical
ordering. C4 has four FP8 input rows totaling16KiB plus512B of activation
scales. Baseline references each A row consecutively (distance1), while the
transpose interleaves rows (mean distance3.99487; maximum25). Both kernels
reference64MiB of A plus2MiB of activation-scale addresses across their CTAs.
C1 remains a single4KiB input row, with distance1 and eight distinct experts;
this capture supplies no duplicate-expert explanation for a C1 gain. Different
eager rank timings cannot be attributed to different route/union counts here;
their cause remains unassigned.

An OMP gain is plausible for C4 only conditionally: if gate/up accounts for a
fraction f of step latency and avoiding duplicate B traffic proportionally
reduces that part, the optimistic step reduction would be f×28.125% at14K or
f×7.5521% atlong. Both f and that proportionality are unmeasured. This sample
does not establish representativeness across all42 MoE layers, actual traffic,
step latency, dynamic OMP behavior or any quality/performance qualification.

After the existing repeat16 graph comparison, one concrete further component
candidate is to pair original route slots with the same expert using GPU-only
metadata. A BN2/KG16 CTA could load B/Bs once, compute two independent A/As
paths in the original32-group FP32 accumulation order, then store both original
C rows. Singles retain one active path. For these all-active C4 packets, the
pairing would reduce logical weight references by25.78125% at14K and6.77083%
atlong; C1 remains on its baseline. Keep the exact FN decoder and original
expert/A/output identities. GPU grouping cost, extra live registers and
occupancy costs are unmeasured, and a different compiler reduction must pass
all192 captured-C bitwise gates. This is a source/data-justified experiment,
not a recommendation to promote it before the current graph evidence.

Reproduce locally with no Torch/Triton import or native work:

```
python -B lib/bench/experiments/glm53-moe-route-reuse-v1/analyze.py \
  --out /absolute/fresh-receipt.json
```

The committed [receipt](../lib/bench/results/glm53-moe-route-reuse-saved-v1.json)
binds its calculation source, capture plan/identities, all eight operand file
hashes, kernel/source contracts, individual packet C hashes and per-rank
geometry references. Calculation integrity checks use the actual complete
reader plus exact address-count and traversal invariants; no new harness or
GPU test was introduced.
