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

That fixed BN2 pairing candidate subsequently completed actual root session
69463, exit0. The independent root receipt is
`lib/bench/results/glm53-moe-expert-pair-captured-replay-actual-v1.json`
(SHA256 `abac15ee644a8cec7bf39cdbf92689311b385957f9b2f4df49d562893aef96d7`).
All four ranks passed the192 captured eager and graph baseline packets before
the candidate lanes, then their captured eager/graph candidate comparisons and
four additional cloned-route controls each. Those controls cover inactive,
signed-zero, odd/even and interleaved occurrences; they do not capture actual
production padding. The parent and independent archive validate all132 normal
cleanup pairs, eight remote closures,19 unchanged production identity snapshots,
exact42/stop, seven idle zeros and the same EX lease closed after cleanup.
Root independently checked149 recorded original local births absent.

The authenticated full384-case ABBA analysis has SHA256
`91590bb4121b45662be086e5f6e6a9f5b0c59a170476f8d057a00bc2803e509a`;
root and the saved-analysis agent reproduced identical bytes. Its root compact
32-pool report is `lib/bench/results/glm53-moe-expert-pair-saved-compact-actual-v1.json`.
Every8 ABBA quartets,4 AA pairs and4 empty controls per case remain included.
The warm C4 diagnostic whole-span/16 pooled means are:

| Rank/host |14K A→B, µs/logical call|14K mean decrease|Long A→B, µs/logical call|Long mean decrease|
|---|---:|---:|---:|---:|
|0 / strix-3|627.95→558.87|11.00%|655.83→647.08|1.33%|
|1 / strix-4|676.14→605.77|10.41%|703.99→698.50|0.78%|
|2 / strix-2|688.31→621.51|9.70%|700.99→699.12|0.27%|
|3 / strix-1|769.43→710.58|7.65%|769.97→778.50|−1.11%|

B includes metadata plus projection on every C4 logical call:32 kernels in
the16-call graph versus16 for A. The allocator workspace is preallocated in
this component. One256MiB pressure write precedes the complete graph; it does
not make each call cold. C1 executes the unchanged baseline and shows mixed
noise rather than a gain. Long-C4 AA maximum absolute span/16 drift is
6.19/30.81/39.03/32.26µs by rank, often greater than the small long effects.
All96 short-C4 quartets per rank favor B; long rank3 has73 slower and23 faster
quartets, and its pressure condition also loses1.16%. Rank executions were
serial component measurements, so their pooled means cannot reconstruct one
joint TP invocation or its collective wait.

Ordinary compiled handles expose101 registers for baseline,159 for paired,
and31 for metadata, all with0 reported spills,4 warps and128B shared memory.
The bounded emitted ISA/HSACO files are hashed and retained. Actual occupancy,
DRAM traffic and the cause of each timing difference remain unmeasured.
The candidate stays default OFF in a separate declarative experimental package.
These results establish a short-C4 component benefit, not an OMP improvement
or a general promotion; long-context critical-rank loss remains part of the
decision. Common-baseline compatibility, actual padded-row numerics and full
model quality still require independent qualification.

The fixed BN1 follow-up completed actual session19606, exit0, with all native,
restoration and owned-closure gates passing. Root and the saved-analysis agent
independently reproduced the full384-case report byte for byte. Every one of
the1536 C4 quartets and192 C4 case means was slower: pooled losses range from
15.93% to38.52% across warm and pressure conditions. The smaller tile reports
93 registers instead of159, with no spills, but doubles the projection grid;
neither fact establishes the cause of the loss or actual occupancy. BN1 is
rejected and remains disabled. The original BN2 result is unchanged. All losses,
AA drift and compiler evidence are retained in
`lib/bench/results/glm53-moe-expert-pair-bn1-saved-completion-root-v1.json`
and the [completed BN1 report](../lib/bench/experiments/glm53-moe-expert-pair-bn1-analysis-v1/COMPLETED.md).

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
