# Completed BN1 saved analysis

Reject BN1 promotion. The root's actual session19606 exited0, all four native
and production/owned-closure gates passed, and the independent saved analyzer
validated all384 cases and32 pools. All1536 C4 paired quartets and192 C4 case
means were slower with BN1. The exact artifacts and compiler/health evidence
are bound by `results/glm53-moe-expert-pair-bn1-saved-completion-agent-v1.json`.

Mean **slowdown** relative to the original baseline, preserving every sample:

| Rank / host | Short warm | Short pressure | Long warm | Long pressure |
|---|---:|---:|---:|---:|
|0 / strix-3|16.97%|15.93%|21.03%|19.95%|
|1 / strix-4|16.10%|16.11%|21.00%|20.06%|
|2 / strix-2|20.98%|21.27%|25.50%|24.57%|
|3 / strix-1|30.79%|30.58%|38.52%|38.45%|

Short warm A→B span/16 means were628.30→734.92,675.57→784.33,
686.11→830.07 and753.52→985.51us. Long warm means were656.33→794.34,
694.37→840.18,703.42→882.78 and757.14→1048.77us. Every pool had0 faster
and96 slower quartets. Warm AA maximum absolute span/16 drift was5.02/47.52/
39.34/36.05us short and9.61/43.67/41.10/36.03us long; these controls remain in
the analysis, without subtraction or sample removal. C1 executes identical
baseline code and has mixed small pooled changes, not a demonstrated gain.

All ranks reported baseline101 registers/128B shared, paired93/64B shared and
metadata31/128B shared, with0 spills and4 warps. Lower register count did not
establish speed or occupancy. No source-only explanation is assigned to the
loss: doubling projection CTAs is an experimental difference, not a measured
causal attribution. The earlier BN2 result and all its losses remain unchanged.

There are192 captured baseline eager matches,192 baseline graph matches,
192 local candidate eager matches,192 candidate graph matches and16 synthetic
baseline-reference route controls. Each case retains8 ABBA quartets,4 AA pairs,
4 empty spans and its first sample. The full artifact SHA is
`f110b1988c15225d666fa6b657b39f421142e3b884726a9ee43cb2b280a5d44c`;
compact SHA is
`d7a1786ac159bed9c02f810d19a14ad663ca88e8629c00d6098b243023b4e642`.

A span/16 represents one baseline kernel; C4 B span/16 represents a metadata
kernel plus projection as one logical call. These are repeated fixed operands
with external event graphs and serial rank measurements. They establish no
whole-model, OMP, physical bandwidth/DRAM, roofline or actual occupancy result.
All fleet and native work belonged to root; this analysis reads completed files.
