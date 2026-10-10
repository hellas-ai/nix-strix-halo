This source-only adapter qualifies the reviewed expert-pair prototype against the
same captured gate/up packets used by route-axis component-v4. No native module
was imported, compiled or executed during preparation. All five live bindings in
`plan-unbound.json` remain null and refuse before native imports. Source-only
preparation does not qualify the candidate's arithmetic, registers or performance.

The original baseline, pair kernel and launch wrapper are byte-identical to
expert-pair-v1. Original FP8 FN decoding, independent32-group accumulation and
original288-expert/output slots are retained. Per resident packet, the adapter
allocates a fresh256-byte GPU int32 pair workspace for C4. Each logical B call
runs metadata then projection on the same stream; there is no CPU route discovery
in that call. C1 B calls the original baseline without metadata or workspace.

Repeat16 topology is inspected through the already-loaded pinned HIP runtime:

| Graph | Kernels | Nodes including two events | Edges |
| --- | ---: | ---: | ---: |
| A, C1 B |16 |18 |17 |
| C4 B |32 (16 metadata,16 projection) |34 |33 |
| Empty |0 |2 |1 |

Every rank first completes its48 eager and48 graph baseline comparisons. The
parent seals all192 baseline captured-C matches across all ranks before any
candidate lane. Each candidate rank repeats its local baseline, then completes
48 eager and48 graph-final candidate captured-C matches **before its own timings**.
There is no all-rank candidate-before-first-timing gate. Graph freshness checks
overwrite output and pair-map sentinels; intermediate16 outputs/maps are unobserved.
Actual final GPU pair bytes are copied only after the span has completed/been read,
and checked for stable same-expert pairs and exactly one owner per original slot.
Signed zero, invalid routes and odd multiplicities retain original skip semantics.

Four untimed GPU baseline-reference controls follow the captured gates: cloned
invalid/zero/signed-zero routes, exact odd3/even4 expert multiplicities, all32 same
expert and interleaved expert groups. They use only resident reconstructed experts,
fresh output sentinels, actual GPU metadata and positive-zero checks for inactive
slots. These controls do **not** establish captured padded-M4 or model equivalence.
The real capture had32 active C4 routes; production raw3→M4 padding remains an
unobserved model case even if the synthetic controls pass.

All original eight ABBA quartets per condition, four AA pairs, four empty controls,
16 alternating warmups, warm/256MiB flush conditioning, losses and raw spans remain.
Candidate `logical_call_average_microseconds` is whole span/16, including metadata.
Baseline `kernel_average_microseconds` remains unchanged. Neither is a device busy
time or physical DRAM measurement. Three resident graphs,2GiB device allocation
cap and450-second native limit remain. Each candidate progress file has5284 rows
(v4's5280 plus four controls); baseline progress remains96 rows.

Already-returned CompiledKernel objects provide host `n_regs`, `n_spills`, `shared`
and `num_warps`, plus bounded ISA/HSACO files and hashes. Missing results/fields
are explicitly unavailable; occupancy is unassessed. No profiler, new GPU query
or extra compilation is used. Limits are12 specializations,16MiB/artifact and64MiB
total. Compiler evidence is collected outside sample spans, including failed gates.

CPU qualification executes actual call/launch/graph/check/measure bodies with fake
handles, actual metadata AST over all192 saved routes, and report/progress parsers.
Artificial output markers test bookkeeping only; there is no CPU projection oracle.
Run the focused test with the pinned CPU Python and a fresh absolute `--out`.
Root must supply capture plan, identities, conditional source/config scope and
native environment; the new parent produces the fresh global baseline binding.
Online reload/loaded object state remain unassessed. Native compilation, numerical
qualification and a new root-owned outer binding/staging are still required.
