This is a fixed BN1 specialization of the reviewed same-expert pair kernel.
Only the paired C4 projection changes: `BLOCK_N=1`, grid `(1024,32)`.
Metadata remains identical; all A and C1 calls retain the original BN2 kernel
and grid. The baseline/FP8 decoder and all per-route 128-element reductions,
ordered 16-group scale accumulation, BF16 conversion and original C slots are
unchanged source. The paired kernel's fixed assertion changes2→1; the launcher
uses a separate BN1 scalar tuple only for C4. No runtime/package default changes.

The original BN2 component showed short-C4 benefit but mixed long-C4 results,
including a rank3 loss. This candidate tests whether a narrower row vector
helps. Lower compiled register pressure is a hypothesis: BN1 registers,
spills, occupancy, numerical equality and timing are UNASSESSED. Nominal
projection programs double16384→32768; extra scheduling and repeated A/scale
loads may lose. B/Bs reuse between the two same-expert routes is retained.
No logical-address result proves cache or physical DRAM savings.

`test.py --out /absolute/fresh.json` runs four CPU-only groups, with Torch,
Triton, library loading and process creation forbidden. It checks the exact
allowed AST delta, source-level B/Bs/C address expressions, unchanged native
and ownership lifecycle, generated plan/source pins and unbound refusal,
and actual CandidateCall arguments with fake handles. The completed capture
supplies192 source-bound route geometries: C1 remains baseline; all96 C4
packets plus16 invalid/zero/signed-zero/odd/multiplicity controls have exact
output-slot coverage and equal logical B/Bs address unions at BN1/BN2.
There is no floating-point projection CPU oracle or native qualification.
Historical BN2 sources, actual run and evidence remain unchanged.
