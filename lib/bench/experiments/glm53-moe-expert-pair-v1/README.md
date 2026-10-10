This source-only proposal shares explicit B/Bs loads between two routes selecting
the same expert at M4. C1 keeps the byte-identical baseline. The saved capture
has96 C4 packets and96 C1 packets across all ranks/layers/cohorts. Pairing reduces
logical B references by25.78125% at14K and6.77083% atlong in these selected C4
packets:32 route projections become mean23.75 and29.8333 weight-load groups.
The [saved reuse calculation](../../results/glm53-moe-route-reuse-saved-v1.json)
binds the real route geometry. This is explicit source load reuse, not evidence
of cache/DRAM savings or whole-model improvement.

`pair_original_routes32(Ids, Route, Pairs)` is one GPU program. It computes each
active route's same-expert ordinal with a32×32 integer comparison matrix and
pairs consecutive occurrences in original route order. Active means exactly
`id>=0 && weight!=0`, matching the original SKIP_ZERO_ROUTE predicate, including
signed zero. It stores a32×2 int32 map in256B of caller-provided fresh GPU
workspace. Even ordinals own a pair or final single. Odd ordinals own no group.
Inactive original slots retain a group that writes the original zero output.
Every active route appears exactly once and original output slots are preserved.
There is no CPU route discovery, tensor value readback or synchronization.

`_gfx1151_fp8_moe_gemv_pair2` keeps N1024/K4096/TOP_K8/BN2/KG16/skip-zero1.
Its first independent path is generated from the original reduction AST.
The second path uses the same B/Bs load results, its own original A/As row,
dot reduction and accumulator, and the same32 group order. Both store through
the original FP32→BF16 expression to their original C rows. The FN decoder is
AST-identical, including signed zero, subnormal and NaN handling. There is no
addition or reduction between routes. This source proof does not establish
compiler reduction identity, bitwise native output, registers/spills or occupancy.
Keeping B live through the second path and adding metadata work may lose time.

`launch.py` is the precise native-call delta. The caller provides existing
compiled handles/tensors plus a fresh nonaliasing `(32,2)` GPU int32 workspace:

```
launch(baseline, metadata, paired, A, B, C, As, Bs, Ids, Route, Pairs)
```

M1 calls only the original baseline grid `(512,8)`. M4 launches metadata at
`(1,)`, then paired projection at `(512,32)`, with num_warps4/num_stages1 on the
same caller stream. All original tensor shapes/dtypes, expert slots and scale
strides remain explicit. Ids/Route/Pairs must remain live and unchanged until
both launches complete. The wrapper reads only CPU shape/dtype/stride metadata;
it allocates nothing and imports no Torch/Triton. Other M, wrong storage,
missing workspace and aliased scale strides refuse before launch.

A future native adaptation must include metadata inside every timed candidate
call and graph repetition. Sixteen candidate calls contain32 kernel nodes,
not the old16, plus the retained timing-event nodes. Reuse the captured operands,
conditional reconstruction and original288 expert slots. Require all192 baseline
captured-C matches and all192 candidate matches before timing, with sentinel
freshness and all losses retained. Use the established2GiB cap and parent-owned
bounds/health/ownership. No parent/harness, package edit, freeze or run is added
here; all live/native bindings in `api-contract.json` remain `None`.

The CPU qualification executes the **actual metadata function AST** with small
integer/vector stand-ins, verifies original route ownership, then exercises the
actual no-import caller on the192 saved packet geometries. It uses the existing
complete reader, not a duplicate synthetic writer fixture. The96 M1 cases
select only baseline;96 M4 cases pass metadata ownership and metadata→projection
call ordering. Controls cover negative IDs, zero/signed-zero weights, odd/mixed
multiplicities, all-shared/all-distinct and the original NaN weight predicate;
malformed/missing/duplicate/out-of-range pairs and caller schema errors refuse.
It compares reduction/decoder ASTs but implements no floatingpoint output oracle.

```
python -B test-pairing.py --out /absolute/fresh-cpu-receipt.json
```

No GPU module import, compilation, native execution, lease or fleet action is
part of this preparation. Native numerical/performance qualification remains
root-owned and pending.
