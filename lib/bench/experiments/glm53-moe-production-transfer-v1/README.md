The saved MoE operands establish **plain eager M1/M4 gate-up behavior**. They
do not establish EAGLE verify geometry or a full-model speedup. The local
restored production unit/launcher sources select nsr2, plain decode and graphs
ON; actual current selected arguments/environment remain **UNBOUND** here.
No speculative configuration is inferred active from the task wording.

`evidence.json` pins the installed source files and completed saved artifacts.
`audit.py` reproduces the source/AST, bucket and saved-shape checks without
importing Torch/Triton or loading libraries. Its only executed installed code
is the extracted CPU graph-bucket generator with a configuration view fixture.
This is a source/saved-artifact audit, not a new measurement.

For citations below, P is the installed nsr2 package
`/nix/store/nsr2b0ff9ddc2zsgkgj0pyrf8i4jmz68-sglang-rocm-gfx1151-0.5.20/lib/python3.13/site-packages/sglang`;
C is the captured 0wm package
`/nix/store/0wm0d9hfnj9fz6kkr3l18a6hir5h5z47-sglang-rocm-gfx1151-moe-operands-0.5.20/lib/python3.13/site-packages/sglang`.
G is `/mnt/Home/src/nixos-config/artifacts/glm53-campaign`; W is the root
roofline worktree. All full file hashes are in the evidence inventory.

| Item | Completed capture | Declared restored production / conditional EAGLE | Transfer limit and source |
|---|---|---|---|
| Forward mode | Plain eager DECODE, M1 or M4; four measured forwards/cohort | Local y217/nsr2 source is plain, graphs ON. EAGLE would use TARGET_VERIFY. | C `srt/managers/glm53_moe_decode_operands.py:101–153` refuses speculation/graphs; P `srt/speculative/eagle_utils.py:551–585` switches target to verify. No actual production EAGLE binding. |
| Request layout | 14500 main +3×7586 peers, or114998 main +3×7583 peers; C1 uses the same main IDs | OMP has independently advancing main/review histories. Verify can process several prospective tokens of each history. | Exact request fixture SHA `bee754a4e36d232c985f7f406515e2d3ead465029da3f5a931daa93f0e0bc8b9`; initial rendered OMP chats, not full generated multi-turn/tool history or frontend output grammar. |
| Pool / prefill / scheduler | 196608 pool, .83 memory fraction, chunk1024, max4, adaptive OFF, prefill-decode interval4 | y217/node defaults131072/.75/chunk1024/max4. P unset interval resolves0; scheduling policy fcfs, scheduler overlap enabled by default. | Node lines87–90; P `fields/schedule.py:63–104,176–181`, `validation_hook.py:452–461`. Source defaults are not actual current readback. Long C4 exceeds the declared131072 pool. |
| Graph / PM4 | CUDA graphs OFF, PM4 configuration1; no retained full-model graph executed by the capture | y217 graphs ON / PM4 default1; default plain buckets1,2,4. Saved static OMP deliberately uses1,2,3,4. | P `cuda_graph_hook.py:577–610`, `decode_cuda_graph_runner.py:1286–1319`. CUDA graph and PM4 are distinct settings. Actual retained backend/provider unassessed by this audit. |
| Gate-up kernel | FN weights[288,1024,4096], scales[288,8,32], A[M,4096], per-token scales[M,32], C[8M,1024] BF16; BN2/KG16/W4/S1 | P same supported gate-up geometry for1≤M≤16 | C producer lines287–324; P route dispatch lines947–1000. AST of active arithmetic subtree and FN→FP32 decoder is equal, not whole function/compiled-model proof. |
| Route masks | All selected captured slots nonzero, no within-request expert duplicates | Padding/invalid/zero routes may differ. C adds SKIP_ZERO_ROUTE; P lacks it. | Complete route inventory pins the observed claim. Captured operands do not cover padding behavior or establish future route overlap. |
| Down / other layers | C grouped down selected with minimum1; grouped up minimum24 exceeds route cap16 | P has no grouped branch and uses per-route down too | C dispatch lines1011–1126, `glm53_moe_grouped.py`; P dispatch lines947–1000. Replayed gate-up layers3/24/44 cannot qualify down, all42 layer outputs or the whole decoder. |
| Component timer | 16 launches of one cloned operand packet, external event graph, all192 captured-C baseline matches and candidate equality | A real forward changes histories/routes and includes KDA, dense/MoE, collectives, sampling and optionally draft work | Repeat16 actual archive/analysis pins below. A256MiB pressure write precedes the span; it does not make all16 launches cold. Span/16 is a diagnostic average. |

For **plain decode**, the declared default graph mapping is:

| Real requests | Captured requests / model GEMM M | Physical gate-up route slots | Slots belonging to real requests |
|---:|---:|---:|---:|
|1|1|8|8|
|2|2|16|16|
|3|4|32|24|
|4, including main+3 peers|4|32|32|

The padding row's computed routing/content is not established by our all-active
M4 capture; it must not simply be called zero. This mapping assumes the default
max-bs4 buckets survive pool/alignment filtering and the non-ragged TP4/DP1
path. Explicit1,2,3,4 buckets instead give C3 M3/24 routes. Actual current bucket
configuration is a prerequisite for a model A/B. The completed OMP static
archive has57 samples/rank, all plain DECODE, target worker, width1, non-ragged;
it observed M1/2/3/4 with those explicit buckets and **zero verify samples**.
Those sampled intervals neither cover all forwards nor join rank critical paths.

The prospective pair component uses the 0wm-derived **skip-zero-TRUE** baseline;
restored nsr2 has no skip-zero path. Direct pair equality and synthetic padding
controls therefore qualify that experimental baseline/candidate pair, not
nsr2's skip-zero-FALSE padding semantics. The all-active CPU/source comparison
does not close this difference. A/B may use the same 0wm-derived base with its
observer OFF, but that base first needs independent numerical and OMP
compatibility checks against declared production. The candidate remains
default OFF and limited to **gate-up N1024/K4096/M4**; other M and down retain
their baseline dispatch. No global kernel transpose or down promotion follows.

For **conditional uniform EAGLE**, let B be real requests and W the actual
`speculative_num_draft_tokens` verify width. Unpadded target M=B×W and route
slots=8B×W. Speculative `eagle_topk` controls draft branching; it is unrelated
to GLM's eight MoE experts/token. Steps alone do not determine a branching
tree's width. P `eagle_worker_v2.py:177–181,719,1260–1349`,
`eagle_worker_common.py:316–398,461–567`, `eagle_info.py:26–41`,
`spec_utils.py:101–128`, `spec_info.py:283–296` establish these contracts.
NEXTN normalizes to the EAGLE family in P `speculative_hook.py:43–82`; neither
DSPARK nor DFlash is implied by the name MTP.

| W | C1 target M / routes | C4 target M / routes | Relation to saved M1/M4 |
|---:|---:|---:|---|
|1|1 /8|4 /32|Array geometry only; verify/draft/cache/sampling semantics still differ.|
|2|2 /16|8 /64|Neither executed geometry is in the actual operand capture.|
|4|4 /32|16 /128|C1 has saved-C4 array shape, but four adjacent/tree tokens of one history differ from four independent requests. C4 geometry is new.|

Speculative default max-bs4 buckets are1,2,3,4; ordinary C3→M4 padding does
not apply to that default. Width mismatches can reject graph replay and fall
back to eager. Ragged verify uses an explicit token tier/compact layout, not
the uniform B×W formula (P decode runner lines1286–1319). Adaptive widths,
actual topk/steps/width, ragged enablement, accepted/output token counts and
current graph buckets all need actual bindings. W is processed target rows,
not necessarily productive accepted tokens per invocation.

The completed repeat16 component pooled warm C4 B/A means were.86486/.88667/
.91642/.97888 on ranks0–3 for short contexts and.94179/.94940/.95559/.98857
for long. C1 was mixed. These are per-rank diagnostic averages across12
layer/step cases; there is no same-forward rank join and no full-model gain.
Small effects on the slow rank overlap AA drift. The full analysis retains all
quartets, losses and empty controls without subtraction:
`results/glm53-moe-captured-route-axis-repeat16-abba-2026-10-11.json`, SHA
`6316dfbbd9c4d4930ed3c2bff480fda3492c25a0f45b82e03219fbe5e3c89e64`.
Actual root terminal SHA is
`a77861fb3cfb0d7d0cb5b67a9b6c94b0804a3151a93bc0b65f244474ed7eca11`.

`acceptance-plan.json` describes the next narrow model test with missing live
bindings left null. It proposes ordinary-sampling fixed-length initial-chat
diagnostics first, followed by natural-EOS OMP sessions as a separate check.
There is no new controller, candidate runtime, activation or implied approval.
Reuse the existing owned OMP arm's lifecycle after root binds the actual source,
launcher, quality and workload; its old ixij pins/explicit graph buckets are not
an invocation for current production.

Local reproduction to a fresh file:

```sh
python3 -B lib/bench/experiments/glm53-moe-production-transfer-v1/audit.py \
  --out /absolute/fresh-production-transfer-evidence.json
```

No whole-phase timing, model quality, physical DRAM traffic/bandwidth,
hardware roofline percentage or cause is qualified by this evidence.
