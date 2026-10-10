# GLM5.3 gate/up checkpoint reconstruction

This CPU-only loader reconstructs the checkpoint bytes used by the scoped FP8
MoE loader. It does not attest the serving process's loaded weights. A baseline
component must first reproduce captured live gate/up C bit for bit before these
bytes can support the route-axis experiment.

The source contract starts at h6wrps3l5p3syz9jikv7v4wa6mykldcv. `observer-plan.json`
explicitly rebases it to the actual built 9dwlgp9bzb16p1xz0jp3bw3x59ya1v8z observer,
binding root build receipt `1ab05cf6…`. `rebase-observer-plan.py` compares all
3739→3740 Python files and reproduces the exact reviewed observer patch with
zero fuzz/offset. Only its four hook files and new helper differ; allocation,
FP8 processing, and expert weight-loader sources are identical. The baseline
plan and its CPU receipt remain separate.

The checkpoint config fixes hidden4096, intermediate2048, 288 routed experts,
dynamic FP8, and block size128×128. Each gate/up tensor is `F8_E4M3 [2048,4096]`;
each `weight_scale_inv` is `F32 [16,32]`. Seven local shard headers cover every
gate/up weight and scale on layers3/24/44 (3456 tensor descriptors); the plan
hashes those headers rather than copying them. Reading them needs 1,235,736 bytes
including the length prefixes, plus the small config and 8.4MB index.

For TP rank r in 0..3, the actual `_load_w13` takes gate rows `[512r,512(r+1))`
and up rows with the same bounds, then concatenates **gate first, up second**.
Its scale path takes rows `[4r,4(r+1))` in each projection, in the same order.
The resulting full-layer storage is:

| Storage | Shape | Element strides |
| --- | --- | --- |
| w13 FN bytes | `[288,1024,4096]` | `[4194304,4096,1]` |
| w13 scale_inv FP32 | `[288,8,32]` | `[256,32,1]` |

The regular `triton` backend differs from `triton_kernels`, which can transpose
weights. This scope excludes the latter, AITER shuffles, FP4/MXFP8, DeepGEMM,
presharded/padded loading, swapped projection order, expert-location remapping,
and offload/reload. On gfx1151 the source FNUZ predicate is false (it checks
`gfx94`); there is no FN normalization, negative-zero rewriting, reciprocal
scale conversion, or transpose in this scoped path. The DeepGEMM requant helper
returns before touching weights or scales. `get_triton_quant_info` passes the
same weight/scale objects. The GEMV addresses
`B[expert,row,k]` and `Bs[expert,row//128,k//128]` directly; scale_inv is used as
the multiplicative checkpoint scale. Copying CPU views before H2D can change
storage ownership, but uses an exact contiguous clone rather than value conversion.

The source checks execute installed `create_fp8_moe_weight_`, outer
`weight_loader`, expert mapping, `_weight_loader_impl`, `_load_w13`, block
post-load processing, and QuantInfo bodies using lazy CPU buffers. They check
all four TP ranks for weights/scales and every EP1 expert mapping. Actual-shaped
synthetic safetensors exercise all four output byte ranges, all256 FN byte
codes, bad headers, nonfinite scales, and 27 domain/source/order negatives.
They import neither torch nor a native runtime. They are source/CPU proof,
not GPU arithmetic evidence.

`probe-local-ranges.py` reads expert0 only on all12 layer/rank combinations:
50,343,936 payload bytes (~48MiB), with exact offsets and payload hashes in
`results/local-range-probes-v1.json`. Whole shard payloads were not hashed.
Header/index identity and those selected hashes do not prove that the serving
process loaded those bytes or that later checkpoint payloads cannot change.

The recorded historical launcher mapping is rank0=strix3, rank1=strix4,
rank2=strix2, rank3=strix1. Its archived `guards/glm_rank.sh` selects that order;
the kernel uses group rank, not hostname. Future replay must bind each captured
rank to the actual parent's configuration/identity proof. No live AITER,
EPLB, reload, dtype, or physical expert mapping readback is claimed here.

To load a single forward's selected expert set, use at most32 sorted unique
IDs (C4×topk8); separate forwards may have a larger union. One expert/rank needs
4,194,304 weight bytes +1024 scale bytes. The loader returns compact storage
`[selected_experts,1024,4096]` plus original IDs and range provenance. **Do not
feed original expert IDs directly to a compact buffer.** A future component
must either populate original slots in a full288-expert tensor or validate an
ID→compact-row remap without changing route/output row order. Replay from the
captured FP8 activation/scales is the first check; separately regenerating FP8
from captured BF16 requires its own quantization equivalence check.

Example local-only read (omit `--out` to retain only the printed receipt):

```sh
python3 -B reconstruct.py --plan observer-plan.json \
  --plan-sha256 05db80211232dadb02038c9fe421eebf10d4be263f28dc570284633a503ca345 \
  --layer 3 --rank 0 --experts 0,7,28 --out /absolute/fresh/output
```

Reproduce CPU checks with `python3 -B test-reconstruction.py --plan
observer-plan.json --out /absolute/fresh/receipt.json`. All source/header checks
are local reads; no GPU, fleet, lease, model requests, build, or deployment runs.
