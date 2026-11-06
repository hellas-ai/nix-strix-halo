# Heterogeneous-MoE expert server (M1)

This directory is the standalone sparse-expert half of the serving design. It
has no SGLang import or runtime dependency. One process on each Strix Halo node
holds 48 global experts for every routed MoE layer on the `gfx1151` iGPU:

| Expert rank | Global expert IDs | Intended device |
| ---: | --- | --- |
| 0 | `[0, 48)` | node 0 Radeon 8060S |
| 1 | `[48, 96)` | node 1 Radeon 8060S |
| 2 | `[96, 144)` | node 2 Radeon 8060S |
| 3 | `[144, 192)` | node 3 Radeon 8060S |

On the Gloo reference transport the tensor payload is exactly
`hidden_states[T, 4096]`, `topk_ids[T, k]`, and `topk_weights[T, k]`. The
transport envelope additionally carries `layer_id` and `request_id`: a single
per-node process owns 80 distinct copies of its expert shard, so it must know
which layer's weights to use. Each server returns its already route-weighted
local partial `[T, 4096]`. Combining the four partials by summation
reconstructs the sparse routed-expert result. The production RCCL/RDMA
transport instead uses the deduplicated v2 wire format (one hidden row per
unique (destination, token) pair plus per-assignment metadata) described in
[`RDMA_TRANSPORT.md`](./RDMA_TRANSPORT.md).

## Compute seam

[`compute.py`](./compute.py) contains the required single compute entry point:

```python
grouped_expert_ffn(
    x,                 # [T, hidden]
    expert_ids,        # global [T, k]
    weights,           # router weights [T, k]
    layer_weights,     # this node's contiguous ExpertLayerWeights
    kernel=None,       # optional GroupedExpertKernel
) -> partial_output    # [T, hidden]
```

The default `bf16_grouped_bmm` implementation packs assignments by expert and
executes gate/up and down with two `torch.bmm` calls. If weights are resident
in fp8 it explicitly dequantizes only the active experts first. This is a
correctness fallback. PyTorch-ROCm does not provide the required native fp8
grouped `bmm`/`baddbmm` path.

A production Triton or hipBLASLt implementation is supplied with
`--compute-kernel MODULE:OBJECT`. The object follows `GroupedExpertKernel`: it
receives assignment rows `[A, H]`, zero-based local expert IDs `[A]`, and
`ExpertLayerWeights`, then returns unweighted `[A, H]` assignment results in
the same order. It must apply the static scales in the weight object. Routing
weight multiplication and token reduction deliberately remain in
`grouped_expert_ffn`.

The dtype resolver mirrors
`lib/bench/moe-expert-microbench/moe_expert_microbench.py`: it prefers
`torch.float8_e4m3fnuz`, then `torch.float8_e4m3fn`, and warns before falling
back to bf16. Unlike the benchmark, the server never silently reduces the
number of experts to make a bf16 fallback fit; doing so would corrupt routing.
It fails its memory-budget check instead. The intended 48-expert, 80-layer fp8
shard is about 67.5 GiB; bf16 is about 135 GiB.

## Normalized checkpoint layout

Pass `--weights-dir /path/to/expert-shards`. It must contain one file per
layer, named `layer_000.pt` through `layer_079.pt`. Each is a dictionary saved
with `torch.save`:

```python
{
    "gate_up": Tensor[E, 4096, 3072],
    "down": Tensor[E, 1536, 4096],
    "gate_up_scale": Tensor[E, 2],  # optional fp32; gate then up
    "down_scale": Tensor[E],        # optional fp32
}
```

`E` may be the node-local 48 (the file is already sharded) or all 192 (the
loader slices it using `--expert-rank`). Shapes use the multiplication-ready
layout, not the common checkpoint `[out, in]` layout. A checkpoint conversion
step must therefore transpose the model's gate/up/down tensors and concatenate
gate and up on the output dimension. Scale values dequantize as
`bf16_value = fp8_value * scale`; gate and up have independent per-expert,
per-tensor scales.

If bf16 source tensors are loaded with fp8 storage selected, the scaffold
computes static scales and quantizes them. Pre-quantized fp8 files are strongly
preferred because converting a full shard at startup needs substantial
temporary memory.

## Package and launch

The root flake exports the wrapper in `default.nix`:

```bash
nix build .#moe-expert-server
```

Select only the `gfx1151` device on every node. The HIP-visible device becomes
`cuda:0` in PyTorch:

```bash
export ROCR_VISIBLE_DEVICES=0  # replace with this node's gfx1151 ordinal
export HIP_VISIBLE_DEVICES=0
export HSA_OVERRIDE_GFX_VERSION=11.5.1
```

The production topology will use one expert server and one dense SGLang rank
per node. With a shared eight-rank reference process group, reserve ranks 0--3
for dense clients and ranks 4--7 for the four servers. On server node `N`, set
`EXPERT_RANK=N` and `RANK=4+N`; all processes must share `MASTER_ADDR`,
`MASTER_PORT`, and `WORLD_SIZE=8`:

```bash
export EXPERT_RANK=0  # 0, 1, 2, or 3 on the corresponding node
export RANK=4         # 4 + EXPERT_RANK
export WORLD_SIZE=8
export MASTER_ADDR=strix-1
export MASTER_PORT=29600

nix run .#moe-expert-server -- \
  --transport torch-distributed \
  --dist-backend gloo \
  --server-rank "$RANK" \
  --weights-dir /srv/model/expert-shards \
  --expert-rank "$EXPERT_RANK" \
  --device cuda:0
```

The Gloo transport stages float32 CPU payloads and serializes requests. It is
for correctness and integration bring-up, not throughput. All ranks in its
process group must be launched; the paired client helper is
`TorchDistributedTransport.request()`.

The production command selects `--transport rccl-rdma`. It uses packed,
variable-split RCCL `all_to_all_single` dispatch and an inverse combine over the
validated aws-ofi-nccl/libfabric verbs path. See
[`RDMA_TRANSPORT.md`](./RDMA_TRANSPORT.md) for the eight-rank dense/server
layout, exact environment, launch commands, and hardware correctness test.
NIC/HCA/GID selection and host bounce remain RCCL/OFI policy; raw ibverbs is not
part of this server.

Important arguments are:

| Argument | Default | Meaning |
| --- | ---: | --- |
| `--expert-rank` | `EXPERT_RANK` or `0` | Contiguous shard index |
| `--expert-world-size` | `4` | Number of expert holders |
| `--experts-per-node` | `48` | Resident experts per layer |
| `--layers` | `80` | Number of resident layer shards |
| `--hidden` | `4096` | Model hidden width |
| `--intermediate` | `1536` | Sparse expert intermediate width |
| `--storage-dtype` | `auto` | Prefer fp8, or force `fp8_e4m3`/`bf16` |
| `--compute-kernel` | unset | `MODULE:OBJECT` grouped-GEMM hook |
| `--transport` | `torch-distributed` | Reference Gloo or production `rccl-rdma` |
| `--rdma-server-ranks` | inferred | RCCL server ranks in placement-node order |
| `--rdma-timeout-ms` | `30000` | RCCL process-group/dispatch timeout |

`--synthetic` replaces `--weights-dir` for deliberately small plumbing runs.
Do not start the defaults with synthetic weights: they allocate the complete
model-sized resident set.

## CPU correctness test

The package has a no-GPU end-to-end test. It spawns a two-rank loopback Gloo
group, sends a request through `TorchDistributedTransport`, runs a tiny server
shard, and compares its partial result with an independent token-by-token
implementation:

```bash
nix run .#moe-expert-server -- --reference-correctness
```

The expected final line starts with `PASS`. This checks framing, layer
selection, local-expert masking, routing weights, and the bf16 grouped-BMM
fallback. It does not test ROCm, fp8, RCCL, RoCE, or performance.

## Remaining production work

- The fp8 grouped-GEMM kernel is a `GroupedExpertKernel` hook.
- Raw ibverbs and NIC registration intentionally remain owned by RCCL/OFI.
- SGLang lifecycle wiring is M2 under `pkgs/sglang/graft/remote-ep/`.
