# Fabric scatter/gather microbenchmark

This four-node benchmark measures the RCCL/RDMA cost of dispatching decode
activations to expert holders and combining the results. Each of four ranks
starts with `B` bf16 hidden states of width 4096, scatters them 4-to-4 with
`all_to_all_single`, and performs the inverse all-to-all. The default timed step
repeats that pair for 80 layers: 80 dispatches plus 80 combines.

It is not a full model. It excludes attention, routing decisions, expert GEMMs,
KV-cache traffic, scheduling, and sampling. This scaffold exists to de-risk the
heterogeneous-MoE serving design: dense layers on GPUs, with routed experts
expert-parallel across the four nodes.

## The 3 ms question

The output distinguishes two quantities that are easy to confuse:

- `80L path ms` is the sequential fabric latency experienced by every user
  token in the batch. It is the median of the slowest rank for a full 160-call
  step.
- `fabric ms/tok` is that path divided by `B`, the throughput-amortized cost
  tested against the approximate 3 ms/token budget. `3ms budget` marks this
  column `PASS` or `FAIL`.

A strict 3 ms user-latency allowance for the whole expert fabric path would
require an average all-to-all below `3000 us / 160 = 18.75 us`. Compare the
`a2a us` and `80L path ms` columns directly for that stricter requirement; batch
amortization improves throughput but does not shorten one user's dependency
chain.

`payload KiB` is the complete `[B, 4096]` bf16 activation owned by one rank.
Bandwidth excludes the local destination and counts only one-way remote payload
injected into RoCE. `rank GB/s` can be compared with the 100 GbE line rate of
12.5 GB/s per node; `4-rank GB/s` is the sum of the four simultaneous senders.

## Prerequisite: a gfx1151-capable RCCL

This is an operator prerequisite, not something the script can repair. Stock
RCCL builds commonly include `gfx1030` (suitable for the Radeon Pro V620) but
the Radeon 8060S iGPU needs a custom `librccl` built with `gfx1151` device code.
Build RCCL from the ROCm source matching the installed PyTorch/ROCm release and
include `gfx1151`, for example with the source tree's supported equivalent of:

```bash
cmake -S rccl -B rccl/build \
  -DAMDGPU_TARGETS=gfx1151 \
  -DCMAKE_INSTALL_PREFIX=/opt/rccl-gfx1151
cmake --build rccl/build --parallel
cmake --install rccl/build
```

The precise CMake option can change between ROCm releases; inspect that source
revision rather than assuming the example is universal. Make sure PyTorch
actually loads the custom library. `LD_PRELOAD` is the least ambiguous test
when a Nix or wheel runtime already supplies its own RCCL:

```bash
export LD_PRELOAD=/opt/rccl-gfx1151/lib/librccl.so
```

Confirm the loaded path with the dynamic loader or `/proc/<pid>/maps`. A run on
the V620 proves only the `gfx1030` path and is not a substitute for this test.

## Select the iGPU and configure RoCEv2

On every node, identify the HIP/KFD ordinal whose architecture is `gfx1151`,
then expose only that device. The visible device is re-numbered to `cuda:0` by
PyTorch:

```bash
export ROCR_VISIBLE_DEVICES=0   # replace 0 with the gfx1151 ordinal on this node
export HIP_VISIBLE_DEVICES=0
export HSA_OVERRIDE_GFX_VERSION=11.5.1
```

A native runtime may not require the HSA override. It cannot manufacture
missing `gfx1151` code objects, and using `11.0.0` would invalidate the fp8/iGPU
software path being de-risked.

Use the actual RoCE interface, HCA, and GID index at the site:

```bash
export NCCL_SOCKET_IFNAME=enp1s0       # rendezvous/control interface; site-specific
export GLOO_SOCKET_IFNAME=enp1s0
export NCCL_IB_HCA=mlx5                # or an exact mlx5_0-style HCA name
export NCCL_IB_DISABLE=0               # enable the verbs/RDMA transport
export NCCL_IB_GID_INDEX=3             # example only; choose the RoCEv2 GID
export NCCL_NET_GDR_LEVEL=0            # no iGPU PeerDirect: use RCCL host bounce
export NCCL_DEBUG=INFO
```

Inspect `ibv_devinfo`, `rdma link`, and the host's GID table before choosing the
HCA and GID. `NCCL_NET_GDR_LEVEL=0` is intentional for the Strix Halo iGPU path:
the ConnectX NIC does not have GPU PeerDirect to the APU, while both CPU and iGPU
memory are backed by the node's unified LPDDR5X. RCCL owns the internal pinned
host staging. The Python program must still pass GPU tensors to the NCCL backend;
copying them to ordinary CPU tensors would be invalid and would measure another
transport.

`NCCL_IB_DISABLE=0` requests RDMA, but the proof is in the logs: accept a RoCE
result only when `NCCL_DEBUG=INFO` reports a `NET/IB`/verbs data path on the
intended `mlx5` device. For a TCP baseline, rerun with:

```bash
export NCCL_IB_DISABLE=1
```

## Launch with torchrun

Use one rank per node. On `strix-1` through `strix-4`, set `NODE_RANK` to 0
through 3 respectively, then run the same command:

```bash
export NODE_RANK=0  # 0 on strix-1, 1 on strix-2, 2 on strix-3, 3 on strix-4

torchrun \
  --nnodes=4 \
  --nproc-per-node=1 \
  --node-rank="$NODE_RANK" \
  --rdzv-backend=c10d \
  --rdzv-id=fabric-scatter-gather \
  --rdzv-endpoint=strix-1:29500 \
  lib/bench/fabric-scatter-gather/fabric_scatter_gather.py \
  --batch-sizes 1 4 16 64 \
  --hidden 4096 \
  --layers 80 \
  --iters 7 \
  --dtype bf16
```

The rendezvous port must be reachable from all four nodes. Rank 0 prints the
table; every timed sample is reduced with `MAX`, so a slow node is not hidden by
rank-0 timing.

## Nix launchers

`default.nix` packages the rank program with this repo's TheRock PyTorch-ROCm
runtime. `benchmark.nix` packages the four-host `torchrun` command and carries
the distributed benchmark metadata. It deliberately does not use
`benchLib.mkBenchmark`: that helper executes one sandboxed derivation on one
builder and cannot coordinate four physical hosts.

Build the worker alone with:

```bash
nix build .#fabric-scatter-gather
```

Or, on each node, use the packaged launcher. Arguments after `--` are forwarded
to the Python benchmark:

```bash
nix run .#fabric-scatter-gather-benchmark -- \
  --node-rank "$NODE_RANK" \
  --master-addr strix-1 \
  --master-port 29500 \
  -- --iters 7 --batch-sizes 1 4 16 64
```

Stop other RCCL jobs first and use a unique rendezvous port for simultaneous
runs.

## Reading the result

The disaggregated design passes the stated throughput test only when
`fabric ms/tok` remains comfortably below 3 ms at the intended operating batch,
with logs proving the RoCE `NET/IB` path. Treat a marginal pass as a failure:
the full server must still add routing, expert compute, dense compute, and
scheduler overhead.

For interactive latency, also require `80L path ms` to fit the per-user decode
budget. A low amortized number at `B=64` cannot hide a long 160-collective
dependency chain. If TCP and RoCE results look similar, or achieved bandwidth
is implausibly low, verify the HCA/GID, lossless RoCE/PFC/ECN configuration,
MTU, NUMA placement, and custom `gfx1151` RCCL before making an architecture
decision.
