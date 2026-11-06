# MoE expert execution microbenchmark

This single-node benchmark measures the optimistic expert-execution ceiling of
the Strix Halo `gfx1151` iGPU. It is not a full model. It excludes attention,
routing, RCCL, KV-cache traffic, residuals, and normalization, and retains a
unique local expert shard for all 80 layers in device-visible LPDDR5X.

The scaffold exists to de-risk the heterogeneous-MoE serving design: dense
layers on GPUs, with routed experts expert-parallel across the four nodes.

## What it measures

For each active expert, one FFN reads these three projections:

```text
gate: 4096 x 1536
up:   4096 x 1536
down: 1536 x 4096
```

At one byte per fp8/int8 weight that is 18,874,368 bytes (18.0 MiB) per expert
per layer. The default 48-expert, 80-layer resident shard is about 67.5 GiB.
For batch `B`, the default expected number of active experts on this node is:

```text
p(touched) = 1 - (1 - 1/192)^(B*8)
active_local = round(48 * p(touched))
```

The script uses batched GEMMs with the expert dimension as the group: fused
gate+up, SiLU and multiply, then down. It reports logical weights read, median
full-step latency, effective weight bandwidth, aggregate tokens/s and the
optimistic per-user tokens/s ceiling. The `190GB/s ms` column is the ideal step
time at the node's approximate 190 GB/s sustainable LPDDR5X bandwidth.

Zero-valued, statically encoded weights are intentional. Their values do not
change GEMM traffic, and zero-initialization touches every device allocation
before timing. The benchmark counts each selected weight once; cache refills,
activation traffic, quantization conversions, and GEMM inefficiency can only
make measured time worse.

## Run on a Strix node

The Nix package uses this repo's `gfx1151` TheRock PyTorch-ROCm runtime:

```bash
nix run .#moe-expert-microbench -- --iters 7
```

The benchmark-suite entry uses the same GPU guard and metadata conventions as
the existing benches:

```bash
nix build .#benchmarks.x86_64-linux.bench-heterogeneous-moe-moe-expert-gfx1151-roofline
cat result/stdout.txt
```

It can also run in an existing PyTorch-ROCm environment:

```bash
python lib/bench/moe-expert-microbench/moe_expert_microbench.py \
  --experts 48 --layers 80 --dtype fp8_e4m3
```

On a mixed Radeon 8060S plus Radeon Pro V620 node, first identify the HIP
ordinal whose architecture is `gfx1151` (`rocminfo` and a short
`torch.cuda.get_device_name()` probe are useful), then expose only that device:

```bash
export ROCR_VISIBLE_DEVICES=0   # replace 0 with the gfx1151 KFD/HIP ordinal
export HIP_VISIBLE_DEVICES=0
python moe_expert_microbench.py --device cuda:0
```

`ROCR_VISIBLE_DEVICES` filters at the ROCr/KFD layer and
`HIP_VISIBLE_DEVICES` filters at the HIP layer; setting both avoids accidentally
benchmarking the `gfx1030` V620. The filtered device is re-numbered to
`cuda:0`. The Nix benchmark entry discovers the `gfx1151` KFD node and applies
this guard automatically.

This repo's target record uses the exact architecture override below. A native
`gfx1151` runtime normally does not need it, but it can help when the installed
ROCm stack expects an explicit target version:

```bash
export HSA_OVERRIDE_GFX_VERSION=11.5.1
```

An override cannot add missing `gfx1151` code objects. Do not use the common
`11.0.0` compatibility override for this fp8 measurement: that can select the
wrong ISA and invalidate the result.

The default fp8 resident set fits in 128 GiB unified memory only when the node
has enough free memory. Stop model servers first. A bf16 48-expert shard would
need roughly 135 GiB, so an automatic fp8-to-bf16 fallback reduces the shard to
the amount that safely fits and prints a warning. Such a fallback is a plumbing
check, not the intended 48-expert result. If native int8 batched GEMM is absent,
the int8 mode keeps int8 resident weights but measures explicit bf16 conversion
and says so in the banner.

Useful variations include:

```bash
# Force a fixed local active-expert count.
nix run .#moe-expert-microbench -- --active 12 --batch-sizes 1 8 64

# Make the statistically active calculation explicit (it is already default).
nix run .#moe-expert-microbench -- --auto-active

# Smaller allocation for a functional check.
nix run .#moe-expert-microbench -- \
  --experts 2 --layers 2 --hidden 512 --intermediate 256 --dtype bf16
```

## Interpreting the decision

`user tok/s` is a hard optimistic ceiling: the real server must add dense
compute, fabric, sampling, and scheduler overhead. If that ceiling is already
below the serving target at the relevant batch, the disaggregated-expert design
is killed by expert execution alone.

For cluster throughput, compare `4 * agg tok/s` with the required routed-token
rate and keep operating headroom. Effective bandwidth near the realistic
150--190 GB/s range says the workload is behaving like the expected LPDDR5X
roofline. If the design still meets its target there, the experiment greenlights
the weight-read side. If bandwidth is much lower, first fix the fp8 grouped-GEMM
kernel or layout; if the ideal `190GB/s ms` number itself misses the latency or
throughput target, no kernel tuning can rescue this placement.
