# Serving GLM-5.3-Flash on Strix Halo

`glm53-serve` runs one tensor-parallel rank of GLM-5.3-Flash per Strix Halo
node (gfx1151), using `sglang-glm53-rocm`: SGLang with the GLM-5.3 patch series
in `pkgs/sglang/glm53/patches`, built against TheRock ROCm 10.2. The default
layout is TP=4 across four nodes with one GPU per node. `GLM_NNODES=2` selects
TP=2.

## Checkpoint

The launcher expects a local snapshot of the official FP8 checkpoint
(`GLM_MODEL_VARIANT=fp8`, the default) or the community AWQ W4A16 checkpoint
(`GLM_MODEL_VARIANT=awq`). The snapshot directory must contain
`_staging/verified.json` with the pinned revision, total bytes and file list.
The launcher refuses to start if the files on disk do not match. To pin a
different verified checkpoint of the same architecture, set
`GLM_MODEL_REVISION`, `GLM_MODEL_BYTES` and `GLM_MODEL_FILES`.

Let the model config select `compressed-tensors`. Do not override it with
`--quantization awq`, which names a different checkpoint layout.

## Running a rank

```bash
# On every node; RANK is 0..3 and differs per node.
export GLM_MODEL_PATH=/models/GLM-5.3-Flash-FP8   # default /models/<checkpoint>
export GLM_DIST_ADDR=rank0.example:50000          # rank 0 HOST:PORT, required
export GLM_FABRIC_IFNAME=fabric0                  # RoCE / rendezvous interface
nix run .#glm53-serve -- "$RANK"
```

Transport is chosen with `GLM_TRANSPORT`:

| `GLM_TRANSPORT` | Requires | Notes |
|---|---|---|
| `roce` (default) | `GLM_FABRIC_IFNAME` | Uses the single RDMA device behind that interface. `NCCL_IB_TC` defaults to 106 (DSCP 26 + ECT(0)) for a lossless switch queue. |
| `tcp` | (none) | Socket transport, for comparison runs. |
| `usb4-tp2pp2` | `GLM_LAN_IFNAME`, `GLM_USB4_HCAS`, `GLM_USB4_PREFLIGHT` | TP2 x PP2 over USB4 RDMA links. `GLM_USB4_HCAS` lists this node's cabled links, e.g. `usb4_rdma0:1,usb4_rdma1:1`. |

`NCCL_SOCKET_IFNAME`/`GLOO_SOCKET_IFNAME` default to `GLM_FABRIC_IFNAME` when
it is set. The optional MSCCL++ small-message all-reduce
(`SGLANG_DSV41_MSAR=1`) uses `SGLANG_DSV41_MSAR_IFNAME`, or else the first
`NCCL_SOCKET_IFNAME` entry.

Other useful knobs: `GLM_CONTEXT_LENGTH`, `GLM_MAX_TOTAL_TOKENS`,
`GLM_MAX_REQUESTS`, `GLM_PREFILL_CHUNK`, `GLM_MEMORY_FRACTION`,
`GLM_RADIX_CACHE`, `GLM_CUDA_GRAPH`, `GLM_SERVED_MODEL_NAME` and `GLM_PORT`
(default 30000, bound to 127.0.0.1). Extra arguments after `RANK` go straight
to `sglang serve`.

Each rank keeps its Triton, AITER and SGLang JIT caches under
`$XDG_CACHE_HOME/glm53/<hostname>/<runtime>`, so different runtimes never share
compiled artifacts. `glm53-serve` stages the packaged offline-compiled WMMA
kernels into that cache first (`GLM_AOT=0` disables this; see
`pkgs/sglang/glm53/aot/README.md`).

A listening port does not mean the model is ready. Check `/health` on rank 0
after weights load.

## Defaults and their reasons

- AITER stays disabled (`SGLANG_USE_AITER=0`). CDNA-only MXFP4 kernels, NVIDIA
  Marlin and FP8 attention defaults do not apply to gfx1151.
- The mHC TileLang paths are disabled in favour of the Triton/torch paths.
- The fused JIT grouped top-k router is used because it has stable tie order;
  `torch.topk(sorted=False)` changes expert order on identical scores.
- Prefix sharing uses complete packed-index pages and complete prefill chunks
  (`SGLANG_DSA_PREFIX_SHARING_CHUNK=1`). Partial chunks can carry different
  hybrid-state rounding from an earlier request.
- The GLM-5.3 kernels (`SGLANG_GLM53_*`) are on by default in `glm53-serve`.
  Each is described in its patch under `pkgs/sglang/glm53/patches`.

## Checks

`lib/bench/glm53-*.py` contains API, cache-boundary, consistency and kernel
checks. Run them against an otherwise idle server; for example
`python3 lib/bench/glm53-cache-boundaries.py` with radix caching and
1024-token chunked prefill requires exact agreement between cached and fresh
output. The package build also runs the CPU tests in
`pkgs/sglang/glm53/tests`.

See the [performance audit](glm53-performance-audit.md) for the decode
roofline analysis.
