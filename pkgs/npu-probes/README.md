# XDNA2 NPU probes

These are hardware probes for `strix-2`; neither result is claimed from the
build host.  `reference/` is the working strix-fantasy prior art and is not
modified.

## Probe 1: RoCE RDMA directly into an XRT `host_only` BO

`rdma_to_npu_bo.cpp` answers three ordered questions:

1. Can `mlx5_0` register the mapped address of an XDNA `host_only` BO with
   `ibv_reg_mr()`?
2. Can an RC RDMA write put the expected bytes in that same BO, followed by
   `XCL_BO_SYNC_BO_TO_DEVICE`, without a GPU copy?
3. What payload bandwidth reaches the BO, and how does it compare with the
   prior approximately 31.6 GB/s GPU/NPU `host_only` staging result?

It uses RDMA CM and the RoCE IP route, as `ib_send_bw -R` does.  There is no
NCCL/RCCL environment and no HIP dependency.  On `strix-2`, binding
`192.168.25.102` selects the `mlx5_0` RoCEv2 address associated with GID index
3.  The GID is deliberately not hard-coded in verbs QP attributes: RDMA CM
derives it from the supplied source/destination IPs.

### Build on each host

From this checkout on `strix-2` (and on `strix-1` for the writer binary):

```bash
cd /tmp/wt-probes

XRT_ROOT="$(nix build --no-link --print-out-paths .#xrt-amdxdna)"
RDMA_ROOT="$(nix build --no-link --print-out-paths '.#rdma-core-usb4^out')"
RDMA_DEV="$(nix build --no-link --print-out-paths '.#rdma-core-usb4^dev')"
UUID_DEV="$(nix build --no-link --print-out-paths 'nixpkgs#util-linux^dev')"
CXX_ROOT="$(nix build --no-link --print-out-paths nixpkgs#gcc)"

XILINX_XRT="$XRT_ROOT" \
RDMA_ROOT="$RDMA_ROOT" \
RDMA_INCLUDE="$RDMA_DEV/include" \
UUID_INCLUDE="$UUID_DEV/include" \
CXX="$CXX_ROOT/bin/g++" \
  pkgs/npu-probes/build.sh
```

`build.sh` accepts both XRT layouts used by this work: `${XILINX_XRT}/include`
and the current Nix `${XILINX_XRT}/opt/xilinx/xrt/include`.  `RDMA_INCLUDE`,
`RDMA_ROOT`, and `UUID_INCLUDE` are overrides for Nix's split development
outputs; on a conventional distribution with system development headers, only
`XILINX_XRT` is normally needed.

### Real two-node run

First start the BO owner on `strix-2`:

```bash
cd /tmp/wt-probes
pkgs/npu-probes/rdma_to_npu_bo server \
  --listen 192.168.25.102 --port 7471 --device 0 --bytes 67108864 \
  | tee /tmp/rdma-npu-server.log
```

The server prints `listening=...` and waits.  Registration occurs only after a
client connects because the MR must use the protection domain belonging to the
resolved `mlx5_0` connection.

Then run the writer on `strix-1`; RDMA CM chooses its RoCE source address from
the route.  Add `--source <strix-1-RoCE-IP>` if that host has an ambiguous
route:

```bash
cd /tmp/wt-probes
pkgs/npu-probes/rdma_to_npu_bo client \
  --connect 192.168.25.102 --port 7471 --iterations 16 \
  | tee /tmp/rdma-npu-client.log
```

A single-host first milestone uses the same commands in two `strix-2`
terminals.  In the client command, add `--source 192.168.25.102`.  Treat that
as a memory-registration/integrity smoke test, not a two-node link-bandwidth
measurement.

The decisive output is:

```text
# strix-2/server
ibv_reg_mr=SUCCESS lkey=0x... rkey=0x...
rdma_route device=mlx5_0 port=1 global=1 sgid_index=3
xrt_sync_to_device=SUCCESS
integrity=PASS errors=0 first=0x... last=0x...
VERDICT rdma_into_xrt_host_only_bo=PASS

# strix-1/client
rdma_write bytes=67108864 iterations=16 seconds=... latency_us_per_write=... GBps=... GiBps=... Gbitps=...
comparison_host_only_staging_GBps=31.600 ratio=...
writer_completion=PASS
```

`ibv_reg_mr=FAILED errno=...` is itself the first headline result.  If it
succeeds, `integrity=PASS` is the second.  The client `GBps` and
`comparison_host_only_staging_GBps` fields are the quantitative third result.
For orientation only, a 27 Gbit/s RoCE result is about 3.375 GB/s and about
0.107 of 31.6 GB/s; the probe reports the actual values.

This pure XRT/verbs program proves that NIC-registered memory and an XRT
`host_only` BO can be the same allocation and that XRT accepts the post-RDMA
sync.  It does **not** launch an AIE passthrough kernel, so it does not by itself
prove an AIE core consumed the bytes.  If that stronger check is needed, the
next human step is to feed this BO to the already-working passthrough xclbin
from `reference/xrt_bo_hip_npu_passthrough.hip`; no GPU fill or GPU verify is
needed.

## Probe 2: streamed W8A8 cost for MTP draft GEMMs

`mtp_draft_w8a8.py` adapts the IRON topology and completion timing from
`reference/jit_w8_scaled_raw_broadcast.py` to these GEMMs:

| name | M sweep | K | N | streamed weights | tiles/column at 8 columns |
|---|---:|---:|---:|---:|---:|
| `eh_proj` | 1, 4, 8, 16 | 12288 | 6144 | 72 MiB | 576 |
| `ffn_up` | 1, 4, 8, 16 | 6144 | 2048 | 12 MiB | 96 |
| `ffn_down` | 1, 4, 8, 16 | 2048 | 6144 | 12 MiB | 96 |

The AIE helper is embedded in the Python file so the probe is self-contained.
It performs int8 by int8 MACs into int32 partials and models the BF16 scale
application for exact (non-pow2-rounded) activation scales combined with
pow2/E8M0 weight scales.  Crucially, it uses separate `aie::mul` and
`aie::add`; it contains no `mac_elem_64_conf` call.  `M=1,4,8` use the minimum
8-row AIE tile, and `M=16` uses two row blocks.  Reported useful TOPS use the
requested M, so padding is not hidden.

### Toolchain and pyxrt environment on `strix-2`

Build the in-repo toolchain, then use the same Python 3.12 `npu-env` that ran
the strix-fantasy `jit_*.py` references.  That environment is the
human-supplied runtime piece: it must expose the `pyxrt` extension built with
the XRT/XDNA runtime.  The following is the complete setup, assuming the prior
environment is at `~/strix-fantasy/npu-env`:

```bash
cd /tmp/wt-probes
nix build .#mlir-aie-env

MLIR_AIE_ENV="$(nix build --no-link --print-out-paths .#mlir-aie-env)"
XRT_ROOT="$(nix build --no-link --print-out-paths .#xrt-amdxdna)"
NPU_ENV="${NPU_ENV:-$HOME/strix-fantasy/npu-env}"
if [[ -d "$XRT_ROOT/opt/xilinx/xrt" ]]; then
  XRT_PREFIX="$XRT_ROOT/opt/xilinx/xrt"
else
  XRT_PREFIX="$XRT_ROOT"
fi

export PATH="$MLIR_AIE_ENV/bin:$PATH"
export PEANO_INSTALL_DIR="$MLIR_AIE_ENV/lib/python3.12/site-packages/llvm-aie"
export MLIR_AIE_INSTALL_DIR="$MLIR_AIE_ENV/lib/python3.12/site-packages/mlir_aie"
export XILINX_XRT="$XRT_PREFIX"
export PYTHONPATH="$MLIR_AIE_ENV/lib/python3.12/site-packages:$XRT_PREFIX/python${PYTHONPATH:+:$PYTHONPATH}"
export LD_LIBRARY_PATH="$XRT_PREFIX/lib:$XRT_ROOT/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

"$NPU_ENV/bin/python" -c \
  'import pyxrt, aie.iron; print("pyxrt:", pyxrt.__file__); print("aie.iron:", aie.iron.__file__)'
```

If `npu-env` is elsewhere, set `NPU_ENV` to its absolute path.  Do not proceed
until both imports pass.  `pyxrt` must match that interpreter's Python ABI—the
reason to reuse the already-working strix-fantasy environment.  If its
ABI-matched `pyxrt` lives in a different XRT Python directory, prepend that
directory to `PYTHONPATH`; this repository packages the compiler and XRT
runtime, but this sandbox could not validate the machine's local pyxrt
placement or `/dev/accel/accel0` access.

Run the complete sweep:

```bash
"$NPU_ENV/bin/python" pkgs/npu-probes/mtp_draft_w8a8.py \
  --shapes eh_proj,ffn_up,ffn_down --m-values 1,4,8,16 \
  --cols 8 --fifo-depth 1 --iters 5 \
  | tee /tmp/mtp-draft-w8a8.csv
```

To make the usefulness comparison explicit, rerun with the measured main-model
GPU time per token, in microseconds:

```bash
GPU_TOKEN_US=1000  # replace with the concurrent main-model measurement
"$NPU_ENV/bin/python" pkgs/npu-probes/mtp_draft_w8a8.py \
  --shapes eh_proj,ffn_up,ffn_down --m-values 1,4,8,16 \
  --cols 8 --fifo-depth 1 --iters 5 --gpu-token-us "$GPU_TOKEN_US" \
  | tee /tmp/mtp-draft-w8a8-vs-gpu.csv
```

The metadata lines confirm `W8A8_int8xint8_int32`, E8M0 weight scales, exact
activation scales, explicit mul/add, and streamed weight residency.  Each CSV
row then reports:

```text
shape,M,K,N,padded_M,weight_MiB,tiles_per_col,first_wall_s,first_npu_us,warm_wall_us_median,warm_npu_us_median,warm_npu_us_min,warm_npu_us_max,useful_TOPS,weight_GBps,cost_gate
```

The two numbers to use are `warm_npu_us_median` (per-GEMM NPU latency) and
`useful_TOPS = 2*M*K*N / median_npu_seconds / 1e12`.  The final
`draft_partial_summary` adds the three median GEMM costs at each M and labels
the sum `BELOW_GPU_TOKEN` or `ABOVE_GPU_TOKEN` when `--gpu-token-us` is given.

This is a feasibility lower bound for the named GEMMs, not a full or
accuracy-checked MTP implementation.  The 96 MiB of weights are streamed for
each partial draft pass; activations/scales are local, output is retained only
to prevent dead-code removal, and attention, normalization, nonlinearities,
the rest of the transformer block, `shared_head` (6144 to 154880), host launch
contention, and simultaneous GPU traffic are not included.  Therefore
`ABOVE_GPU_TOKEN` rejects the proposal for these shapes, while
`BELOW_GPU_TOKEN` only justifies a fuller concurrent prototype—it does not by
itself prove end-to-end speculative-decoding benefit.
