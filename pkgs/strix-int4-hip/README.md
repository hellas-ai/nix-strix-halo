# Strix/V620 hand-HIP W4A16 MoE decode GEMV

This directory contains one HIP source and exactly two architecture kernel
entry points:

- `moe_int4_gemv_gfx1030`: 8 wave32 rows per block, four expert-sorted routing
  slots per streamed row, four independent FP32 accumulator chains, and one
  256-thread block occupancy bound. This is the wide-transaction/high-ILP V620
  path.
- `moe_int4_gemv_gfx1151`: 4 wave32 rows per block, two routing slots, two FP32
  chains, and a two-resident-block launch bound. This reduces live registers
  and exposes more independent blocks on the LPDDR5X iGPU.

The host reads `hipDeviceProp_t::gcnArchName` once while creating the context
and launches the corresponding entry point. The projection selector is
launch-uniform: the selected architecture entry point is launched once for the
fused gate/up + SiLU projection and once for the down projection. ISA selection
itself is done by the HIP fat binary/runtime.

Both paths use the same compressed-tensors representation: row-major INT32
words, eight `q + 8` nibbles per word, group size 128 on the reduction axis,
FP16 or BF16 scales, and asymmetric zero points packed across eight output
rows. One lane issues a 16-byte `uint4` weight load, four adjacent lanes cover
one group-128 unit, and a wave issues a contiguous 512-byte row transaction per
1024-value tile. Current and next weight vectors, scales, and zero points are
explicitly double-buffered in registers. There is no LDS tile and no matrix
instruction.

This follows the useful structure of llama.cpp MMVQ—physical waves own output
rows, lanes traverse quant blocks, partials stay in registers, and the result
is wave-reduced—while adapting the dequantization and expert scheduling to
W4A16 compressed-tensors. The upstream implementation is in
[`ggml/src/ggml-cuda/mmvq.cu`](https://github.com/ggml-org/llama.cpp/blob/master/ggml/src/ggml-cuda/mmvq.cu).

## Build on strix-2

From the repository root:

```sh
nix run --builders '' .#therock-rocm-env -- \
  pkgs/strix-int4-hip/build.sh
```

The script invokes the important command directly:

```sh
hipcc -O3 -std=c++17 -ffast-math -mwavefrontsize32 \
  -munsafe-fp-atomics -fPIC --shared \
  --offload-arch=gfx1030,gfx1151 \
  pkgs/strix-int4-hip/int4_moe.hip \
  -o pkgs/strix-int4-hip/libstrix_int4_moe.so
```

This produces one host shared object containing native code objects for both
targets.

## Run on strix-2

The default run builds deterministic packed tensors with the exact GLM-5.2
shape (`E=64`, `K=6144`, `I=2048`, top-8), verifies M=1 against a streaming
NumPy packed-INT32 reference, then sweeps M=1,4,8:

```sh
HIP_VISIBLE_DEVICES=0 nix run --builders '' .#therock-python-env -- \
  python pkgs/strix-int4-hip/bench.py

HIP_VISIBLE_DEVICES=1 nix run --builders '' .#therock-python-env -- \
  python pkgs/strix-int4-hip/bench.py
```

Device 0 must report `gfx1030` and
`selected host dispatch: moe_int4_gemv_gfx1030`; device 1 must report `gfx1151`
and the gfx1151 kernel.

To use the normalized tensors exported from the GLM checkpoint:

```sh
HIP_VISIBLE_DEVICES=0 nix run --builders '' .#therock-python-env -- \
  python pkgs/strix-int4-hip/bench.py \
  --weights /data/glm52-int4-npy --storage bf16 \
  --json v620-int4-hip.json

HIP_VISIBLE_DEVICES=1 nix run --builders '' .#therock-python-env -- \
  python pkgs/strix-int4-hip/bench.py \
  --weights /data/glm52-int4-npy --storage bf16 \
  --json igpu-int4-hip.json
```

The directory must contain these C-contiguous arrays:

| file | dtype | shape |
| --- | --- | --- |
| `w1_packed.npy` | int32 | `[64, 4096, 768]` |
| `w1_scale.npy` | uint16 bits | `[64, 4096, 48]` |
| `w1_zero.npy` | int32 | `[64, 512, 48]` |
| `w2_packed.npy` | int32 | `[64, 6144, 256]` |
| `w2_scale.npy` | uint16 bits | `[64, 6144, 16]` |
| `w2_zero.npy` | int32 | `[64, 768, 16]` |

For a BF16 PyTorch tensor, export raw storage with
`tensor.contiguous().view(torch.uint16).cpu().numpy()` before `numpy.save`.
The packed and zero-point tensors are the native contiguous `torch.int32`
arrays. A `metadata.json` containing `{"storage":"bf16"}` can replace the
explicit `--storage bf16`.

The headline `GB/s` column is:

```text
active unique experts * (3 * I * K / 2 stored INT4 bytes) / elapsed time
```

That matches the effective stored-weight definition used by the adjacent
Triton benchmark. The timed region contains output clear, gate/up GEMV, SiLU,
down GEMV, and routed FP32 atomic reduction; weight upload and token sorting are
outside it. `stream GB/s` additionally includes group scales and packed zero
points and uses scheduled expert blocks, making traffic amplification visible.
The final columns report the measured ratio to 155 GB/s and 334 GB/s; they are
computed results, not target claims.
