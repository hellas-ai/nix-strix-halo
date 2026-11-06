# gfx1151 FP8 grouped expert kernel

`fp8_grouped_gemm.py` computes the unweighted expert FFN

```text
down(silu(x @ gate) * (x @ up))
```

for every active expert. Activations are grouped as `[G, M, H]`; resident
weights remain in multiplication-ready `[E, H, 2I]` and `[E, I, H]` layouts.
Each GEMM uses one two-dimensional Triton launch whose second grid dimension is
the active-expert group. Each program owns one `(expert, M tile, N tile)`.

## Dequantization and fusion

The safe path loads E4M3-FNUZ weights, multiplies each by its static scalar
scale in FP32, rounds the operand to BF16, and uses `tl.dot` with FP32
accumulation. The first kernel computes matching gate and up tiles together and
fuses SiLU and their product, so it writes only a BF16 `[G, M, I]`
intermediate. The down kernel consumes that intermediate and returns BF16.
BF16 or unscaled FP8 activations are accepted. A true FP8-MFMA path remains a
marked TODO until the therock gfx1151 lowering is verified.

Gate and up have independent per-expert tensor scales (`[E, 2]`); down has one
per-expert tensor scale (`[E]`). These are the normalized checkpoint
conventions documented by the parent expert server.

## gfx1151 / wave32 notes

The code has no 64-lane assumptions. Triton's `num_warps` means 32-lane waves
on gfx1151. Autotune candidates vary `BLOCK_M`, `BLOCK_N`, `BLOCK_K`, wave
count, and pipeline stages. On hardware, tune those values first, followed by
tile scheduling/grouping and AMD backend controls such as waves-per-EU. The
best choice will change with tokens per expert; production `H=4096`, `I=1536`
must be included in the tuning set.

Select it in the server with:

```bash
--compute-kernel compute:triton_fp8_grouped
```

The default remains the BF16 `torch.bmm` reference.

## Numerical test

From the repository root, on the intended therock-python environment:

```bash
ROCR_VISIBLE_DEVICES=<igpu> python pkgs/moe-expert-server/kernels/test_fp8_grouped_gemm.py
```

The standalone test quantizes small deterministic weights to E4M3-FNUZ and
compares both BF16-activation and FP8-activation Triton results with explicit
BF16 dequantization followed by `torch.bmm`. It skips cleanly if no ROCm GPU is
visible.
