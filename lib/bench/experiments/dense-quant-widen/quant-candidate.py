import triton
import triton.language as tl

@triton.jit
def _e4m3_to_f16_scaled(code_i8):
    # Exact E4M3FN -> FP16/256, including both NaNs and signed zero. Sign-extend first; the carry flips the
    # duplicated sign bit normally, but leaves bit 14 set for magnitudes 0x7f (FP16 NaN, rather than +/-1.875).
    # Keep this before _pin so each byte is converted once in the coalesced load layout.
    signed = code_i8.to(tl.int16)
    bits = ((signed ^ ((signed + 1) & 0x80)) << 7).to(tl.int16)
    return bits.to(tl.float16, bitcast=True)

@triton.jit
def _per_token_group_quant_8bit(
    # Pointers to inputs and output
    y_ptr,
    y_q_ptr,
    y_s_ptr,
    # Stride of input
    y_stride,
    # Columns of input
    N,
    # Avoid to divide zero
    eps,
    # Information for float8
    bit8_min,
    bit8_max,
    # Meta-parameters
    BLOCK: tl.constexpr,
):
    """A Triton-accelerated function to perform per-token-group quantization on a
    tensor.

    This function converts the tensor values into float8 values.
    """
    # Map the program id to the row of X and Y it should compute.
    g_id = tl.program_id(0)
    y_ptr += g_id * y_stride
    y_q_ptr += g_id * y_stride
    y_s_ptr += g_id

    cols = tl.arange(0, BLOCK)  # N <= BLOCK
    mask = cols < N

    y = tl.load(y_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    # Quant
    _absmax = tl.maximum(tl.max(tl.abs(y)), eps)
    y_s = _absmax / bit8_max
    y_s_inv = 1.0 / y_s
    y_q = tl.clamp(y * y_s_inv, bit8_min, bit8_max).to(tl.float8e4nv)
    y_q = _e4m3_to_f16_scaled(y_q.to(tl.int8, bitcast=True))

    tl.store(y_q_ptr + cols, y_q, mask=mask)
    tl.store(y_s_ptr, y_s)


@triton.jit
def half_probe(X, Y):
    i = tl.arange(0, 256)
    tl.store(Y + i, _e4m3_to_f16_scaled(tl.load(X + i)))
