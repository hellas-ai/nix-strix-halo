import triton
import triton.language as tl


@triton.jit
def decoder_bits(X, Y, WIDEN: tl.constexpr):
    offsets = tl.arange(0, 256)
    value = WIDEN(tl.load(X + offsets))
    tl.store(Y + offsets, value.to(tl.int32, bitcast=True))
