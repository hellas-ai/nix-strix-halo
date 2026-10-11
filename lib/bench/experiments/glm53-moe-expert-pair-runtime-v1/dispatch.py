"""Default-off, metadata-only gate for the fixed M4 paired expert kernel."""
import os


def parse_flag(value):
    if value not in ('0', '1'):
        raise ValueError('SGLANG_GLM53_MOE_EXPERT_PAIR requires 0 or 1')
    return value == '1'


ENABLED = parse_flag(os.environ.get('SGLANG_GLM53_MOE_EXPERT_PAIR', '0'))


def eligible(A, B, C, As, Bs, Ids, Route, n, k, kg, top_k, mul_route, skip):
    if (n, k, kg, top_k) != (1024, 4096, 16, 8) or mul_route is not False or skip is not True:
        return False
    tensors = (A, B, C, As, Bs, Ids, Route)
    shapes = ((4,4096), (288,1024,4096), (32,1024), (4,32), (288,8,32), (4,8), (4,8))
    dtypes = ('torch.float8_e4m3fn', 'torch.float8_e4m3fn', 'torch.bfloat16',
              'torch.float32', 'torch.float32', 'torch.int32', 'torch.float32')
    if not all(tuple(t.shape) == s and str(t.dtype) == d for t,s,d in zip(tensors,shapes,dtypes,strict=True)):
        return False
    if A.device.type != 'cuda' or not all(t.device == A.device for t in tensors):
        return False
    if not all(t.is_contiguous() for t in (A, B, C, Bs, Ids, Route)):
        return False
    a_m, a_k = As.stride(0), As.stride(1)
    if type(a_m) is not int or type(a_k) is not int or a_m <= 0 or a_k <= 0:
        return False
    offsets = [r*a_m + g*a_k for r in range(4) for g in range(32)]
    return len(set(offsets)) == 128 and max(offsets) < 4096


def try_launch(baseline, A, B, C, As, Bs, Ids, Route,
               n, k, kg, top_k, mul_route, skip, observer_enabled):
    if not ENABLED or observer_enabled or not eligible(A,B,C,As,Bs,Ids,Route,n,k,kg,top_k,mul_route,skip):
        return False
    # Only eligible calls import the JIT module or allocate device storage.
    import torch
    from . import glm53_moe_expert_pair_kernels as kernels
    from .glm53_moe_expert_pair_launch import launch
    pairs = torch.empty((32,2), dtype=torch.int32, device=A.device)
    assert pairs.untyped_storage().data_ptr() not in {
        t.untyped_storage().data_ptr() for t in (A,B,C,As,Bs,Ids,Route)
    }, 'PAIR_FRESH_NONALIAS_WORKSPACE'
    launch(baseline, kernels.pair_original_routes32, kernels._gfx1151_fp8_moe_gemv_pair2,
           A,B,C,As,Bs,Ids,Route,pairs)
    # PyTorch's stream-aware allocator protects this temporary after release;
    # captured allocations are retained by the graph's private pool. No sync.
    pairs.record_stream(torch.cuda.current_stream(A.device))
    return True
