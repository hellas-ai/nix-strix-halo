#!/usr/bin/env python3
"""GPU qualification of opt-in decode mHC combine and rounded-BF16 RMSNorm.

Checks the complete hc_pre dispatcher against the same runtime with 0036 off,
including output flags, actual 4x4096 geometry, row cap, strided inputs, FP32
norm weights, nonfinite inputs and CUDA-graph replay after in-place mutations.
Run under the campaign cluster lock on an idle node; exits nonzero on failure.
"""
import os
os.environ['SGLANG_GLM53_MHC_COMBINE_NORM'] = '1'
os.environ['SGLANG_ROCM_TRITON_RMSNORM'] = '1'
os.environ['SGLANG_USE_AITER'] = '0'
os.environ['SGLANG_OPT_USE_TILELANG_MHC_PRE'] = '0'

import json
import statistics
import torch
from sglang.kernels.ops.layernorm import mhc
from sglang.kernels.ops.layernorm.rocm_rmsnorm import rmsnorm

torch.manual_seed(563)
dev='cuda'

def fixtures(m, h=4096, strided=False, norm_dtype=torch.bfloat16):
    x=torch.randn(m*2 if strided else m,4*h,device=dev,dtype=torch.bfloat16)
    if strided:
        x=x[::2]
    fn=torch.randn(24,4*h,device=dev,dtype=torch.float32)*0.005
    scale=torch.rand(3,device=dev,dtype=torch.float32)
    base=torch.randn(24,device=dev,dtype=torch.float32)*0.01
    weight=torch.rand(h,device=dev,dtype=norm_dtype)
    return x,fn,scale,base,weight

def call(data, enabled, eps=1e-6, with_norm=True):
    x,fn,scale,base,weight=data
    mhc._GLM53_MHC_COMBINE_NORM=enabled
    out,h_res,h_post,fused=mhc.hc_pre(
        x,fn,scale,base,4,1e-6,1e-6,20,
        out_norm_weight=weight if with_norm else None,
        out_norm_eps=eps if with_norm else None,
    )
    if with_norm and not fused and x.shape[0]:
        out=rmsnorm(out,weight,eps,torch.bfloat16)
    return out,h_res,h_post,fused

def compare(data, expect_fused, eps=1e-6, with_norm=True):
    expected=call(data,False,eps,with_norm)
    result=call(data,True,eps,with_norm)
    for got,ref in zip(result[:3],expected[:3]):
        torch.testing.assert_close(got,ref,rtol=0,atol=0,equal_nan=True)
    assert result[3]==expect_fused, (data[0].shape,result[3],expect_fused)
    return result

def timing(data,enabled):
    for _ in range(2):
        call(data,enabled)
    torch.cuda.synchronize()
    stream=torch.cuda.Stream();stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        graph=torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            call(data,enabled)
    torch.cuda.current_stream().wait_stream(stream)
    graph.replay();torch.cuda.synchronize()
    times=[]
    for _ in range(3):
        start=torch.cuda.Event(enable_timing=True);end=torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(32):
            graph.replay()
        end.record();end.synchronize()
        times.append(start.elapsed_time(end)*1000/32)
    return statistics.median(times)

for m in (1,2,3,4,8,16,32):
    data=fixtures(m)
    compare(data,True)
    compare(data,False,with_norm=False)
    print(json.dumps({'rows':m,'full_mhc_baseline_us':timing(data,False),
                      'full_mhc_fused_us':timing(data,True),'bitwise':True}),flush=True)

for dtype,eps in ((torch.float32,1e-5),(torch.bfloat16,1e-5)):
    compare(fixtures(3,norm_dtype=dtype),True,eps)
    print(f'FP32/BF16 norm weight {dtype}, eps={eps}: exact',flush=True)

# Existing empty, large-row and non-GLM geometries retain their normalization call.
for m,h in ((0,4096),(33,4096),(3,257)):
    compare(fixtures(m,h),False)
    print(f'Fallback M={m}, H={h}: exact, norm_fused=False',flush=True)

# Disable the Triton norm backend: raw combine is still exact and the caller keeps normalization.
from sglang.srt.layers import layernorm as ln
ln._use_rocm_triton_rmsnorm=False
compare(fixtures(3),False)
ln._use_rocm_triton_rmsnorm=True
print('Backend fallback preserves norm_fused=False',flush=True)

# Inputs that poison projection/Sinkhorn must retain NaN/Inf output masks.
for value in (float('inf'),-float('inf'),float('nan')):
    data=fixtures(2)
    data[0][0,17]=value
    compare(data,True)
print('Input NaN/Inf parity: exact',flush=True)

# Replay the entire dispatcher with token-strided residuals. Later calls reuse
# the captured output pointers while reading changed input and norm weights.
data=fixtures(3,strided=True,norm_dtype=torch.float32)
compare(data,True)
for _ in range(2):
    call(data,True)
stream=torch.cuda.Stream();stream.wait_stream(torch.cuda.current_stream())
with torch.cuda.stream(stream):
    graph=torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured=call(data,True)
torch.cuda.current_stream().wait_stream(stream)
pointers=tuple(t.data_ptr() for t in captured[:3])
for _ in range(3):
    data[0].mul_(0.7);data[4].add_(0.025)
    graph.replay();torch.cuda.synchronize()
    reference=call(data,False)
    for got,ref in zip(captured[:3],reference[:3]):
        torch.testing.assert_close(got,ref,rtol=0,atol=0,equal_nan=True)
    assert tuple(t.data_ptr() for t in captured[:3])==pointers
print('PASS: complete dispatch, BF16 rounding, fallbacks, nonfinite parity and strided replay',flush=True)
