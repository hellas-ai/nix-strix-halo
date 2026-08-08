import torch, triton, triton.language as tl
@triton.jit
def add_k(x_ptr, y_ptr, o_ptr, n, BLOCK: tl.constexpr):
    pid=tl.program_id(0); offs=pid*BLOCK+tl.arange(0,BLOCK); m=offs<n
    tl.store(o_ptr+offs, tl.load(x_ptr+offs,mask=m)+tl.load(y_ptr+offs,mask=m), mask=m)
d='cuda:1'; x=torch.randn(4096,device=d); y=torch.randn(4096,device=d); o=torch.empty_like(x)
add_k[(4,)](x,y,o,4096,BLOCK=1024); torch.cuda.synchronize(d)
print("TRITON JIT OK on iGPU:", torch.allclose(o,x+y))
