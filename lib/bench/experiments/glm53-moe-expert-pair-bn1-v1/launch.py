"""Caller supplies GPU tensors and compiled handles; no allocation/import/readback here."""

def launch(baseline, metadata, paired, A, B, C, As, Bs, Ids, Route, Pairs=None):
    m = A.shape[0]  # CPU tensor geometry, never a GPU route value.
    assert type(m) is int and m in (1, 4), 'PAIR_M_SCOPE'
    tensors = (A, B, C, As, Bs, Ids, Route)
    shapes = ((m,4096),(288,1024,4096),(m*8,1024),(m,32),(288,8,32),(m,8),(m,8))
    dtypes = ('torch.float8_e4m3fn','torch.float8_e4m3fn','torch.bfloat16','torch.float32','torch.float32','torch.int32','torch.float32')
    assert all(tuple(t.shape)==s and str(t.dtype)==d for t,s,d in zip(tensors,shapes,dtypes,strict=True)), 'PAIR_STORAGE_CONTRACT'
    assert A.device.type == 'cuda' and all(t.device==A.device for t in tensors), 'PAIR_SAME_DEVICE'
    assert A.is_contiguous() and B.is_contiguous() and C.is_contiguous() and Bs.is_contiguous()
    assert Ids.is_contiguous() and Route.is_contiguous()
    # As may use the captured column-major scale stride; preserve both scalars.
    a_m, a_k = As.stride(0), As.stride(1)
    assert type(a_m) is type(a_k) is int and a_m > 0 and a_k > 0
    offsets = [r*a_m+k*a_k for r in range(m) for k in range(32)]
    assert len(set(offsets)) == m*32 and max(offsets) < 4096, 'PAIR_AS_STRIDE_CONTRACT'
    scalar = (1024,4096,a_m,a_k,8,False,2,16,True)
    if m == 1:
        baseline[(512,8)](A,B,C,As,Bs,Ids,Route,*scalar,num_warps=4,num_stages=1)
        return
    assert Pairs is not None and tuple(Pairs.shape)==(32,2) and str(Pairs.dtype)=='torch.int32'
    assert Pairs.device==A.device and Pairs.is_contiguous(), 'PAIR_WORKSPACE_CONTRACT'
    # Both launches use the caller's same current stream. Ids/Route and Pairs
    # must remain live and unchanged until the projection has completed.
    metadata[(1,)](Ids,Route,Pairs,num_warps=4,num_stages=1)
    paired_scalar = (*scalar[:6],1,*scalar[7:])
    paired[(1024,32)](A,B,C,As,Bs,Ids,Route,Pairs,*paired_scalar,num_warps=4,num_stages=1)
