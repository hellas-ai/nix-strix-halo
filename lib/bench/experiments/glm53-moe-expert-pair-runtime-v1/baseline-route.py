def invoke_fused_moe_kernel():
    if _gfx1151_fp8_widen.value and use_fp8_w8a8 and (A.dtype == B.dtype == torch.float8_e4m3fn) and (block_shape == [128, 128]) and (B.shape[0] == 288) and (tuple(B.shape[1:]) in {(1024, 4096), (4096, 512)}) and (topk_ids.ndim == 2) and (1 <= topk_ids.shape[0] <= _GLM53_MOE_GEMV_MAX_ROWS) and (topk_ids.shape[1] == 8) and (top_k in (1, 8)) and (A.shape[0] * top_k == topk_ids.numel()) and (C.numel() == topk_ids.numel() * B.shape[1]) and (C.dtype == torch.bfloat16) and (compute_type == tl.bfloat16) and A.is_contiguous() and B.is_contiguous() and C.is_contiguous() and B_scale.is_contiguous() and (B_scale.dtype == torch.float32) and (A_scale.dtype == torch.float32) and topk_ids.is_contiguous() and topk_weights.is_contiguous() and (bias is None) and (B_zp is None) and (not any((no_combine, a_use_tma, b_use_tma, c_sorted, fuse_sum_all_reduce, fuse_add_to_output, mask_output, lora_preserve_base, fuse_swiglu, swap_ab))):
        n, k = B.shape[1:]
        groups = k // 128
        kg = min(16, groups & -groups)
        if _glm53_moe_operands.ENABLED:
            _glm53_moe_operands.before_kernel(A, A_scale, B, B_scale, C, topk_ids, topk_weights, top_k, mul_routed_weight, block_shape, n, k, kg, 2, _GLM53_MOE_SKIP_ZERO_ROUTES)
        _gfx1151_fp8_moe_gemv[n // 2, topk_ids.numel()](A, B, C, A_scale, B_scale, topk_ids, topk_weights, n, k, A_scale.stride(0), A_scale.stride(1), top_k, mul_routed_weight, 2, kg, _GLM53_MOE_SKIP_ZERO_ROUTES, num_warps=4, num_stages=1)
        if _glm53_moe_operands.ENABLED:
            _glm53_moe_operands.after_kernel(C, top_k, mul_routed_weight)
        return
