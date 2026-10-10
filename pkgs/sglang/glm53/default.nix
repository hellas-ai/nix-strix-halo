{
  lib,
  pythonPackages,
  rocmSdk,
  sglang-rocm,
  mscclpp-rocm,
  numactl,
  rdma-core,
}:

# GLM-5.3-Flash campaign runtime: sglang-rocm (same SGLang source and kernels) with extra runtime patches.
#   0001-0003  Codex's FP8 decode/prefill experiments: contiguous batch-one dense GEMV, prefill tiles, TP4 expert GEMV
#   0004       expert GEMV guard/grid for batches 1-4 (needed once decode runs more than one request)
#   0005       opt-in MSCCL++ small-message all-reduce (the DS4 v41 0090 patch rebased onto this SGLang;
#              SGLANG_DSV41_MSAR=1, see sglang/srt/distributed/device_communicators/dsv41_msar.py)
#   0006       opt-in single-launch Triton (add+)RMSNorm for ROCm without vLLM/AITER (SGLANG_ROCM_TRITON_RMSNORM=1),
#              replacing ~11 torch kernels per norm
#   0007       opt-in fused linear-attention projections under the FP8 checkpoint (SGLANG_GLM53_FUSED_QKVBFG=1): its
#              modules_to_not_convert lists the fused module names, so q/k/v/beta/f_a/g_a run as one BF16 GEMM
#   0008       opt-in lossy int8 TP4 ring all-reduce for prefill-sized messages (SGLANG_GLM53_COMPRESSED_RING=1), the
#              DS4 v41 fused compressed ring generalised to any hidden size, hooked into GroupCoordinator.all_reduce
#   0009       opt-in GC controls inside scheduler processes: SGLANG_GLM53_GC_THRESHOLD, SGLANG_GLM53_GC_LOG_SECS
#   0010       opt-in: linear-attention extend takes its token count from the CPU (SGLANG_GLM53_KDA_NOSYNC=1|check),
#              removing a device-to-host sync per layer from every eager prefill
#   0011       opt-in WMMA block-FP8 GEMV for 2..8 rows on the GLM dense shapes (SGLANG_GLM53_WMMA_GEMV=1), the DS4 v41
#              kernel with GLM's 128x128 block scales; for MTP verify and small prefills
#   0012       SGLANG_GLM53_MOE_GEMV_MAX_ROWS (default 4): rows served by the TP4 FP8 expert GEMV (0003/0004) before
#              the generic fused_moe kernel (~0.9 s for a 12-token step)
#   0013       DSA kpool target_verify on HIP (it uses the same Triton kpool helpers as decode): MTP/NEXTN verify
#   0014       opt-in FP32 router logits from a BF16 weight copy with a one-pass Triton GEMV (SGLANG_GLM53_ROUTER_GEMV=1):
#              ~27 us instead of ~60 us per MoE layer through hipBLASLt
#   0015       opt-in BF16 shadow for the dense block-FP8 projections in prefill (SGLANG_GLM53_BF16_SHADOW_MIN_M=rows):
#              a dequantised BF16 copy (~1.4 GB per rank) through hipBLASLt for chunks of at least that many rows
#   0016       opt-in block-FP8 MoE GEMM for prefill (SGLANG_GLM53_MOE_WMMA=1, SGLANG_GLM53_MOE_WMMA_BLOCK_M): FP8->FP16
#              conversion once per element before the LDS store instead of per WMMA operand fragment; same maths
#   0017       opt-in prefill mHC pre from the BF16 residual (SGLANG_GLM53_MHC_PREFILL=1): split-K WMMA projection + sum
#              of squares in one pass and hc_combine for the layer input, instead of ~10 eager FP32 torch kernels
#   0018       opt-in prefill tail merge (SGLANG_PREFILL_TAIL_MERGE_ROWS=rows): merge a small prompt tail with its last
#              full chunk, subject to KV budget checks (default off)
#   0019       opt-in one-part mHC projection (SGLANG_GLM53_MHC_SINGLE_PART=1): verify finite BF16-exact weights once,
#              omit their two zero parts, and retain the generic three-part fallback
#   0020       opt-in adaptive eager prefill (SGLANG_GLM53_ADAPTIVE_PREFILL=1): immutable 1K cache grid, 4K buffer
#              ceiling and solitary-prefill budget; 1K forwards with decoders/peers, existing continuation order
#   0030       SGLANG_GLM53_WMMA_GEMV_MAX_ROWS (default 8, at most 32): 0011's WMMA GEMV for MTP/DFlash verify batches
#              (beyond 8 rows the generic Triton block-FP8 matmul ran ~1 ms per dense projection), tiled per shape
#              SGLANG_GLM53_WMMA_GEMV_TUNED=1 enables the measured tiling and load-layout FP8 conversions
#   0031       SGLANG_GLM53_ROUTER_GEMV_MAX_ROWS (default 8, at most 32): router logits for 9..32 rows as bf16 WMMA dots
#              with FP32 accumulation and fixed-order split-K, instead of F.linear in FP32 through hipBLASLt
#   0032       opt-in expert-grouped WMMA GEMV for the routed experts (SGLANG_GLM53_MOE_GROUPED=1): verify batches of
#              SGLANG_GLM53_MOE_GROUPED_MIN_ROWS..SGLANG_GLM53_MOE_GEMV_MAX_ROWS rows stream each chosen expert once
#              with separate lower bounds for gate_up (SGLANG_GLM53_MOE_GROUPED_UP_MIN_ROWS, default 24) and
#              down (SGLANG_GLM53_MOE_GROUPED_DOWN_MIN_ROWS, default 1), preserving the faster per-slot gate_up
#   0033       opt-in sparse MLA (DSA attention) for 1..32 query tokens that does not spill on RDNA3.5
#              (SGLANG_GLM53_SPARSE_MLA_RDNA=1): decode, MTP/DFlash verify and draft steps
#   0034       SGLANG_GLM53_MOE_SKIP_ZERO_ROUTES=1 skips unused expert slots, including HIP graph padding
#   0035       SGLANG_GLM53_WMMA_PAD_WEIGHTS=1 caches unchanged FP8 weights with 256-byte row padding for K=4096;
#              avoids the 4 KiB row-stride slowdown and refreshes copies in place when weights change
#   0036       SGLANG_GLM53_MHC_COMBINE_NORM=1 combines the four mHC residual streams in one kernel at 1..32 rows;
#              fuses the following simple ROCm Triton RMSNorm, retaining the intermediate BF16 rounding
#   0037       preserve both FP8 NaN codes in the opt-in dense/grouped WMMA conversion; every finite code unchanged
#   0039       GLM prefill saves absolute radix checkpoints even with the adaptive budget disabled
#   0040       opt-in MTP verify width per running-request count for NEXTN/EAGLE (SGLANG_GLM53_MTP_VERIFY_WIDTHS="4,4,2,2"):
#              one static adaptive-spec runtime state per width (steps = width - 1, own draft/verify graphs), KV
#              reservation and pools at the widest; the DSA k-pool tail accepts a narrower verify
#   0041       speculative verify on HIP samples instead of silently going greedy (SGLANG_GLM53_HIP_SPEC_SAMPLING=0
#              restores stock): lossless chain speculative sampling for topk-1 NEXTN/EAGLE, point-mass argmax drafts
#              by default or drafts sampled from the MTP distribution with --speculative-use-rejection-sampling
#              (greedy requests keep argmax drafts)
#   0042       opt-in DFlash verify width per running-request count (SGLANG_GLM53_DFLASH_VERIFY_WIDTHS="8,4,4,2"): the
#              draft still proposes the whole block; the target verifies its first `width` tokens with a per-width
#              attention backend and graph set (KV reservation stays at the block)
#   0043       graph sampling metadata stays on the graph device; sampled NEXTN proposals agree across HIP TP
#              ranks before each forward, including the first proposal after prefill
#   0044       DFlash HIP proposals agree before target verification; HIP target sampling matches the ordinary
#              sampler's filters, with exact point-mass chain sampling for DFlash drafters without a selector
#   0045       opt-in vocabulary-parallel sampled verification (SGLANG_GLM53_HIP_PARALLEL_SPEC_SAMPLING=1): exact
#              chain acceptance followed by a tiled exponential-max residual/bonus draw; seeded requests keep
#              the original verifier's deterministic CDF trace
#   0046       opt-in live-row routing metadata at HIP EP1 (SGLANG_GLM53_LIVE_ROWS=1): padded graphs refresh the
#              capture scalar from the active width-scaled row count, preserving attention-TP local slices
#   0047       the same live-row flag also masks padding inside NEXTN's specialized MTP draft graph
#   0048       variable-width acceptance uses the sum of actual verify widths, including width switches
#   0049       HIP deterministic topk1 proposals also agree across TP before every draft/target forward
#   0051       opt-in plain decode graph for <=16K GLM pooled indexer contexts; full graph remains the fallback
#   0052       short indexer capture labels require a plain, non-draft decode runner
#   0053       chunked continuations reuse their request row without consuming new-row admission budget
#   0060       default-off host metadata diagnoses checkpoint depth and radix key alignment
#   0061       default-off plain forced-token decode reference preserves raw target logprobs
#   0063       default-off all-rank prefill geometry and completed checkpoint lifecycle trace
#   0064       complete the default-off geometry observer's unified Mamba cache lifecycle hooks
#   0065       default-off bounded row samples for packed-prefix numerical localization
let
  basePatches =
    let
      dir = ../patches;
      names = lib.sort (a: b: a < b) (
        builtins.filter (lib.hasSuffix ".patch") (builtins.attrNames (builtins.readDir dir))
      );
    in
    map (n: dir + "/${n}") names;
  base = sglang-rocm.override {
    runtimePatches = basePatches ++ [
      ./patches/0001-glm53-fp8-contiguous-decode.patch
      ./patches/0002-glm53-fp8-prefill-config.patch
      ./patches/0003-glm53-fp8-moe-gemv.patch
      ./patches/0004-glm53-fp8-moe-batch4.patch
      ./patches/0005-glm53-mscclpp-allreduce.patch
      ./patches/0006-rocm-triton-rmsnorm.patch
      ./patches/0007-glm53-fused-qkvbfg-under-fp8.patch
      ./patches/0008-glm53-compressed-ring-prefill.patch
      ./patches/0009-glm53-scheduler-gc-controls.patch
      ./patches/0010-glm53-kda-extend-no-sync.patch
      ./patches/0011-glm53-wmma-fp8-gemv-rows.patch
      ./patches/0012-glm53-moe-gemv-max-rows.patch
      ./patches/0013-glm53-dsa-kpool-verify-hip.patch
      ./patches/0014-glm53-router-gemv.patch
      ./patches/0015-glm53-bf16-shadow-prefill.patch
      ./patches/0016-glm53-moe-wmma-prefill.patch
      ./patches/0017-glm53-mhc-prefill.patch
      ./patches/0018-glm53-prefill-tail-merge.patch
      ./patches/0019-glm53-mhc-single-bf16-part.patch
      ./patches/0020-glm53-adaptive-prefill.patch
      ./patches/0030-glm53-wmma-gemv-verify-rows.patch
      ./patches/0031-glm53-router-gemv-verify-rows.patch
      ./patches/0032-glm53-moe-grouped-verify.patch
      ./patches/0033-glm53-sparse-mla-rdna.patch
      ./patches/0034-glm53-moe-skip-zero-routes.patch
      ./patches/0035-glm53-wmma-padded-weights.patch
      ./patches/0036-glm53-mhc-combine-norm.patch
      ./patches/0037-glm53-wmma-fp8-nan-carry.patch
      ./patches/0038-glm53-sampled-graph-timing.patch
      ./patches/0039-glm53-absolute-checkpoint-grid.patch
      ./patches/0040-glm53-mtp-verify-widths.patch
      ./patches/0041-glm53-hip-spec-sampling.patch
      ./patches/0042-glm53-dflash-verify-widths.patch
      ./patches/0043-glm53-sampled-draft-graph-tp.patch
      ./patches/0044-glm53-dflash-hip-sampling-tp.patch
      ./patches/0045-glm53-parallel-spec-final-sampling.patch
      ./patches/0046-glm53-live-graph-rows.patch
      ./patches/0047-glm53-live-mtp-draft-rows.patch
      ./patches/0048-glm53-actual-width-metrics.patch
      ./patches/0049-glm53-point-mass-draft-tp.patch
      ./patches/0050-glm53-runtime-prefill-cadence.patch
      ./patches/0051-glm53-indexer-context-graphs.patch
      ./patches/0052-glm53-indexer-plain-capture-guard.patch
      ./patches/0053-glm53-chunked-owned-row-admission.patch
      ./patches/0060-glm53-cache-depth-diagnostic.patch
      ./patches/0061-glm53-forced-decode-reference.patch
      ./patches/0063-glm53-prefill-geometry-trace.patch
      ./patches/0064-glm53-unified-cache-geometry-lifecycle.patch
      ../../../lib/bench/experiments/glm53-layer-input-capture-v1.patch
    ];
  };
  sitePackages = pythonPackages.python.sitePackages;
in
base.overrideAttrs (old: {
  postInstall = old.postInstall + ''
    # Prebuild the opt-in MSCCL++ small-message all-reduce (0005). libibverbs is dlopen'ed by MSCCL++; the path is pinned.
    ${rocmSdk}/bin/therock-hip-clang++ -x hip --offload-arch=gfx1151 \
      -std=c++17 -O2 -fPIC -shared -I${mscclpp-rocm}/include \
      -DMSAR_IBV_SO='"${rdma-core}/lib/libibverbs.so.1"' \
      "$out/${sitePackages}/sglang/srt/distributed/device_communicators/dsv41_msar.hip.cpp" \
      -o "$out/${sitePackages}/sglang/srt/distributed/device_communicators/libdsv41_msar.so" \
      -L${mscclpp-rocm}/lib -lmscclpp -L${rocmSdk}/lib -lamdhip64 \
      -Wl,-rpath,${mscclpp-rocm}/lib -Wl,-rpath,${rocmSdk}/lib -Wl,-rpath,${numactl}/lib -Wl,-rpath,${rdma-core}/lib
  '';
  postFixup = (old.postFixup or "") + ''
    ROCP_TOOL_LIBRARIES="" HIP_VISIBLE_DEVICES="" ROCR_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 \
      PYTHONDONTWRITEBYTECODE=1 SGLANG_GLM53_ADAPTIVE_PREFILL=0 \
      "$out/bin/sglang-python" ${../../../lib/bench/test-glm53-chunked-admission.py} \
      --source "$out/${sitePackages}/sglang"
    HIP_VISIBLE_DEVICES="" ROCR_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 \
      "$out/bin/sglang-python" ${../v41/tests/msar-dispatch-cpu.py} "$out"
    ROCP_TOOL_LIBRARIES="" HIP_VISIBLE_DEVICES="" ROCR_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 \
      "$out/bin/sglang-python" ${./tests/adaptive-prefill-cpu.py} "$out"
    ROCP_TOOL_LIBRARIES="" HIP_VISIBLE_DEVICES="" ROCR_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 \
      "$out/bin/sglang-python" ${../../../lib/bench/glm53-checkpoint-grid-cpu.py} \
      --runtime-root "$out" --expect-corrected
    ROCP_TOOL_LIBRARIES="" HIP_VISIBLE_DEVICES="" ROCR_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 \
      "$out/bin/sglang-python" ${../../../lib/bench/glm53-cache-depth-diagnostic-cpu.py} \
      --runtime-root "$out"
    ROCP_TOOL_LIBRARIES="" HIP_VISIBLE_DEVICES="" ROCR_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 \
      "$out/bin/sglang-python" ${./tests/test-forced-decode-reference.py} \
      --source "$out/${sitePackages}/sglang"
    ROCP_TOOL_LIBRARIES="" HIP_VISIBLE_DEVICES="" ROCR_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 \
      "$out/bin/sglang-python" ${./tests/test-prefill-geometry-trace.py} \
      --source "$out/${sitePackages}/sglang" \
      --checker ${../../../lib/bench/glm53-prefill-geometry-trace-check.py}
    ROCP_TOOL_LIBRARIES="" HIP_VISIBLE_DEVICES="" ROCR_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 \
      "$out/bin/sglang-python" ${./tests/test-unified-cache-geometry-lifecycle-v2.py} \
      --source "$out/${sitePackages}/sglang" \
      --patch ${./patches/0064-glm53-unified-cache-geometry-lifecycle.patch} \
      --installed
    ROCP_TOOL_LIBRARIES="" HIP_VISIBLE_DEVICES="" ROCR_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 \
      "$out/bin/sglang-python" ${./tests/test-layer-input-capture-installed.py} \
      --source "$out/${sitePackages}/sglang" \
      --plan ${../../../lib/bench/experiments/glm53-layer-input-capture-plan-v1.json}
    HIP_VISIBLE_DEVICES="" ROCR_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 TRITON_INTERPRET=1 \
      "$out/bin/sglang-python" ${./tests/spec-sampling-cpu.py}
    HIP_VISIBLE_DEVICES="" ROCR_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 TRITON_INTERPRET=1 \
      "$out/bin/sglang-python" ${./tests/graph-live-rows-cpu.py}
    HIP_VISIBLE_DEVICES="" ROCR_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 \
      "$out/bin/sglang-python" ${./tests/spec-width-metrics-cpu.py}
    HIP_VISIBLE_DEVICES="" ROCR_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 \
      "$out/bin/sglang-python" ${./tests/prefill-cadence-cpu.py}
    HIP_VISIBLE_DEVICES="" ROCR_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 \
      "$out/bin/sglang-python" ${./tests/indexer-context-graphs-cpu.py}
    HIP_VISIBLE_DEVICES="" ROCR_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 \
      "$out/bin/sglang-python" ${../../../lib/bench/glm53-graph-timing-cpu.py} --runtime-root "$out"
  '';
})
