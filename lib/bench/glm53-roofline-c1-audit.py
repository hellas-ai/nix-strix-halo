#!/usr/bin/env python3
"""Offline TP4/C1 useful-byte audit. Does not access GPU or running services."""
import collections
import gzip
import json
import math
import re
import statistics
import subprocess
from fractions import Fraction
from pathlib import Path

import importlib.util
_HELPER = Path(__file__).with_name('glm53-roofline-evidence.py')
_spec = importlib.util.spec_from_file_location('glm53_roofline_evidence', _HELPER)
_evidence = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_evidence)
G, S, OUT, EVIDENCE = _evidence.audit_inputs('c1')
D = G/'codex/roofline-audit'
raw = json.loads(subprocess.check_output(['zstd', '-dc', str(D/'checkpoint-headers.json.zst')]))
cfg = raw['config']['text_config']
H = raw['headers']
sizes = {'BF16':2, 'F16':2, 'F32':4, 'F8_E4M3':1, 'I32':4, 'I64':8, 'U8':1}
tp = 4
old_split = re.compile(r'(experts\.\d+\.|shared_experts|mlp\.(gate|up|down)_proj|self_attn\.(q_proj|k_proj|v_proj|o_proj|q_b_proj|kv_b_proj)|lm_head)')
old = collections.Counter()
new = collections.Counter()
deltas = collections.Counter()
ledger = {}
selected = {}

def category(k, layer):
    if 'lm_head' in k: return 'lm_head_bf16'
    if '.experts.' in k: return 'routed_top8_fp8_and_scales'
    if 'shared_experts' in k: return 'shared_fp8_and_scales'
    if re.search(r'mlp\.(gate|up|down)_proj', k): return 'dense_mlp_fp8_and_scales'
    if 'mlp.gate.' in k: return 'router_bf16_copy_and_bias'
    if 'self_attn' in k: return 'kda_weights' if cfg['layer_types'][layer]=='linear_attention' else 'dsa_mla_and_indexer_weights'
    if re.search(r'hc_(attn|ffn)_fn', k): return 'mhc_fp32_matrices'
    return 'norms_mhc_controls_other'

for k,v in H.items():
    m=re.search(r'layers\.(\d+)\.', k)
    layer=int(m[1]) if m else None
    if 'visual' in k or 'vision' in k or (layer is not None and layer>=45) or 'embed_tokens' in k:
        continue
    n=math.prod(v['shape']); dtype=v['dtype']; shape=list(v['shape'])
    assert dtype in sizes, (k,dtype)
    old_share=Fraction(1,tp) if old_split.search(k) else 1
    routed='.experts.' in k
    if routed: old_share=Fraction(8,288*tp)
    old_b=n*sizes[dtype]*old_share
    share=old_share
    runtime_dtype=dtype
    reason=[]
    if 'self_attn' in k and layer is not None and cfg['layer_types'][layer]=='linear_attention':
        if any(x in k for x in ('.f_b_proj.', '.g_b_proj.', '.b_proj.', '_conv1d.', '.dt_bias', '.A_log')):
            share=Fraction(1,tp)
            reason.append('KDA local heads/column parallel')
        if '_conv1d.' in k:
            runtime_dtype='F32'
            reason.append('conv parameter explicitly FP32')
    if re.search(r'hc_(attn|ffn)_fn$', k):
        runtime_dtype='F32'; reason.append('mHC parameter/kernel FP32')
    if any(x in k for x in ('.indexer.weights_proj.', '.indexer.k_norm.', '.indexer.index_kpool_compress_ape')):
        runtime_dtype='F32'; reason.append('indexer explicit FP32 parameter')
    # Gate is an FP32 persistent parameter, but warmed campaign router path consumes its exact BF16 copy.
    if '.mlp.gate.weight' in k:
        runtime_dtype='BF16'; reason.append('router GEMV BF16 shadow; fallback FP32')
    b=n*sizes[runtime_dtype]*share
    c=category(k,layer); old[c]+=old_b; new[c]+=b
    if b!=old_b:
        deltas['; '.join(reason)] += b-old_b
    family=re.sub(r'layers\.\d+\.', 'layers.{layer}.', k)
    family=re.sub(r'experts\.\d+\.', 'experts.{expert}.', family)
    rank_shape=list(shape)
    axis=None
    if share!=1:
        if any(x in k for x in ('.down_proj.', '.o_proj.')): axis=1
        elif '.A_log' in k or '.dt_bias' in k: axis=0
        else: axis=0
        assert rank_shape[axis]%tp==0, (k,rank_shape,axis)
        rank_shape[axis]//=tp
    # KDA BF16 and DSA FP8 o_proj share a name but not a shape/dtype. Keep
    # separate family records while preserving the exact original byte sum.
    previous=ledger.get(family)
    if previous is not None and (
        previous['checkpoint_dtype'] != dtype
        or previous['checkpoint_shape'] != v['shape']
        or previous['runtime_dtype'] != runtime_dtype
        or previous['runtime_rank_shape'] != rank_shape
        or previous['category'] != c
    ):
        family += f' [{c}; {dtype}; {shape}]'
    e=ledger.setdefault(family,dict(checkpoint_dtype=dtype,checkpoint_shape=v['shape'],runtime_dtype=runtime_dtype,
        runtime_rank_shape=rank_shape,tp_shard_axis=axis,
        rank_share=share, useful_bytes_total=0, tensors=0, category=c, reasons=reason))
    e['useful_bytes_total']+=b; e['tensors']+=1
    if not routed and dtype=='F8_E4M3' and k.endswith('.weight'):
        # Reconstruct fused/TP matrix geometry from checkpoint constituent tensors below.
        selected[k]=(shape,share)

# Shapes of all ordinary FP8 dense modules in the GLM target, including fusion/sharding.
dense_shapes=collections.Counter({(2048,4096):11, (4096,1536):11, (4096,4096):11,
                                 (1024,4096):42, (4096,512):42, (6144,4096):3, (4096,3072):3})
fp8_dense_payload=sum(n*k*count for (n,k),count in dense_shapes.items())
assert fp8_dense_payload==sum(b for b in (new['shared_fp8_and_scales'],new['dense_mlp_fp8_and_scales']) ) / (1+4/(128*128)) + (
    11*(2048*4096+4096*1536+4096*4096)), 'dense shape consistency'
padding_payload=sum(n*(k+256)*count for (n,k),count in dense_shapes.items() if k==4096)
padding_holes=sum(n*256*count for (n,k),count in dense_shapes.items() if k==4096)
state_ssm=34*16*128*128*4*2
state_conv=34*3*(3*16*128)*2*2
state_total=state_ssm+state_conv
contexts={}
for ctx in (14000,14500,100000):
    pools=ctx//4
    tail=ctx%4
    picked=min(pools,512)*4+tail
    unique_kv=11*picked*512*2
    idx_keys=11*pools*132
    valid_logits_rw=11*pools*4*2
    kv_write=11*512*2
    base=sum(new.values())+8192+state_total+unique_kv+idx_keys+valid_logits_rw+kv_write
    qtiles=math.ceil((2048+3)/16)
    partial_rw=11*64*16*512*4*2
    allocated_pool_cols=math.ceil(math.ceil((131072+4)/64)/4)*64
    contexts[str(ctx)]={
        'valid_pools':pools,'selected_history_tokens':picked,'selected_kv_unique_read_bytes':unique_kv,
        'indexer_unique_key_scale_read_bytes':idx_keys,'valid_logits_write_plus_read_bytes':valid_logits_rw,
        'new_mla_kv_write_bytes':kv_write,'useful_bytes_lower_estimate':base,
        'candidate_sparse_kernel_logical_loads':{
            'kv_reads_two_passes':2*unique_kv,
            'query_rereads_per_16_token_tile':11*qtiles*16*512*2,
            'partial_accumulator_write_read':partial_rw,
            'lse_write_and_four_combine_reads':11*64*16*4*5,
            'description':'Logical load/store volume, NOT a DRAM upper bound; hits, lines, spills and writebacks differ.'},
        'captured_indexer_at_nominal_context131072':{
            'allocated_pool_columns':allocated_pool_cols,
            'query_reload_bytes':11*math.ceil(allocated_pool_cols/64)*32*128,
            'full_logits_write_bytes':11*allocated_pool_cols*4,
            'explicit_mask_scores_read_write_bytes':11*allocated_pool_cols*4*2,
            'argsort_essential_score_read_index_write_bytes':11*allocated_pool_cols*(4+8),
            'caveat':'Plain graph req_to_token width is context131072+4, so pooled output has32832 columns. NEXTN adds draftwidth slack but remains32832 at width4. Stable argsort scratch/passes uncounted; no finite physical DRAM upper bound from source alone.'},
        'conditional_floor_by_bandwidth':{str(bw):{'ms':base/(bw*1e9)*1000,'tokens_per_second':bw*1e9/base} for bw in (205,228,241.5)}
    }

fabric={p.stem:json.loads(p.read_text()) for p in (G/'prefill/codex').glob('fabric-strix-*.json')}
assert len(fabric)==4 and all(v['current_link_width']=='4' and v['current_link_speed']=='8.0 GT/s PCIe' for v in fabric.values())
pci=8e9*4*(128/130)/8
reduction_oneway=91*8192*2*(4-1)/4
comm={
    'measured_link_geometry':'All four active NICs: PCIe 3.0, 8 GT/s x4, Ethernet advertises 100 Gbit/s',
    'theoretical_bytes_per_second_per_direction_before_protocol_overhead':pci,
    'c1_reductions_per_token':91,'reduction_input_bytes':8192,'algorithm':'MSAR reduce-scatter then all-gather, 3 peers x input/4 in each phase',
    'reduction_send_bytes_per_rank_per_token':reduction_oneway,'reduction_receive_bytes_per_rank_per_token':reduction_oneway,
    'reduction_payload_serialization_floor_ms':1000*reduction_oneway/pci,
    'logits_gathers_per_token':1,
    'logits_receive_bytes_bf16':154880*2*3/4,'logits_receive_bytes_fp32':154880*4*3/4,
    'payload_floor_including_logits_ms_range':[1000*(reduction_oneway+154880*w*3/4)/pci for w in (2,4)],
    'latency_term':'Each layer reduction is on a sequential dependency: 91 collective latencies plus logits gather latency. No defensible numerical minimum alpha is inferred from payload/link speed.',
    'overlap':'Resource bound is max(memory floor, compute floor, communication critical-path floor). Do not add aggregate memory time and communication time unless traces establish non-overlap; both PCIe directions can overlap, so sent+received volume must not be divided by one directional rate.'}
prof=G/'runs/p-eager5/torchprof-decode/1791515059.508649-TP-0-DECODE.trace.json.gz'
events=json.loads(gzip.open(prof,'rt').read())['traceEvents']
kernels=[e for e in events if e.get('cat')=='kernel']
msar=[e for e in kernels if 'msar_kernel' in e['name']]
trace={'path':str(prof),'msar_calls':len(msar),'plain_decode_steps':64,
    'calls_per_step':len(msar)//64,'logits_nccl_kernels_per_step':sum('nccl' in e['name'].lower() for e in kernels)//64,
    'median_profiled_msar_us':statistics.median(e['dur'] for e in msar),
    'warning':'Eager profiler is perturbed and has severe outliers; its median is not a hardware latency floor and aggregate kernel sums are not elapsed time.'}
out={
    'scope':'Plain target decode C1, TP4/EP1/attention TP4, official FP8 snapshot; native MTP/drafter and vision excluded',
    'revision':raw['revision'],'tensor_header_count':len(H),'runtime_source':str(S),
    'measurement_kind':'SOURCE-DERIVED USEFUL BYTE MODEL, NOT measured physical DRAM bytes or attained hardware roofline',
    'units':'Bytes are decimal integer bytes; GB=1e9 bytes, GiB=2**30 bytes; BW GB/s=1e9 bytes/s',
    'original_weight_model_bytes':sum(old.values()),'corrected_campaign_weight_read_once_bytes':sum(new.values()),
    'weight_category_bytes':dict(new),'corrections_bytes':dict(deltas),
    'runtime_router_fp32_fallback_extra_bytes':42*288*4096*2,
    'dense_fp8_projection_payload_bytes':fp8_dense_payload,
    'dense_fp8_projection_scales_unique_bytes':fp8_dense_payload*4/(128*128),
    'dense_module_shapes':[{ 'n':n,'k':k,'modules':v } for (n,k),v in dense_shapes.items()],
    'state':{'ssm_shape_per_layer_rank':[16,128,128],'ssm_dtype':'FP32','layers':34,
        'ssm_read_plus_write_bytes':state_ssm,'conv_shape_per_layer_rank':[3,6144],'conv_dtype':'BF16',
        'conv_read_plus_write_bytes':state_conv,'total_read_plus_write_bytes':state_total,
        'track_boundary_extra_bytes':state_total,
        'track_average_extra_bytes_formula':'total_read_plus_write_bytes / lcm(mamba_cache_chunk_size, actual tree page, mamba_track_interval)',
        'caveat':'Plain decode updates in place once. Prefix-cache track kernel conditionally copies the entire state at a track boundary. It is not unconditional per-token traffic.'},
    'padding_and_shadows':{
        'dense_bf16_shadow_persistent_extra_bytes':2*fp8_dense_payload,
        'dense_bf16_shadow_c1_read_bytes':0,
        'dense_bf16_shadow_description':'Threshold16 means eager prefill M>=16 only; C1 and graph captures continue FP8. Persistent allocation does not imply decode reads.',
        'padded_fp8_copy_persistent_extra_bytes':padding_payload,'padded_copy_hole_bytes':padding_holes,
        'padded_copy_description':'0035 only ordinary 2D FP8 dense weights K=4096 and matching SHAPES: copy [N,4352], view [N,4096]. Holes are never addressed. No expert 3D tensor copy or 6.25% compulsory decode-read inflation.',
        'new_c1_useful_weight_read_delta_from_padding_bytes':0},
    'contexts':contexts,'collectives':comm,'historical_profile_count_check':trace,
    'bandwidth_provenance':{'228':'Existing PLAN.md calls this measured streaming bandwidth; raw trace not independently requalified here.',
        '205':'Existing vk/roofline_table.py comparison bandwidth.', '241.5':'Alternative denominator in original script; source measurement provenance not established here.'},
    'limitations':[
        'Active routed experts assumed exactly8 with nonzero routes. C1 per-token read-once accounting differs from multirow union of experts and speculation acceptance.',
        'On-chip cache reuse can make DRAM lower than useful reads; transaction width, cache misses, rereads, spills, scratch sorts and activation passes can make DRAM larger.',
        'Full-model GCEA/GL2 calibration plus counter capture is needed before calling this a physical memory utilization result. Standalone calibration2 exists but does not measure the model.',
        'Floor omits many activation/scratch/logits filtering/launch/control costs intentionally; it is optimistic and conditional on streaming the counted useful bytes.',
        'Sparse MLA/indexer issued logical load volume is not a physical DRAM upper bound; no claimed hard physical bound without counters.'],
    'source_evidence':{
        'kda_shards_and_conv_fp32':'srt/models/glm5_next.py:307-498', 'mhc_fp32':'srt/models/glm5_next.py:681-698; kernels/ops/layernorm/mhc.py:996-999',
        'indexer_fp32':'srt/layers/attention/dsa/dsa_indexer_kpool.py:111-149',
        'pooled_scan':'kernels/ops/attention/dsa/rocm_kpool_mqa.py:12-80',
        'topk512_pools_expanded2048_tail':'srt/layers/attention/dsa/kpool_fp8_index.py:1727-1788',
        'graph_padded_scan_width':'srt/layers/attention/dsa_backend.py:1262-1298; dsa_indexer_kpool.py:680-858',
        'sparse_two_passes_and_partials':'kernels/ops/attention/dsa/glm53_sparse_mla.py:64-160',
        'state_track_conditional':'srt/layers/attention/hybrid_linear_attn_backend.py:867-903; managers/schedule_batch.py:3487-3514',
        'dense_shadow':'srt/layers/quantization/fp8_utils.py:1275-1332',
        'padding':'kernels/ops/gemm/glm53_wmma_gemv.py:82-110',
        'msar_algorithm':'srt/distributed/device_communicators/dsv41_msar.hip.cpp:65-134',
        'logits_gather_before_fp32_cast':'srt/layers/logits_processor.py:835-888,903-946,1090-1092'},
    'tensor_family_ledger':ledger
}
assert len(ledger)>40
def encode(v):
    if isinstance(v,Fraction): return v.numerator if v.denominator==1 else float(v)
    raise TypeError(type(v).__name__)
OUT.write_text(json.dumps(out,indent=2,default=encode)+'\n')
print(json.dumps({k:out[k] for k in ('original_weight_model_bytes','corrected_campaign_weight_read_once_bytes','weight_category_bytes','corrections_bytes','state','padding_and_shadows')},indent=2,default=encode))
print('contexts', json.dumps({k:v['conditional_floor_by_bandwidth']['228'] for k,v in contexts.items()}))
print('collective_payload_ms',comm['payload_floor_including_logits_ms_range'])
