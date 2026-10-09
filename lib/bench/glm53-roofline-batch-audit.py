#!/usr/bin/env python3
"""CPU-only useful-byte/operation/transport ledger; never imports torch."""
import collections
import hashlib
import json
import math
import re
import struct
import subprocess
from fractions import Fraction
from pathlib import Path

import importlib.util
_HELPER = Path(__file__).with_name('glm53-roofline-evidence.py')
_spec = importlib.util.spec_from_file_location('glm53_roofline_evidence', _HELPER)
_evidence = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_evidence)
G, S, OUT, EVIDENCE = _evidence.audit_inputs('batch')
D = G/'codex/roofline-audit'
raw = json.loads(subprocess.check_output(['zstd', '-dc', str(D/'checkpoint-headers.json.zst')]))
H = raw['headers']
cfg = raw['config']['text_config']
old = json.load(open(_evidence.RESULTS/'glm53-c1-byte-audit-2026-10-09.json'))
draft_dir = G/'models/GLM-5.3-Flash-DFlash2'
dcfg = json.load(open(draft_dir/'config.json'))
dcfg = {**dcfg, **dcfg['dflash_config']}
with open(draft_dir/'model.safetensors', 'rb') as f:
    header_len = struct.unpack('<Q', f.read(8))[0]
    draft_header_bytes = f.read(header_len)
DH = json.loads(draft_header_bytes)
DH.pop('__metadata__', None)
sizes = {'BF16': 2, 'F32': 4, 'F8_E4M3': 1}
split = re.compile(r'(experts\.\d+\.|shared_experts|mlp\.(gate|up|down)_proj|self_attn\.(q_proj|k_proj|v_proj|o_proj|q_b_proj|kv_b_proj)|lm_head)')

def rank_tensor(name, tensor, layer):
    shape = list(tensor['shape'])
    dtype = tensor['dtype']
    share = Fraction(1, 4) if split.search(name) else Fraction(1)
    if layer < 45 and 'self_attn' in name and cfg['layer_types'][layer] == 'linear_attention':
        if any(x in name for x in ('.f_b_proj.', '.g_b_proj.', '.b_proj.', '_conv1d.', '.dt_bias', '.A_log')):
            share = Fraction(1, 4)
        if '_conv1d.' in name:
            dtype = 'F32'
    if re.search(r'hc_(attn|ffn)_fn$', name):
        dtype = 'F32'
    if any(x in name for x in ('.indexer.weights_proj.', '.indexer.k_norm.', '.indexer.index_kpool_compress_ape')):
        dtype = 'F32'
    if '.mlp.gate.weight' in name:
        dtype = 'BF16'
    if share != 1:
        axis = 1 if any(x in name for x in ('.down_proj.', '.o_proj.')) else 0
        shape[axis] //= 4
    return shape, dtype, math.prod(shape)*sizes[dtype]

ledgers = {x: [] for x in ('target', 'nextn')}
for name, tensor in H.items():
    match = re.search(r'layers\.(\d+)\.', name)
    layer = int(match[1]) if match else 0
    if 'visual' in name or 'vision' in name or 'embed_tokens' in name:
        continue
    which = 'nextn' if match and layer == 45 else 'target'
    if match and layer > 45:
        continue
    shape, dtype, byte_count = rank_tensor(name, tensor, layer)
    routed = '.experts.' in name
    matrix = len(shape) == 2 and (name.endswith('.weight') or name.endswith('_fn'))
    ledgers[which].append(dict(name=name, shape=shape, dtype=dtype, bytes=byte_count,
                               routed=routed, indexer='.indexer.' in name,
                               matrix_macs=math.prod(shape) if matrix else 0))

def aggregate(rows):
    fixed = sum(t['bytes'] for t in rows if not t['routed'])
    routed_per_expert_all_layers = sum(t['bytes'] for t in rows if t['routed']) // 288
    mac = collections.Counter()
    for t in rows:
        mac[t['dtype']] += Fraction(t['matrix_macs'] * (8 if t['routed'] else 288), 288)
    return fixed, routed_per_expert_all_layers, {k: int(v) for k,v in mac.items()}

def compact_ledger(tensors, layer_kind=None):
    families={}
    for t in tensors:
        layer_match=re.search(r'layers\.(\d+)\.',t['name'])
        kind=('KDA' if cfg['layer_types'][int(layer_match[1])]=='linear_attention' else 'DSA') if layer_match and int(layer_match[1])<45 else 'other/native'
        if layer_kind is not None:
            kind=layer_kind
        family=re.sub(r'layers\.\d+\.', 'layers.{layer}.', t['name'])
        family=re.sub(r'experts\.\d+\.', 'experts.{expert}.', family)
        key=(family,kind,tuple(t['shape']),t['dtype'])
        row=families.setdefault(key,dict(family=family,layer_kind=kind,rank_shape=t['shape'],runtime_dtype=t['dtype'],
           tensors=0,bytes_per_tensor=t['bytes'],matrix_macs_per_tensor=t['matrix_macs']))
        row['tensors']+=1
    return list(families.values())

F, E, target_mac = aggregate(ledgers['target'])
NF, NE, native_mac = aggregate(ledgers['nextn'])
head = 154880//4*4096*2
head_mac = head//2
indexer_native = sum(t['bytes'] for t in ledgers['nextn'] if t['indexer'])
indexer_native_mac = sum(t['matrix_macs'] for t in ledgers['nextn'] if t['indexer'])
assert F+8*E == old['corrected_campaign_weight_read_once_bytes'] == 6053131128
assert E*8 == 2114445312 and len([t for t in ledgers['nextn'] if t['routed']]) == 288*6
assert cfg['indexer_types'] == ['full']*45 and cfg['index_share_for_mtp_iteration']
assert dcfg['num_hidden_layers'] == 5 and dcfg['block_size'] == 8

dledger=[]
for name,t in DH.items():
    shape=list(t['shape']); dtype=t['dtype']
    assert dtype == 'BF16'
    if re.search(r'self_attn\.(q_proj|k_proj|v_proj)|mlp\.(gate_proj|up_proj)', name):
        shape[0] //= 4
    elif re.search(r'(self_attn\.o_proj|mlp\.down_proj)', name):
        shape[1] //= 4
    dledger.append(dict(name=name, shape=shape, dtype=dtype, bytes=math.prod(shape)*2,
        matrix_macs=math.prod(shape) if len(shape)==2 and name.endswith('.weight') else 0))
df_back = [t for t in dledger if not t['name'].startswith(('candidate_selector.', 'fc.', 'hidden_norm.'))]
DF = sum(t['bytes'] for t in df_back)
DFmac = sum(t['matrix_macs'] for t in df_back)
df_fc = next(t for t in dledger if t['name']=='fc.weight')
df_hp = next(t for t in dledger if t['name']=='candidate_selector.hidden_projection.weight')
df_kv = sum(t['bytes'] for t in dledger if re.search(r'self_attn\.(k|v)_proj', t['name']))
df_kvmac = df_kv//2
Sstate = 34*16*128*128*4
Cstate = 34*3*6144*2
link = 8e9*4*128/130/8

def union(fixed, per_expert, rows):
    return [fixed+8*per_expert, fixed+min(8*rows,288)*per_expert]

def routed_logical(rows, expert_bytes):
    # gate_up is per route for M<24; down grouped with 16 rows per expert tile.
    # FP8 scale bytes here count unique scale addresses; the actual N-tiled
    # kernel reloads scales and activations, documented separately.
    return [expert_bytes*(8*rows*Fraction(2,3)+8*Fraction(1,3)),
            expert_bytes*8*rows]

def state(B,W,plain=False):
    if plain:
        return dict(persistent_ssm_read_write=2*B*Sstate,
                    persistent_conv_read_write=2*B*Cstate, total=2*B*(Sstate+Cstate))
    parts=dict(initial_ssm_read=B*Sstate, intermediate_ssm_writes=B*W*Sstate,
               accepted_ssm_read_and_persistent_write=2*B*Sstate,
               initial_conv_read=B*Cstate, terminal_conv_write=B*Cstate,
               intermediate_conv_writes=B*W*Cstate,
               accepted_conv_read_and_persistent_write=2*B*Cstate)
    parts['total']=sum(parts.values())
    # Separate conv update at T=2 also rereads the surviving 3-T history rows
    # in its terminal-window pre-update. This is a logical reread, not unique data.
    parts['unfused_conv_additional_logical_surviving_history_reads']=B*max(3-W,0)*Cstate//3
    return parts

def transport(B,W,algorithm):
    M=B*W
    nr=91; reduction_row_calls=91*M; gathers=[M]; small=0; small_calls=0; broadcasts=[]
    if algorithm=='nextn':
        nr+=3*(W-1)
        reduction_row_calls+=3*B*(2*W-2)
        gathers += [B]*(W-1)
        broadcasts = [8*B]*(W-1) + [4*B*W,4*B*W,4*B]
    elif algorithm=='dflash2':
        nr+=11
        reduction_row_calls+=11*B*8
        # Two gathers of K=16 candidate values FP32 and IDs INT64,
        # each rank receives three peers' local candidate arrays.
        small=3*B*7*16*(4+8); small_calls=2
        # Entire block IDs, then accepted length and bonus ID.
        broadcasts=[8*B*8,4*B,8*B]
    rbytes=reduction_row_calls*8192*Fraction(3,2)
    gbytes=[sum(gathers)*154880*d*Fraction(3,4)+small for d in (2,4)]
    return dict(reduction_calls=nr, reduction_row_calls=reduction_row_calls,
        msar_directional_bytes_per_rank=int(rbytes), full_vocab_gather_calls=len(gathers),
        full_vocab_gather_query_rows=sum(gathers), candidate_gather_calls=small_calls,
        candidate_gather_receive_bytes=small, gather_receive_bytes_bf16_fp32=[int(x) for x in gbytes],
        decision_broadcast_calls=len(broadcasts), decision_broadcast_tensor_bytes=broadcasts,
        payload_only_floor_ms_excluding_broadcasts=[float((rbytes+x)/link*1000) for x in gbytes],
        latency_formula=f'{nr}*alpha_reduce + {len(gathers)}*alpha_vocab_gather + {small_calls}*alpha_candidate_gather + {len(broadcasts)}*alpha_broadcast',
        broadcast_note='Leaves receive one tensor copy. The root/tree send critical path depends on broadcast implementation; wire/root fanout is not inferred from the Python call. Small payloads do not remove collective latency.')

def target_attention(B,W,L):
    pools=L//4; selected=min(pools,512)*4+L%4
    selected_one=11*selected*512*2
    index_one=11*pools*132
    # Disjoint contexts: B independent histories. Within each request, all W
    # queries may choose the same pools or disjoint selections. With at least
    # 14K tokens all W<=8 fit the disjoint upper case used in this table.
    return dict(assumption='B disjoint request histories; no cached-prefix alias assumed. W query selections within one request can overlap.',
       selected_history_unique_read_bytes=[B*selected_one,B*W*selected_one],
       index_keys_unique_read_bytes=B*index_one,
       valid_query_logits_write_plus_read_bytes=B*W*11*pools*8,
       new_mla_kv_write_bytes=B*W*11*512*2,
       mla_qk_pv_min_fma_flops=B*W*11*4*16*512*selected,
       issued_sparse_two_pass_qk_pv_fma_flops=B*W*11*6*16*512*selected,
       indexer_dot_fma_flops=B*W*11*2*32*128*pools,
       target_plain_graph_columns_if_short_variant_enabled=4096 if L<=16384 else 32832,
       target_plain_graph_columns_if_short_variant_disabled=32832,
       target_spec_graph_columns=32832,
       allocation_width_sort_essential_bytes_formula='query_rows*11*captured_columns*(4-byte score read + 8-byte index write); stable-sort passes and scratch omitted')

scenarios=[]
for algorithm,B,W in [('plain',1,1),('plain',4,1),('nextn',1,4),('nextn',4,2),('dflash2',1,8),('dflash2',4,2)]:
    M=B*W; tu=union(F,E,M); tr=routed_logical(M,E)
    union_bytes=tu[:]
    phase_bytes=[F+x for x in tr]
    matrix_flops=2*M*sum(target_mac.values())
    detail={}
    if algorithm=='nextn':
        # Native shared lm_head is included in target F; native checkpoint
        # contains only the draft decoder/eh projection, not another head.
        Drows=B*(2*W-2)
        nu=union(NF,NE,Drows)
        union_bytes=[tu[i]+nu[i] for i in range(2)]
        # Draft extend runs BW rows and indexer once. Inner decode reuses
        # the extend-carried top-k and skips the entire indexer module.
        nfixed=NF+(W-2)*(NF-indexer_native)+(W-1)*head
        nroute=[routed_logical(M,NE)[i]+(W-2)*routed_logical(B,NE)[i] for i in range(2)]
        phase_bytes=[phase_bytes[i]+nfixed+nroute[i] for i in range(2)]
        matrix_flops+=2*(M*sum(native_mac.values())+(W-2)*B*(sum(native_mac.values())-indexer_native_mac)+(W-1)*B*head_mac)
        detail=dict(inner_draft_forwards=W-2, inner_query_rows=B, draft_extend_rows=M,
            draft_head_rows=B*(W-1), native_total_rows=Drows, native_expert_union=[8,min(8*Drows,288)],
            indexer='Only draft-extend computes native top-k; inner decode uses config index_share_for_mtp_iteration and its carry seed.',
            native_attention_fma_flops_formula='Drows*4*16*512*selected_history_tokens + BW*2*32*128*floor(L/4); sparse two-pass QK adds another Drows*2*16*512*selected_history_tokens')
    elif algorithm=='dflash2':
        # Selector reads candidate codebook rows, never all vocabulary tables.
        # Maximum distinct predecessors: anchor+6*16; successors:7*16.
        codebooks=B*(1+6*16+7*16)*256*2
        codebooks_min=2*16*256*2
        own_fixed=DF+df_fc['bytes']+8192+df_hp['bytes']
        union_bytes=[tu[0]+own_fixed+codebooks_min, tu[1]+own_fixed+codebooks]
        # DFlash shared head is read again for 7B candidates; append KV
        # reads its K/V projection matrices again after draft forward.
        # Program reads all7B*16 predecessor rows (including repeated anchor)
        # and successor rows, irrespective of codebook address overlap.
        codebook_logical=B*7*16*256*2*2
        phase_extra=own_fixed+codebook_logical+head+df_kv
        phase_bytes=[x+phase_extra for x in phase_bytes]
        matrix_flops+=2*(B*8*DFmac+B*7*(head_mac+df_hp['matrix_macs'])+M*(df_fc['matrix_macs']+df_kvmac))
        selector_edge_flops=B*7*16*16*256*2
        matrix_flops+=selector_edge_flops
        detail=dict(block_size=8, backbone_rows=B*8, selector_head_rows=B*7,
            selector_candidates=16, target_feature_projector_rows=M,
            kv_materialize_projected_rows=M, kv_materialize_valid_store_rows='sum measured commit_lens (each <=W)',
            codebook_unique_candidate_bytes_range=[codebooks_min,codebooks],
            codebook_logical_indexed_rows_bytes=codebook_logical,
            selector_edge_dot_fma_flops=selector_edge_flops,
            sliding_kv_history_unique_bytes_per_round=B*5*2048*2*2*128*2,
            sliding_kv_union_window_bytes_upper=B*5*(2048+8)*2*2*128*2,
            draft_current_block_kv_write_bytes=B*8*5*2*2*128*2,
            draft_committed_prefix_kv_write_bytes_formula='sum(commit_lens)*5*2(K/V)*2(local KV heads)*128*2(BF16) = sum(commit_lens)*5120',
            sliding_attention_fma_flops_upper=4*B*8*5*8*128*(2048+8))
    st=state(B,W,algorithm=='plain')
    contexts={}
    for L in (14000,100000):
        at=target_attention(B,W,L)
        add=[st['total']+at['selected_history_unique_read_bytes'][i]+at['index_keys_unique_read_bytes']+at['valid_query_logits_write_plus_read_bytes']+at['new_mla_kv_write_bytes']+M*8192 for i in range(2)]
        if algorithm=='nextn':
            selected=at['selected_history_unique_read_bytes'][0]//(11*B*1024)
            native_extra=[B*selected*1024, B*(2*W-2)*selected*1024]
            native_keys=B*(L//4)*132
            native_logits_rw=M*(L//4)*8
            native_kv_write=B*(2*W-2)*1024
            native_extra=[x+native_keys+native_logits_rw+native_kv_write for x in native_extra]
            at['native_draft_cache_and_valid_logits_bytes']=native_extra
            at['native_draft_mla_min_fma_flops']=B*(2*W-2)*4*16*512*selected
            at['native_draft_indexer_dot_fma_flops']=M*2*32*128*(L//4)
            add=[add[i]+native_extra[i] for i in range(2)]
        elif algorithm=='dflash2':
            df_extra=[detail['sliding_kv_history_unique_bytes_per_round'], detail['sliding_kv_union_window_bytes_upper']]
            # Prefix stores may be acceptance-dependent. Charge only the
            # guaranteed one committed position/request in an optimistic bound.
            df_extra=[x+detail['draft_current_block_kv_write_bytes']+B*5120 for x in df_extra]
            at['external_draft_sliding_cache_bytes']=df_extra
            add=[add[i]+df_extra[i] for i in range(2)]
        counted=[union_bytes[i]+add[i] for i in range(2)]
        # Recurrence element operations: decay multiply + state dot with k +
        # delta outer product + state dot with q = 1+2+2+2 per matrix element.
        recurrence_flops=M*34*16*128*128*7
        useful_ops=matrix_flops+recurrence_flops+at['mla_qk_pv_min_fma_flops']+at['indexer_dot_fma_flops']
        if algorithm=='nextn':
            useful_ops+=at['native_draft_mla_min_fma_flops']+at['native_draft_indexer_dot_fma_flops']
        elif algorithm=='dflash2':
            # Conservative row-count bound when each backbone query attends
            # 2048 history positions. Block positions add at most8 perquery.
            useful_ops+=4*B*8*5*8*128*2048
        contexts[str(L)]=dict(target_attention=at, counted_union_weights_plus_state_attention_bytes=counted,
            counted_projection_recurrence_attention_fma_flops=useful_ops,
            target_recurrence_element_flops=recurrence_flops,
            conditional_228GB_s_ms=[x/228e9*1000 for x in counted])
    scenarios.append(dict(algorithm=algorithm, requests=B, verify_width=W, target_rows=M,
        target_expert_union_per_layer=[8,min(8*M,288)], ideal_whole_round_unique_weight_bytes=union_bytes,
        phase_weight_logical_reference_bytes=[int(x) for x in phase_bytes], state=st,
        matrix_and_selector_dot_fma_flops=matrix_flops, draft=detail, contexts=contexts,
        transport=transport(B,W,algorithm), output_advance_formula='B*a_bar outputs per round; a_bar=1+sum(j=1..W-1)P(first j drafts accepted), measured at this workload/temperature/top_p. Throughput=B*a_bar/T_round. EOS/length truncation requires measuring emitted IDs instead.'))

source_files=['srt/models/glm5_next.py','srt/models/glm5_next_nextn.py','srt/models/deepseek_nextn.py','srt/models/dflash.py',
  'srt/speculative/eagle_worker_v2.py','srt/speculative/eagle_draft_extend_cuda_graph_runner.py',
  'srt/speculative/dflash_worker_v2.py','srt/speculative/spec_utils.py','srt/speculative/eagle_utils.py',
  'srt/layers/attention/linear/kda_backend.py','kernels/ops/mamba/causal_conv1d_triton.py',
  'kernels/ops/mamba/mamba_state_scatter_triton.py','kernels/ops/moe/glm53_moe_grouped.py',
  'srt/models/deepseek_common/attention_forward_methods/forward_mla_rocm.py',
  'srt/models/deepseek_common/attention_forward_methods/forward_mla.py',
  'kernels/ops/attention/fla/fused_kda_conv_recurrent_verify.py',
  'srt/layers/attention/linear/kernels/kda_triton.py']
out=dict(scope='TP4/EP1 GLM5.3 target + native NEXTN / external incoai GLM-5.3-Flash-DFlash2; CPU source/header audit only',
   units='bytes; GB=1e9; GiB=2**30; MAC=one multiply-accumulate, counted as 2 FMA FLOPs', runtime=str(S),
   target_revision=raw['revision'], dflash_header_sha256=hashlib.sha256(draft_header_bytes).hexdigest(),
   dflash_config={k:dcfg[k] for k in ['architectures','num_hidden_layers','hidden_size','intermediate_size','num_attention_heads','num_key_value_heads','head_dim','block_size','sliding_window','conv_group_size','conv_kernel_size','selector_rank','selector_top_k','target_layer_ids']},
   target_fixed_bytes=F,target_expert_bytes_per_selected_expert_all_42_layers=E,
   target_top8_bytes=8*E, nextn_fixed_decoder_bytes=NF,nextn_expert_bytes_per_expert=NE,
   nextn_indexer_bytes=indexer_native, shared_head_bytes_per_rank=head,
   target_matrix_macs_per_query_by_storage_dtype=target_mac, nextn_matrix_macs_per_query_by_storage_dtype=native_mac,
   dflash_backbone_bytes_per_rank=DF, dflash_projector_bytes=df_fc['bytes'],
   dflash_selector_hidden_projection_bytes=df_hp['bytes'], dflash_kv_proj_bytes_all_5_layers=df_kv,
   persistent_ssm_bytes_per_request=Sstate,persistent_conv_bytes_per_request=Cstate,
   theoretical_pcie_payload_bytes_per_second_per_direction=link,
   formulas={
      'target_weight_union':'F + e*sum_l U_l ; 8<=U_l<=min(8*M,288), e=6292992 bytes per expert per MoE layer',
      'target_weight_logical_reference':'F + (2/3)*E*8*M + (1/3)*E*sum_l(U_l)/42 for M<24 and down grouped. This includes unique scale addresses, not the full issued scale/activation instruction volume.',
      'verify_state':'B*((W+3)*S + (W+4)*C); S=35651584, C=1253376. Includes all W snapshots, initial reads, terminal conv write, and accepted-state read/write. Prefix-cache track boundaries add conditional 2B*(S+C).',
      'plain_state':'2B*(S+C); same conditional prefix-cache tracking extra.',
      'native_round':'target verify BW; (W-2) inner native forwards B + one native extend BW; (W-1) native head projections B. No KDA state in native layer45.',
      'dflash_round':'target verify BW; drafter always 8B, head/selector always7B; FC and KV projection computed for BW feature rows, KV stores limited by accepted commit_lens.',
      'compute_bound':'T>=ops_FP32/P_FP32, ops_WMMA/P_WMMA, and conversion/softmax/sort resources separately. Stored FP8 matrices are widened; storage dtype does not identify the arithmetic engine. No numerical full-model compute ceiling is inferred from storage dtype.',
      'resource_bound':'Under an explicitly assumed streaming model T_model>=max(B_counted/beta, compute_resource_bounds, transport_payload/link + unknown serial collective latency). B_counted/beta is not an unconditional physical runtime bound: model DRAM misses are unmeasured and useful streaming beta is not a full-model resource ceiling. Summing memory and transport requires established non-overlap. Whole-round unique-weight accounting allows ideal reuse across phases; phase reference counts program rereads without claiming DRAM misses.',
   }, scenarios=scenarios, target_tensor_ledger=ledgers['target'], nextn_tensor_ledger=ledgers['nextn'], dflash_tensor_ledger=dledger,
   source_sha256={p:hashlib.sha256((S/p).read_bytes()).hexdigest() for p in source_files},
   limitations=[
      'These are useful-address and arithmetic models, not physical DRAM measurements or achieved hardware rooflines. Neither unique-address bytes nor logical rereads is a hard physical DRAM bound when caches, transaction granularity, evictions, spills, stores and sort scratch are unknown.',
      'Phase reference fixed weights are counted once per forward. Actual dense/LM-head library tiling may reread them. Per-route gate_up and grouped down behavior is source exact at default up threshold24/down1; repeated common-expert gate_up source loads can hit L2, so this phase reference is not a DRAM floor. Scale loads repeat by N tile and activation loads repeat by output tile.',
      'Multirow down grouped uses BLOCK_M16. For the scenarios M<=8 and distinct top8 routes per row, any expert has <=8 rows and one tile. Beyond16 occurrences per expert, logical grouped weights reread per tile.',
      'Target state accounting assumes snapshot path, no ReplaySSM/fused-accept, valid real rows and no padding. Width2 is unfused conv/recurrence (fused eligibility requires width>=3); width4/8 can fuse chain verify without changing unique snapshot bytes. Fused verify uses BV4 and rereads Q/K conv history/parameters across 32 V tiles; its conv logical read volume differs from this unique-address count.',
      'Target/native sparse attention and DFlash sliding cache extras are added in tables. Target q/p/logit filtering, full-vocabulary residual sampler, RNG, stable topk scratch, activation/norm/gate/dequant ops and launches are omitted from the counted floor. DFlash prefix KV stores count the guaranteed one accepted position per request in the optimistic minimum; extra accepted stores are 5120 bytes each.',
      'DFlash codebook upper bytes assume all non-anchor candidate rows distinct. All full-vocabulary codebook tables are persistent replicated allocation; only chosen rows are read. Actual source duplicates anchor indices K times; emitted logical gather/compiled loads may reread that row.',
      '228 GB/s is an existing standalone useful streaming reference, not a calibrated full-model ceiling. Store state, cache and shared head may stay in cache; phase reuse is neither assumed physically present nor absent.',
      'TP reduction count derives plain91=embedding1+2*45; native3=embedding1+attention1+MLP1; DFlash11=embedding1+2*5. Native and DFlash source counts require graph trace confirmation. Gather byte calculations assume the standard four-rank all-gather payload; broadcast fanout depends on implementation.',
   ])
out['target_tensor_ledger']=compact_ledger(ledgers['target'])
out['nextn_tensor_ledger']=compact_ledger(ledgers['nextn'])
out['dflash_tensor_ledger']=compact_ledger(dledger, 'DFlash2 dense Qwen3/sliding')
# Round ledger invariants ensure batching does not multiply fixed weights.
assert scenarios[1]['ideal_whole_round_unique_weight_bytes'] == [6053131128,12396467064]
assert scenarios[2]['draft']['native_total_rows']==6 and scenarios[3]['draft']['native_total_rows']==8
assert scenarios[4]['draft']['backbone_rows']==8 and scenarios[5]['draft']['backbone_rows']==32
assert scenarios[3]['transport']['reduction_calls']==94
OUT.write_text(json.dumps(out,indent=2)+'\n')
for x in scenarios:
    print(x['algorithm'],f"C{x['requests']} W{x['verify_width']}", 'union_weight_GB', [round(v/1e9,4) for v in x['ideal_whole_round_unique_weight_bytes']], 'phase_ref_GB', [round(v/1e9,4) for v in x['phase_weight_logical_reference_bytes']], 'state_MB', round(x['state']['total']/1e6,3), 'matrix_GFLOPs',round(x['matrix_and_selector_dot_fma_flops']/1e9,3), '14K_counted_ms', [round(v,3) for v in x['contexts']['14000']['conditional_228GB_s_ms']], 'transport_ms',[round(v,4) for v in x['transport']['payload_only_floor_ms_excluding_broadcasts']])
