"""Default-OFF layer0 numerical boundary collector; no native import when off."""
import hashlib
import json
import math
import os
from array import array
from numbers import Integral
from pathlib import Path
import struct
import sys
import time

PLAN_PATH = os.environ.get('SGLANG_GLM53_KDA_CACHE_BOUNDARY_PLAN')
ENABLED = bool(PLAN_PATH)
MAX_BYTES = 64 * 1024**2
MAX_PACKET = 8 * 1024**2
MAX_TRANSFERS = 64
PACKED_SCHEMA = 'GLM53_KDA_CACHE_BOUNDARY_PLAN_V2'
PACKED_LIMITS = (128 * 1024**2, 20 * 1024**2, 32)
PACKED_STAGES = ('projection', 'initial', 'conv_output', 'core', 'final')
_plan = None
_writer = None
_invocation = 0
_tracked_requests = {}
_selected_ranges = set()


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def digest(value):
    return sha(json.dumps(value, sort_keys=True, separators=(',', ':')).encode())


def integer_ids(values):
    assert isinstance(values, (list, tuple, array))
    assert all(isinstance(v, Integral) and not isinstance(v, bool) for v in values)
    return [int(v) for v in values]


def required(plan):
    if packed(plan):
        return {(c['label'], tuple(r), stage) for c in plan['cases']
                for r in c['ranges'] for stage in PACKED_STAGES}
    keys = {(c['label'], stage) for c in plan['cases'] if c['role'] == 'target'
            for stage in ('projection', 'initial', 'conv_output', 'core')}
    keys |= {(c['label'], 'donor') for c in plan['cases'] if c['donor']}
    keys |= {(c['label'], 'tracked') for c in plan['cases'] if c['donor']}
    keys |= {(c['label'], 'restored') for c in plan['cases'] if c['role'] == 'target' and c['label'] != 'partial-fresh-a'}
    assert len(keys) == 27
    return keys


def packed(plan):
    return plan.get('schema') == PACKED_SCHEMA


def validate_packed_plan(plan):
    assert packed(plan) and plan['mode'] == 'packed_range'
    assert (plan['max_payload_bytes'], plan['max_packet_bytes'], plan['max_blocking_D2H']) == PACKED_LIMITS
    assert plan['max_forward_tokens'] == 1024 and plan['max_peers'] == 4
    cases = plan['cases']; assert len(cases) == 2
    assert {c['phase'] for c in cases} == {'A', 'B'}
    assert len({c['label'] for c in cases}) == len({c['rid_sha256'] for c in cases}) == 2
    for c in cases:
        assert set(c) == {'label', 'phase', 'rid_sha256', 'origin_input_ids_sha256',
                          'origin_tokens', 'cache_salt_sha256', 'ranges'}
        assert isinstance(c['label'], str) and c['label']
        assert c['origin_tokens'] == 3869 and type(c['origin_tokens']) is int
        for name in ('rid_sha256', 'origin_input_ids_sha256'):
            assert isinstance(c[name], str) and len(c[name]) == 64 and set(c[name]) <= set('0123456789abcdef')
        salt = c['cache_salt_sha256']
        assert salt is None or isinstance(salt, str) and len(salt) == 64 and set(salt) <= set('0123456789abcdef')
        expected = [[3072, 3328], [3328, 3869]] if c['phase'] == 'A' else [[3072, 3869]]
        assert c['ranges'] == expected and all(type(v) is int for r in c['ranges'] for v in r)
    assert len({c['origin_input_ids_sha256'] for c in cases}) == 1
    assert plan['suffix_semantic_range'] == [3072, 3869]
    assert type(plan['suffix_input_ids_sha256']) is str and len(plan['suffix_input_ids_sha256']) == 64
    assert set(plan['suffix_input_ids_sha256']) <= set('0123456789abcdef')
    assert set(plan['range_input_ids_sha256']) == {'3072:3328','3328:3869','3072:3869'}
    assert all(type(v) is str and len(v) == 64 and set(v) <= set('0123456789abcdef') for v in plan['range_input_ids_sha256'].values())
    assert plan['range_input_ids_sha256']['3072:3869'] == plan['suffix_input_ids_sha256']
    peers = plan['peer_bindings']; assert isinstance(peers,dict) and len(peers) == 8
    assert all(sum(v['phase'] == phase for v in peers.values()) == 4 for phase in ('A','B'))
    for rid, peer in peers.items():
        assert type(rid) is str and len(rid) == 64 and set(rid) <= set('0123456789abcdef')
        assert set(peer) == {'phase','origin_input_ids_sha256','origin_tokens','cache_salt_sha256','range_input_ids_sha256'}
        assert peer['phase'] in ('A','B') and type(peer['origin_tokens']) is int and peer['origin_tokens'] > 0
        assert type(peer['origin_input_ids_sha256']) is str and len(peer['origin_input_ids_sha256']) == 64 and set(peer['origin_input_ids_sha256']) <= set('0123456789abcdef')
        salt=peer['cache_salt_sha256']
        assert salt is None or type(salt) is str and len(salt) == 64 and set(salt) <= set('0123456789abcdef')
        assert isinstance(peer['range_input_ids_sha256'],dict) and peer['range_input_ids_sha256']
        for r,h in peer['range_input_ids_sha256'].items():
            assert type(r) is str and r.count(':') == 1
            a,b = map(int,r.split(':')); assert r == str(a)+':'+str(b) and 0 <= a < b <= peer['origin_tokens']
            assert type(h) is str and len(h) == 64 and set(h) <= set('0123456789abcdef')
    for c in cases:
        peer=peers[c['rid_sha256']]
        assert all(peer[k] == c[k] for k in ('phase','origin_input_ids_sha256','origin_tokens','cache_salt_sha256'))
        assert all(peer['range_input_ids_sha256'][str(a)+':'+str(b)] == plan['range_input_ids_sha256'][str(a)+':'+str(b)] for a,b in c['ranges'])
    assert len(required(plan)) == 15
    return plan


def context(value):
    return {k: (None if k == 'plan' else v) for k, v in value.items() if not k.startswith('_')}


def load_plan():
    global _plan
    if _plan is None:
        assert not sys.flags.optimize
        raw = Path(PLAN_PATH).read_bytes(); assert len(raw) <= 65536
        _plan = json.loads(raw)
        if packed(_plan):
            validate_packed_plan(_plan)
        else:
            assert _plan['schema'] == 'GLM53_KDA_CACHE_BOUNDARY_PLAN_V1'
            assert _plan['max_payload_bytes'] == MAX_BYTES and _plan['max_packet_bytes'] == MAX_PACKET
            assert _plan['max_blocking_D2H'] == MAX_TRANSFERS
            assert len(_plan['cases']) == len({c['rid_sha256'] for c in _plan['cases']}) == 7
        required(_plan)
    return _plan


def prepare(batch, forward, runner):
    global _writer, _invocation
    if not ENABLED:
        return None
    plan = load_plan(); selected = {c['rid_sha256']: c for c in plan['cases']}
    cases = [selected.get(sha(req.rid.encode())) for req in batch.reqs]
    if packed(plan):
        return prepare_packed(batch, forward, runner, plan, cases)
    if not any(cases) or not forward.forward_mode.is_extend():
        return None
    assert not os.environ.get('SGLANG_GLM53_LAYER_INPUT_CAPTURE_PLAN')
    assert not os.environ.get('SGLANG_GLM53_MOE_DECODE_OPERAND_PLAN')
    assert not forward.forward_mode.is_target_verify() and not forward.forward_mode.is_draft_extend_v2()
    assert not batch.decoding_reqs and batch.spec_algorithm.is_none() and forward.spec_info is None
    assert not forward.can_run_tbo and not forward.attn_tp_sequence_sharded
    ps = runner.ps
    assert ps.tp_size == ps.attn_tp_size == 4 and ps.pp_size == 1
    assert ps.dp_size == ps.attn_dp_size == ps.attn_dcp_size == ps.moe_ep_size == ps.moe_dp_size == ps.attn_cp_size == 1
    config = runner.model_config.hf_text_config
    assert (config.hidden_size, config.num_hidden_layers, config.hc_mult) == (4096,45,4)
    assert config.mhc and str(runner.model_config.dtype) == 'torch.bfloat16'
    prefixes, lengths = forward.extend_prefix_lens_cpu, forward.extend_seq_lens_cpu
    assert isinstance(prefixes,list) and isinstance(lengths,list) and len(prefixes) == len(lengths) == len(cases) <= 4
    assert all(type(p) is int and p >= 0 and type(n) is int and n > 0 for p,n in zip(prefixes,lengths))
    assert sum(lengths) == forward.extend_num_tokens == len(forward.input_ids) <= 4096
    peers, start = [], 0
    _invocation += 1
    for i,(req,case,prefix,length) in enumerate(zip(batch.reqs,cases,prefixes,lengths,strict=True)):
        ids = integer_ids(req.origin_input_ids)
        peer = dict(rid_sha256=sha(req.rid.encode()), origin_input_ids_sha256=digest(ids),
                    origin_tokens=len(ids), cache_salt_sha256=sha(req.cache_salt.encode()) if isinstance(req.cache_salt,str) else None,
                    prefix=prefix, extend=length, peer=i, row_start=start, req_slot=req.kv.req_pool_idx,
                    raw_checkpoint_depth=req.kv.mamba_last_track_seqlen,
                    branching_depth=req.mamba_branching_seqlen, case=case['label'] if case else None)
        if case:
            assert (peer['origin_input_ids_sha256'],peer['origin_tokens'],peer['cache_salt_sha256']) == (
                case['origin_input_ids_sha256'],case['origin_tokens'],case['cache_salt_sha256'])
            assert digest(ids[:1024]) == plan['semantic_prefix1024_sha256']
        peers.append(peer); start += length
    packet = dict(plan=plan,rank=ps.tp_rank,invocation=_invocation,peers=peers,
                  logical_tokens=start,physical_tokens=len(forward.input_ids),mode='EXTEND')
    if _writer is None:
        _writer = Writer(packet)
    return packet


def prepare_packed(batch, forward, runner, plan, cases):
    global _writer, _invocation
    validate_packed_plan(plan)
    if not any(cases): return None
    # Ordinary decode after the selected prefill is outside this collector.
    # Speculative/mixed extend modes are rejected before selecting a range.
    if not forward.forward_mode.is_extend(): return None
    assert not forward.forward_mode.is_target_verify() and not forward.forward_mode.is_draft_extend_v2()
    assert not batch.decoding_reqs and batch.spec_algorithm.is_none() and forward.spec_info is None
    assert not forward.can_run_tbo and not forward.attn_tp_sequence_sharded
    assert not os.environ.get('SGLANG_GLM53_LAYER_INPUT_CAPTURE_PLAN')
    assert not os.environ.get('SGLANG_GLM53_MOE_DECODE_OPERAND_PLAN')
    ps = runner.ps
    assert ps.tp_size == ps.attn_tp_size == 4 and ps.pp_size == 1
    assert ps.dp_size == ps.attn_dp_size == ps.attn_dcp_size == ps.moe_ep_size == ps.moe_dp_size == ps.attn_cp_size == 1
    config = runner.model_config.hf_text_config
    assert (config.hidden_size, config.num_hidden_layers, config.hc_mult) == (4096, 45, 4)
    assert config.mhc and str(runner.model_config.dtype) == 'torch.bfloat16'
    prefixes, lengths = forward.extend_prefix_lens_cpu, forward.extend_seq_lens_cpu
    assert isinstance(prefixes, list) and isinstance(lengths, list)
    assert 0 < len(prefixes) == len(lengths) == len(cases) <= 4
    assert all(type(p) is int and p >= 0 and type(n) is int and n > 0 for p, n in zip(prefixes, lengths))
    matches = []
    for case, prefix, length in zip(cases, prefixes, lengths, strict=True):
        if case is None or prefix + length <= 3072: continue
        assert [prefix, prefix + length] in case['ranges'], 'Unknown selected packed range'
        matches.append((case, [prefix, prefix + length]))
    if not matches: return None
    assert len(matches) == 1, 'One selected range per packed forward'
    case, selected_range = matches[0]
    identity = (case['label'], tuple(selected_range))
    assert identity not in _selected_ranges, 'Duplicate selected packed range'
    logical = sum(lengths); physical = len(forward.input_ids)
    assert logical == forward.extend_num_tokens and 0 < logical <= 1024
    assert logical <= physical <= 4096
    peers, start = [], 0
    for i, (req, selected, prefix, length) in enumerate(zip(batch.reqs, cases, prefixes, lengths, strict=True)):
        ids = integer_ids(req.origin_input_ids); end = prefix + length
        assert end <= len(ids), 'Packed peer exceeds original input IDs'
        salt = sha(req.cache_salt.encode()) if isinstance(req.cache_salt, str) else None
        peer = dict(rid_sha256=sha(req.rid.encode()), origin_input_ids_sha256=digest(ids), origin_tokens=len(ids),
                    cache_salt_sha256=salt, prefix=prefix, extend=length, peer=i, row_start=start,
                    req_slot=req.kv.req_pool_idx, raw_checkpoint_depth=req.kv.mamba_last_track_seqlen,
                    branching_depth=req.mamba_branching_seqlen, case=selected['label'] if selected else None,
                    range=[prefix, end], chunk_input_ids_sha256=digest(ids[prefix:end]))
        assert type(peer['req_slot']) is int and peer['req_slot'] >= 0
        bound = plan['peer_bindings'][peer['rid_sha256']]
        assert bound['phase'] == case['phase']
        assert all(peer[k] == bound[k] for k in ('origin_input_ids_sha256','origin_tokens','cache_salt_sha256'))
        assert peer['chunk_input_ids_sha256'] == bound['range_input_ids_sha256'][str(prefix)+':'+str(end)]
        if selected:
            assert (peer['origin_input_ids_sha256'], peer['origin_tokens'], salt) == (
                selected['origin_input_ids_sha256'], selected['origin_tokens'], selected['cache_salt_sha256'])
            assert peer['chunk_input_ids_sha256'] == plan['range_input_ids_sha256'][str(prefix)+':'+str(end)]
        peers.append(peer); start += length
    _invocation += 1
    packet = dict(plan=plan, rank=ps.tp_rank, invocation=_invocation, peers=peers, logical_tokens=logical,
                  physical_tokens=physical, mode='EXTEND', selection=dict(case=case['label'], range=selected_range))
    if _writer is None: _writer = Writer(packet)
    _selected_ranges.add(identity)
    return packet


class Writer:
    def __init__(self, packet):
        plan = packet['plan']; root = Path(plan['capture_root'])
        assert root.is_absolute() and root.is_dir() and not any(p.is_symlink() for p in (root,*root.parents))
        self.rank = packet['rank']; assert type(self.rank) is int and 0 <= self.rank < 4
        package = Path(__file__).parents[2]
        pins = plan['applied_source_sha256'] | plan['context_source_sha256']
        assert {n:sha((package/n).read_bytes()) for n in pins} == pins
        assert sha(Path(plan['model_config_path']).read_bytes()) == plan['model_config_sha256']
        self.plan = plan; self.bytes = self.transfers = 0; self.seen = set(); self.nonfinite = 0; self.complete = False
        self.range_invocations = {}; self.positive_seen = set()
        directory = root / ('rank-'+str(self.rank)); directory.mkdir(mode=0o700)
        self.raw = (directory/'samples.bin').open('xb'); self.records = (directory/'samples.jsonl').open('x')
        stat = Path('/proc/self/stat').read_text(); birth = int(stat[stat.rfind(')')+2:].split()[19])
        self.emit(dict(kind='source',rank=self.rank,plan_sha256=digest(plan),source_sha256=pins,
                       producer_identity=dict(pid=os.getpid(),birth=birth,boot=Path('/proc/sys/kernel/random/boot_id').read_text().strip()),
                       scope='Immediate consuming-stream D2H; timing and model quality unassessed.'))

    def emit(self, record):
        self.records.write(json.dumps(record,sort_keys=True,allow_nan=False)+'\n'); self.records.flush()

    def append(self, case, stage, context, tensors, *, extra=None):
        import torch
        assert not torch.cuda.is_current_stream_capturing() and not torch.compiler.is_compiling()
        is_packed = packed(self.plan)
        max_bytes, max_packet, max_transfers = PACKED_LIMITS if is_packed else (MAX_BYTES, MAX_PACKET, MAX_TRANSFERS)
        if is_packed:
            selected = context['selection']; selected_range = tuple(selected['range'])
            assert selected['case'] == case and type(context['invocation']) is int and context['invocation'] > 0
            stable = (case, selected_range, stage)
            indices = {(c['label'], tuple(r), 'initial_indices') for c in self.plan['cases'] for r in c['ranges']}
            assert stable in required(self.plan) | indices
            identity = (case, selected_range)
            assert self.range_invocations.get(identity, context['invocation']) == context['invocation']
            self.range_invocations[identity] = context['invocation']
            key = (case, selected_range, context['invocation'], stage)
        else:
            key = (case, stage)
            assert key in required(self.plan) or stage in ('initial_indices','restore_indices','donor_indices','track_indices')
        assert not self.complete and key not in self.seen
        chunks, fields = [], []
        for name,tensor in tensors.items():
            assert tensor.device.type == 'cuda' and tensor.dtype in (torch.bfloat16,torch.float32,torch.int32,torch.int64,torch.bool)
            shape,stride = list(tensor.shape),list(tensor.stride())
            assert 0 < tensor.numel()*tensor.element_size() <= max_packet
            base=tensor.untyped_storage().data_ptr(); pointer=tensor.data_ptr()
            storage_offset=tensor.storage_offset()*tensor.element_size()
            span=(1+sum((n-1)*s for n,s in zip(shape,stride,strict=True)))*tensor.element_size()
            storage_nbytes=tensor.untyped_storage().nbytes()
            assert pointer==base+storage_offset and 0<=storage_offset and storage_offset+span<=storage_nbytes
            value = tensor.detach().contiguous().reshape(-1).view(torch.uint8)
            assert value.numel() > 0
            fields.append(dict(name=name,dtype=str(tensor.dtype),shape=shape,stride=stride,
                               data_ptr=pointer,storage_base=base,storage_offset_bytes=storage_offset,
                               storage_nbytes=storage_nbytes,addressed_span_bytes=span,
                               offset=sum(c.numel() for c in chunks),bytes=value.numel()))
            chunks.append(value)
        size = sum(c.numel() for c in chunks)
        assert 0 < size <= max_packet and self.bytes+size <= max_bytes and self.transfers < max_transfers
        # The byte packet is frozen on the currently consuming forward/scheduler
        # stream and copied immediately, before the next inplace mutation.
        raw = torch.cat(chunks).cpu().numpy().tobytes(); assert len(raw) == size
        for field in fields:
            piece = raw[field['offset']:field['offset']+field['bytes']]
            field['sha256'] = sha(piece)
            field['finite'] = all(math.isfinite(v[0]) for v in struct.iter_unpack('<f',piece)) if field['dtype'] == 'torch.float32' else (
                all((v[0]&0x7f80)!=0x7f80 for v in struct.iter_unpack('<H',piece)) if field['dtype'] == 'torch.bfloat16' else True)
            self.nonfinite += not field['finite']
        record = dict(kind='packet',rank=self.rank,case=case,stage=stage,context=context,extra=extra,
                      offset=self.bytes,bytes=size,sha256=sha(raw),fields=fields,transfer=self.transfers+1,
                      capture_monotonic_ns=time.monotonic_ns(),stream_handle=int(torch.cuda.current_stream().cuda_stream))
        if is_packed: record.update(range=list(selected_range), invocation=context['invocation'])
        self.raw.write(raw); self.raw.flush(); self.bytes += size; self.transfers += 1; self.emit(record); self.seen.add(key)
        if is_packed: self.positive_seen.add(stable)
        completed = required(self.plan) | indices <= self.positive_seen if is_packed else required(self.plan) <= self.seen
        if completed:
            self.complete = True
            complete = dict(kind='capture_complete',rank=self.rank,required_packets=18 if is_packed else 27,
                            payload_bytes=self.bytes,blocking_transfers=self.transfers,nonfinite_fields=self.nonfinite)
            if is_packed: complete['selected_ranges'] = 3
            self.emit(complete)
        return {f['name']:(raw[f['offset']:f['offset']+f['bytes']],f['dtype']) for f in fields}


def packet(forward):
    return getattr(forward,'glm53_kda_cache_boundary',None) if ENABLED else None


def target_peers(value):
    return [p for p in value['peers'] if p['case'] and p['prefix'] == 1024 and p['extend'] == 253]


def integers(field):
    raw,dtype = field; assert dtype in ('torch.int32','torch.int64','torch.bool')
    return [v[0] for v in struct.iter_unpack({'torch.int32':'<i','torch.int64':'<q','torch.bool':'<?'}[dtype],raw)]


def projection(layer, forward, qkv, beta, forget, gate):
    value = packet(forward)
    if value is None or layer != 0: return
    assert not forward.attn_tp_sequence_sharded
    if packed(value['plan']):
        assert (qkv.shape[1], beta.shape[1], forget.shape[1]) == (6144, 16, 2048)
        assert all(t.shape[0] == value['physical_tokens'] and str(t.dtype) == 'torch.bfloat16' for t in (qkv,beta,forget))
        n = value['logical_tokens']
        tensors = {name:t.narrow(0,0,n) for name,t in zip(('qkv','beta','forget'),(qkv,beta,forget))}
        tensors.update(input_ids=forward.input_ids.narrow(0,0,n),positions=forward.positions.narrow(0,0,n))
        _writer.append(value['selection']['case'],'projection',context(value),tensors)
        return
    for p in target_peers(value):
        assert (qkv.shape[1],beta.shape[1],forget.shape[1],gate.shape[1]) == (6144,16,2048,2048)
        assert all(t.shape[0] == value['physical_tokens'] and str(t.dtype)=='torch.bfloat16' for t in (qkv,beta,forget,gate))
        tensors = {name:t.narrow(0,p['row_start'],253) for name,t in zip(('qkv','beta','forget','norm_gate'),(qkv,beta,forget,gate))}
        tensors.update(input_ids=forward.input_ids.narrow(0,p['row_start'],253),positions=forward.positions.narrow(0,p['row_start'],253))
        _writer.append(p['case'],'projection',dict(value,plan=None),tensors)


def layer_cache(pool):
    assert pool.mamba_ckpt_pool is None and pool.mamba_v2p_table is None
    state = pool.mamba2_layer_cache(0)
    assert tuple(state.temporal.shape[1:]) == (16,128,128) and str(state.temporal.dtype) == 'torch.float32'
    assert tuple(state.conv[0].shape[1:]) == (3,6144) and str(state.conv[0].dtype) == 'torch.bfloat16'
    return state


def state_tensors(state, slot, prefix=''):
    assert type(slot) is int and 0 <= slot < state.temporal.shape[0] == state.conv[0].shape[0]
    return {prefix+'state':state.temporal.narrow(0,slot,1),prefix+'history':state.conv[0].narrow(0,slot,1)}


def initial(layer, forward, metadata, pool):
    value = packet(forward)
    if value is None or layer != 0: return
    state = layer_cache(pool)
    if packed(value['plan']):
        names = ('query_start_loc','mamba_cache_indices','track_chunk_idx','track_ssm_h_src','track_ssm_h_dst','track_conv_indices','conv_states_mask_indices')
        indices = {n:getattr(metadata,n) for n in names if getattr(metadata,n,None) is not None and getattr(metadata,n).numel()}
        assert all(t.numel() <= 64 for t in indices.values())
        indices['has_initial_state'] = forward.extend_prefix_lens > 0
        fields = _writer.append(value['selection']['case'],'initial_indices',context(value),indices,
            extra={'absent_or_empty':{n:'absent' if getattr(metadata,n,None) is None else 'empty' for n in names if n not in indices}})
        slots = integers(fields['mamba_cache_indices']); starts = integers(fields['query_start_loc'])
        assert len(slots) == len(set(slots)) == len(value['peers'])
        assert starts == [p['row_start'] for p in value['peers']] + [value['logical_tokens']]
        assert integers(fields['has_initial_state']) == [p['prefix'] > 0 for p in value['peers']]
        value['_slots'] = slots
        value['_initial_mamba_indices'] = metadata.mamba_cache_indices
        _writer.append(value['selection']['case'],'initial',context(value),packed_states(state, slots),extra=packed_state_extra(value))
        return
    for p in target_peers(value):
        names = ('query_start_loc','mamba_cache_indices','track_chunk_idx','track_ssm_h_src','track_ssm_h_dst','track_conv_indices','conv_states_mask_indices')
        indices = {n:getattr(metadata,n) for n in names if getattr(metadata,n,None) is not None and getattr(metadata,n).numel()}
        assert all(t.numel()<=64 for t in indices.values())
        fields = _writer.append(p['case'],'initial_indices',dict(value,plan=None),indices,
                                extra={'absent_or_empty':{n:'absent' if getattr(metadata,n,None) is None else 'empty' for n in names if n not in indices}})
        slots = integers(fields['mamba_cache_indices']); starts = integers(fields['query_start_loc'])
        assert len(slots) == len(value['peers']) and starts[p['peer']:p['peer']+2] == [p['row_start'],p['row_start']+253]
        slot = slots[p['peer']]
        _writer.append(p['case'],'initial',dict(value,plan=None),state_tensors(state,slot),extra=dict(slot=slot,raw_depth=p['raw_checkpoint_depth'],prefix=1024))


def outputs(layer, forward, stage, tensor):
    value = packet(forward)
    if value is None or layer != 0: return
    assert stage in ('conv_output','core') and str(tensor.dtype) == 'torch.bfloat16'
    axis = 0 if stage == 'conv_output' else 1
    assert tuple(tensor.shape[1:]) == (6144,) if axis == 0 else tuple(tensor.shape[2:]) == (16,128) and tensor.shape[0] == 1
    assert tensor.shape[axis] == value['logical_tokens']
    if packed(value['plan']):
        _writer.append(value['selection']['case'],stage,context(value),{stage:tensor})
        return
    for p in target_peers(value):
        _writer.append(p['case'],stage,dict(value,plan=None),{stage:tensor.narrow(axis,p['row_start'],253)})


def packed_states(state, slots):
    tensors = {}
    for i, slot in enumerate(slots):
        values = state_tensors(state,slot)
        tensors.update({name+'_'+str(i):tensor for name,tensor in values.items()})
    return tensors


def packed_state_extra(value):
    return dict(slots=value['_slots'],ranges=[p['range'] for p in value['peers']])


def final(layer, forward, metadata, pool):
    value = packet(forward)
    if value is None or layer != 0 or not packed(value['plan']): return
    # Same metadata object used by the actual conv/extend call; no guessed slot.
    assert metadata.mamba_cache_indices is value['_initial_mamba_indices']
    _writer.append(value['selection']['case'],'final',context(value),
                   packed_states(layer_cache(pool),value['_slots']),extra=packed_state_extra(value))


def restored(forward, pool):
    value = packet(forward)
    if value is None or forward.mamba_cow_src_indices is None: return
    if packed(value['plan']): return
    state = layer_cache(pool)
    targets = target_peers(value)
    if not targets: return
    assert all(t.numel() <= 4 for t in (forward.mamba_cow_src_indices,forward.mamba_cow_dst_indices,forward.req_pool_indices))
    # Read actual COW indices before the runner clears them, and read the
    # actual req->state map rather than guessing a slot from matching numbers.
    for p in targets:
        fields = _writer.append(p['case'],'restore_indices',dict(value,plan=None),{
            'src':pool.translate_mamba_indices(forward.mamba_cow_src_indices),
            'dst':pool.translate_mamba_indices(forward.mamba_cow_dst_indices),
            'addressed':pool.get_mamba_indices(forward.req_pool_indices)})
        src,dst,slots = (integers(fields[n]) for n in ('src','dst','addressed'))
        assert len(src)==len(dst)<=4 and len(slots)==len(value['peers'])
        slot = slots[p['peer']]; assert dst.count(slot)==1
        source = src[dst.index(slot)]
        _writer.append(p['case'],'restored',dict(value,plan=None),
                       state_tensors(state,source,'source_')|state_tensors(state,slot,'restored_'),
                       extra=dict(source_slot=source,restored_slot=slot,prefix=p['prefix']))


def donor(component, req, token_ids_len, is_finished, cache_len):
    if not ENABLED or cache_len != 1024: return
    plan = load_plan(); rid = sha(req.rid.encode())
    if packed(plan): return
    case = next((c for c in plan['cases'] if c['rid_sha256']==rid and c['donor']),None)
    if case is None: return
    assert _writer is not None and rid in _tracked_requests
    assert digest(integer_ids(req.origin_input_ids)) == case['origin_input_ids_sha256']
    assert isinstance(req.cache_salt,str) and sha(req.cache_salt.encode()) == case['cache_salt_sha256']
    assert req.kv.mamba_last_track_seqlen == 1024 and token_ids_len >= 1024
    pool = component.cache.req_to_token_pool
    assert component.cache.enable_mamba_extra_buffer and component.int8_ckpt_pool is None
    state = layer_cache(pool); keep = pool.get_mamba_ping_pong_keep_idx(req)
    assert keep in (0,1) and type(is_finished) is bool
    indices = pool.translate_mamba_indices(req.kv.mamba_ping_pong_track_buffer[keep].reshape(1))
    context = dict(_tracked_requests[rid],finished=is_finished,raw_depth=req.kv.mamba_last_track_seqlen,
                   effective_depth=cache_len,key_floor=min(token_ids_len,cache_len)//1024*1024,keep_index=keep)
    fields = _writer.append(case['label'],'donor_indices',context,{'slot':indices})
    slot = integers(fields['slot'])[0]
    assert slot==context['tracked_slot']
    _writer.append(case['label'],'donor',context,state_tensors(state,slot),extra=dict(slot=slot,depth=1024))


def tracked(layer, forward, pool):
    value = packet(forward)
    if value is None or layer != 0: return
    if packed(value['plan']): return
    state = layer_cache(pool)
    cases = {c['label']:c for c in value['plan']['cases']}
    for p in value['peers']:
        if not p['case'] or not cases[p['case']]['donor'] or p['raw_checkpoint_depth'] != 1024:
            continue
        assert p['prefix'] < 1024 <= p['prefix']+p['extend']
        fields = _writer.append(p['case'],'track_indices',dict(value,plan=None),{
            'indices':forward.mamba_track_indices,'mask':forward.mamba_track_mask})
        slots,mask = integers(fields['indices']),integers(fields['mask'])
        assert len(slots)==len(mask)==len(value['peers']) and mask[p['peer']] is True
        slot=slots[p['peer']]
        _writer.append(p['case'],'tracked',dict(value,plan=None),state_tensors(state,slot),
                       extra=dict(slot=slot,depth=1024,boundary='after_forward_track_copy_before_return'))
        # Retain the exact tracked invocation, never a later prepare's mutable
        # per-request entry. Donation must address the same keep-slot.
        _tracked_requests[p['rid_sha256']]=json.loads(json.dumps(dict(p,invocation=value['invocation'],tracked_slot=slot)))
