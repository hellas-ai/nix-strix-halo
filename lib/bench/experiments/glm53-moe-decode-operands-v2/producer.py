"""Default-off eager numerical observation. No Torch import or IO while disabled."""
from array import array
from contextlib import contextmanager, nullcontext
from contextvars import ContextVar
import hashlib
import json
from numbers import Integral
import os
from pathlib import Path
import struct
import sys

PLAN_PATH = os.environ.get('SGLANG_GLM53_MOE_DECODE_OPERAND_PLAN')
ENABLED = bool(PLAN_PATH)
MAX_BYTES = 5 * 1024**2
MAX_TRANSFERS = 784  # 16 semantic + 672 routes + 48 quant + 48 baseline packets.
LAYERS = tuple(range(3, 45))
SAMPLED = (3, 24, 44)
LABELS = ('14k-c1', '14k-c4', 'long-c1', 'long-c4')
_plan = _writer = None
_steps = {}
_frame = ContextVar('glm53_moe_decode_operand_frame', default=None)

def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()

def hex64(value):
    return isinstance(value, str) and len(value) == 64 and all(c in '0123456789abcdef' for c in value)

def integer(value, minimum=0):
    assert type(value) is int and value >= minimum
    return value

def cpu_integer_sequence(values):
    assert isinstance(values, (list, tuple, array)), 'Expected a CPU integer sequence'
    assert all(isinstance(v, Integral) and not isinstance(v, bool) for v in values)
    return [int(v) for v in values]

def cpu_lengths(values):
    if isinstance(values, (list, tuple, array)):
        result = cpu_integer_sequence(values)
    else:
        import torch
        assert isinstance(values, torch.Tensor) and values.device.type == 'cpu'
        assert values.dtype in (torch.int32, torch.int64) and values.ndim == 1
        result = cpu_integer_sequence(values.tolist())
    assert result and all(v > 0 for v in result)
    return result

def validate_plan(plan, *, require_bound=True):
    assert plan['schema'] == 'GLM53_MOE_DECODE_OPERAND_CAPTURE_V1'
    assert plan['max_total_file_bytes'] == MAX_BYTES and plan['max_blocking_D2H'] == MAX_TRANSFERS
    assert plan['layers'] == list(LAYERS) and plan['sampled_layers'] == list(SAMPLED)
    assert [c['label'] for c in plan['cohorts']] == list(LABELS)
    assert [c['actual_M'] for c in plan['cohorts']] == [1, 4, 1, 4]
    assert all(c['steps'] == 4 for c in plan['cohorts'])
    assert plan['capture_root'] is None or (isinstance(plan['capture_root'], str) and Path(plan['capture_root']).is_absolute())
    assert plan['request_fixture'] is None or (set(plan['request_fixture']) == {'path', 'sha256'}
           and isinstance(plan['request_fixture']['path'], str) and hex64(plan['request_fixture']['sha256']))
    assert plan['scope'] == 'plain eager DECODE TP4 EP1 DP1 CP1 PP1; ordinary T1/top_p.95; no performance or model-law claim'
    assert plan['source_sha256'] and all(isinstance(k, str) and not k.startswith('/') and '..' not in Path(k).parts
                                      and hex64(v) for k, v in plan['source_sha256'].items())
    assert set(plan['checkpoint']) == {'config_path', 'config_sha256', 'index_path', 'index_sha256', 'header_revision', 'header_archive_sha256'}
    assert all(hex64(plan['checkpoint'][key]) for key in ('config_sha256', 'index_sha256', 'header_archive_sha256'))
    assert plan['checkpoint']['header_revision'] == 'eb9eb208eb0d988989d07a6a12d0fdeb5f52574a'
    all_rids = []
    for case in plan['cohorts']:
        peers = case['peers']
        if peers is None:
            assert not require_bound, 'Unbound cohort: refuse before lease or runtime activation'
            continue
        assert isinstance(peers, list) and len(peers) == case['actual_M']
        for peer in peers:
            assert set(peer) == {'rid_sha256', 'origin_sha256', 'origin_tokens', 'cache_salt_sha256', 'seq_len_range'}
            assert all(hex64(peer[k]) for k in ('rid_sha256', 'origin_sha256', 'cache_salt_sha256'))
            integer(peer['origin_tokens'], 1)
            limits = peer['seq_len_range']
            assert isinstance(limits, list) and len(limits) == 2
            assert 1 <= integer(limits[0], 1) <= integer(limits[1], 1) <= 131072
            all_rids.append(peer['rid_sha256'])
    assert len(all_rids) == len(set(all_rids)), 'Duplicate RID binding'
    if require_bound:
        assert plan['capture_root'] and plan['request_fixture'], 'Unbound namespace or fixture: refuse before lease'
    return plan

def load_plan():
    global _plan
    if _plan is None:
        assert not sys.flags.optimize, 'Observation guards require optimization disabled'
        raw = Path(PLAN_PATH).read_bytes()
        assert len(raw) <= 65536
        _plan = validate_plan(json.loads(raw))
        package = Path(__file__).parents[2]
        assert {p: hashlib.sha256((package/p).read_bytes()).hexdigest() for p in _plan['source_sha256']} == _plan['source_sha256']
        for key in ('config', 'index'):
            assert hashlib.sha256(Path(_plan['checkpoint'][key+'_path']).read_bytes()).hexdigest() == _plan['checkpoint'][key+'_sha256']
        fixture = _plan['request_fixture']
        assert hashlib.sha256(Path(fixture['path']).read_bytes()).hexdigest() == fixture['sha256']
    return _plan

def prepare(batch, forward, runner):
    if not ENABLED:
        return None
    plan = load_plan()
    assert runner.server_args.disable_cuda_graph is True
    assert not os.environ.get('SGLANG_GLM53_LAYER_INPUT_CAPTURE_PLAN'), 'Separate observer namespaces cannot coexist'
    assert batch.spec_algorithm.is_none() and forward.spec_info is None and not runner.is_draft_worker
    ps = runner.ps
    assert ps.tp_size == ps.attn_tp_size == 4 and ps.pp_size == 1
    assert ps.dp_size == ps.attn_dp_size == ps.attn_dcp_size == ps.moe_ep_size == ps.moe_dp_size == ps.attn_cp_size == 1
    assert not forward.can_run_tbo and not forward.attn_tp_sequence_sharded
    config = runner.model_config.hf_text_config
    assert config.mhc and (config.hidden_size, config.num_hidden_layers, config.hc_mult) == (4096, 45, 4)
    assert str(runner.model_config.dtype) == 'torch.bfloat16'
    if not forward.forward_mode.is_decode():
        return None
    rids = [hashlib.sha256(req.rid.encode()).hexdigest() for req in batch.reqs]
    case = next((c for c in plan['cohorts'] if set(rids) == {p['rid_sha256'] for p in c['peers']}), None)
    if case is None or _steps.get(case['label'], 0) == 4:
        return None
    assert len(rids) == len(set(rids)) == forward.batch_size == case['actual_M']
    lengths = cpu_lengths(forward.seq_lens_cpu)
    assert len(lengths) == len(rids)
    expected = {p['rid_sha256']: p for p in case['peers']}
    peers = []
    for req, rid, length in zip(batch.reqs, rids, lengths, strict=True):
        binding = expected[rid]
        origin = cpu_integer_sequence(req.origin_input_ids)
        assert len(origin) == binding['origin_tokens'] and digest(origin) == binding['origin_sha256']
        assert isinstance(req.cache_salt, str)
        salt = hashlib.sha256(req.cache_salt.encode()).hexdigest()
        assert salt == binding['cache_salt_sha256']
        if not binding['seq_len_range'][0] <= length <= binding['seq_len_range'][1]:
            return None
        slots = dict(req_slot=req.kv.req_pool_idx, keep_buffer_index=req.kv.mamba_last_track_idx,
                     checkpoint_depth=req.kv.mamba_last_track_seqlen)
        assert all(v is None or (type(v) is int and v >= 0) for v in slots.values())
        assert slots['req_slot'] is not None
        peers.append(dict(rid_sha256=rid, origin_sha256=binding['origin_sha256'],
                          origin_tokens=len(origin), cache_salt_sha256=salt, seq_len=length, **slots))
    step = _steps.get(case['label'], 0)
    _steps[case['label']] = step + 1
    return dict(plan=plan, rank=integer(ps.tp_rank), cohort=case['label'], step=step,
                M=len(peers), peers=peers, seq_lens=lengths, semantic_done=False)

class Writer:
    def __init__(self, packet):
        self.rank = packet['rank']; assert 0 <= self.rank < 4
        self.plan_sha = digest(packet['plan'])
        root = Path(packet['plan']['capture_root'])
        assert root.is_dir() and not any(p.is_symlink() for p in (root, *root.parents))
        self.out = root / ('rank-'+str(self.rank)); self.out.mkdir(mode=0o700)
        self.raw = (self.out/'operands.bin').open('xb')
        self.records = (self.out/'records.jsonl').open('x')
        self.bytes = self.record_bytes = self.transfers = 0
        self.seen = set(); self.complete = False
        self.required = {(c['label'], step, layer, stage) for c in packet['plan']['cohorts']
            for step in range(4) for layer in LAYERS for stage in ('routes', 'dispatch', 'gate_complete')}
        stat = Path('/proc/self/stat').read_text().rsplit(')', 1)[1].split()
        self.emit(dict(kind='source', rank=self.rank, plan_sha256=self.plan_sha,
            producer_pid=os.getpid(), producer_birth=int(stat[19]),
            producer_boot=Path('/proc/sys/kernel/random/boot_id').read_text().strip(),
            source_sha256=packet['plan']['source_sha256'],
            scope=packet['plan']['scope'], synchronization='Blocking diagnostic D2H; no model timing claim'))

    def emit(self, value):
        encoded = json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False)+'\n'
        size = len(encoded.encode())
        assert self.bytes+self.record_bytes+size <= MAX_BYTES, 'Total observation file budget exceeded'
        self.records.write(encoded); self.records.flush(); self.record_bytes += size

    def mark(self, packet, layer, stage, **metadata):
        assert self.rank == packet['rank'] and self.plan_sha == digest(packet['plan'])
        key = (packet['cohort'], packet['step'], layer, stage)
        assert key in self.required and key not in self.seen, 'Repeated or unknown capture identity'
        self.seen.add(key)
        self.emit(dict(kind=stage, cohort=packet['cohort'], step=packet['step'], layer=layer, **metadata))

    def append(self, packet, layer, kind, names):
        import torch
        assert not torch.cuda.is_current_stream_capturing() and not torch.compiler.is_compiling()
        chunks, fields = [], []
        for name, tensor in names.items():
            assert tensor.device.type == 'cuda'
            dtype, shape, stride = str(tensor.dtype), list(tensor.shape), list(tensor.stride())
            assert dtype in ('torch.bfloat16', 'torch.float8_e4m3fn', 'torch.float32', 'torch.int32', 'torch.int64')
            bits = tensor.detach().contiguous().reshape(-1).view(torch.uint8)
            size = bits.numel(); assert size > 0
            fields.append(dict(name=name, dtype=dtype, shape=shape, stride=stride,
                               offset=sum(t.numel() for t in chunks), bytes=size))
            chunks.append(bits)
        size = sum(t.numel() for t in chunks)
        assert 0 < size <= 131072 and self.transfers < MAX_TRANSFERS
        assert self.bytes+self.record_bytes+size <= MAX_BYTES
        raw = torch.cat(chunks).cpu().numpy().tobytes(); assert len(raw) == size
        values = {}
        for field in fields:
            data = raw[field['offset']:field['offset']+field['bytes']]
            field['sha256'] = hashlib.sha256(data).hexdigest()
            dtype = field['dtype']
            if dtype == 'torch.float32':
                decoded = [v[0] for v in struct.iter_unpack('<f', data)]
                assert all(abs(v) < float('inf') for v in decoded), 'Nonfinite normal operands'
            elif dtype == 'torch.bfloat16':
                assert all((v[0] & 0x7f80) != 0x7f80 for v in struct.iter_unpack('<H', data)), 'Nonfinite normal operands'
                decoded = None
            elif dtype == 'torch.float8_e4m3fn':
                assert all((v & 0x7f) != 0x7f for v in data), 'NaN normal FP8 operands'
                decoded = None
            else:
                decoded = [v[0] for v in struct.iter_unpack('<i' if dtype == 'torch.int32' else '<q', data)]
            values[field['name']] = decoded
        offset = self.bytes
        self.raw.write(raw); self.raw.flush(); self.bytes += size; self.transfers += 1
        self.emit(dict(kind=kind, cohort=packet['cohort'], step=packet['step'], layer=layer,
            offset=offset, bytes=size, sha256=hashlib.sha256(raw).hexdigest(), transfer=self.transfers, fields=fields))
        return values

def writer(packet):
    global _writer
    if _writer is None:
        _writer = Writer(packet)
    assert _writer.rank == packet['rank'] and _writer.plan_sha == digest(packet['plan'])
    return _writer

@contextmanager
def _selected_layer(layer, forward, packet):
    import torch
    assert not torch.cuda.is_current_stream_capturing() and not torch.compiler.is_compiling()
    assert not forward.attn_tp_sequence_sharded and not forward.can_run_tbo
    assert len(forward.input_ids) == len(forward.positions) == forward.batch_size == packet['M']
    assert cpu_lengths(forward.seq_lens_cpu) == packet['seq_lens'], 'Eager padding changed sequence correspondence'
    w = writer(packet)
    if not packet['semantic_done']:
        values = w.append(packet, -1, 'semantic', dict(input_ids=forward.input_ids,
            positions=forward.positions, req_pool_indices=forward.req_pool_indices))
        assert values['positions'] == [n-1 for n in packet['seq_lens']]
        assert values['req_pool_indices'] == [p['req_slot'] for p in packet['peers']]
        assert len(values['input_ids']) == packet['M']
        w.emit(dict(kind='step', cohort=packet['cohort'], step=packet['step'], M=packet['M'], peers=packet['peers']))
        packet['semantic_done'] = True
    frame = dict(packet=packet, layer=layer, gate=False, kernel=False, complete=False)
    assert _frame.get() is None, 'Nested or stale MoE observation context'
    token = _frame.set(frame)
    try:
        yield
        assert frame['gate'] and frame['kernel'] and frame['complete'], 'Selected gate/up bypassed the per-route GEMV observation branch'
        if layer == 44 and w.seen == w.required and not w.complete:
            w.complete = True
            w.emit(dict(kind='capture_complete', required_records=len(w.required),
                blocking_D2H=w.transfers, payload_bytes=w.bytes, metadata_bytes=w.record_bytes,
                numerical_equivalence='UNASSESSED', graph_equivalence='UNASSESSED', performance='UNASSESSED'))
            w.raw.close(); w.records.close()
    finally:
        _frame.reset(token)

def layer_context(layer, forward):
    if not ENABLED:
        return nullcontext()
    packet = getattr(forward, 'glm53_moe_decode_operands', None)
    if packet is None or layer not in LAYERS:
        return nullcontext()
    return _selected_layer(layer, forward, packet)

def before_gate(hidden, B, Bs, ids, weights, mul_route, top_k, block_shape, pre_quant):
    frame = _frame.get()
    if not ENABLED or frame is None:
        return
    import torch
    packet, layer = frame['packet'], frame['layer']; m = packet['M']
    assert not frame['gate'] and not mul_route and top_k == 8 and block_shape == [128, 128]
    assert hidden.dtype == torch.bfloat16 and tuple(hidden.shape) == (m, 4096)
    assert ids.dtype == torch.int32 and weights.dtype == torch.float32
    assert tuple(ids.shape) == tuple(weights.shape) == (m, 8)
    assert hidden.is_contiguous() and ids.is_contiguous() and weights.is_contiguous()
    names = dict(topk_ids=ids, topk_weights=weights)
    if layer in SAMPLED:
        names['BF16_input'] = hidden
    values = writer(packet).append(packet, layer, 'operand_routes', names)
    route_ids, route_weights = values['topk_ids'], values['topk_weights']
    assert all(-1 <= e < 288 for e in route_ids) and all(w >= 0 for w in route_weights)
    active = [e for e, w in zip(route_ids, route_weights, strict=True) if e >= 0 and w != 0]
    union = sorted(set(active))
    writer(packet).mark(packet, layer, 'routes', active_slots=len(active), unique_experts=len(union),
                         expert_multiplicity=[[e, active.count(e)] for e in union])
    frame.update(gate=True, ids=ids, weights=weights, B=B, Bs=Bs, pre_quant=pre_quant)

def before_kernel(A, As, B, Bs, C, ids, weights, top_k, mul_route, block_shape, n, k, kg, bn, skip_zero):
    frame = _frame.get()
    if not ENABLED or frame is None or top_k != 8:
        return
    import torch
    packet, layer = frame['packet'], frame['layer']; m = packet['M']
    assert frame['gate'] and not frame['kernel'] and not frame['complete']
    assert ids is frame['ids'] and weights is frame['weights'] and B is frame['B'] and Bs is frame['Bs']
    assert (n, k, kg, bn, top_k, mul_route, block_shape, skip_zero) == (1024, 4096, 16, 2, 8, False, [128, 128], True)
    assert A.dtype == B.dtype == torch.float8_e4m3fn and As.dtype == Bs.dtype == torch.float32
    assert C.dtype == torch.bfloat16 and tuple(A.shape) == (m, 4096) and tuple(As.shape) == (m, 32)
    assert tuple(B.shape) == (288, 1024, 4096) and tuple(Bs.shape) == (288, 8, 32)
    assert C.numel() == m*8*1024 and C.is_contiguous() and A.is_contiguous() and B.is_contiguous() and Bs.is_contiguous()
    assert C is not A and C is not B
    if layer in SAMPLED:
        writer(packet).append(packet, layer, 'operand_quantized', dict(FP8_input=A, activation_scales=As))
    writer(packet).mark(packet, layer, 'dispatch', actual_M=m, A_scale_stride=list(As.stride()),
        pre_quant=frame['pre_quant'], output_shape=list(C.shape), branch='gfx1151_fp8_moe_gemv_BN2_KG16')
    frame.update(kernel=True, C=C)

def after_kernel(C, top_k, mul_route):
    frame = _frame.get()
    if not ENABLED or frame is None or top_k != 8:
        return
    packet, layer = frame['packet'], frame['layer']
    assert frame['kernel'] and not frame['complete'] and C is frame['C'] and not mul_route
    if layer in SAMPLED:
        writer(packet).append(packet, layer, 'operand_baseline', dict(baseline_gate_up=C))
    writer(packet).mark(packet, layer, 'gate_complete')
    frame['complete'] = True
