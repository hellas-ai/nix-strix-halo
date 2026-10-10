"""Unapplied, bounded numerical diagnostic; default import has no Torch/GPU use.

Marked eager prefills deliberately block for bounded D2H samples. No timings or
model-law claims are supported. The existing owned arm supplies lifetime/lease.
"""
import hashlib
import json
import math
import os
from array import array
from numbers import Integral
from pathlib import Path
import struct
import sys

PLAN_PATH = os.environ.get('SGLANG_GLM53_LAYER_INPUT_CAPTURE_PLAN')
ENABLED = bool(PLAN_PATH)
MAX_BYTES = 64 * 1024**2
MAX_TRANSFERS = 4096
MAX_PACKET_BYTES = 256 * 1024
_writer = None
_plan = None


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def cpu_integer_sequence(values):
    """Canonical CPU token IDs; never coerce a device tensor or truncate floats."""
    assert isinstance(values, (list, tuple, array)), 'Expected a CPU integer sequence'
    assert all(isinstance(value, Integral) and not isinstance(value, bool) for value in values)
    return [int(value) for value in values]


def load_plan():
    global _plan
    if _plan is None:
        if sys.flags.optimize:
            raise RuntimeError('Diagnostic guards require Python optimization disabled')
        raw = Path(PLAN_PATH).read_bytes()
        assert len(raw) <= 65536
        _plan = json.loads(raw)
        assert _plan['schema'] == 'glm53-layer-input-capture-v1'
        assert len(_plan['cases']) == 7 and len({r['rid_sha256'] for r in _plan['cases']}) == 7
        assert _plan['max_payload_bytes'] == MAX_BYTES and _plan['max_blocking_D2H'] == MAX_TRANSFERS
    return _plan


def positions(prefixes, lengths, cases):
    """Actual concatenated logical-row mapping; never reads GPU positions."""
    assert len(prefixes) == len(lengths) == len(cases) <= 4
    result, start = [], 0
    for index, (prefix, length, case) in enumerate(zip(prefixes, lengths, cases, strict=True)):
        assert type(prefix) is int and type(length) is int and prefix >= 0 and length > 0
        if case is not None:
            assert case['positions'] and all(p in (1023, 1276) for p in case['positions'])
            for position in case['positions']:
                if prefix <= position < prefix+length:
                    result.append(dict(case=case['label'], peer=index, position=position,
                        physical_row=start+position-prefix, prefix=prefix, extend=length))
        start += length
    return result, start


def prepare(batch, forward, runner):
    if not ENABLED:
        return None
    plan = load_plan()
    selected = {row['rid_sha256']: row for row in plan['cases']}
    cases = [selected.get(hashlib.sha256(req.rid.encode()).hexdigest()) for req in batch.reqs]
    if not any(cases) or forward.forward_mode.is_decode():
        return None
    assert forward.forward_mode.is_extend() and not forward.forward_mode.is_target_verify()
    assert not batch.decoding_reqs and batch.spec_algorithm.is_none() and forward.spec_info is None
    assert runner.ps.tp_size == runner.ps.attn_tp_size == 4 and runner.ps.pp_size == 1
    assert runner.ps.dp_size == runner.ps.attn_dp_size == runner.ps.attn_dcp_size == 1
    # ParallelState has EP/DP widths, not a moe_tp_size attribute. Installed
    # derive_parallel_widths uses TP // EP // MoE-DP; TP4/EP1/DP1 gives MoE-TP4.
    # CP1 also excludes the installed MOE_DP-to-ATTN_CP group alias.
    assert runner.ps.moe_ep_size == runner.ps.moe_dp_size == runner.ps.attn_cp_size == 1
    assert not forward.can_run_tbo
    config = runner.model_config.hf_text_config
    assert config.mhc and (config.hidden_size, config.num_hidden_layers, config.hc_mult) == (4096, 45, 4)
    assert str(runner.model_config.dtype) == 'torch.bfloat16'
    prefixes, lengths = forward.extend_prefix_lens_cpu, forward.extend_seq_lens_cpu
    assert isinstance(prefixes, list) and isinstance(lengths, list)
    samples, tokens = positions(prefixes, lengths, cases)
    if not samples:
        return None
    assert tokens == forward.extend_num_tokens == len(forward.input_ids)
    peers = []
    for i, (req, case) in enumerate(zip(batch.reqs, cases, strict=True)):
        origin = cpu_integer_sequence(req.origin_input_ids)
        origin_sha = digest(origin)
        salt_sha = hashlib.sha256(req.cache_salt.encode()).hexdigest() if isinstance(req.cache_salt, str) else None
        if case is not None:
            assert origin_sha == case['origin_input_ids_sha256'] and len(origin) == case['origin_tokens']
            assert salt_sha == case['cache_salt_sha256']
            assert digest(origin[:1024]) == plan['semantic_prefix1024_sha256']
        peers.append(dict(rid_sha256=hashlib.sha256(req.rid.encode()).hexdigest(),
            origin_sha256=origin_sha, origin_tokens=len(origin), cache_salt_sha256=salt_sha,
            prefix=prefixes[i], extend=lengths[i], req_slot=req.kv.req_pool_idx,
            raw_checkpoint_depth=req.kv.mamba_last_track_seqlen,
            keep_buffer_index=req.kv.mamba_last_track_idx,
            branching_depth=req.mamba_branching_seqlen))
    return dict(plan=plan, rank=runner.ps.tp_rank, samples=samples, logical_tokens=tokens,
        peers=peers, mode='EXTEND', batch_size=len(peers), initial_gpu_metadata=False,
        physical_tokens=tokens)


class Writer:
    def __init__(self, packet):
        plan = packet['plan']; root = Path(plan['capture_root'])
        assert root.is_absolute() and root.is_dir()
        assert not any(p.is_symlink() for p in (root, *root.parents))
        assert plan['max_payload_bytes'] == MAX_BYTES and plan['max_blocking_D2H'] == MAX_TRANSFERS
        self.rank = packet['rank']; self.plan_sha = digest(plan)
        assert type(self.rank) is int and 0 <= self.rank < 4
        package = Path(__file__).parents[2]
        hashes = {name: hashlib.sha256((package/name).read_bytes()).hexdigest()
                  for name in plan['applied_source_sha256']}
        assert hashes == plan['applied_source_sha256']
        context_hashes = {name: hashlib.sha256((package/name).read_bytes()).hexdigest()
                          for name in plan['context_source_sha256']}
        assert context_hashes == plan['context_source_sha256']
        assert hashlib.sha256(Path(plan['model_config_path']).read_bytes()).hexdigest() == plan['model_config_sha256']
        self.out = root / ('rank-'+str(self.rank)); self.out.mkdir(mode=0o700)
        self.raw = (self.out/'samples.bin').open('xb')
        self.records = (self.out/'samples.jsonl').open('x')
        self.bytes = self.transfers = 0
        self.seen = set()
        self.complete = False
        self.nonfinite_fields = 0
        self.required = set()
        for case in plan['cases']:
            for position in case['positions']:
                for name in ('input_id', 'position'):
                    self.required.add((case['label'],position,-1,'semantic_gpu_rows',name))
                for layer in range(45):
                    for stage in plan['required_stages']:
                        self.required.add((case['label'],position,layer,stage,'hidden'))
                for layer in plan['kda_layer_ids']:
                    for name in ('qkv','beta','forget','norm_gate'):
                        self.required.add((case['label'],position,layer,'kda_projection_rows',name))
                    self.required.add((case['label'],position,layer,'kda_core_rows','core'))
        assert len(self.required) == 3536
        self.emit(dict(kind='source', rank=self.rank, plan_sha256=self.plan_sha,
            applied_source_sha256=hashes, context_source_sha256=context_hashes,
            model_config_sha256=plan['model_config_sha256'],
            synchronization='One blocking CPU transfer per packet; instrumentation changes execution timing.'))

    def emit(self, record):
        self.records.write(json.dumps(record, sort_keys=True, allow_nan=False)+'\n')
        self.records.flush()

    def append(self, packet, kind, layer, names, *, row_axis):
        import torch  # Only selected diagnostic packets initialize/import Torch.
        assert not torch.cuda.is_current_stream_capturing() and not torch.compiler.is_compiling()
        assert self.rank == packet['rank'] and self.plan_sha == digest(packet['plan'])
        chunks, descriptions = [], []
        selections = packet['samples'] if row_axis is not None else [None]
        for sample in selections:
            for name, (tensor, axis) in names.items():
                if tensor is None:
                    descriptions.append(dict(name=name, sample=sample, absent=True)); continue
                assert tensor.device.type == 'cuda'
                assert tensor.dtype in (torch.bfloat16, torch.float32, torch.int32, torch.int64, torch.bool)
                shape, stride = list(tensor.shape), list(tensor.stride())
                if sample is not None:
                    assert tensor.shape[axis] == packet['physical_tokens'], 'Token-sharded stage lacks proven row correspondence'
                    validate_shape(kind, name, tensor.shape, axis)
                    validate_dtype(kind, name, str(tensor.dtype))
                    tensor = tensor.narrow(axis, sample['physical_row'], 1)
                    key = (sample['case'], sample['position'], layer, kind, name)
                    assert key not in self.seen, 'Repeated or stale sample identity'
                    self.seen.add(key)
                else:
                    assert tensor.numel() <= 64, 'Metadata tensor unexpectedly large'
                value = tensor.detach().contiguous().reshape(-1).view(torch.uint8)
                assert value.numel() > 0 or (sample is None and tensor.dtype in
                    (torch.int32, torch.int64, torch.bool)), 'Empty field must be integer or boolean metadata'
                descriptions.append(dict(name=name, sample=sample, dtype=str(tensor.dtype),
                    original_shape=shape, original_stride=stride, selected_shape=list(tensor.shape),
                    packet_byte_offset=sum(v.numel() for v in chunks), bytes=value.numel()))
                if value.numel() == 0:
                    descriptions[-1]['empty'] = True
                else:
                    chunks.append(value)
        assert descriptions
        size = sum(v.numel() for v in chunks)
        assert row_axis is None or size > 0
        assert size <= MAX_PACKET_BYTES and self.bytes+size <= MAX_BYTES and self.transfers+(size > 0) <= MAX_TRANSFERS
        # uint8 concatenation preserves every dtype's bits; the immediate blocking
        # copy precedes future inplace writes on this consuming forward stream.
        raw = torch.cat(chunks).cpu().numpy().tobytes() if size else b''
        assert len(raw) == size
        for description in descriptions:
            if description.get('absent'):
                continue
            begin, length = description['packet_byte_offset'], description['bytes']
            value = raw[begin:begin+length]
            dtype = description['dtype']
            description['finite'] = (all(abs(v[0]) < float('inf') for v in struct.iter_unpack('<f', value))
                if dtype == 'torch.float32' else all((v[0] & 0x7f80) != 0x7f80 for v in struct.iter_unpack('<H', value))
                if dtype == 'torch.bfloat16' else True)
            description['sha256'] = hashlib.sha256(value).hexdigest()
            self.nonfinite_fields += not description['finite']
            if kind == 'semantic_gpu_rows':
                assert dtype in ('torch.int32', 'torch.int64')
                actual = struct.unpack('<i' if dtype == 'torch.int32' else '<q', value)[0]
                sample = description['sample']
                case = next(c for c in packet['plan']['cases'] if c['label'] == sample['case'])
                expected = (sample['position'] if description['name'] == 'position'
                    else case['sample_input_ids'][str(sample['position'])])
                assert actual == expected, 'GPU semantic row differs from the sealed CPU identity'
                description['actual'] = actual
        offset = self.bytes; self.raw.write(raw); self.raw.flush()
        self.bytes += size; self.transfers += size > 0
        self.emit(dict(kind=kind, rank=self.rank, layer=layer, offset=offset, bytes=size,
            sha256=hashlib.sha256(raw).hexdigest(), transfer=self.transfers,
            blocking_transfer=size > 0,
            context={k:packet[k] for k in ('mode', 'batch_size', 'logical_tokens', 'physical_tokens', 'peers')},
            backend_host_flags=packet.get('backend_host_flags'), fields=descriptions))
        if not self.complete and self.required <= self.seen:
            self.complete = True
            self.emit(dict(kind='capture_complete', rank=self.rank, plan_sha256=self.plan_sha,
                required_sample_fields=len(self.required),
                payload_bytes=self.bytes, blocking_transfers=self.transfers,
                nonfinite_fields=self.nonfinite_fields,
                scope='Sample coverage only; numerical equivalence and parent ownership are unassessed.'))


def validate_shape(kind, name, shape, axis):
    """Actual checkpoint widths; 6144 is packed local QKV, not model hidden."""
    shape = tuple(shape)
    if kind == 'semantic_gpu_rows':
        assert axis == 0 and len(shape) == 1
    elif name in ('h_res', 'h_post'):
        assert axis == 0 and math.prod(shape[1:]) == (16 if name == 'h_res' else 4)
    elif kind == 'kda_projection_rows':
        width = {'qkv': 6144, 'beta': 16, 'forget': 2048, 'norm_gate': 2048}[name]
        assert axis == 0 and len(shape) == 2 and shape[1] == width
    elif kind == 'kda_core_rows':
        assert axis == 1 and len(shape) == 4 and shape[0] == 1 and shape[2:] == (16,128)
    elif name == 'residual' or kind in ('layer_entry', 'layer_exit'):
        assert axis == 0 and (shape[1:] in ((4096,), (16384,), (4,4096)))
    else:
        assert axis == 0 and len(shape) == 2 and shape[1] == 4096


def validate_dtype(kind, name, dtype):
    if kind == 'semantic_gpu_rows':
        assert dtype in ('torch.int32', 'torch.int64')
    else:
        assert dtype == ('torch.float32' if name in ('h_res','h_post') else 'torch.bfloat16')


def record(layer, kind, forward, tensors):
    global _writer
    if not ENABLED:
        return
    packet = getattr(forward, 'glm53_layer_input_capture', None)
    if packet is None:
        return
    assert not forward.attn_tp_sequence_sharded, 'Token-sharded execution is outside this row mapping'
    packet['physical_tokens'] = len(forward.input_ids)
    assert packet['physical_tokens'] >= packet['logical_tokens']
    assert len(forward.positions) == packet['physical_tokens']
    if kind in ('layer_entry','layer_exit'):
        assert tensors['residual'][0] is None, 'Unexpected residual lifetime invalidates the source budget'
    assert type(layer) is int and 0 <= layer < 45
    if _writer is None:
        _writer = Writer(packet)
    if not packet['initial_gpu_metadata']:
        names = ('req_pool_indices', 'mamba_track_indices', 'mamba_track_mask', 'mamba_track_seqlens')
        _writer.append(packet, 'forward_gpu_metadata', -1,
            {name:(getattr(forward,name,None),0) for name in names}, row_axis=None)
        _writer.append(packet, 'semantic_gpu_rows', -1,
            {'input_id':(forward.input_ids,0), 'position':(forward.positions,0)}, row_axis=True)
        packet['initial_gpu_metadata'] = True
    _writer.append(packet, kind, layer, tensors, row_axis=True)


def cache_metadata(layer, forward, metadata):
    global _writer
    if not ENABLED:
        return
    packet = getattr(forward, 'glm53_layer_input_capture', None)
    if packet is None:
        return
    if _writer is None:
        _writer = Writer(packet)
    names = ('query_start_loc', 'mamba_cache_indices', 'track_chunk_idx',
             'track_ssm_h_src', 'track_ssm_h_dst', 'track_conv_indices', 'conv_states_mask_indices')
    track = metadata.has_mamba_track_mask
    assert type(track) is bool
    _writer.append(dict(packet, backend_host_flags={'has_mamba_track_mask': track}), 'kda_cache_metadata', layer,
        {name:(getattr(metadata,name,None),0) for name in names}, row_axis=None)
