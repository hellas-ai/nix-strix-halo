#!/usr/bin/env python3
"""Prospective layer-0 KDA selector diagnostic; prepare/cpu never initialize HIP."""
from __future__ import annotations
import argparse
from contextlib import contextmanager
from datetime import datetime, timezone
import faulthandler
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import shutil
import sys
import time

sys.dont_write_bytecode = True
G = Path('/mnt/Home/src/nixos-config/artifacts/glm53-campaign')
ORIGIN = G / 'prefill/codex/safe-gate-fixture-v4'
ORIGIN_SHA = 'e4201d9f5f2f9c82f388568797045c4c672dba397cb4af3b35da34ef7d4b7399'
WRAPPER_ORIGIN = G / 'prefill/codex/fp8-scale-native-fixture-v5'
WRAPPER_SHA = '06812b6437367cab7dafc5d6a4494746167b57ae2b54cf3121848b7d11ccf554'
RUNTIME = '/nix/store/zm7d3v2fi4wn4xswc0b5pxsj8wy896gx-sglang-rocm-gfx1151-0.5.20'
PACKAGE = Path(RUNTIME) / 'lib/python3.13/site-packages/sglang'
BOUNDS = dict(fixture_seconds=600, guardian_seconds=630, parent_seconds=660,
              max_allocated_bytes_exclusive=1 << 30, max_reserved_bytes_exclusive=1 << 30)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def atom(path, value):
    temporary = path.with_suffix(path.suffix + '.tmp')
    with temporary.open('w') as file:
        json.dump(value, file, indent=2, sort_keys=True, allow_nan=False)
        file.write('\n'); file.flush(); os.fsync(file.fileno())
    temporary.replace(path)


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    return module


def matrix():
    return [dict(label='alone72', order=['target'], lengths=[72], slots=[3], negative=False),
            *[dict(label='peer' + str(n), order=['target', 'peer'], lengths=[72, n],
                   slots=[3, 0], negative=False) for n in (895, 896, 897)],
            dict(label='permuted896', order=['peer', 'target'], lengths=[896, 72],
                 slots=[1, 4], negative=False),
            dict(label='wrong_slot896', order=['target', 'peer'], lengths=[72, 896],
                 slots=[1, 0], negative=True)]


def fresh_directory(path):
    requested = Path(path).absolute()
    if any(p.is_symlink() for p in (requested, *requested.parents)):
        raise ValueError('Freeze must not traverse symlinks')
    if requested.exists():
        raise FileExistsError('Freeze must be fresh')
    resolved = requested.resolve()
    if any(resolved.is_relative_to(p.resolve()) for p in (ORIGIN, WRAPPER_ORIGIN, Path(RUNTIME))):
        raise ValueError('Freeze is inside a protected source tree')
    return resolved


def fresh_result(path, bundle):
    result = fresh_directory(path)
    if result.is_relative_to(bundle.resolve()):
        raise ValueError('Result is inside its frozen fixture')
    return result


def origin_verified(path, expected):
    if sha(path / 'manifest.json') != expected:
        raise RuntimeError('Origin manifest mismatch')
    manifest = json.loads((path / 'manifest.json').read_text())
    for name, digest in manifest['files'].items():
        if sha(path / name) != digest:
            raise RuntimeError('Origin source mismatch')
    return manifest


def prepare(output):
    output = fresh_directory(output)
    origin_verified(ORIGIN, ORIGIN_SHA); origin_verified(WRAPPER_ORIGIN, WRAPPER_SHA)
    original = json.loads((ORIGIN / 'plan.json').read_text())
    if len(original['source_inventory']) != 20:
        raise RuntimeError('Unexpected reviewed source inventory')
    for name, pin in original['source_inventory'].items():
        if sha(PACKAGE / name) != pin['sha256']:
            raise RuntimeError('Current KDA source differs from reviewed v4')
    output.mkdir(parents=True)
    for source, destination in (('remote-helper.py', 'safe-v4-helper.py'), ('plan.json', 'safe-v4-plan.json')):
        shutil.copyfile(ORIGIN / source, output / destination)
    parameters = [r for r in original['parameters'] if r['layer'] == 0]
    if len(parameters) != 5:
        raise RuntimeError('Expected exactly five layer0 parameter slices')
    for record in parameters:
        shutil.copyfile(ORIGIN / record['file'], output / record['file'])
    shutil.copyfile(__file__, output / 'remote-helper.py')
    for name in ('parent-arm.py', 'remote-guardian.py', 'test-parent-guardian.py', 'test-helper.py'):
        shutil.copyfile(Path(__file__).with_name(name), output / name)
    plan = dict(schema='GLM53_KDA_SELECTOR_CROSSOVER_V1', runtime=RUNTIME,
                remote_helper_sha256=sha(output / 'remote-helper.py'), safe_v4_manifest_sha256=ORIGIN_SHA,
                wrapper_origin_manifest_sha256=WRAPPER_SHA, source_inventory=original['source_inventory'],
                modules={n: sha(output / n) for n in ('safe-v4-helper.py', 'safe-v4-plan.json')},
                parameters=parameters, seed=original['seed'], target_recipe_tokens=192,
                target_tokens=72, peer_tokens=897, peer_seed_offset=10007, trained_layer=0,
                gate_dtype='BF16', lower_bound=-5., heads=16, key_dim=128, value_dim=128,
                pool_slots=6, pool_layer_envelope=3, active_layer=1, bounds=BOUNDS,
                matrix=matrix(), kernel_bodies_changed=False, model_requests=False,
                hardware_counters=False, deployed_page_or_track_interval_attested=False,
                numerical_assessment='REPORT_BITS_AND_FP64_ERRORS_NO_TOLERANCE_PASS',
                scope='Synthetic common-QKV KDA selector/slot diagnostic; no model causality, quality, law or performance qualification.')
    atom(output / 'plan.json', plan)
    atom(output / 'cpu.json', cpu(plan, output))
    parent = (output / 'parent-arm.py').read_text()
    parent = parent.replace("G/'codex/kda-crossover-fixture-v1'", repr(str(output)))
    parent = parent.replace("BUNDLE=" + repr(str(output)), "BUNDLE=Path(" + repr(str(output)) + ")")
    parent = parent.replace('__HELPER_SHA__', plan['remote_helper_sha256']).replace('__PLAN_SHA__', sha(output / 'plan.json'))
    (output / 'parent-arm.py').write_text(parent)
    files = {str(p.relative_to(output)): sha(p) for p in output.rglob('*') if p.is_file()}
    atom(output / 'manifest.json', {'files': files, 'status': 'CPU_PREPARED_GPU_NOT_RUN'})
    return plan, output


def verify(plan, bundle):
    if sha(__file__) != plan['remote_helper_sha256'] or plan['runtime'] != RUNTIME:
        raise RuntimeError('Frozen helper/runtime mismatch')
    required = dict(schema='GLM53_KDA_SELECTOR_CROSSOVER_V1', safe_v4_manifest_sha256=ORIGIN_SHA,
                    wrapper_origin_manifest_sha256=WRAPPER_SHA, target_recipe_tokens=192,
                    target_tokens=72, peer_tokens=897, peer_seed_offset=10007,
                    trained_layer=0, gate_dtype='BF16', lower_bound=-5., heads=16,
                    key_dim=128, value_dim=128, pool_slots=6, pool_layer_envelope=3,
                    active_layer=1, bounds=BOUNDS, matrix=matrix(), kernel_bodies_changed=False,
                    model_requests=False, hardware_counters=False,
                    deployed_page_or_track_interval_attested=False,
                    numerical_assessment='REPORT_BITS_AND_FP64_ERRORS_NO_TOLERANCE_PASS')
    for key, expected in required.items():
        if plan.get(key) != expected:
            raise RuntimeError('Unsupported selector configuration: ' + key)
    if set(plan['modules']) != {'safe-v4-helper.py', 'safe-v4-plan.json'}:
        raise RuntimeError('Incomplete immutable reference inventory')
    for name, digest in plan['modules'].items():
        if sha(bundle / name) != digest:
            raise RuntimeError('Immutable reference changed')
    original = json.loads((bundle / 'safe-v4-plan.json').read_text())
    if plan['seed'] != original['seed'] or plan['source_inventory'] != original['source_inventory']:
        raise RuntimeError('Reviewed source/seed provenance changed')
    if plan['parameters'] != [r for r in original['parameters'] if r['layer'] == 0]:
        raise RuntimeError('Trained layer0 selection changed')
    for name, pin in plan['source_inventory'].items():
        if sha(PACKAGE / name) != pin['sha256']:
            raise RuntimeError('Installed source pin changed')
    for record in plan['parameters']:
        path = bundle / record['file']
        if path.stat().st_size != record['selected_bytes'] or sha(path) != record['selected_sha256']:
            raise RuntimeError('Trained bytes changed')


def cpu(plan, bundle):
    verify(plan, bundle)
    original = load(bundle / 'safe-v4-helper.py', 'crossover_reference_cpu')
    state = [[3., -1., 2.], [-4., 2., 1.]]
    got, out = original.fp64_delta_step(state, [1., 0., 0.], [1., 0., 0.], [2., -3.],
                                       [0., 0., 0.], 0., 0., [0., 0., 0.])
    if len(got) != 2 or any(len(row) != 3 for row in got) or len(out) != 2:
        raise RuntimeError('Independent nonsquare state[V,K] reference contract changed')
    shapes = [dict(label=r['label'], aggregate_tokens=sum(r['lengths']),
                   chunks=sum((n + 63) // 64 for n in r['lengths']),
                   small_grid=sum((n + 63) // 64 for n in r['lengths']) * 16 <= 256) for r in matrix()]
    if not all(r['aggregate_tokens'] <= 1024 for r in shapes):
        raise RuntimeError('Budget exceeded')
    return dict(status='CPU_SOURCE_AND_REFERENCE_PASS', GPU_initialized=False, GPU_run=False,
                immutable_v4_reused=True, source_files_verified=20, parameter_slices_verified=5,
                declared_shapes=shapes, actual_GPU_selector_arguments='UNOBSERVED',
                reference='Reused immutable FP64 state[V,K] recurrence; no GPU numerical claim.')


class Progress:
    def __init__(self, output):
        self.output = output; self.started = time.monotonic(); self.sequence = 0
        self.emit('START', 'runner')

    def emit(self, event, stage, **fields):
        self.sequence += 1
        record = dict(schema='GLM53_KDA_CROSSOVER_PROGRESS_V1', sequence=self.sequence,
                      event=event, stage=stage, utc=datetime.now(timezone.utc).isoformat(),
                      host_elapsed_seconds=time.monotonic() - self.started, **fields)
        line = json.dumps(record, sort_keys=True, allow_nan=False) + '\n'
        with (self.output.parent / 'progress.jsonl').open('a') as file:
            file.write(line); file.flush(); os.fsync(file.fileno())
        atom(self.output.parent / 'progress.json', record)
        # The guardian hashes stdout before persistence; progress files contain
        # only fixture-controlled fields, never arbitrary exception messages.
        print('CROSSOVER_PROGRESS ' + line.rstrip(), flush=True)

    @contextmanager
    def stage(self, stage, **fields):
        self.emit('BEGIN', stage, **fields)
        try:
            yield
        except BaseException as error:
            self.emit('ERROR', stage, error_type=type(error).__name__,
                      error_sha256=hashlib.sha256(str(error).encode()).hexdigest(), **fields)
            raise
        else:
            self.emit('END', stage, **fields)


def fresh_qkv(values):
    # Extend aliases output to V; every call owns all three operand buffers.
    return tuple(x.clone().contiguous() for x in values)


@contextmanager
def observe_intra(module, observations):
    original = module.chunk_kda_fwd_intra

    def observer(*args, **kwargs):
        q = kwargs['q']; chunk_indices = kwargs['chunk_indices']
        rows = int(chunk_indices.shape[0])
        b, h = int(q.shape[0]), int(q.shape[-2])
        diagonal, recompute = kwargs['fuse_diagonal'], kwargs['fuse_recompute']
        if type(diagonal) is not bool or type(recompute) is not bool:
            raise RuntimeError('Fusion arguments must be actual booleans')
        if diagonal != (b * rows * h <= 256) or recompute != diagonal:
            raise RuntimeError('Observed selector disagrees with pinned source')
        observations.append(dict(q_shape=list(q.shape), actual_chunk_index_rows=rows,
                                 physical_B=b, rank_H=h, selector_CTAs=b * rows * h,
                                 observed_fuse_diagonal=diagonal, observed_fuse_recompute=recompute))
        return original(*args, **kwargs)

    module.chunk_kda_fwd_intra = observer
    try:
        yield
    finally:
        module.chunk_kda_fwd_intra = original


def memory(torch):
    result = {name: getattr(torch.cuda, name)(0) for name in
              ('memory_allocated', 'memory_reserved', 'max_memory_allocated', 'max_memory_reserved')}
    if result['max_memory_allocated'] >= 1 << 30 or result['max_memory_reserved'] >= 1 << 30:
        raise RuntimeError('Fixture allocator bound exceeded')
    return result


def tensor_hash(torch, value):
    value = value.detach().cpu().contiguous()
    return dict(shape=list(value.shape), dtype=str(value.dtype),
                sha256=hashlib.sha256(value.view(torch.uint8).numpy().tobytes()).hexdigest())


def bits(torch, left, right):
    left = left.detach().cpu().contiguous(); right = right.detach().cpu().contiguous()
    if left.shape != right.shape or left.dtype != right.dtype:
        raise RuntimeError('Bit comparison dtype/shape differs')
    integer = torch.int16 if left.dtype == torch.bfloat16 else torch.int32
    different = int((left.view(integer) != right.view(integer)).sum())
    result = dict(different_bits=different, elements=left.numel())
    if left.dtype == torch.bfloat16:
        a, b = left.view(torch.int16).long() & 65535, right.view(torch.int16).long() & 65535
        ordered = lambda x: torch.where(x & 32768 != 0, 32768 - (x & 32767), 32768 + (x & 32767))
        result['max_bfloat16_ULP'] = int((ordered(a) - ordered(b)).abs().max())
    return result


def numerical(torch, reference, left, right):
    result = reference.errors(torch, left, right)
    if left.dtype == right.dtype:
        result['bit_comparison'] = bits(torch, left, right)
    elif left.dtype == torch.bfloat16:
        result['FP64_rounded_BF16_bit_comparison'] = bits(torch, left, right.to(torch.bfloat16))
    if not result['finite']:
        raise RuntimeError('Nonfinite diagnostic result')
    return result


def recipe(torch, reference, trained, seed, length):
    # Matches v4 recurrent_run's target192 draw order exactly. Peer uses a
    # separate generator and generates897 once; shorter peers are slices.
    generator = torch.Generator(device='cpu').manual_seed(seed)
    random = lambda shape, dtype, scale: (torch.randn(shape, generator=generator) * scale).to(dtype)
    scales = torch.tensor([.125, .5, 1., 4.])[torch.arange(length) % 4].reshape(length, 1)
    raw = (random((length, 6144), torch.float32, 1.) * scales).to(torch.bfloat16)
    state = random((16, 128, 128), torch.float32, 32.)
    history = random((3, 6144), torch.bfloat16, .5)
    a, b = reference.controlled_gates(torch, trained, length, torch.bfloat16)
    return dict(raw=raw, state=state, history=history, a=a, b=b)


def run_gpu(plan, bundle, output, progress, report):
    verify(plan, bundle)
    reference = load(bundle / 'safe-v4-helper.py', 'crossover_reference_run')
    with progress.stage('torch-import'):
        import torch
    torch.set_num_threads(1)
    with progress.stage('cuda-initialization'):
        torch.cuda.init()
        arch = torch.cuda.get_device_properties(0).gcnArchName.split(':')[0]
        if arch != 'gfx1151' or torch.cuda.device_count() != 1:
            raise RuntimeError('Requires one visible gfx1151')
        torch.cuda.reset_peak_memory_stats(0); report['gpu_arch'] = arch; report['memory'] = memory(torch)
    with progress.stage('installed-kernel-import'):
        import sglang
        from sglang.kernels.ops.mamba.causal_conv1d_triton import causal_conv1d_fn
        from sglang.kernels.ops.attention.fla import kda as kda_module
        from sglang.srt.layers.attention.linear.kernels.kda_triton import TritonKDAKernel
        if Path(sglang.__file__).resolve().parent != PACKAGE:
            raise RuntimeError('Wrong imported installed runtime')
        kernel = TritonKDAKernel()
    trained = reference.load_trained(dict(parameters=plan['parameters'], _bundle=str(bundle)), torch, 0)
    inputs = dict(target=recipe(torch, reference, trained, plan['seed'], 192),
                  peer=recipe(torch, reference, trained, plan['seed'] + 10007, 897))
    weights, alog, bias = [trained[n].to('cuda') for n in ('conv', 'A_log', 'dt_bias')]
    for name, data in inputs.items():
        length = len(data['raw'])
        with progress.stage('common-conv-' + name):
            history = data['history'].unsqueeze(0).clone().to('cuda')
            conv = causal_conv1d_fn(data['raw'].to('cuda').transpose(0, 1), weights, None,
                   conv_states=history.transpose(-1, -2), query_start_loc=torch.tensor([0, length], device='cuda', dtype=torch.int32),
                   seq_lens_cpu=[length], cache_indices=torch.tensor([0], device='cuda', dtype=torch.int32),
                   has_initial_state=torch.tensor([True], device='cuda'), activation='silu', validate_data=True).transpose(0, 1)
            data['conv'] = conv.cpu()
            if not bool(torch.isfinite(data['conv']).all()):
                raise RuntimeError('Nonfinite common conv')
    report['input_provenance'] = {name: {key: tensor_hash(torch, data[key]) for key in
                                ('raw', 'conv', 'state', 'history', 'a', 'b')} for name, data in inputs.items()}
    target = inputs['target']; ref_state = target['state'].double(); ref_outputs = []; ref_snapshots = {}
    with progress.stage('independent-CPU-FP64-reference'):
        for t in range(72):
            q, k, v = [x.reshape(16, 128) for x in target['conv'][t].split(2048)]
            ref_state, out = reference.reference_step(torch, ref_state, q, k, v,
                       target['a'][0, t].reshape(16, 128), target['b'][0, t], trained['A_log'], trained['dt_bias'])
            ref_outputs.append(out)
            if t + 1 in (1, 64, 72): ref_snapshots[t + 1] = ref_state.clone()
    ref_output = torch.stack(ref_outputs)

    def evaluate(case):
        order, lengths, slots = case['order'], case['lengths'], case['slots']
        progress.emit('BEGIN', 'extend-case', label=case['label'], lengths=lengths, slots=slots)
        backing = torch.full((6, 3, 16, 128, 128), 17., device='cuda', dtype=torch.float32)
        states = backing[:, 1]
        intended_slots = [3, 0] if case['negative'] else slots
        for name, slot in zip(order, intended_slots, strict=True): states[slot].copy_(inputs[name]['state'])
        if case['negative']: states[1].copy_(inputs['peer']['state'] * -3.)
        before = states.clone()
        packed = torch.cat([inputs[n]['conv'][:length] for n, length in zip(order, lengths, strict=True)]).to('cuda')
        qkv = fresh_qkv([x.unflatten(-1, (16, 128)).unsqueeze(0) for x in packed.split(2048, dim=-1)])
        a = torch.cat([inputs[n]['a'][:, :length] for n, length in zip(order, lengths, strict=True)], dim=1).unflatten(-1, (16, 128)).clone().contiguous().to('cuda')
        b = torch.cat([inputs[n]['b'][:, :length] for n, length in zip(order, lengths, strict=True)], dim=1).clone().contiguous().to('cuda')
        starts = [0]
        for length in lengths: starts.append(starts[-1] + length)
        locations = torch.tensor(starts, device='cuda', dtype=torch.int32)
        indices = torch.tensor(slots, device='cuda', dtype=torch.int32)
        observed = []
        original = kda_module.chunk_kda_fwd_intra
        with observe_intra(kda_module, observed):
            out, intermediate = kernel.extend(*qkv, a, b, ssm_states=states, cache_indices=indices,
                 query_start_loc=locations, A_log=alog, dt_bias=bias, lower_bound=-5.,
                 beta_is_raw=True, return_intermediate_states=True)
        if kda_module.chunk_kda_fwd_intra is not original:
            raise RuntimeError('Local selector observer not restored')
        if len(observed) != 1 or observed[0]['actual_chunk_index_rows'] != sum((n + 63) // 64 for n in lengths):
            raise RuntimeError('Unexpected actual selector call/count')
        output_cpu = out.cpu()[0]; state_cpu = states.cpu()
        unused = [n for n in range(6) if n not in slots]
        if not torch.equal(states[unused], before[unused]) or not bool((backing[:, [0, 2]] == 17).all()):
            raise RuntimeError('Unaddressed slot/layer canary changed')
        row = order.index('target'); start = starts[row]; result = dict(
            state=state_cpu[slots[row]].clone(), output=output_cpu[start:start + 72].clone(),
            intended_state=state_cpu[3].clone() if case['negative'] else None)
        intended_untouched = bool(torch.equal(states[3], before[3])) if case['negative'] else None
        receipt = dict(**case, cu_seqlens=starts, observer=observed[0], observer_restored=True,
                       state_stride=list(states.stride()), unaddressed_slots=unused,
                       unaddressed_slot_and_layer_canaries_exact=True,
                       intended_target_slot_unchanged=intended_untouched,
                       wrong_addressed_slot_changed=not bool(torch.equal(states[1], before[1])) if case['negative'] else None,
                       target_input_hashes={n: tensor_hash(torch, target[n][:72] if n == 'conv' else target[n]) for n in ('conv', 'state', 'a', 'b')},
                       target_state_hash=tensor_hash(torch, result['state']), target_output_hash=tensor_hash(torch, result['output']),
                       target_vs_FP64=dict(state=numerical(torch, reference, result['state'], ref_state),
                                           output=numerical(torch, reference, result['output'], ref_output)), memory=memory(torch))
        report['cases'].append(receipt); atom(output, report); progress.emit('END', 'extend-case', label=case['label'])
        return result

    results = {case['label']: evaluate(case) for case in matrix()}
    with progress.stage('common-QKV-Generic72'):
        backing = torch.full((6, 3, 16, 128, 128), 17., device='cuda', dtype=torch.float32)
        states = backing[:, 1]; states[3].copy_(target['state']); initial = states.clone()
        generic_outputs = []; snapshots = {}
        for t in range(72):
            qkv = fresh_qkv([x.reshape(1, 1, 16, 128).to('cuda') for x in target['conv'][t].split(2048)])
            out = kernel.decode(*qkv, target['a'][:, t:t + 1].unflatten(-1, (16, 128)).clone().to('cuda'),
                   target['b'][:, t:t + 1].clone().to('cuda'), ssm_states=states,
                   cache_indices=torch.tensor([3], device='cuda', dtype=torch.int32),
                   query_start_loc=torch.tensor([0, 1], device='cuda', dtype=torch.int32),
                   A_log=alog, dt_bias=bias, lower_bound=-5.)
            generic_outputs.append(out.cpu()[0, 0].clone())
            if t + 1 in (1, 64, 72): snapshots[t + 1] = states[3].cpu().clone()
        if not torch.equal(states[[0, 1, 2, 4, 5]], initial[[0, 1, 2, 4, 5]]) or not bool((backing[:, [0, 2]] == 17).all()):
            raise RuntimeError('Generic slot/layer canary changed')
        generic = dict(state=snapshots[72], output=torch.stack(generic_outputs))
        report['generic_vs_FP64'] = dict(state=numerical(torch, reference, generic['state'], ref_state),
                     output=numerical(torch, reference, generic['output'], ref_output),
                     prefix_states={str(p): numerical(torch, reference, snapshots[p], ref_snapshots[p]) for p in snapshots})
    def compare(left, right):
        result = {name: numerical(torch, reference, left[name], right[name]) for name in ('state', 'output')}
        result['output_prefix1'] = numerical(torch, reference, left['output'][:1], right['output'][:1])
        unequal = (left['output'].contiguous().view(torch.int16) != right['output'].contiguous().view(torch.int16)).reshape(72, -1).any(dim=1)
        result['first_different_output_token_1_based'] = next((i + 1 for i, changed in enumerate(unequal.tolist()) if changed), None)
        return result
    report['comparisons'] = dict(Extend72_vs_Generic72=compare(results['alone72'], generic),
            packed895_vs_alone=compare(results['peer895'], results['alone72']),
            same_selector_peer896_vs895=compare(results['peer896'], results['peer895']),
            crossover_peer897_vs896=compare(results['peer897'], results['peer896']),
            same_selector_permuted896_vs_original896=compare(results['permuted896'], results['peer896']),
            deliberate_wrong_slot896_vs_correct896=compare(results['wrong_slot896'], results['peer896']))
    wrong = report['comparisons']['deliberate_wrong_slot896_vs_correct896']
    intended = numerical(torch, reference, results['wrong_slot896']['intended_state'], results['peer896']['state'])
    report['deliberate_wrong_slot_intended_destination_vs_correct'] = intended
    # Initial-state influence may decay away by token72. The durable slot
    # address invariant remains an independent detector even then.
    report['wrong_slot_detected'] = bool(intended['bit_comparison']['different_bits']
                                         and report['cases'][-1]['intended_target_slot_unchanged']
                                         and report['cases'][-1]['wrong_addressed_slot_changed'])
    if not report['wrong_slot_detected']:
        raise RuntimeError('Wrong-slot detector failed its negative control')
    after = {name: {key: tensor_hash(torch, data[key]) for key in ('raw', 'conv', 'state', 'history', 'a', 'b')} for name, data in inputs.items()}
    if after != report['input_provenance']:
        raise RuntimeError('Fixed common input/seed mutated')
    report.update(status='SYNTHETIC_SELECTOR_DIAGNOSTIC_COMPLETE', structural_status='COMPLETE',
                  numerical_assessment='REPORTED_NO_TOLERANCE_PASS', model_cause='UNASSESSED',
                  input_bytes_immutable=True, installed_kernel_bodies_changed=False, memory=memory(torch))


def run(plan, bundle, output):
    verify(plan, bundle)
    progress = Progress(output)
    report = dict(status='RUNNING', cases=[], model_requests=False, hardware_counters=False,
                  runtime=RUNTIME, scope=plan['scope'], numerical_assessment='UNASSESSED', GPU_run=True)
    atom(output, report); faulthandler.dump_traceback_later(60, repeat=True)
    try:
        run_gpu(plan, bundle, output, progress, report)
        atom(output, report); progress.emit('COMPLETE', 'runner'); return 0
    except BaseException as error:
        report.update(status='ERROR', error_type=type(error).__name__,
                      error_sha256=hashlib.sha256(str(error).encode()).hexdigest(), numerical_assessment='UNASSESSED')
        atom(output, report); atom(output.parent / 'failure.json', dict(error_type=type(error).__name__,
             error_sha256=hashlib.sha256(str(error).encode()).hexdigest(), last_progress=json.loads((output.parent / 'progress.json').read_text())))
        return 1
    finally:
        faulthandler.cancel_dump_traceback_later()


def main():
    parser = argparse.ArgumentParser(description=__doc__); sub = parser.add_subparsers(dest='action', required=True)
    p = sub.add_parser('prepare'); p.add_argument('--out', type=Path, required=True)
    for action in ('cpu', 'run'):
        p = sub.add_parser(action); p.add_argument('--plan', type=Path, required=True); p.add_argument('--out', type=Path, required=True)
        if action == 'run': p.add_argument('--campaign-lock-held', action='store_true', required=True)
    args = parser.parse_args()
    if args.action == 'prepare':
        prepare(args.out); return 0
    plan = json.loads(args.plan.read_text()); output = fresh_result(args.out, args.plan.parent)
    if args.action == 'cpu':
        value = cpu(plan, args.plan.parent)
        with output.open('x') as file: json.dump(value, file, indent=2); file.write('\n')
        return 0
    return run(plan, args.plan.parent, output)


if __name__ == '__main__':
    raise SystemExit(main())
