#!/usr/bin/env python3
"""Reproduce the completed KDA receipt using saved bytes only; no Torch imports."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import re
import struct

G = Path('/mnt/Home/src/nixos-config/artifacts/glm53-campaign')
R = G / 'runs/codex-kda-recompute-v1'
O = G / 'runs/codex-kda-recompute-v1-supervisor'
S = G / 'runs/codex-kda-runtime-stage-v1'
F = G / 'prefill/codex/kda-recompute-fixture-v1'
IXIJ = Path('/nix/store/ixij0z28hx9j656rk2vw6l71aj4hi94d-sglang-rocm-gfx1151-0.5.20')
HEX = re.compile(r'[0-9a-f]{64}')
IDLE = ('num_running_reqs', 'num_waiting_reqs', 'num_waiting_uncached_tokens',
        'num_used_tokens', 'num_total_tokens', 'num_active_tokens', 'num_prealloc_ready_tokens')


def sha(path):
    path = Path(path)
    assert path.is_file() and not path.is_symlink(), str(path)
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(Path(path).read_bytes())


def inventory(path):
    assert not any(p.is_symlink() for p in (path, *path.parents))
    files = {}
    for p in sorted(path.rglob('*')):
        assert not p.is_symlink(), str(p)
        if p.is_file():
            files[str(p.relative_to(path))] = {'bytes': p.stat().st_size, 'sha256': sha(p)}
    return {'path': str(path), 'count': len(files), 'files': files}


def identity(value):
    out = {k: value[k] for k in ('pid', 'pgid', 'session', 'birth')}
    assert all(type(v) is int and v > 0 for v in out.values())
    assert out['pid'] == out['pgid'] == out['session']
    for key in ('ppid', 'boot', 'state'):
        if key in value:
            out[key] = value[key]
    return out


def zero(value):
    assert value['status'] == 'PASS' and value['remaining_owned_descendants'] == []
    return value


def pairs(path, owner_suffix, cleanup_suffix, expected):
    owners = {p.name[:-len(owner_suffix)]: p for p in path.glob('*' + owner_suffix)}
    cleanups = {p.name[:-len(cleanup_suffix)]: p for p in path.glob('*' + cleanup_suffix)}
    assert set(owners) == set(cleanups) and len(owners) == expected
    result = {}
    for label in sorted(owners):
        owner, cleanup = read(owners[label]), zero(read(cleanups[label]))
        assert HEX.fullmatch(owner['argv_sha256'])
        assert owner['exec_gate'] in ('Owned command blocked until this receipt was fsynced',
                                     'Command cannot execute before fsynced ownership receipt')
        assert cleanup['leader_reserved_until_cleanup'] is True
        result[label] = {'owner_sha256': sha(owners[label]), 'cleanup_sha256': sha(cleanups[label]),
                         'identity': identity(owner), 'argv_sha256': owner['argv_sha256'],
                         'exec_gate': owner['exec_gate'], 'cleanup': cleanup}
    return result


def idle(path, require_zero=True):
    rows = read(path)['loads']
    assert len(rows) == 1
    out = {k: rows[0][k] for k in IDLE}
    assert all(type(v) is int and v >= 0 for v in out.values())
    assert not require_zero or all(v == 0 for v in out.values())
    return out


def comparison(value, exact):
    assert math.prod(value['shape']) == value['elements'] > 0
    assert value['dtype'] in ('torch.float32', 'torch.bfloat16')
    assert type(value['different_bits']) is int
    assert 0 <= value['different_bits'] <= value['elements']
    assert value['finite'] is True and value['exact_bits'] is exact
    assert (value['different_bits'] == 0) is exact
    error = value['errors']
    assert error['finite'] is True and error['elements'] == value['elements']
    for mapping, names in ((value, ('max_abs', 'rms')),
                           (error, ('max_abs', 'rms', 'reference_max_abs'))):
        assert all(type(mapping[n]) in (float, int) and math.isfinite(mapping[n])
                   and mapping[n] >= 0 for n in names)
    if exact:
        assert value['max_abs'] == value['rms'] == error['max_abs'] == error['rms'] == 0
        assert error['relative_l2'] in (0, None)
    else:
        assert value['max_abs'] > 0


def dispatch(value, length, mode, diagonal=None):
    chunks = (length + 63) // 64
    native = chunks * 16 <= 256
    assert value == {'tokens': length, 'chunks': chunks, 'native_diagonal': native,
                     'native_recompute': native, 'effective_recompute': mode,
                     'effective_diagonal': native if diagonal is None else diagonal,
                     'scope': 'Host Python dispatch, not GPU execution count'}


def run():
    gpu, plan, manifest = read(R / 'gpu.json'), read(F / 'plan.json'), read(F / 'manifest.json')
    assert sha(R / 'gpu.json') == 'fc257f196aff9641e701781cb699c91d53b7c28de7a3790194f3be3cf656b255'
    assert sha(F / 'manifest.json') == 'dc605e0e44fec3acd515e042a4dd7c9284f2b11cb4a62dbb2cda2d7432e4835b'
    copies = {}
    for root in (F, R / 'fixture', R / 'remote-evidence/fixture'):
        assert {p.name for p in root.iterdir()} == set(manifest['files']) | {'manifest.json'}
        assert read(root / 'manifest.json') == manifest
        for name, pin in manifest['files'].items():
            assert sha(root / name) == pin
        copies[str(root)] = inventory(root)
    for name, pin in read(R / 'frozen-sha256.json').items():
        assert sha(R / name) == pin
    assert sha(F / 'trained-base.py') == plan['reused_helper_sha256']
    assert sha(G / 'prefill/codex/safe-gate-fixture-v4/manifest.json') == plan['original_manifest_sha256']
    package = Path(plan['runtime']) / 'lib/python3.13/site-packages/sglang'
    source = {}
    for name, record in plan['source_inventory'].items():
        assert sha(package / name) == record['sha256']
        source[name] = {'sha256': record['sha256']}
        if name.startswith(('kernels/', 'srt/layers/attention/')):
            assert sha(IXIJ / 'lib/python3.13/site-packages/sglang' / name) == record['sha256']
            source[name]['ixij_byte_identical'] = True
    assert len(source) == 20
    assert gpu['effective_tile_environment'] == {'SGLANG_GDN_CHUNK_H_BV': 32,
        'SGLANG_GDN_CHUNK_H_NUM_STAGES': 2, 'SGLANG_GDN_CHUNK_H_NUM_WARPS': 4}
    assert gpu['parameters'] == plan['parameters'] and gpu['runtime'] == plan['runtime']
    assert gpu['status'] == 'KDA_RECOMPUTE_ERRORS_REPORTED'
    assert gpu['same_arithmetic_status'] == 'EXACT' and gpu['numerical_equivalence'] == 'UNASSESSED'
    assert gpu['timing_claim'] is gpu['production_runtime_or_model_mutation'] is False
    loaded = {}
    for layer in plan['layers']:
        values, conv = {}, []
        for record in plan['parameters']:
            raw = (F / record['file']).read_bytes()
            assert len(raw) == record['selected_bytes'] and sha(F / record['file']) == record['selected_sha256']
            if record['layer'] != layer:
                continue
            if record['selected_dtype'] == 'BF16':
                raw = b''.join(b'\0\0' + raw[i:i+2] for i in range(0, len(raw), 2))
                conv.append(raw)
            else:
                assert record['selected_dtype'] == 'F32'
                values[record['suffix']] = raw
        values['conv_weights'] = b''.join(conv)
        assert len(conv) == 3 and len(values['conv_weights']) == 6144 * 4 * 4
        assert all(math.isfinite(v[0]) for raw in values.values() for v in struct.iter_unpack('<f', raw))
        loaded[layer] = {key: hashlib.sha256(raw).hexdigest() for key, raw in values.items()}
    cohorts = {(0, 'torch.bfloat16'), (0, 'torch.float32'), (22, 'torch.bfloat16'), (44, 'torch.bfloat16')}
    assert len(gpu['cases']) == 12
    assert {(r['layer'], r['raw_gate_dtype'], r['length']) for r in gpu['cases']} == {
        (l, dtype, t) for l, dtype in cohorts for t in (1024, 1277, 539)}
    diagnostic, positive, bad_state, bad_history = [], [], [], []
    for row in gpu['cases']:
        assert row['canaries'] == 'PASS'
        assert {k: v['sha256'] for k, v in row['trained_loaded_hashes'].items()} == loaded[row['layer']]
        for mode in (False, True):
            dispatch(row['dispatch_on' if mode else 'dispatch_off'], row['length'], mode)
        diagnostic.extend([row['output_on_vs_off'], row['state_on_vs_off']])
        if row['checkpoint_on_vs_off'] is not None:
            diagnostic.append(row['checkpoint_on_vs_off'])
        if row['length'] == 1277:
            assert len(row['same_arithmetic_checkpoint_exact']) == 2
            for rec in row['same_arithmetic_checkpoint_exact']:
                positive.extend(rec[k] for k in ('state', 'history', 'conv_prefix'))
                assert rec['metadata']['track_chunk_idx'] == [16] and rec['metadata']['depths'] == [1024]
                assert rec['metadata']['markers'] == [1025]
                assert rec['metadata']['conv_indices'] == [[1021, 1022, 1023]]
                dispatch(rec['dispatch_reference'], 1024, rec['recompute'], diagonal=False)
                bad_history.extend(rec['wrong_valid_history_windows'])
            assert {(r['recompute'], r['snapshot_index']) for r in row['wrong_snapshot_negatives']} == {
                (m, i) for m in (False, True) for i in (15, 17)}
            bad_state.extend(rec['difference'] for rec in row['wrong_snapshot_negatives'])
    assert len(gpu['splits']) == 8
    assert {(r['label'], r['recompute']) for r in gpu['splits']} == {
        (f'layer{l}-{dtype.split(".")[-1]}-T1024', mode) for l, dtype in cohorts for mode in (False, True)}
    for rec in gpu['splits']:
        assert rec['exact_bits'] is True and rec['canaries'] == 'PASS'
        positive.extend(rec[k] for k in ('state', 'output', 'donated_state', 'conv', 'history', 'donated_history'))
        for value, length in zip(rec['dispatch'], (1024, 576, 448), strict=True):
            dispatch(value, length, rec['recompute'])
        assert [m['prefixes'] for m in rec['metadata']] == [[0], [0], [576]]
        assert [m['depths'] for m in rec['metadata']] == [[1024], [None], [1024]]
        assert [m['conv_indices'] for m in rec['metadata']] == [[[1021, 1022, 1023]], [], [[445, 446, 447]]]
    assert (len(diagnostic), len(positive), len(bad_state), len(bad_history)) == (32, 72, 16, 16)
    for value in diagnostic + positive:
        comparison(value, True)
    for value in bad_state + bad_history:
        comparison(value, False)
    assert all(v['different_bits'] == 262144 for v in bad_state)
    parent, outer, remote = read(R / 'parent-result.json'), read(O / 'result.json'), read(R / 'remote-result.json')
    assert parent['exit'] == 0 and parent['failures'] == [] and all(parent['checks'].values())
    assert parent['service_changed'] is False and parent['caller_lock_required_until_return'] is True
    assert outer['status'] == 'COMPLETE_INDEPENDENT_COMPONENTS' and outer['failures'] == []
    assert outer['fd_closed_after_cleanup'] is True and len(outer['results']) == 1
    for name, key in [('gpu.json', 'gpu_result_sha256'), ('parent-result.json', 'parent_result_sha256'),
                      ('remote-result.json', 'remote_result_sha256')]:
        assert outer['results'][0][key] == sha(R / name)
    assert remote['fixture_exit'] == 0 and remote['execution_status'] == 'COMPLETED'
    zero(remote['cleanup']); zero(outer['cleanup']['aggregate'])
    assert outer['cleanup']['aggregate']['anchor_reservation_claim'] == 'NOT_ASSERTED'
    local = pairs(R, '.owner.json', '.cleanup.json', 19)
    outer_pairs = pairs(O / 'owned', '-owner.json', '-cleanup.json', 1)
    before = read(R / 'before.json')
    assert set(before) == {f'strix-{i}' for i in range(1, 5)}
    assert read(R / 'after.json') == read(R / 'after-chat.json') == before
    assert all(v['dropins'] == [] and v['pid'] > 0 and v['birth'] > 0 for v in before.values())
    chat = read(R / 'production-chat.json')['choices'][0]
    assert chat['message']['content'] == '42' and chat['finish_reason'] == 'stop'
    health = {n: idle(R / n) for n in ('idle-before.json', 'idle-after.json', 'idle-immediately-before.json',
              'idle-after-chat.json', 'idle-after-chat-sample-02.json')}
    health['idle-after-chat-sample-01.json'] = idle(R / 'idle-after-chat-sample-01.json', require_zero=False)
    lease, acquired = read(R / 'lock-attestation.json'), read(O / 'lease-acquired.json')
    retained = read(O / 'owned-zero-and-retained-lease.json')['lease']
    assert all((v['device'], v['inode'], v['inherited_fd']) == (41, 114051952, 4)
               for v in (lease, acquired, retained))
    assert lease['same_open_description_exclusive'] is lease['separate_shared_open_blocked'] is lease['separate_open_blocked'] is True
    assert retained['same_open_description_EX'] is retained['separate_shared_and_exclusive_opens_blocked'] is True
    guardian, fixture_owner = read(R / 'guardian-owner.json'), read(R / 'fixture-owner.json')
    assert identity(guardian) == remote['guardian_session']
    assert fixture_owner['guardian'] == guardian and fixture_owner['gate'] == 'GPU exec blocked until this receipt was fsynced'
    assert fixture_owner['deadline_seconds'] == 600 and fixture_owner['guardian_total_bound_seconds'] == 630
    projected_remote_owner = {'identity': identity(fixture_owner), 'guardian': guardian,
        'deadline_seconds': 600, 'guardian_total_bound_seconds': 630, 'gate': fixture_owner['gate'],
        'argv_sha256': hashlib.sha256(json.dumps(fixture_owner['argv'], sort_keys=True).encode()).hexdigest()}
    progress = [json.loads(line) for line in (R / 'progress.jsonl').read_text().splitlines()]
    assert [r['sequence'] for r in progress] == list(range(1, 105))
    assert progress[-1] == read(R / 'progress.json') == parent['last_progress']
    assert progress[-1]['event'] == 'END' and progress[-1]['stage'] == 'runner'
    assert all(r['event'] in ('START', 'BEGIN', 'END') for r in progress)
    memory = gpu['memory']['final']
    assert memory['max_memory_allocated'] < 1 << 30 and memory['max_memory_reserved'] < 1 << 30
    stage = read(S / 'result.json')
    assert stage['status'] == 'PINNED_KDA_RUNTIME_STAGED' and stage['failures'] == []
    assert stage['changes_to_serving'] is False and stage['same_four_production_identities'] is True
    assert read(S / 'before.json') == read(S / 'after.json') == before
    assert stage['runtime_verified'] == read(S / 'runtime-verified.json')
    assert set(stage['runtime_verified']['source_files']) == set(source)
    assert all(stage['runtime_verified']['source_files'].values())
    assert stage['runtime_verified']['GPU_or_RDMA_initialization'] is stage['runtime_verified']['mutations'] is False
    zero(stage['owned_closure']['cleanup'])
    stage_pairs = pairs(S / 'owned', '-owner.json', '-cleanup.json', 10)
    sources = {str(p): sha(p) for p in (G / 'codex/kda-recompute-supervisor-v1.py',
        G / 'codex/kda-runtime-stage-v1.py', G / 'codex/serial-prefix-control-v4-supervisor-root-v2.py',
        G / 'codex/glm53-startup-ops-v1.py', G / 'prefill/codex/fp8-route-transpose-graph-fixture-v1/parent-arm.py')}
    assert read(O / 'source-plan.json')['source_sha256'] == sources[str(G / 'codex/kda-recompute-supervisor-v1.py')]
    stage_source = read(S / 'source-plan.json')
    assert stage_source['source_sha256'] == sources[str(G / 'codex/kda-runtime-stage-v1.py')]
    assert stage_source['ops_sha256'] == sources[str(G / 'codex/glm53-startup-ops-v1.py')]
    assert stage_source['health_sha256'] == sources[str(G / 'prefill/codex/fp8-route-transpose-graph-fixture-v1/parent-arm.py')]
    assert stage_source['plan_sha256'] == sha(F / 'plan.json')
    controllers = {'supervisor': identity(read(O / 'controller-owner.json')),
                   'runtime_stage': identity(read(S / 'controller-owner.json'))}
    assert read(O / 'controller-owner.json')['source_sha256'] == sources[str(G / 'codex/kda-recompute-supervisor-v1.py')]
    return {'schema': 'glm53-kda-recompute-saved-independent-v1',
        'status': 'SAVED_SOURCE_HEALTH_AND_COMPARISON_CONSISTENCY_VERIFIED',
        'auditor_sha256': sha(__file__), 'sources': sources,
        'inventories': {'component': inventory(R), 'supervisor': inventory(O), 'runtime_stage': inventory(S)},
        'frozen_source_copies': copies, 'manifest': manifest, 'plan': plan, 'runtime_sources': source,
        'independently_reconstructed_loaded_FP32_sha256': loaded,
        'comparison_summary': {'recompute_pairs': 12, 'reported_recompute_metrics_exact': 32,
            'same_arithmetic_checkpoint_pairs': 8, 'cold_split_pairs': 8,
            'same_arithmetic_positive_metrics_exact': 72,
            'wrong_snapshot_metrics_different': 16, 'wrong_history_metrics_different': 16,
            'wrong_history_differing_elements_range': [min(v['different_bits'] for v in bad_history), max(v['different_bits'] for v in bad_history)],
            'different_bits_field_means': 'Count of elements whose stored bit patterns differ, not bit Hamming distance'},
        'gpu_report': gpu, 'progress': progress,
        'supervision': {'parent': parent, 'outer': outer, 'remote': remote,
            'local_pairs': local, 'outer_pairs': outer_pairs, 'controller_identities': controllers, 'guardian_owner': guardian,
            'fixture_owner_projection': projected_remote_owner, 'parent_lease': lease,
            'outer_lease': acquired, 'retained_lease': retained, 'runtime_stage': stage,
            'runtime_stage_pairs': stage_pairs, 'runtime_stage_owned_zero': read(S / 'owned-zero.json')},
        'health': {'four_snapshots_before_after_after_chat': before, 'idle': health,
            'untrimmed_chat42': True, 'finish_reason_stop': True,
            'runtime_stage_idle': {n: idle(S / n) for n in ('idle-before.json', 'idle-after.json')}},
        'limits': ['GPU output/state arrays are not archived; no independent recomputation of their metrics or hashes.',
            'Nine loaded trained-parameter FP32 hashes are reconstructed from the fifteen saved source tensors using stdlib only.',
            'Synthetic single-sequence TP0 activations, trained layers 0/22/44, three lengths; no other shapes or layers qualified.',
            'Different-arithmetic recompute comparison is diagnostic, with no tolerance-based equivalence PASS.',
            'Double-precision subtraction of compared GPU tensors is not an independent FP64 recurrence reference.',
            'Dispatch records attest host selector arguments, not GPU execution counts.',
            'Allocator high-water marks exclude production residency and do not attest total physical memory.',
            'No model quality, sampled law, performance, physical DRAM roofline, or global arithmetic equivalence claim.'],
        'live_operations_by_auditor': False, 'GPU_initialized_by_auditor': False}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    output = parser.parse_args().out.absolute()
    assert not output.exists() and not any(p.is_symlink() for p in (output, *output.parents))
    assert not any(output.is_relative_to(p.resolve()) for p in (R, O, S, F, IXIJ))
    result = run()
    with output.open('x') as stream:
        json.dump(result, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write('\n')
    print(json.dumps({'status': result['status'], 'sha256': sha(output),
                      'comparisons': result['comparison_summary']}, sort_keys=True))
