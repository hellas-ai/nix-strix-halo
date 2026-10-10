#!/usr/bin/env python3
"""Run the KDA recompute discriminator under one EX lease; default local plan only."""
import argparse
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import re
import signal
import sys
import time

sys.dont_write_bytecode = True
G = Path('/mnt/Home/src/nixos-config/artifacts/glm53-campaign')
SUPPORT = G / 'codex/serial-prefix-control-v4-supervisor-root-v2.py'
SUPPORT_SHA = 'd6e2f1b7ea907d8c0d1c4c938082ac7dacbbee0151b1db1d35e41a1baa5bbf95'
PYTHON = '/nix/store/d64q19q1xjdwfhqx6czvrjgrhq0n3lcc-python3-3.14.7/bin/python3'
FIXTURE = G / 'prefill/codex/kda-recompute-fixture-v1'
MANIFEST_SHA = 'dc605e0e44fec3acd515e042a4dd7c9284f2b11cb4a62dbb2cda2d7432e4835b'
PARENT_SHA = 'cab3c4333954b6e476d7520006ecf81545bebd1ebc8a54ff310e065c97cdbe02'
HELPER_SHA = '664de363967e11e9b2ced32ca6a047b4aa2665676a8dee21bc8b6f240a097fa9'
PLAN_SHA = '5fab4484ef1a916d300d2694646a610c55246b764267ff0713d339e77e60ccf6'
GUARDIAN_SHA = '9f9a00fc7abf33b195e5bde4cc91ae9e8ae5aa66889478ab7a2d1aefbee76d58'
LABEL = 'codex-kda-recompute-v1'
OUT = G / 'runs' / (LABEL + '-supervisor')
LANES = (('recompute', FIXTURE, MANIFEST_SHA, PARENT_SHA, LABEL),)


def helper():
    assert hashlib.sha256(SUPPORT.read_bytes()).hexdigest() == SUPPORT_SHA
    spec = importlib.util.spec_from_file_location('independent_kernel_support', SUPPORT)
    h = importlib.util.module_from_spec(spec); spec.loader.exec_module(h)
    return h


def verify_sources(h):
    h.need(h.sha(FIXTURE / 'manifest.json') == MANIFEST_SHA, 'MANIFEST_PIN')
    manifest = h.read(FIXTURE / 'manifest.json')
    h.need(manifest['schema'] == 'GLM53_KDA_RECOMPUTE_BUNDLE_V1'
           and manifest['status'] == 'PREPARED_SOURCE_CPU_ONLY_GPU_NOT_RUN', 'SOURCE_ONLY_MANIFEST')
    h.need({v.name for v in FIXTURE.iterdir()} == set(manifest['files']) | {'manifest.json'}, 'SEALED_FILE_BIJECTION')
    for name, pin in manifest['files'].items():
        path = FIXTURE / name
        h.need(path.is_file() and not path.is_symlink() and h.sha(path) == pin, 'SEALED_FILE_PIN')
    for name, pin in [('parent-arm.py', PARENT_SHA), ('remote-helper.py', HELPER_SHA),
                      ('plan.json', PLAN_SHA), ('remote-guardian.py', GUARDIAN_SHA)]:
        h.need(h.sha(FIXTURE / name) == pin, 'COMPONENT_SOURCE_PIN')
    p = h.read(FIXTURE / 'plan.json'); proof = p['CPU_metadata_proof']
    for name, pin in [('source_file', 'source_sha256'), ('receipt_file', 'receipt_sha256')]:
        h.need(h.sha(FIXTURE / proof[name]) == proof[pin], 'CPU_METADATA_PIN')
    metadata = h.read(FIXTURE / proof['receipt_file'])
    h.need(metadata['status'] == 'ACTUAL_SOURCE_CPU_METADATA_PASS' and len(metadata['cases']) == 5
           and metadata['GPU_initialized'] is False, 'ACTUAL_INSTALLED_CPU_METADATA')
    return p


def plan(h):
    verify_sources(h)
    for path in (FIXTURE, G / 'runs' / LABEL, OUT):
        h.need(not any(p.is_symlink() for p in (path, *path.parents)), 'SYMLINK_REFUSED')
    h.need(not (G / 'runs' / LABEL).exists() and not OUT.exists(), 'FRESH_COMPONENT_OUTPUT')
    return {'status': 'LOCAL_PLAN_ONLY', 'source_sha256': h.sha(__file__), 'fixture': str(FIXTURE),
            'manifest_sha256': MANIFEST_SHA, 'parent_sha256': PARENT_SHA,
            'helper_sha256': HELPER_SHA, 'plan_sha256': PLAN_SHA, 'guardian_sha256': GUARDIAN_SHA,
            'lanes': [LABEL], 'seconds_per_parent': 1200, 'remote_fixture_seconds': 600,
            'runtime_copy': 'Root must ensure exact96558 closure on strix3 before run',
            'lease_or_child_opened': False, 'GPU_run': False,
            'model_quality': 'UNASSESSED', 'physical_roofline': 'UNASSESSED'}


def validate_report(h, report, expected):
    """Strict checkpoint/split bits; recompute errors stay reported, without a numerical tolerance PASS."""
    h.need(report['status'] == 'KDA_RECOMPUTE_ERRORS_REPORTED' and report['same_arithmetic_status'] == 'EXACT'
           and report['GPU_arch'].split(':')[0] == 'gfx1151'
           and report['runtime'] == expected['runtime'] and report['lower_bound'] == -5.
           and report['original_manifest_sha256'] == expected['original_manifest_sha256']
           and report['parameters'] == expected['parameters']
           and report['numerical_equivalence'] == 'UNASSESSED' and report['timing_claim'] is False
           and report['production_runtime_or_model_mutation'] is False, 'RECOMPUTE_COMPLETION_SCOPE')
    h.need(report['effective_tile_environment'] == {'SGLANG_GDN_CHUNK_H_BV': 32,
           'SGLANG_GDN_CHUNK_H_NUM_WARPS': 4, 'SGLANG_GDN_CHUNK_H_NUM_STAGES': 2}, 'FIXED_TILE_ENVIRONMENT')
    def comparison(v, exact=False, different=False):
        h.need(v['finite'] is True and type(v['elements']) is int and v['elements'] > 0
               and type(v['different_bits']) is int and 0 <= v['different_bits'] <= v['elements']
               and type(v['exact_bits']) is bool and v['exact_bits'] == (v['different_bits'] == 0), 'FINITE_COMPARED_BITS')
        e = v['errors']
        h.need(e['finite'] is True and e['elements'] == v['elements'], 'FINITE_ERROR_REFERENCE')
        for container, keys in [(v, ('max_abs', 'rms')), (e, ('max_abs', 'rms', 'reference_max_abs'))]:
            h.need(all(type(container[k]) in (int, float) and math.isfinite(container[k]) and container[k] >= 0
                       for k in keys), 'FINITE_ERROR_VALUES')
        h.need(e['relative_l2'] is None or (type(e['relative_l2']) in (int, float)
               and math.isfinite(e['relative_l2']) and e['relative_l2'] >= 0), 'FINITE_RELATIVE_ERROR')
        h.need(not exact or v['exact_bits'], 'SAME_ARITHMETIC_BITS_EXACT')
        h.need(not different or v['different_bits'] > 0, 'WRONG_VALID_INDEX_REJECTED')
    def dispatch(v, tokens, mode, diagonal=None):
        chunks = (tokens + 63) // 64; native = chunks * 16 <= 256
        h.need(v['tokens'] == tokens and v['chunks'] == chunks and v['native_diagonal'] is native
               and v['native_recompute'] is native and v['effective_recompute'] is mode
               and v['effective_diagonal'] is (native if diagonal is None else diagonal)
               and v['scope'] == 'Host Python dispatch, not GPU execution count', 'FUSION_BINDING')
    cases = report['cases']
    identities = {(layer, dtype, t) for layer, dtype in [(0, 'torch.bfloat16'), (0, 'torch.float32'),
                   (22, 'torch.bfloat16'), (44, 'torch.bfloat16')] for t in (1024, 1277, 539)}
    h.need(len(cases) == 12 and {(r['layer'], r['raw_gate_dtype'], r['length']) for r in cases} == identities,
           'TWELVE_UNIQUE_NATIVE_RECOMPUTE_PAIRS')
    labels = {}
    for row in cases:
        labels[(row['layer'], row['raw_gate_dtype'])] = 'layer'+str(row['layer'])+'-'+row['raw_gate_dtype'].split('.')[-1]+'-T1024'
        h.need(row['label'] == 'layer'+str(row['layer'])+'-'+row['raw_gate_dtype'].split('.')[-1]+'-T'+str(row['length'])
               and row['canaries'] == 'PASS' and row['criterion'] == 'FINITE_ERRORS_ONLY_NO_TOLERANCE_OR_MODEL_EQUIVALENCE_PASS',
               'NATIVE_CASE_IDENTITY_CANARIES')
        h.need(set(row['inputs']) == {'raw', 'common_QKV', 'raw_a', 'raw_beta', 'initial_state', 'initial_history'}
               and set(row['trained_loaded_hashes']) == {'conv_weights', 'A_log', 'dt_bias'}, 'COMMON_INPUT_PARAMETER_HASHES')
        for value in [*row['inputs'].values(), *row['trained_loaded_hashes'].values()]:
            h.need(re.fullmatch('[0-9a-f]{64}', value['sha256']) and value['shape'] and value['dtype'], 'INPUT_BYTE_HASH')
        for mode in (False, True): dispatch(row['dispatch_on' if mode else 'dispatch_off'], row['length'], mode)
        comparison(row['output_on_vs_off']); comparison(row['state_on_vs_off'])
        if row['length'] != 539: comparison(row['checkpoint_on_vs_off'])
        else: h.need(row['checkpoint_on_vs_off'] is None, 'NO539_CHECKPOINT')
        h.need(row['raw_beta_controls'] == [-10, 0, 10] and len(row['gate_controls']) == 5
               and [v['intended_sigmoid_argument'] for v in row['gate_controls']] == [-10, -2, 0, 2, 10]
               and all(math.isfinite(v[k]) for v in row['gate_controls'] for k in ('achieved_min', 'achieved_max')), 'FINITE_GATE_CONTROLS')
        if row['length'] == 1277:
            pos, neg = row['same_arithmetic_checkpoint_exact'], row['wrong_snapshot_negatives']
            h.need(len(pos) == 2 and {v['recompute'] for v in pos} == {False, True}
                   and len(neg) == 4 and {(v['recompute'], v['snapshot_index']) for v in neg}
                   == {(mode, index) for mode in (False, True) for index in (15, 17)}, 'CHECKPOINT_POSITIVE_NEGATIVE_COVERAGE')
            for v in pos:
                for key in ('state', 'history', 'conv_prefix'): comparison(v[key], exact=True)
                h.need(v['metadata']['track_chunk_idx'] == [16] and v['metadata']['depths'] == [1024]
                       and v['metadata']['conv_indices'] == [[1021, 1022, 1023]], 'ACTUAL1024_INTERIOR_METADATA')
                dispatch(v['dispatch_reference'], 1024, v['recompute'], diagonal=False)
                h.need(len(v['wrong_valid_history_windows']) == 2, 'TWO_HISTORY_NEGATIVES')
                for value in v['wrong_valid_history_windows']: comparison(value, different=True)
            for v in neg: comparison(v['difference'], different=True)
    splits = report['splits']
    h.need(len(splits) == 8 and {(v['label'], v['recompute']) for v in splits}
           == {(label, mode) for label in labels.values() for mode in (False, True)}, 'EIGHT_COLD_SPLIT_PAIRS')
    for v in splits:
        h.need(v['exact_bits'] is True and v['canaries'] == 'PASS'
               and v['criterion'] == 'SAME_ARITHMETIC_BITS_EXACT_NO_RELAXED_TOLERANCE', 'COLD_SPLIT_BITS_EXACT')
        for key in ('state', 'output', 'donated_state', 'conv', 'history', 'donated_history'): comparison(v[key], exact=True)
        h.need(len(v['dispatch']) == len(v['metadata']) == 3, 'FULL_PREFIX_SUFFIX_RECORDS')
        for d, tokens in zip(v['dispatch'], (1024, 576, 448)): dispatch(d, tokens, v['recompute'])
        h.need([m['prefixes'] for m in v['metadata']] == [[0], [0], [576]]
               and [m['lengths'] for m in v['metadata']] == [[1024], [576], [448]]
               and v['metadata'][2]['conv_indices'] == [[445, 446, 447]], 'COLD_SPLIT_METADATA')
    for phase in ('startup', 'current', 'final'):
        h.need(all(type(report['memory'][phase][k]) is int and 0 <= report['memory'][phase][k] < 1 << 30
                   for k in ('memory_allocated', 'memory_reserved', 'max_memory_allocated', 'max_memory_reserved')), 'STRICT_ALLOCATED_RESERVED_BOUND')
    return {'status': 'PASS_FINITE_DIAGNOSTIC_AND_EXACT_SAME_ARITHMETIC_CONTROLS', 'recompute_pairs': 12,
            'same_arithmetic_checkpoints': 8, 'wrong_valid_snapshots': 16, 'wrong_valid_history_windows': 16,
            'cold_split_pairs': 8, 'recompute_numerical_equivalence': 'UNASSESSED', 'model_quality': 'UNASSESSED'}


def run(h):
    initial = plan(h); S, O, lease = h.support()
    h.need(h.sha(sys.executable) == h.sha(PYTHON), 'LOCAL_PYTHON_PIN')
    lock = G / 'cluster.lock'; fd = os.open(lock, os.O_RDWR | os.O_NOFOLLOW)
    try:
        h.fcntl.flock(fd, h.fcntl.LOCK_EX | h.fcntl.LOCK_NB); first = lease(fd, lock)
    except BaseException:
        os.close(fd); raise
    child = None; failures = []; results = []; cleanup = None; saved = {}
    try:
        h.need(plan(h) == initial, 'PRELAUNCH_SOURCE_OR_OUTPUT_DRIFT')
        O.enable_subreaper(); root = O.process(os.getpid())
        OUT.mkdir(mode=0o700); owned = OUT / 'owned'; owned.mkdir(mode=0o700)
        S.durable(OUT / 'controller-owner.json', dict(root, source_sha256=initial['source_sha256']))
        S.durable(OUT / 'source-plan.json', initial)
        S.durable(OUT / 'lease-acquired.json', first)
        def cancelled(*_): raise InterruptedError('Independent component parent interrupted')
        saved = {s: signal.signal(s, cancelled) for s in (signal.SIGTERM, signal.SIGINT)}
        for name, fixture, manifest, parent, label in LANES:
            h.need(h.sha(fixture / 'manifest.json') == manifest and h.sha(fixture / 'parent-arm.py') == parent
                   and h.sha(__file__) == initial['source_sha256'], 'COMPONENT_PREEXEC_PINS')
            argv = [PYTHON, '-B', str(fixture / 'parent-arm.py'), '--run', '--campaign-lock-held',
                    '--manifest-sha', manifest, '--label', label]
            output = hashlib.sha256()
            def filtered(raw): output.update(raw)
            S.durable(OUT / (name + '-lease.json'), lease(fd, lock))
            child = S.Owned(argv, None, owned, name, O, filtered, inherited_fds=(fd,))
            pid = child.proc.pid
            try:
                end = time.monotonic() + 1200
                while (code := child.peek()) is None:
                    h.need(time.monotonic() < end, 'COMPONENT_PARENT_DEADLINE'); time.sleep(.1)
            finally:
                closing, child = child, None; closing.close()
                S.durable(OUT / (name + '-output-summary.json'), {'sha256': output.hexdigest(), 'raw_text_persisted': False})
            h.zero(h.read(owned / (name + '-cleanup.json')))
            lane = G / 'runs' / label; value = h.read(lane / 'parent-result.json'); remote = h.read(lane / 'remote-result.json')
            h.need(0 == code == value['exit'] == remote['fixture_exit'] and value['failures'] == []
                   and all(v is True for v in value['checks'].values()) and remote['execution_status'] == 'COMPLETED'
                   and remote['cleanup']['status'] == 'PASS' and remote['cleanup']['remaining_owned_descendants'] == [], 'COMPONENT_COMPLETION_AND_HEALTH')
            h.need(all(h.read(lane / n) == h.read(lane / 'before.json') for n in ('after.json', 'after-chat.json')), 'FOUR_PRODUCTION_IDENTITIES_UNCHANGED')
            chat = h.read(lane / 'production-chat.json')['choices']
            h.need(len(chat) == 1 and chat[0]['message']['content'] == '42' and chat[0]['finish_reason'] == 'stop', 'EXACT42_STOP')
            idle = h.read(lane / 'idle-after-chat.json')['loads']
            keys = ('num_running_reqs', 'num_waiting_reqs', 'num_waiting_uncached_tokens', 'num_used_tokens', 'num_total_tokens', 'num_active_tokens', 'num_prealloc_ready_tokens')
            h.need(bool(idle) and all(type(row.get(k)) is int and row[k] == 0 for row in idle for k in keys), 'SEVEN_IDLE_INTEGER_ZERO')
            gpu = h.read(lane / 'gpu.json'); assessment = validate_report(h, gpu, h.read(fixture / 'plan.json'))
            S.durable(OUT / 'native-validation.json', assessment)
            results.append({'gpu_result_sha256': h.sha(lane / 'gpu.json'), 'lane': name, 'out': str(lane), 'component_exit': code, 'actual_parent_pid': pid,
                            'parent_result_sha256': h.sha(lane / 'parent-result.json'), 'remote_result_sha256': h.sha(lane / 'remote-result.json')})
            S.durable(OUT / (name + '-completion.json'), results[-1])
    except BaseException as error:
        failures.append({'type': type(error).__name__, 'error_sha256': h.digest(str(error).encode())})
    finally:
        if child is not None:
            try: child.close()
            except BaseException as error: failures.append({'phase': 'child-close', 'type': type(error).__name__})
        try:
            aggregate = S.aggregate_cleanup(O); h.zero(aggregate)
            owners = {p.name.removesuffix('-owner.json') for p in (OUT / 'owned').glob('*-owner.json')}
            certs = {p.name.removesuffix('-cleanup.json') for p in (OUT / 'owned').glob('*-cleanup.json')}
            h.need(owners == certs, 'OWNED_CHILD_BIJECTION')
            for name in certs: h.zero(h.read(OUT / 'owned' / (name + '-cleanup.json')))
            cleanup = {'aggregate': aggregate, 'individual_children': sorted(owners), 'lease': lease(fd, lock)}
            S.durable(OUT / 'owned-zero-and-retained-lease.json', cleanup)
        except BaseException as error: failures.append({'phase': 'aggregate', 'type': type(error).__name__})
        finally:
            os.close(fd)
            for sig, handler in saved.items(): signal.signal(sig, handler)
    result = {'status': 'COMPLETE_INDEPENDENT_COMPONENTS' if not failures and len(results) == 1 else 'FAILED_INDEPENDENT_COMPONENTS',
              'results': results, 'failures': failures, 'cleanup': cleanup, 'fd_closed_after_cleanup': True,
              'model_quality': 'UNASSESSED', 'physical_roofline': 'UNASSESSED'}
    if OUT.exists(): S.durable(OUT / 'result.json', result)
    print(json.dumps(result), flush=True)
    return int(bool(failures) or len(results) != 1 or any(r['component_exit'] != 0 for r in results))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__); p.add_argument('--run', action='store_true')
    p.add_argument('--report', type=Path, help='Validate a saved native report locally, without lease or children')
    args = p.parse_args(); h = helper()
    if args.report:
        h.need(not args.run, 'REPORT_LOCAL_ONLY')
        print(json.dumps(validate_report(h, h.read(args.report), verify_sources(h)), indent=2))
    elif args.run: raise SystemExit(run(h))
    else: print(json.dumps(plan(h), indent=2))
