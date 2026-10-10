#!/usr/bin/env python3
"""Run four sequential useful-stream references under one EX lease."""
import argparse
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import re
import signal
import statistics
import sys
import time

sys.dont_write_bytecode = True
G = Path('/mnt/Home/src/nixos-config/artifacts/glm53-campaign')
SUPPORT = G / 'codex/serial-prefix-control-v4-supervisor-root-v2.py'
SUPPORT_SHA = 'd6e2f1b7ea907d8c0d1c4c938082ac7dacbbee0151b1db1d35e41a1baa5bbf95'
PYTHON = '/nix/store/d64q19q1xjdwfhqx6czvrjgrhq0n3lcc-python3-3.14.7/bin/python3'
RUNTIME = '/nix/store/ixij0z28hx9j656rk2vw6l71aj4hi94d-sglang-rocm-gfx1151-0.5.20'
HOSTS = ('strix-1', 'strix-2', 'strix-3', 'strix-4')


def helper():
    assert hashlib.sha256(SUPPORT.read_bytes()).hexdigest() == SUPPORT_SHA
    spec = importlib.util.spec_from_file_location('independent_kernel_support', SUPPORT)
    h = importlib.util.module_from_spec(spec); spec.loader.exec_module(h)
    return h


def plan(h, args):
    fixture = args.fixture.absolute()
    labels = [args.label + '-' + host for host in HOSTS]
    h.need(re.fullmatch(r'codex-[a-z0-9_-]+', args.label), 'SAFE_FRESH_LABEL')
    h.need(not any(p.is_symlink() for p in (fixture, *fixture.parents)), 'SOURCE_NOT_SYMLINK')
    for label in [*labels, args.label + '-supervisor']:
        out = G / 'runs' / label
        h.need(not out.exists() and not any(p.is_symlink() for p in (out, *out.parents)), 'FRESH_COMPONENT_OUTPUT')
    manifest = None
    if fixture.exists():
        h.need(args.manifest_sha and h.sha(fixture / 'manifest.json') == args.manifest_sha, 'EXPLICIT_MANIFEST_PIN')
        parent = h.load('stream_source_parent', fixture / 'parent-arm.py')
        manifest = parent.verify_manifest(fixture)
        h.need(h.sha(fixture / 'remote-guardian.py') == 'aafb91568ee50c9eeb85e084f64187c595a4c6b02353b526c75d13ec30c7f549', 'BF16_GUARDIAN_UNCHANGED')
    return {'status': 'LOCAL_PLAN_ONLY', 'source_sha256': h.sha(__file__), 'fixture': str(fixture),
            'manifest_sha256': args.manifest_sha, 'sealed_sources_verified': manifest is not None,
            'parent_sha256': None if manifest is None else manifest['files']['parent-arm.py'],
            'lanes': labels, 'hosts': list(HOSTS), 'seconds_per_parent': 2100,
            'seconds_per_runtime_copy': 720, 'lease_or_child_opened': False,
            'GPU_run': False, 'model_quality': 'UNASSESSED', 'physical_roofline': 'UNASSESSED'}


def validate_report(h, report, expected, refs):
    """Validate saved native stream output; this is not a physical byte measurement."""
    for key, value in expected.items():
        h.need(report.get(key) == value, 'STREAM_NATIVE_PLAN_BINDING')
    h.need(report['status'] == 'COMPLETE_USEFUL_STREAM_REFERENCE' and report['device_arch'] == 'gfx1151'
           and type(report['torch']) is str and type(report['hip']) is str
           and type(report['host']) is str and report['host'], 'STREAM_NATIVE_COMPLETION')
    for key in ('peak_allocated_bytes', 'peak_reserved_bytes', 'startup_allocated_bytes', 'startup_reserved_bytes'):
        h.need(type(report[key]) is int and 0 <= report[key] < 1 << 30, 'STREAM_STRICT_MEMORY_BOUND')
    h.need(expected['array_bytes'] == 256 << 20 and expected['read_bytes'] == 512 << 20
           and expected['variants'] == 3 and expected['repetitions'] == 20
           and expected['warmups'] == 5 and expected['torch_memory_limit_exclusive_bytes'] == 1 << 30,
           'STREAM_FIXED_SIX_GROUP_PLAN')
    groups = report['samples']
    h.need(len(groups) == 6 and {(r['kind'], r['variant']) for r in groups}
           == {(kind, v) for kind in ('read_read_write', 'read_heavy') for v in range(3)}, 'STREAM_SIX_UNIQUE_GROUPS')
    for row in groups:
        ref = refs[row['variant']]
        add = row['kind'] == 'read_read_write'
        n = expected['array_bytes'] // 4
        count = 16384 + len(range(16384, n, 65536)) + 1 if add else expected['read_bytes'] // 4 // 8192
        useful = 3 * expected['array_bytes'] if add else expected['read_bytes'] + 4 * count
        h.need(row['input_pattern_sha256'] == ref['add_input_sha256' if add else 'read_input_sha256']
               and row['counted_useful_bytes'] == useful and row['checked_output_elements'] == count
               and row['output_exact'] is True and type(row['exact_validation_passes']) is int
               and row['exact_validation_passes'] == 2, 'STREAM_EXACT_REFERENCE_CHECKS')
        if not add:
            h.need(row['source_read_bytes'] == expected['read_bytes'] and row['checksum_write_bytes'] == 4 * count
                   and row['alternating_tile_checksums'] == ref['alternating_tile_checksums'], 'STREAM_READ_CONTROL')
        times = row['raw_event_ms']
        h.need(len(times) == 20 and all(type(v) in (int, float) and math.isfinite(v) and v > 0 for v in times),
               'STREAM_120_FINITE_POSITIVE_RAW_TIMES')
        median = statistics.median(times)
        h.need(row['median_ms'] == median and math.isclose(row['useful_GB_s'], useful / (median * 1e6), rel_tol=1e-12),
               'STREAM_RAW_MEDIAN_AND_USEFUL_RATE')
    h.need(len({r['add_input_sha256'] for r in refs}) == 3 and len({r['read_input_sha256'] for r in refs}) == 3,
           'STREAM_THREE_DISTINCT_INPUT_VARIANTS')
    return {'status': 'PASS_SIX_GROUPS_RAW_TIMES_EXACT_CHECKS_MEMORY_BOUND',
            'groups': 6, 'raw_times': 120, 'physical_DRAM_or_roofline_qualified': False,
            'add_check_scope': 'full pattern, distributed samples and last element; not every full-array element',
            'timing_scope': 'eager event elapsed including possible enqueue/scheduling gaps',
            'groups_numeric': [{k: row[k] for k in ('kind', 'variant', 'median_ms', 'useful_GB_s')} for row in groups]}


def run(h, args):
    initial = plan(h, args); h.need(initial['sealed_sources_verified'], 'ROOT_SEALED_FIXTURE_REQUIRED')
    OUT = G / 'runs' / (args.label + '-supervisor')
    fixture = args.fixture.absolute(); parent_pin = initial['parent_sha256']
    S, O, lease = h.support()
    h.need(h.sha(sys.executable) == h.sha(PYTHON), 'LOCAL_PYTHON_PIN')
    lock = G / 'cluster.lock'; fd = os.open(lock, os.O_RDWR | os.O_NOFOLLOW)
    try:
        h.fcntl.flock(fd, h.fcntl.LOCK_EX | h.fcntl.LOCK_NB); first = lease(fd, lock)
    except BaseException:
        os.close(fd); raise
    child = None; failures = []; results = []; cleanup = None; saved = {}
    try:
        h.need(plan(h, args) == initial, 'PRELAUNCH_SOURCE_OR_OUTPUT_DRIFT')
        O.enable_subreaper(); root = O.process(os.getpid())
        OUT.mkdir(mode=0o700); owned = OUT / 'owned'; owned.mkdir(mode=0o700)
        S.durable(OUT / 'controller-owner.json', dict(root, source_sha256=initial['source_sha256']))
        S.durable(OUT / 'source-plan.json', initial)
        S.durable(OUT / 'lease-acquired.json', first)
        def cancelled(*_): raise InterruptedError('Independent component parent interrupted')
        saved = {s: signal.signal(s, cancelled) for s in (signal.SIGTERM, signal.SIGINT)}
        baseline = None
        for host, label in zip(HOSTS, initial['lanes']):
            output = hashlib.sha256()
            name = host
            copy_name = host + '-runtime-copy'
            copy_argv = ['nix-copy-closure', '--to', host, RUNTIME]
            child = S.Owned(copy_argv, None, owned, copy_name, O, output.update, inherited_fds=(fd,))
            try:
                end = time.monotonic() + 720
                while (copy_code := child.peek()) is None:
                    h.need(time.monotonic() < end, 'RUNTIME_COPY_DEADLINE'); time.sleep(.1)
            finally:
                closing, child = child, None; closing.close()
                S.durable(OUT / (copy_name + '-output-summary.json'), {'sha256': output.hexdigest(), 'raw_text_persisted': False})
            h.zero(h.read(owned / (copy_name + '-cleanup.json')))
            h.need(copy_code == 0, 'EXACT_RUNTIME_COPY')
            h.need(h.sha(fixture / 'manifest.json') == args.manifest_sha and h.sha(fixture / 'parent-arm.py') == parent_pin
                   and h.sha(__file__) == initial['source_sha256'], 'COMPONENT_PREEXEC_PINS')
            argv = [PYTHON, '-B', str(fixture / 'parent-arm.py'), '--campaign-lock-held', '--label', label, '--host', host]
            output = hashlib.sha256()
            def filtered(raw): output.update(raw)
            S.durable(OUT / (name + '-lease.json'), lease(fd, lock))
            child = S.Owned(argv, None, owned, name, O, filtered, inherited_fds=(fd,))
            pid = child.proc.pid
            try:
                end = time.monotonic() + 2100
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
            current = h.read(lane / 'before.json')
            if baseline is None: baseline = current
            h.need(current == baseline, 'FOUR_IDENTITIES_UNCHANGED_ACROSS_ALL_RANK_LANES')
            native = h.load('stream_pinned_helper', fixture / 'remote-helper.py')
            expected = h.read(fixture / 'plan.json'); references = native.cpu_reference(expected)['references']
            gpu = h.read(lane / 'gpu.json'); assessment = validate_report(h, gpu, expected, references)
            h.need(gpu['host'] == host, 'STREAM_REPORT_TARGET_HOST')
            S.durable(OUT / (name + '-stream-validation.json'), assessment)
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
    result = {'status': 'COMPLETE_INDEPENDENT_COMPONENTS' if not failures and len(results) == 4 else 'FAILED_INDEPENDENT_COMPONENTS',
              'results': results, 'failures': failures, 'cleanup': cleanup, 'fd_closed_after_cleanup': True,
              'model_quality': 'UNASSESSED', 'physical_roofline': 'UNASSESSED'}
    if OUT.exists(): S.durable(OUT / 'result.json', result)
    print(json.dumps(result), flush=True)
    return int(bool(failures) or len(results) != 4 or any(r['component_exit'] != 0 for r in results))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run', action='store_true')
    p.add_argument('--fixture', type=Path, default=G / 'codex/stream-reference-fixture-v1')
    p.add_argument('--manifest-sha')
    p.add_argument('--label', default='codex-stream-reference-v1')
    p.add_argument('--report', type=Path, help='Validate one saved report locally; requires pinned fixture')
    args = p.parse_args(); h = helper()
    if args.report:
        h.need(not args.run and args.manifest_sha and h.sha(args.fixture / 'manifest.json') == args.manifest_sha,
               'READONLY_REPORT_EXPLICIT_FIXTURE_PIN')
        parent = h.load('stream_source_parent', args.fixture / 'parent-arm.py'); parent.verify_manifest(args.fixture)
        native = h.load('stream_pinned_helper', args.fixture / 'remote-helper.py')
        expected = h.read(args.fixture / 'plan.json')
        print(json.dumps(validate_report(h, h.read(args.report), expected, native.cpu_reference(expected)['references']), indent=2))
        raise SystemExit(0)
    if args.run: raise SystemExit(run(h, args))
    print(json.dumps(plan(h, args), indent=2))
