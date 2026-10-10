#!/usr/bin/env python3
"""Run the larger-M BF16 Torch weight-layout component under one EX lease."""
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
OUT = G / 'runs/codex-bf16-layout-prefill-v1-supervisor'
RUNTIME = '/nix/store/ixij0z28hx9j656rk2vw6l71aj4hi94d-sglang-rocm-gfx1151-0.5.20'
LANES = (
    ('layout', G / 'codex/bf16-layout-prefill-fixture-v1',
     '8ec61f65fb64ddae790294cbd5aae157d671a3505b3ee214fb734fc9ad1baf48',
     '09d693ac44cc1138f133b1c6b9b0be7b8dd11e5a3d5b79f890a64a4e46225292',
     'codex-bf16-layout-prefill-v1'),
)


def helper():
    assert hashlib.sha256(SUPPORT.read_bytes()).hexdigest() == SUPPORT_SHA
    spec = importlib.util.spec_from_file_location('independent_kernel_support', SUPPORT)
    h = importlib.util.module_from_spec(spec); spec.loader.exec_module(h)
    return h


def plan(h):
    for _, fixture, manifest, parent, label in LANES:
        h.need(h.sha(fixture / 'manifest.json') == manifest and h.sha(fixture / 'parent-arm.py') == parent, 'COMPONENT_SOURCE_PINS')
        h.need(not (G / 'runs' / label).exists(), 'FRESH_COMPONENT_OUTPUT')
    h.need(not OUT.exists(), 'FRESH_OUTER_OUTPUT')
    return {'status': 'LOCAL_PLAN_ONLY', 'source_sha256': h.sha(__file__), 'lanes': [r[4] for r in LANES],
            'seconds_per_parent': 2100, 'lease_or_child_opened': False,
            'GPU_run': False, 'model_quality': 'UNASSESSED', 'physical_roofline': 'UNASSESSED'}


def validate_report(h, report):
    """Require complete native evidence; arithmetic equality is reported separately."""
    h.need(report['status'] == 'BF16_LAYOUT_PREFILL_COMPLETE'
           and report['native_status'] == 'COMPLETE12_RAW_IDENTITIES_CANARIES_NUMERICAL_DIFFERENCES_REPORTED'
           and report['timing_status'] == 'TORCH_MM_LAYOUT_CONTROL_CAPTURED_EVENTS_SUPPORTED'
           and report['model_numerical_quality'] == 'UNASSESSED'
           and report['arithmetic_identity'] == 'REPORTED_NOT_ASSERTED', 'LAYOUT_COMPLETION_SCOPE')
    shapes = ((6416, 4096),); rows = (32, 128, 512, 1024)
    triples = {(n, k, m) for n, k in shapes for m in rows}
    native = report['correctness']; groups = report['timings']; controls = report['graph_controls']
    h.need(len(native) == 12 and {(r['n'], r['k'], r['rows'], r['pattern']) for r in native}
           == {(*t, p) for t in triples for p in ('random', 'cancellation', 'signedzero_nonfinite')}, 'LAYOUT_NATIVE_COVERAGE')
    for row in native:
        h.need(row['canaries_exact'] is True and row['input_weight_bits_unchanged_after_calls'] is True
               and row['numerical_policy'] == 'OUTPUT_DIFFERENCES_REPORTED_NO_TOLERANCE_PASS', 'LAYOUT_NATIVE_GUARDS')
        for key in ('raw_weight_bits', 'raw_input_bits'):
            bits = row[key]
            h.need(bits['accepted'] is True and type(bits['bits_differing']) is int and bits['bits_differing'] == 0
                   and bits['original_bits_sha256'] == bits['candidate_bits_sha256'], 'LAYOUT_INPUT_WEIGHT_IDENTITY')
        comparisons = row['output_comparisons']
        h.need(set(comparisons) == {'F_linear_cross_layout', 'mm_out_cross_layout', 'mm_out_vs_F_linear'}
               and len(comparisons['mm_out_vs_F_linear']) == 2, 'LAYOUT_OUTPUT_EVIDENCE_PRESENT')
        for bits in [comparisons['F_linear_cross_layout'], comparisons['mm_out_cross_layout'], *comparisons['mm_out_vs_F_linear']]:
            h.need(type(bits['accepted']) is bool and type(bits['bits_differing']) is int and bits['bits_differing'] >= 0
                   and bits['accepted'] == (bits['bits_differing'] == 0)
                   and all(re.fullmatch('[0-9a-f]{64}', bits[k]) for k in ('original_bits_sha256', 'candidate_bits_sha256')),
                   'LAYOUT_OUTPUT_DIFFERENCES_REPORTED')
        errors = row['FP32_reference_errors']
        h.need(set(errors) == {'F_linear', 'mm_out'} and all(len(v) == 2 for v in errors.values()), 'LAYOUT_FP32_REFERENCE_PRESENT')
        for error in [*errors['F_linear'], *errors['mm_out']]:
            h.need(type(error['elements']) is int and error['elements'] == row['n'] * row['rows']
                   and type(error['common_finite_elements']) is int and 0 <= error['common_finite_elements'] <= error['elements']
                   and error['finite_only_metrics'] is True
                   and error['reference_scope'] == 'FP32 Torch mm of identical BF16 input/weight values, not FP64 or independent arithmetic'
                   and all(type(error[k]) is bool for k in ('nan_positions_exact', 'positive_inf_positions_exact', 'negative_inf_positions_exact')),
                   'LAYOUT_REFERENCE_METRIC_SCOPE')
            for key in ('max_abs_finite_error', 'finite_relative_L2', 'finite_reference_L2'):
                value = error[key]
                h.need((value is None and key != 'finite_reference_L2')
                       or (type(value) in (int, float) and math.isfinite(value) and value >= 0), 'LAYOUT_REFERENCE_METRIC_VALUES')
    h.need(len(controls) == 4 and {(r['n'], r['k'], r['rows']) for r in controls} == triples, 'LAYOUT_GRAPH_COVERAGE')
    for row in controls:
        receipts = row['node_receipts']
        h.need(row['call_counts'] == [1, 1, 0, 4, 4] and len(receipts) == 5, 'LAYOUT_CALL_CONTROLS')
        counts = [r['kernel_nodes'] for r in receipts]
        h.need(all(type(k) is int for k in counts) and 1 <= counts[0] <= 8 and 1 <= counts[1] <= 8
               and counts[2] == 0 and counts[3:] == [4 * counts[0], 4 * counts[1]]
               and all(r['retained_event_handles_match'] is True and r['linear_event_kernel_event_chain'] is True
                       for r in receipts), 'LAYOUT_COMPLETE_CAPTURED_CALLS')
        h.need(row['fixed_output_pointers_canaries_exact'] is True
               and row['output_snapshots_cloned_before_following_calls'] is True
               and len(row['output_freshness']) == 4
               and all(r['output_sentinel_overwritten'] is True and r['output_bits_exact'] is True
                       for r in row['output_freshness'])
               and len(row['changed_input_replay_checks']) == 4
               and all(r['accepted'] is True and r['bits_differing'] == 0
                       for r in row['changed_input_replay_checks']), 'LAYOUT_CAPTURE_FRESHNESS')
    h.need(len(groups) == 16 and {(r['n'], r['k'], r['rows'], r['cache_mode'], r['call_count']) for r in groups}
           == {(*t, mode, calls) for t in triples for mode in ('warm', 'flushed256MiB') for calls in (1, 4)}, 'LAYOUT_TIMING_COVERAGE')
    for row in groups:
        pairs, duplicate, empty = (row[k] for k in ('baseline_candidate_pairs_us', 'baseline_duplicate_pairs_us', 'empty_event_control_us'))
        h.need(len(pairs) == 16 and len(duplicate) == 4 and len(empty) == 4
               and all(len(p) == 2 for p in [*pairs, *duplicate]), 'LAYOUT_RAW_TIMING_CONTROLS')
        h.need(all(type(v) in (int, float) and math.isfinite(v) and v > 0 for p in [*pairs, *duplicate] for v in p)
               and all(type(v) in (int, float) and math.isfinite(v) and v >= 0 for v in empty), 'LAYOUT_VALID_TIMING_VALUES')
        h.need(row['empty_control_subtracted'] is False and row['per_replay_read_before_reuse'] is True
               and row['numerical_identity_is_not_asserted'] is True, 'LAYOUT_TIMING_SCOPE')
    for phase in ('startup', 'current', 'final'):
        memory = report['memory'][phase]
        h.need(all(type(memory[k]) is int and 0 <= memory[k] < 1 << 30 for k in
                   ('allocated_bytes', 'reserved_bytes', 'max_allocated_bytes', 'max_reserved_bytes')), 'LAYOUT_MEMORY_BOUND')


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
        output = hashlib.sha256()
        copy_argv = ['nix-copy-closure', '--to', 'strix-3', RUNTIME]
        child = S.Owned(copy_argv, None, owned, 'layout-runtime-copy', O, output.update, inherited_fds=(fd,))
        try:
            end = time.monotonic() + 720
            while (copy_code := child.peek()) is None:
                h.need(time.monotonic() < end, 'RUNTIME_COPY_DEADLINE'); time.sleep(.1)
        finally:
            closing, child = child, None; closing.close()
            S.durable(OUT / 'runtime-copy-output-summary.json', {'sha256': output.hexdigest(), 'raw_text_persisted': False})
        h.zero(h.read(owned / 'layout-runtime-copy-cleanup.json'))
        h.need(copy_code == 0, 'EXACT_RUNTIME_COPY')
        for name, fixture, manifest, parent, label in LANES:
            h.need(h.sha(fixture / 'manifest.json') == manifest and h.sha(fixture / 'parent-arm.py') == parent
                   and h.sha(__file__) == initial['source_sha256'], 'COMPONENT_PREEXEC_PINS')
            argv = [PYTHON, '-B', str(fixture / 'parent-arm.py'), '--campaign-lock-held', '--label', label]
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
            gpu = h.read(lane / 'gpu.json'); validate_report(h, gpu)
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
    p = argparse.ArgumentParser(description=__doc__); p.add_argument('--run', action='store_true'); args = p.parse_args(); h = helper()
    if args.run: raise SystemExit(run(h))
    print(json.dumps(plan(h), indent=2))
