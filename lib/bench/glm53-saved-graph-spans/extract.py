#!/usr/bin/env python3
"""Read a completed, restored bridge archive; never call a server or runtime."""
import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import re

BUNDLE_SHA = '27a96f41aa1ebb6164424efaf82535850c86ea7bf132641ece27c8ab7e9a44b8'
PARENT_SHA = '5f968c8ffa902cf387ea4a3f8cb119242ef1f26e15311c12268644c5f59653f4'
RUNTIME = '/nix/store/zm7d3v2fi4wn4xswc0b5pxsj8wy896gx-sglang-rocm-gfx1151-0.5.20'
HOST_RANKS = {'strix-3': 0, 'strix-4': 1, 'strix-2': 2, 'strix-1': 3}
SOURCE_PINS = {
    'srt/model_executor/runner/glm53_graph_timing.py': '5aafc87462aa26e48bcb6d3ef18ca1557da9315ba70d9686e8fc9d5ee2ad9da1',
    'srt/model_executor/runner/decode_cuda_graph_runner.py': '7022dd5e5e769c95bb53c5937a49b80c4ccb4e36be3c429b54a8a6920f757f86',
    'srt/model_executor/runner_backend/full_cuda_graph_backend.py': '0dc52a9a581636a20f5070cbb81d921bc56e4fb3394a9a1cf601747271c6905b',
}
FIELDS = set(('forward_mode raw_batch_size raw_num_tokens captured_key_size capture_size_unit '
    'captured_num_tokens captured_tokens_per_request ragged_verify attention_variant lora_variant '
    'stream_index live_context_lengths live_context_max sampled_step rank worker pid diagnostic '
    'gpu_interval scope host_graph_submit_ms host_runner_submit_ms host_submit_end_monotonic_ns '
    'graph_gpu_elapsed_ms collected_on_step samples_dropped_busy_ring').split())
ENUMS = {
    'forward_mode': ('DECODE', 'TARGET_VERIFY', 'EXTEND', 'IDLE'),
    'capture_size_unit': ('requests', 'tokens'), 'worker': ('target', 'draft'),
    'attention_variant': (None, 'dense', 'sparse', 'sparse16k'),
    'lora_variant': (None, 'lora', 'nolora'),
    'diagnostic': ('full_model_graph_replay_span',),
    'gpu_interval': ('launch-stream start/end HIP event timestamps',),
    'scope': ('model graph including dependencies; excludes host metadata and post-forward sampling',),
}


def check(condition, code):
    if not condition:
        raise ValueError(code)  # Fixed codes only: never echo saved data.


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_bytes(), parse_constant=lambda _: (_ for _ in ()).throw(ValueError('NONFINITE_JSON')))


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def inventory(root, exclude=()):
    files = {}
    for p in sorted(root.rglob('*')):
        check(not p.is_symlink(), 'INVENTORY_LINK')
        if p.is_file() and str(p.relative_to(root)) not in exclude:
            files[str(p.relative_to(root))] = sha(p)
    return files


def verify_inventory(root, files, exclude=()):
    check(type(files) is dict and bool(files), 'INVENTORY_SCHEMA')
    for name, wanted in files.items():
        rel = Path(name)
        check(type(name) is str and not rel.is_absolute() and '..' not in rel.parts, 'INVENTORY_PATH')
        check(type(wanted) is str and re.fullmatch('[0-9a-f]{64}', wanted), 'INVENTORY_DIGEST')
        p = root / rel
        check(not p.is_symlink() and p.resolve().is_relative_to(root.resolve()), 'INVENTORY_LINK')
    check(inventory(root, exclude) == files, 'INVENTORY_CHANGED')


def cleanup_zero(root):
    owners = {p.name.removesuffix('.owner.json') for p in root.glob('*.owner.json')}
    cleanups = {p.name.removesuffix('.cleanup.json'): p for p in root.glob('*.cleanup.json')}
    check(bool(owners) and owners == cleanups.keys(), 'CLEANUP_BIJECTION')
    for p in cleanups.values():
        row = read(p)
        check(row['status'] == 'PASS' and row['remaining_owned_descendants'] == [], 'CLEANUP_NONZERO')
    return len(owners)


def restored_gate(run, checks):
    # This is deliberately the first run read. An incomplete/active run fails
    # before configuration, journals, traces, or phase files are consumed.
    receipt = read(run / 'normal-forced-bridge-receipt.json')
    check(receipt['restored'] is True and receipt['failure'] is None, 'NOT_COMPLETED_RESTORED')
    check(receipt['status'] in ('PASS_NORMAL_FORCED_BRIDGE', 'FAIL_NORMAL_FORCED_BRIDGE'), 'INCOMPLETE_STATUS')
    check(receipt['bundle_sha256'] == BUNDLE_SHA, 'WRONG_RECEIPT_BUNDLE')
    verify_inventory(run, receipt['files'], ('normal-forced-bridge-receipt.json',))
    outer = read(checks / 'result.json')
    for key in ('same_four_boots_and_benign_dropins', 'final_active_99_absent', 'strict_idle',
                'extra_owned_cleanup_zero', 'outer_qualified'):
        check(outer[key] is True, 'OUTER_QUALIFICATION')
    expected_exit = 0 if receipt['status'] == 'PASS_NORMAL_FORCED_BRIDGE' else 1
    check(outer['wrapper_exit'] == outer['inner_driver_exit'] == expected_exit, 'EXIT_STATUS')
    check(outer['qualified_control_status'] == receipt['status'], 'OUTER_STATUS')
    check(outer['numeric_receipt']['receipt_sha256'] == sha(run / 'normal-forced-bridge-receipt.json'), 'OUTER_RECEIPT')
    source = read(checks / 'source.json')
    check(source['parent_sha256'] == PARENT_SHA and source['bridge_bundle_sha256'] == BUNDLE_SHA, 'OUTER_SOURCE')
    before, after = (read(checks / (side + '.json')) for side in ('before', 'after'))
    check(before['failures'] == after['failures'] == [], 'SNAPSHOT_FAILURE')
    check(set(before['nodes']) == set(after['nodes']) == set(HOST_RANKS), 'SNAPSHOT_HOSTS')
    inner_before, inner_after = (read(run / 'plain-arm' / ('boots-' + side + '.json')) for side in ('before', 'after'))
    check(inner_before == inner_after and set(inner_before) == set(HOST_RANKS), 'INNER_BOOTS')
    for host in HOST_RANKS:
        a, b = before['nodes'][host], after['nodes'][host]
        check(a['boot'] == b['boot'] == inner_before[host], 'BOOTS_CHANGED')
        check(a['dropins'] == b['dropins'], 'DROPINS_CHANGED')
        check(all(p['path'] != '/run/systemd/system/glm53-serve.service.d/99-glm53.conf' for p in b['dropins']), 'OVERRIDE_REMAINS')
    idle = read(checks / 'idle-after.json')['loads']
    check(type(idle) is list and bool(idle), 'IDLE_SCHEMA')
    for row in idle:
        check(all(type(row[k]) is int and row[k] == 0 for k in ('num_running_reqs', 'num_waiting_reqs',
                  'num_waiting_uncached_tokens', 'num_active_tokens')), 'NOT_IDLE')
    chat = read(run / 'plain-arm/production-chat.json')
    check(chat['status'] == 'PASS' and chat['answer'] == '42', 'RESTORE_CHAT')
    return receipt, {'inner_cleanup_pairs': cleanup_zero(run / 'plain-arm'), 'outer_cleanup_pairs': cleanup_zero(checks),
                     'same_four_boots': inner_before, 'inner_receipt_sha256': sha(run / 'normal-forced-bridge-receipt.json'),
                     'outer_result_sha256': sha(checks / 'result.json'), 'outer_source_sha256': sha(checks / 'source.json')}


def configuration(bundle, run):
    expected = read(bundle / 'expected-env.json')['plain']
    check(expected['GLM_RUNTIME'] == RUNTIME and expected['SGLANG_GLM53_GRAPH_TIMING'] == '1', 'TIMING_RUNTIME')
    every, slots = int(expected['SGLANG_GLM53_GRAPH_TIMING_EVERY']), int(expected['SGLANG_GLM53_GRAPH_TIMING_SLOTS'])
    check(every == 32 and slots == 8, 'TIMING_POLICY')
    a, b = (read(run / 'plain-arm' / name) for name in ('configuration.json', 'configuration-after.json'))
    check(a['status'] == b['status'] == 'PASS_MATCHED_CONFIGURATION' and a['nodes'] == b['nodes'], 'CONFIG_CHANGED')
    check(set(a['nodes']) == set(HOST_RANKS), 'CONFIG_HOSTS')
    dependency = read(bundle / 'bridge-dependency.json')['calibration_reference_flags']
    identities = {}
    for host, rank in HOST_RANKS.items():
        row = a['nodes'][host]
        check(row['rank'] == rank and row['hostname'] == host and row['environment_matches'] is True, 'CONFIG_IDENTITY')
        check(type(row['pid']) is int and row['pid'] > 1 and type(row['birth']) is int and row['birth'] > 0, 'CONFIG_PID')
        check(row['matched_keys'] == sorted(expected), 'CONFIG_ENV_KEYS')
        check(row['reference_flags'] == dependency[host], 'CONFIG_REFERENCE_FLAGS')
        mapping = row['source_and_mapping']
        check(all(mapping[k] is True for k in ('private_execstart', 'frozen_guards_match', 'runtime_mapping_matches')), 'CONFIG_MAPPING')
        check(mapping['pm4'] == expected['GLM_PM4'] and mapping['shadow_min_m'] == expected['SGLANG_GLM53_BF16_SHADOW_MIN_M'], 'CONFIG_POLICY')
        identities[host] = {'rank': rank, 'pid': row['pid'], 'birth': row['birth'],
            'reference_settings_sha256': digest(row['reference_flags']), 'mapping_receipt_sha256': digest(mapping)}
    wanted = {'chunked_prefill_size': 1024, 'context_length': 131072, 'max_running_requests': 4,
        'max_total_num_tokens': 196608, 'mem_fraction_static': .83, 'prefill_decode_interval': 1,
        'tp_size': 4, 'nnodes': 4, 'speculative_algorithm': None, 'disable_overlap_schedule': False, 'enable_mixed_chunk': False}
    check(all(a['server'].get(k) == v and b['server'].get(k) == v for k, v in wanted.items()), 'SERVER_SETTINGS')
    return identities, {'expected_nonsecret_settings': expected, 'resolved_server_settings': wanted,
        'configuration_sha256': sha(run / 'plain-arm/configuration.json'),
        'configuration_after_sha256': sha(run / 'plain-arm/configuration-after.json'),
        'matched_environment_and_library_mapping_only': True, 'tensor_or_loaded_python_byte_identity_proven': False}, every, slots


def validate_row(row, every):
    check(type(row) is dict and set(row) == FIELDS, 'TIMING_FIELDS')
    for key, values in ENUMS.items():
        check(row[key] in values and (row[key] is None or type(row[key]) is str), 'TIMING_ENUM')
    ints = ('raw_batch_size', 'raw_num_tokens', 'captured_key_size', 'captured_num_tokens', 'captured_tokens_per_request',
            'sampled_step', 'rank', 'pid', 'host_submit_end_monotonic_ns', 'collected_on_step', 'samples_dropped_busy_ring')
    check(all(type(row[k]) is int and row[k] >= 0 for k in ints), 'TIMING_INTEGER')
    check(0 <= row['rank'] < 4 and 0 < row['raw_batch_size'] <= 4 and row['pid'] > 1, 'TIMING_GEOMETRY')
    check(row['sampled_step'] > 0 and row['sampled_step'] % every == 0
          and row['collected_on_step'] >= row['sampled_step'], 'TIMING_CADENCE')
    check(type(row['ragged_verify']) is bool and (row['stream_index'] is None or type(row['stream_index']) is int), 'TIMING_STREAM')
    lengths = row['live_context_lengths']
    check(lengths is None or (type(lengths) is list and len(lengths) == row['raw_batch_size']
          and all(type(x) is int and x >= 0 for x in lengths)), 'TIMING_CONTEXT')
    check(row['live_context_max'] is None or type(row['live_context_max']) is int, 'TIMING_CONTEXT_MAX_TYPE')
    check(row['live_context_max'] == (max(lengths) if lengths else None), 'TIMING_CONTEXT_MAX')
    for k in ('graph_gpu_elapsed_ms', 'host_graph_submit_ms', 'host_runner_submit_ms'):
        check(type(row[k]) in (float, int) and math.isfinite(row[k]) and row[k] >= 0, 'TIMING_DURATION')
    check(row['graph_gpu_elapsed_ms'] > 0 and row['host_runner_submit_ms'] >= row['host_graph_submit_ms'], 'TIMING_SPAN')


def distribution(values):
    check(bool(values), 'NO_VALUES')
    values = sorted(values)
    def quantile(q):
        pos = (len(values) - 1) * q
        i = math.floor(pos)
        return values[i] + (values[min(i + 1, len(values) - 1)] - values[i]) * (pos - i)
    return {'n': len(values), 'min': values[0], 'p05': quantile(.05), 'median': quantile(.5),
            'p95': quantile(.95), 'max': values[-1], 'mean': math.fsum(values) / len(values),
            'quantile_method': 'linear interpolation at (n-1)*q'}


def rank_spans(rows, identity, low, high, every):
    check(type(low) is int and type(high) is int and 0 < low < high, 'CLOCK_BRACKET')
    for row in rows:
        validate_row(row, every)
    matching = [r for r in rows if r['rank'] == identity['rank'] and r['pid'] == identity['pid'] and r['worker'] == 'target']
    seen = set()
    for row in matching:
        check(row['sampled_step'] not in seen, 'DUPLICATE_SAMPLE')
        seen.add(row['sampled_step'])
    in_phase = [r for r in matching if low <= r['host_submit_end_monotonic_ns'] <= high]
    selected = sorted((r for r in in_phase if r['forward_mode'] == 'DECODE'
        and r['raw_batch_size'] == 4 and r['raw_num_tokens'] == 4), key=lambda r: r['sampled_step'])
    check(bool(selected), 'NO_NORMAL_C4_DECODE')
    for row in selected:
        check(row['captured_key_size'] == row['captured_num_tokens'] == 4 and row['captured_tokens_per_request'] == 1
              and row['capture_size_unit'] == 'requests' and not row['ragged_verify'], 'C4_CAPTURE_GEOMETRY')
    steps = [r['sampled_step'] for r in selected]
    deltas = [b - a for a, b in zip(steps, steps[1:])]
    check(all(x > 0 and x % every == 0 for x in deltas), 'SAMPLE_STEP_GAPS')
    drops = [r['samples_dropped_busy_ring'] for r in selected]
    return {'identity': identity, 'samples': len(selected), 'raw_batch_size': 4, 'raw_num_tokens': 4,
        'captured_requests': 4, 'captured_tokens_per_request': 1, 'phase_host_monotonic_ns': {'before': low, 'after': high},
        'selection': 'Inclusive node-local NORMAL-score bracket on host_submit_end_monotonic_ns; target DECODE raw_bs4/token4',
        'milliseconds': {k: distribution([r[k] for r in selected]) for k in
            ('graph_gpu_elapsed_ms', 'host_graph_submit_ms', 'host_runner_submit_ms')},
        'live_context_max': distribution([r['live_context_max'] for r in selected if r['live_context_max'] is not None])
            if any(r['live_context_max'] is not None for r in selected) else None,
        'capture_attention_variant_counts': dict(Counter(str(r['attention_variant']) for r in selected)),
        'sampled_step_range': [steps[0], steps[-1]], 'selected_sample_step_gaps': dict(Counter(deltas)),
        'collection_delay_steps': distribution([r['collected_on_step'] - r['sampled_step'] for r in selected]),
        'observed_cumulative_busy_ring_drops': {'min': min(drops), 'max': max(drops), 'first_by_sample': drops[0],
                                               'last_by_sample': drops[-1]},
        'all_matching_saved_samples': len(matching), 'in_bracket_matching_saved_samples': len(in_phase),
        'excluded_in_bracket_non_c4_decode': len(in_phase) - len(selected),
        'outside_bracket_matching_samples': len(matching) - len(in_phase),
        'saved_samples_other_pid_rank_worker': len(rows) - len(matching),
        'selected_records_sha256': digest(selected)}


def extract(bundle, run, checks):
    receipt, restoration = restored_gate(run, checks)
    check(sha(bundle / 'bundle.json') == BUNDLE_SHA, 'BUNDLE_PIN')
    manifest = read(bundle / 'bundle.json')
    check(len(manifest['files']) == 59 and manifest['runtime'] == RUNTIME, 'BUNDLE_SCOPE')
    verify_inventory(bundle, manifest['files'], ('bundle.json',))
    external_pins = {}
    for name in ('reference-source.json', 'cache-reset-source.json', 'launcher-provenance.json'):
        for key, row in read(bundle / name).items():
            if type(row) is dict and 'path' in row and 'sha256' in row:
                check(sha(Path(row['path'])) == row['sha256'], 'EXTERNAL_SOURCE_PIN')
                external_pins[name + ':' + key] = {'path': row['path'], 'sha256': row['sha256']}
    root = Path(RUNTIME) / 'lib/python3.13/site-packages/sglang'
    for path, wanted in SOURCE_PINS.items():
        check(sha(root / path) == wanted, 'GRAPH_SOURCE_PIN')
    identities, settings, every, slots = configuration(bundle, run)
    before, after = (read(run / 'plain-arm' / ('normal-score-clock-' + side + '.json')) for side in ('before', 'after'))
    check(set(before) == set(after) == set(HOST_RANKS), 'CLOCK_HOSTS')
    ranks, inputs = {}, {}
    for host in HOST_RANKS:
        path = run / 'plain-arm' / (host + '-journal-safe.json')
        journal = read(path)
        check(set(journal) == {'lines_seen', 'warning_lines', 'error_lines', 'timings'}, 'JOURNAL_FIELDS')
        check(all(type(journal[k]) is int and journal[k] >= 0 for k in ('lines_seen', 'warning_lines', 'error_lines')),
              'JOURNAL_COUNTS')
        check(type(journal['timings']) is list, 'JOURNAL_TIMINGS')
        ranks[host] = rank_spans(journal['timings'], identities[host], before[host], after[host], every)
        inputs[str(path.relative_to(run))] = sha(path)
    for name in ('normal-score-clock-before.json', 'normal-score-clock-after.json'):
        inputs['plain-arm/' + name] = sha(run / 'plain-arm' / name)
    return {'status': 'EXTRACTED_RESTORED_DIAGNOSTIC_GRAPH_SPANS', 'numerical_bridge_status': receipt['status'],
        'run': str(run), 'bundle_sha256': BUNDLE_SHA, 'bundle_files_verified': 59, 'bundle_source_inventory': manifest['files'],
        'runtime': RUNTIME, 'graph_source_pins': SOURCE_PINS, 'external_source_library_pins': external_pins,
        'settings': settings, 'restoration': restoration,
        'saved_input_sha256': inputs, 'per_rank': ranks, 'timing_every_steps': every, 'event_ring_slots': slots,
        'sampling_limits': ['Cadence applies to all runner executes, not each request or score group.',
            'Cumulative drop counts are observed at later polls, not exact phase-boundary counters.',
            'No final ring drain is present; a sampled replay can complete without a saved record.',
            'The bracket locates host submission end, not GPU start/end or individual output positions.',
            'Timing PID is the hook-emitted field, matched to stable configuration; this journal collector does not retain trusted journal _PID.',
            'Includes score-phase warmups and runtime dependencies; no subgroup/request attribution.'],
        'scope': 'Same hook-enabled normal/forced diagnostic workload. Normal-score samples are ordinary requests; prescribed A/B spans are excluded.',
        'normal_performance_measurement': False, 'quality_pass_claimed': False, 'PM4_environment_is_backend_attestation': False,
        'actual_retained_PM4_replay_attested': False, 'kernel_busy_time_or_roofline_claimed': False,
        'kernel_subgroup_attribution': False, 'times_summed_across_ranks': False, 'independent_live_operations': False}


def output_gate(out, inputs):
    check(not any(out.resolve().is_relative_to(root.resolve()) for root in inputs), 'OUTPUT_INSIDE_SEALED_INPUT')
    check(not out.exists() and not out.is_symlink(), 'OUTPUT_ALREADY_EXISTS')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('bundle', 'run', 'checks', 'out'):
        p.add_argument('--' + name, type=Path, required=True)
    a = p.parse_args()
    try:
        output_gate(a.out, (a.bundle, a.run, a.checks))
        report = extract(a.bundle.resolve(), a.run.resolve(), a.checks.resolve())
    except (ValueError, KeyError, FileNotFoundError, TypeError) as error:
        print(json.dumps({'status': 'REFUSED_SAVED_DATA', 'error_type': type(error).__name__}))
        return 1
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(report, sort_keys=True, indent=2, allow_nan=False) + '\n')
    print(json.dumps({'status': report['status'], 'report_sha256': sha(a.out),
                      'samples_by_host': {h: r['samples'] for h, r in report['per_rank'].items()}}, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
