#!/usr/bin/env python3
"""Reuse the completed BF16 component outer; default checks local frozen sources."""
import hashlib
import importlib.util
import math
from pathlib import Path
import re
import sys

sys.dont_write_bytecode = True
G = Path('/mnt/Home/src/nixos-config/artifacts/glm53-campaign')
BASE = G / 'codex/bf16-layout-prefill-supervisor-v1.py'
BASE_SHA = 'f6eb35857c6865199263474a48b843456b998146d79e365bdc775f253c270aac'
FIXTURE = G / 'codex/phase-clock-calibration-fixture-v2'
MANIFEST_SHA = 'df286fa3e1403ba99e2b4a1aaf521618c8f9125bf36838cea03d0b13f6eed138'
PARENT_SHA = 'ae20c7b2dc8106396f2596d6165e78cb967bbea4312e00313a4a55d32e323656'
LABEL = 'codex-phase-clock-calibration-v2'
COUNTS = (0, 2, 128, 512, 2048, 4096)
MODES = ('trace_disabled', 'flag_disabled', 'flag_enabled')
HIP_SHA = '1a8bcd00d05cce36bebcf4acf30289f36f6562ec532e9c618c42e9bd2d90ed05'


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def check_clock_agreement(h, assessment, ticks, frequency, graph_us, count, policy):
    h.need(type(graph_us) in (int, float) and math.isfinite(graph_us) and graph_us > 0
           and type(ticks['first']) is int and type(ticks['last']) is int
           and 0 < ticks['first'] < ticks['last'], 'CLOCK_AGREEMENT_RAW_INPUTS')
    chain = (ticks['last'] - ticks['first']) * 1000 / frequency
    ratio = chain / graph_us
    allowance = max(policy['containment_floor_us'], policy['containment_RTC_ticks'] * 1000 / frequency)
    required = count >= policy['ratio_min_marker_nodes']
    ratio_pass = policy['ratio_min'] <= ratio <= policy['ratio_max']
    h.need(assessment['accepted'] is True and assessment['policy'] == policy
           and assessment['native_clock_khz'] == frequency
           and assessment['graph_elapsed_us'] == graph_us and assessment['chain_elapsed_us'] == chain
           and assessment['chain_to_graph_ratio'] == ratio
           and assessment['containment_allowance_us'] == allowance
           and assessment['contained'] is True and chain <= graph_us + allowance
           and assessment['two_sided_ratio_required'] is required
           and assessment['two_sided_ratio_accepted'] is ratio_pass
           and (not required or ratio_pass), 'RAW_CLOCK_EVENT_AGREEMENT_RECOMPUTED')


def validate_report(h, report):
    plan = h.read(FIXTURE / 'plan.json')
    h.need(report['status'] == 'PHASE_CLOCK_STANDALONE_CALIBRATION_COMPLETE'
           and report['scope'] == plan['scope']
           and report['timing_scope'] == 'RAW_CAPTURED_AND_COMPLETE_CALL'
           and report['native_clock_slots_canaries'] == 'PASS'
           and report['model_quality'] == report['PM4_retention'] == 'UNASSESSED'
           and report['model_requests'] is False and report['hardware_counters'] is False
           and report['gpu_arch'].split(':')[0] == 'gfx1151', 'CALIBRATION_COMPLETION_SCOPE')
    frequency = report['native_clock_khz']
    h.need(type(frequency) is int and frequency > 0, 'NATIVE_WALL_CLOCK_RATE')
    agreement = report['empirical_clock_agreement']
    h.need(agreement['status'] == 'PASS_EMPIRICAL_PREDECLARED_GUARDS'
           and agreement['timed_enabled_chains'] == 80
           and agreement['timed_two_sided_ratio_chains'] == 48
           and agreement['backpressure_two_sided_ratio_chains'] == 4
           and agreement['physical_clock_precision'] == 'UNASSESSED'
           and agreement['policy'] == plan['clock_policy'], 'EMPIRICAL_CLOCK_EVENT_AGREEMENT_COVERAGE')
    identity = report['HIP_API_identity']
    h.need(identity['status'] == 'ONE_RESOLVED_HIP_ELF'
           and identity['sha256'] == HIP_SHA
           and report['loaded_HIP_runtime'] == {identity['path']: HIP_SHA}
           and identity['retained_PM4_backend'] == 'UNASSESSED', 'ACTUAL_SINGLE_HIP_ELF')
    symbols = identity['symbols']
    h.need(len(symbols) == 29 and len({(r['scope'], r['symbol']) for r in symbols}) == 29
           and {r['resolved_path'] for r in symbols} == {identity['path']}
           and {r['sha256'] for r in symbols} == {HIP_SHA}
           and len({r['ELF_base'] for r in symbols}) == 1
           and all(type(r['address']) is int and r['address'] > 0 for r in symbols), 'ACTUAL_HIP_API_RESOLUTION')
    expected = {(payload, count) for payload in (False, True) for count in COUNTS}
    topologies, timings = report['topologies'], report['timings']
    h.need(len(topologies) == len(timings) == 12
           and {(r['payload_kernel'], r['marker_nodes']) for r in topologies} == expected
           and {(r['payload_kernel'], r['marker_nodes']) for r in timings} == expected,
           'TWELVE_EXACT_CAPTURE_AND_TIMING_GROUPS')
    for row in topologies:
        topology = row['topology']
        kernels = row['marker_nodes'] + int(row['payload_kernel'])
        h.need(row['instantiated'] is True
               and row['payload_pair_ordinal'] == (((row['marker_nodes'] // 2) & ~1) // 2
                     if row['payload_kernel'] and row['marker_nodes'] else None)
               and topology['kernel_nodes'] == kernels and topology['node_count'] == kernels + 2
               and topology['event_record_nodes'] == 2 and topology['edges'] == kernels + 1
               and topology['retained_event_handles_match'] is True
               and topology['linear_event_kernel_event_chain'] is True
               and all(type(row[k]) is int and row[k] > 0 for k in
                       ('capture_stream_handle', 'replay_stream_handle')),
               'ACTUAL_EXTERNAL_EVENT_KERNEL_TOPOLOGY')
    for group in timings:
        raw = group['raw']; count = group['marker_nodes']
        h.need(len(raw) == 24 and group['numerical_freshness_canaries_input_bits_exact'] is True,
               'BALANCED_RAW_REPLAYS_AND_FRESHNESS')
        for rep in range(8):
            rows = raw[3 * rep:3 * rep + 3]
            modes = MODES if rep % 2 == 0 else tuple(reversed(MODES))
            actual = [r.get('requested_mode', r['mode']) for r in rows]
            h.need(actual == list(modes) and all(r['rep'] == rep for r in rows), 'BALANCED_MODE_ORDER')
        for row in raw:
            mode = row['mode']
            h.need(row['event_completed_before_read'] is True and row['empty_control_subtracted'] is False
                   and type(row['host_enqueue_ns']) is int and row['host_enqueue_ns'] >= 0
                   and all(type(row[k]) in (int, float) and math.isfinite(row[k]) and row[k] >= 0
                           for k in ('graph_elapsed_us', 'complete_stream_operation_us')),
                   'RAW_COMPLETED_EVENT_AND_HOST_SPANS')
            h.need(row['payload_kernel'] is group['payload_kernel']
                   and row['marker_nodes'] == (0 if mode == 'trace_disabled' else count), 'EXACT_REPLAY_GRAPH_INVENTORY')
            h.need(row['transport_enabled'] is (mode == 'flag_enabled'), 'TRANSPORT_MODE')
            if mode == 'flag_enabled':
                tick = row['ticks']
                h.need(tick['count'] == count and tick['strictly_increasing'] is True
                       and tick['unused_endpoints_zero'] is True
                       and type(tick['first']) is int and 0 < tick['first'] < tick['last']
                       and re.fullmatch('[0-9a-f]{64}', tick['ticks_sha256'])
                       and row['chain_elapsed_us'] == (tick['last'] - tick['first']) * 1000 / frequency,
                       'COMPLETED_NATIVE_CHAIN_ENDPOINTS')
                check_clock_agreement(h, row['clock_agreement'], tick, frequency,
                                      row['graph_elapsed_us'], count, plan['clock_policy'])
    controls = report['controls']; backpressure = controls['backpressure']
    h.need(controls['flag_disabled_zero_writes'] is True
           and sorted(backpressure['selected_slots']) == [0, 1, 2, 3]
           and backpressure['fifth_refused'] is True and backpressure['dropped'] == 1
           and backpressure['drained_slots'] == 4
           and backpressure['query_visibility'] == 'HOST_WITHHELD_UNTIL_REAL_EVENTS_COMPLETE'
           and backpressure['natural_GPU_backpressure'] == 'UNASSESSED'
           and len(backpressure['snapshots']) == 4
           and len(backpressure['clock_agreements']) == 4
           and all(r['clock_agreement']['accepted'] is True
                   and r['clock_agreement']['two_sided_ratio_required'] is True
                   and r['clock_agreement']['policy'] == plan['clock_policy']
                   for r in backpressure['clock_agreements'])
           and len({r['first'] for r in backpressure['snapshots']}) == 4,
           'NATIVE_CONTROL_ZERO_AND_COMPLETED_FOUR_SLOT_DRAIN')
    for index, row in enumerate(backpressure['clock_agreements']):
        ticks = row['ticks']; assessment = row['clock_agreement']
        h.need(row['sequence'] == index and row['control'] == 'withheld_host_completion'
               and row['interval_scope'] == 'REPLAY_ONLY_EXTERNAL_EVENT_PAIR'
               and ticks == backpressure['snapshots'][index]
               and ticks['count'] == 4096 and ticks['strictly_increasing'] is True
               and ticks['unused_endpoints_zero'] is True
               and re.fullmatch('[0-9a-f]{64}', ticks['ticks_sha256']), 'RAW_BACKPRESSURE_SNAPSHOT_CORRESPONDENCE')
        check_clock_agreement(h, assessment, ticks, frequency,
                              assessment['graph_elapsed_us'], 4096, plan['clock_policy'])
    armed, parts, dropped = {}, {}, []
    for row in report['clock_records']:
        step = row['sampled_step']
        if row['record'] == 'sample_armed':
            h.need(step not in armed, 'DUPLICATE_ARMED_SAMPLE')
            armed[step] = row
        elif row['record'] == 'sample_part':
            h.need(row['status'] == 'COMPLETE' and row['invalid_count'] == 0 and row['invalid'] == []
                   and row['clock_khz'] == frequency, 'COMPLETE_NATIVE_SAMPLE_PART')
            parts.setdefault(step, []).append(row)
            for interval in row['intervals']:
                h.need(interval['phase'] == 'calibration' and interval['start_tick'] > 0
                       and interval['end_tick'] > interval['start_tick']
                       and math.isfinite(interval['elapsed_us']) and interval['elapsed_us'] >= 0,
                       'FINITE_ORDERED_NATIVE_PAIR_ENDPOINTS')
        else:
            h.need(row['record'] == 'sample_dropped' and row['status'] == 'INVALID_BUSY_SLOTS', 'EXPLICIT_BUSY_DROP_ONLY')
            dropped.append(row)
    h.need(len(armed) == len(parts) == 84 and set(armed) == set(parts) and len(dropped) == 1,
           'EIGHTY_FOUR_COMPLETE_SAMPLES_AND_ONE_DELAYED_POLL_DROP')
    for step, rows in parts.items():
        first = rows[0]; total = sum(len(r['intervals']) for r in rows)
        h.need(len(rows) == first['parts'] and sorted(r['part'] for r in rows) == list(range(first['parts']))
               and all(r['parts'] == first['parts'] and r['interval_count'] == total
                       and r['sample_slot'] == armed[step]['sample_slot'] for r in rows)
               and total == armed[step]['expected_intervals'], 'COMPLETE_MULTIPART_PUBLICATION_BEFORE_REUSE')
    h.need(set(report['memory']) == {'torch', 'torch_final'}, 'ACTUAL_MEMORY_RECEIPTS')
    for memory in report['memory'].values():
        h.need(all(type(memory[k]) is int and 0 <= memory[k] < 1 << 30 for k in
                   ('allocated_bytes', 'reserved_bytes', 'max_allocated_bytes', 'max_reserved_bytes')),
               'TORCH_ALLOCATION_AND_RESERVATION_BOUND')


def supervisor():
    assert sha(BASE) == BASE_SHA
    outer = load(BASE, 'phase_clock_reused_component_outer')
    outer.OUT = G / 'runs' / (LABEL + '-supervisor')
    outer.LANES = (('clock', FIXTURE, MANIFEST_SHA, PARENT_SHA, LABEL),)
    outer.validate_report = validate_report
    old_plan = outer.plan
    def plan(h):
        result = old_plan(h)
        parent = load(FIXTURE / 'parent-arm.py', 'phase_clock_frozen_parent')
        parent.verify_manifest(FIXTURE)
        manifest = h.read(FIXTURE / 'manifest.json')
        h.need({p.name for p in FIXTURE.iterdir()} == set(manifest['files']) | {'manifest.json'}
               and not any(p.is_symlink() for p in (FIXTURE, *FIXTURE.parents, *FIXTURE.iterdir())),
               'EXACT_FROZEN_NONSYMLINK_INVENTORY')
        return dict(result, reused_outer_sha256=BASE_SHA, fixture_manifest_sha256=MANIFEST_SHA,
                    retained_PM4='UNASSESSED', model_timing='UNASSESSED')
    outer.plan = plan
    outer.__file__ = __file__
    return outer


if __name__ == '__main__':
    import argparse
    import json
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', action='store_true')
    args = parser.parse_args(); outer = supervisor(); helper = outer.helper()
    if args.run:
        raise SystemExit(outer.run(helper))
    print(json.dumps(outer.plan(helper), sort_keys=True, indent=2))
