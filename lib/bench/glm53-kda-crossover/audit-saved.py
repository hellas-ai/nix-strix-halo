#!/usr/bin/env python3
"""Audit only the sealed, completed target72 run; no runtime imports or calls."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import re

G = Path('/mnt/Home/src/nixos-config/artifacts/glm53-campaign')
RUN = G / 'runs/codex-kda-crossover-v3'
FROZEN = G / 'codex/kda-crossover-fixture-v3'
ROOT_RECEIPT = G / 'codex/kda-crossover-root-final-v3.json'
ROOT_SHA = '7c56effc9b68f0bbb3347e98b1a2192719331d166ca562e48bf4a341b440cde9'
GPU_SHA = '8f70954875019936e3c3cdfc53d614e13417cfdee740c1cd45e7eb36213bb03a'
PARENT_SHA = '48ab498f57311075a25b0947f4f41db8b28dbfefb48d68dbace880eac7326fb1'
MANIFEST_SHA = '8d2ec7bb60f19947bfc637cf378ff8a3ed4e14592521f2c575fb7d3292adb44e'
PLAN_SHA = '0add516b90e2289c55efa46fb477dec25ba6722f54dd483ddf81c62b20223ba7'
RUNTIME = '/nix/store/zm7d3v2fi4wn4xswc0b5pxsj8wy896gx-sglang-rocm-gfx1151-0.5.20'
HOSTS = {'strix-1', 'strix-2', 'strix-3', 'strix-4'}
IDLE = ('num_running_reqs', 'num_waiting_reqs', 'num_waiting_uncached_tokens',
        'num_used_tokens', 'num_total_tokens', 'num_active_tokens', 'num_prealloc_ready_tokens')
ASSESSMENT = 'REPORTED_DIFFERENT_ARITHMETIC_PATH_NO_TOLERANCE_PASS'


def check(value, code):
    if not value:
        raise ValueError(code)  # Controlled codes; never echo saved content.


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_bytes(), parse_constant=lambda _: (_ for _ in ()).throw(ValueError('NONFINITE_JSON')))


def inventory(root, exclude=()):
    check(not root.is_symlink(), 'INVENTORY_LINK')
    result = {}
    for p in sorted(root.rglob('*')):
        check(not p.is_symlink(), 'INVENTORY_LINK')
        if p.is_file() and str(p.relative_to(root)) not in exclude:
            result[str(p.relative_to(root))] = sha(p)
    return result


def verify_inventory(root, pins, exclude=()):
    check(type(pins) is dict and bool(pins), 'INVENTORY_SCHEMA')
    for name, digest in pins.items():
        check(type(name) is str, 'INVENTORY_PATH')
        p = Path(name)
        check(not p.is_absolute() and '..' not in p.parts, 'INVENTORY_PATH')
        check(type(digest) is str and re.fullmatch('[a-f0-9]{64}', digest), 'INVENTORY_DIGEST')
    check(inventory(root, exclude) == pins, 'INVENTORY_CHANGED')


def metric(row, elements, bits=False):
    check(type(row) is dict and row['assessment'] == ASSESSMENT and row['finite'] is True,
          'METRIC_ASSESSMENT')
    check(type(row['elements']) is int and row['elements'] == elements, 'METRIC_ELEMENTS')
    for k in ('max_abs', 'reference_max_abs', 'relative_l2', 'rms'):
        check(type(row[k]) in (float, int) and math.isfinite(row[k]) and row[k] >= 0, 'METRIC_NUMBER')
    check(row['rms'] <= row['max_abs'], 'METRIC_ORDER')
    for key in ('bit_comparison', 'FP64_rounded_BF16_bit_comparison'):
        if key in row:
            b = row[key]
            check(type(b['elements']) is int and b['elements'] == elements, 'BIT_ELEMENTS')
            check(type(b['different_bits']) is int and 0 <= b['different_bits'] <= elements, 'BIT_COUNT')
            if 'max_bfloat16_ULP' in b:
                check(type(b['max_bfloat16_ULP']) is int and b['max_bfloat16_ULP'] >= 0, 'BIT_ULP')
    if bits:
        check('bit_comparison' in row, 'BITS_MISSING')


def bit_equal(row):
    return row['bit_comparison']['different_bits'] == 0 and all(row[k] == 0 for k in ('max_abs', 'rms', 'relative_l2'))


def tensor_hash(row, dtype, shape):
    check(set(row) == {'dtype', 'shape', 'sha256'} and row['dtype'] == dtype and row['shape'] == shape,
          'TENSOR_METADATA')
    check(type(row['sha256']) is str and re.fullmatch('[a-f0-9]{64}', row['sha256']), 'TENSOR_HASH')


def saved_numerics(gpu, plan):
    check(gpu['GPU_run'] is True and gpu['structural_status'] == 'COMPLETE'
          and gpu['status'] == 'SYNTHETIC_SELECTOR_DIAGNOSTIC_COMPLETE', 'GPU_COMPLETION')
    check(gpu['runtime'] == RUNTIME and gpu['gpu_arch'] == 'gfx1151', 'GPU_RUNTIME')
    check(gpu['model_cause'] == 'UNASSESSED' and gpu['numerical_assessment'] == 'REPORTED_NO_TOLERANCE_PASS',
          'GPU_SCOPE')
    check(gpu['hardware_counters'] is False and gpu['model_requests'] is False
          and gpu['installed_kernel_bodies_changed'] is False and gpu['input_bytes_immutable'] is True,
          'GPU_POLICY')
    check(len(gpu['cases']) == len(plan['matrix']) == 6, 'CASE_COUNT')
    cases = {}
    for case, spec in zip(gpu['cases'], plan['matrix']):
        check(all(case[k] == spec[k] and type(case[k]) is type(spec[k])
                  for k in ('label', 'lengths', 'negative', 'order', 'slots')), 'CASE_GEOMETRY')
        label = case['label']
        check(label not in cases, 'DUPLICATE_CASE')
        cases[label] = case
        counts = [0]
        for length in case['lengths']:
            counts.append(counts[-1] + length)
        chunks = sum((length + 63) // 64 for length in case['lengths'])
        check(case['cu_seqlens'] == counts and counts[-1] <= 1024, 'CU_SEQLENS')
        observer = {'actual_chunk_index_rows': chunks, 'observed_fuse_diagonal': chunks * 16 <= 256,
            'observed_fuse_recompute': chunks * 16 <= 256, 'physical_B': 1,
            'q_shape': [1, counts[-1], 16, 128], 'rank_H': 16, 'selector_CTAs': chunks * 16}
        check(case['observer'] == observer and all(type(case['observer'][k]) is type(v)
              for k, v in observer.items()), 'SELECTOR_OBSERVATION')
        check(case['observer_restored'] is True and case['unaddressed_slot_and_layer_canaries_exact'] is True,
              'CASE_GUARDS')
        check(case['state_stride'] == [786432, 16384, 128, 1], 'POOL_STRIDE')
        check(case['unaddressed_slots'] == [s for s in range(6) if s not in case['slots']], 'POOL_SLOTS')
        tensor_hash(case['target_output_hash'], 'torch.bfloat16', [72, 16, 128])
        tensor_hash(case['target_state_hash'], 'torch.float32', [16, 128, 128])
        check(case['target_input_hashes'] == gpu['cases'][0]['target_input_hashes'], 'INPUT_HASHES')
        metric(case['target_vs_FP64']['output'], 147456)
        metric(case['target_vs_FP64']['state'], 262144)
        for value in case['memory'].values():
            check(type(value) is int and 0 <= value < 2 ** 30, 'MEMORY_BOUND')
    valid = [c for c in gpu['cases'] if not c['negative']]
    check(len(valid) == 5 and all(c['target_output_hash'] == valid[0]['target_output_hash']
          and c['target_state_hash'] == valid[0]['target_state_hash'] for c in valid), 'VALID_HASHES_DIFFER')
    same = ('packed895_vs_alone', 'same_selector_peer896_vs895', 'crossover_peer897_vs896',
            'same_selector_permuted896_vs_original896')
    check(set(gpu['comparisons']) == set(same) | {'Extend72_vs_Generic72',
          'deliberate_wrong_slot896_vs_correct896'}, 'COMPARISON_COVERAGE')
    for name, row in gpu['comparisons'].items():
        for k, elements in (('output', 147456), ('output_prefix1', 2048), ('state', 262144)):
            metric(row[k], elements, bits=True)
        if name in same:
            check(row['first_different_output_token_1_based'] is None
                  and all(bit_equal(row[k]) for k in ('output', 'output_prefix1', 'state')), 'VALID_COMPARISON_DIFFERS')
        else:
            check(type(row['first_different_output_token_1_based']) is int
                  and row['first_different_output_token_1_based'] == 1
                  and row['output']['bit_comparison']['different_bits'] > 0, 'DIFFERENCE_CONTROL')
    wrong = cases['wrong_slot896']
    wrong_comparison = gpu['comparisons']['deliberate_wrong_slot896_vs_correct896']
    check(gpu['wrong_slot_detected'] is True and wrong['intended_target_slot_unchanged'] is True
          and wrong['wrong_addressed_slot_changed'] is True, 'WRONG_SLOT_GUARD')
    check(wrong['target_output_hash'] != cases['peer896']['target_output_hash']
          and wrong['target_state_hash'] == cases['peer896']['target_state_hash']
          and bit_equal(wrong_comparison['state']), 'WRONG_SLOT_CONVERGENCE')
    intended = gpu['deliberate_wrong_slot_intended_destination_vs_correct']
    metric(intended, 262144, bits=True)
    check(intended['bit_comparison']['different_bits'] > 0, 'INTENDED_DESTINATION_CONTROL')
    metric(gpu['generic_vs_FP64']['output'], 147456)
    metric(gpu['generic_vs_FP64']['state'], 262144)
    check(set(gpu['generic_vs_FP64']['prefix_states']) == {'1', '64', '72'}, 'REFERENCE_PREFIXES')
    for row in gpu['generic_vs_FP64']['prefix_states'].values():
        metric(row, 262144)
    return {'valid_Extend_layouts': 5, 'valid_Extend_saved_target_hashes_identical': True,
        'actual_selector_crossed_16_to_17_chunks': True,
        'Extend_vs_Generic_first_different_output_token': 1,
        'Extend_vs_Generic_max_output_abs': gpu['comparisons']['Extend72_vs_Generic72']['output']['max_abs'],
        'wrong_slot_early_output_detected': True, 'wrong_slot_addressed_final_state_matches_after72': True,
        'wrong_slot_intended_slot_unchanged': True}


def health(run, parent, remote, root):
    check(parent['exit'] == 0 and type(parent['exit']) is int and parent['failures'] == [], 'PARENT_FAILURE')
    check(parent['service_changed'] is False and parent['caller_lock_required_until_return'] is True
          and all(parent['checks'][k] is True for k in ('unchanged_four_pid_birth_boots', 'exact_chat42',
                                                       'owned_cleanup_zero')), 'PARENT_CHECKS')
    check(remote['fixture_exit'] == 0 and remote['execution_status'] == 'COMPLETED'
          and remote['cleanup']['status'] == 'PASS' and remote['cleanup']['remaining_owned_descendants'] == [],
          'REMOTE_CLEANUP')
    identities = read(run / 'before.json')
    check(set(identities) == HOSTS and identities == read(run / 'after.json') == read(run / 'after-chat.json')
          == root['four_identity_maps'], 'IDENTITIES_CHANGED')
    for row in identities.values():
        check(type(row['pid']) is int and row['pid'] > 1 and type(row['birth']) is int and row['birth'] > 0,
              'IDENTITY_NUMBER')
        check(row['dropins'] == [{'path': '/run/systemd/system/glm53-serve.service.d/50-path.conf',
            'sha256': '004b712a80eaee4b45ea92e07ad6a7e441444599faaf87c11ffd02db99ae009a'}], 'DROPINS')
    for filename in ('idle-before.json', 'idle-immediately-before.json', 'idle-after.json', 'idle-after-chat.json'):
        loads = read(run / filename)['loads']
        check(type(loads) is list and bool(loads), 'IDLE_SCHEMA')
        check(all(type(row[k]) is int and row[k] == 0 for row in loads for k in IDLE), 'STRICT_IDLE')
    chat = read(run / 'production-chat.json')
    check(chat['choices'][0]['message']['content'] == '42', 'EXACT_CHAT')
    owners = {p.name.removesuffix('.owner.json'): p for p in run.glob('*.log.owner.json')}
    cleanups = {p.name.removesuffix('.cleanup.json'): p for p in run.glob('*.log.cleanup.json')}
    check(len(owners) == 19 and owners.keys() == cleanups.keys(), 'CLEANUP_BIJECTION')
    for p in cleanups.values():
        row = read(p)
        check(row['status'] == 'PASS' and row['remaining_owned_descendants'] == [], 'LOCAL_CLEANUP')
    lock = read(run / 'lock-attestation.json')
    check(all(lock[k] is True for k in ('separate_open_blocked', 'separate_shared_open_blocked',
                                       'same_open_description_exclusive')), 'LEASE_ATTESTATION')
    progress = [json.loads(line) for line in (run / 'progress.jsonl').read_text().splitlines()]
    check(len(progress) == 28 and [r['sequence'] for r in progress] == list(range(1, 29))
          and progress[-1]['event'] == 'COMPLETE', 'PROGRESS_COMPLETION')
    return {'four_unchanged_identities_and_benign_dropins': identities, 'strict_seven_key_idle': True,
        'untrimmed_production_chat42': True, 'local_owner_cleanup_pairs': len(owners),
        'remote_cleanup_zero': True, 'progress_events': len(progress), 'campaign_EX_lease_attested': True,
        'fleet_hardware_exclusive': False, 'service_changed': False}


def audit(run=RUN, root_receipt=ROOT_RECEIPT, frozen=FROZEN):
    # Read the pinned completed root receipt before any run content. Reject
    # active, partial, changed or superseded runs; no side effects on failure.
    check(sha(root_receipt) == ROOT_SHA, 'ROOT_RECEIPT_PIN')
    root = read(root_receipt)
    check(root['status'] == 'COMPLETE_SAVED_STRUCTURE_AND_HEALTH_VERIFIED', 'ROOT_COMPLETION')
    verify_inventory(run, root['files'])
    check(len(root['files']) == 125 and root['gpu_sha256'] == GPU_SHA and root['parent_sha256'] == PARENT_SHA,
          'RUN_PINS')
    check(sha(run / 'gpu.json') == GPU_SHA and sha(run / 'parent-result.json') == PARENT_SHA, 'RESULT_PINS')
    check(sha(frozen / 'manifest.json') == MANIFEST_SHA, 'FROZEN_MANIFEST')
    manifest = read(frozen / 'manifest.json')['files']
    check(len(manifest) == 14, 'FROZEN_FILE_COUNT')
    copies = (frozen, run / 'fixture', run / 'remote-evidence/fixture')
    for copy in copies:
        check(sha(copy / 'manifest.json') == MANIFEST_SHA, 'SOURCE_MANIFEST')
        verify_inventory(copy, manifest, ('manifest.json',))
    launch = read(run / 'frozen-sha256.json')
    check(len(launch) == 18 and all(root['files'][k] == v for k, v in launch.items()), 'LAUNCH_PINS')
    check(sha(frozen / 'plan.json') == PLAN_SHA, 'PLAN_PIN')
    plan = read(frozen / 'plan.json')
    check(plan['runtime'] == RUNTIME and len(plan['source_inventory']) == 20, 'SOURCE_PLAN')
    source_root = Path(RUNTIME) / 'lib/python3.13/site-packages/sglang'
    for name, pin in plan['source_inventory'].items():
        check(sha(source_root / name) == pin['sha256'], 'RUNTIME_SOURCE_CHANGED')
    gpu = read(run / 'gpu.json')
    numeric = saved_numerics(gpu, plan)
    guarded = health(run, read(run / 'parent-result.json'), read(run / 'remote-result.json'), root)
    return {'schema': 'GLM53_KDA_CROSSOVER_SAVED_AUDIT_V3', 'status': 'SEALED_SAVED_CONSISTENCY_COMPLETE',
        'run': str(run), 'root_receipt': {'path': str(root_receipt), 'sha256': ROOT_SHA},
        'saved_file_inventory': root['files'], 'launch_pins': launch,
        'frozen_bundle': {'path': str(frozen), 'manifest_sha256': MANIFEST_SHA, 'files': manifest,
                          'three_source_copies_verified': True},
        'runtime': RUNTIME, 'runtime_source_pins': plan['source_inventory'],
        'trained_parameter_provenance': plan['parameters'], 'health_and_cleanup': guarded,
        'saved_numerical_findings': numeric, 'unaltered_saved_GPU_metrics': gpu,
        'limits': {'full_GPU_arrays_archived': False, 'independent_GPU_numerical_rerun': False,
            'saved_check_scope': 'File/source pins, reported hash/metric/selector/control consistency and health',
            'model_cause': 'UNASSESSED', 'global_numerical_equivalence': 'UNASSESSED',
            'model_quality': 'UNASSESSED', 'physical_roofline': 'UNASSESSED',
            'timing_or_counter_qualification': False,
            'deployed_page_or_track_interval_attested': False}}


def write_fresh(path, value, protected):
    path = Path(path).absolute()
    check(not any(p.is_symlink() for p in (path, *path.parents)), 'OUTPUT_LINK')
    check(not any(path.resolve().is_relative_to(Path(p).resolve()) for p in protected), 'OUTPUT_PROTECTED')
    check(not path.exists(), 'OUTPUT_EXISTS')
    path.parent.mkdir(parents=True, exist_ok=True)
    check(not any(p.is_symlink() for p in (path, *path.parents)), 'OUTPUT_LINK')
    with path.open('x') as f:
        json.dump(value, f, sort_keys=True, indent=2, allow_nan=False)
        f.write('\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    report = audit()
    write_fresh(args.out, report, (RUN, FROZEN, Path(RUNTIME)))
    print(json.dumps({'status': report['status'], 'report_sha256': sha(args.out)}, sort_keys=True))


if __name__ == '__main__':
    main()
