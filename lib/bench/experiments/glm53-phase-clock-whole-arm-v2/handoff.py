"""Concrete CPU handoff; no executable fleet parent, transport or lease opener.

Default prints a local source plan. --execute refuses before any live operation;
the root-owned lifecycle adapter, provider and quality policy are still unbound.
"""
import argparse
import copy
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import re
import stat as stat_module

HERE = Path(__file__).resolve().parent
OBSERVER = HERE.parent / 'glm53-phase-clock-cohorts-v3'
OBSERVER_PINS = {
    'glm53_phase_clock.py': '14ce1a917cf5095df2086cc37410b94c457b6d48cb2fd4e19d02fe5d669ba759',
    'support/phase-v1/glm53_phase_clock.hip.cpp': '62a79d6c8ab3197fe6dcb60bf705c6d703a0250d595dbf4dd3504f326c5716ab',
    'phase_journal.py': '6eac5c46abed33ac338d857dbc4ae461f86623cc6035808c1308fe43b94f528d',
    'whole-arm-handoff.json': '91dec29a9557e10612f64497392e66075637d73c7c37da178e030bd6c6243d01',
}
ORDER = ('OFF', 'ON', 'ON', 'OFF')
LABELS = ('14k-c1', '14k-c4', 'long-c1', 'long-c4')
MAX_NEW = 256
MIN_COMPLETE_SAMPLES_PER_COHORT_RANK = 2
RANKS = {'strix-3': 0, 'strix-4': 1, 'strix-2': 2, 'strix-1': 3}
# Neither the actual new Nix output nor a prior standalone HIP ELF is a binding.
BINDINGS = dict.fromkeys((
    'runtime', 'launcher', 'build_and_installed_CPU_receipt', 'source_correspondence_receipt',
    'staging_receipt', 'HIP_ELF', 'HIP_ELF_SHA256', 'native_helper_deployed_path',
    'private_identity_namespace_and_target_UID_GID', 'namespace', 'effective_configuration',
    'expected_capture_keys_per_rank', 'timing_driver_and_manifest', 'quality_policy_manifest',
    'quality_dataset_and_ordinary_output_seal', 'quality_RID_salt_adapter',
    'owned_parent_and_outer_manifest', 'root_reviewed_execution_adapter',
))
# Four independently restoring lanes share one retained outer lease.
# Global collection budgets include resets/warms/requests; no result extensions.
DEADLINE = {
    'stage_and_preflight': 720,
    'four_private_namespace_and_launch_preparations': 4 * 180,
    'four_startups': 4 * 720,
    'all_timing_resets_warms_and_requests': 2400,
    'all_static_quality_requests': 1200,
    'two_fixed_sampled_law_arms': 2 * (180 + 270),
    'all_node_clock_brackets': 4 * 40,
    'four_all_rank_graph_phase_harvests_and_transport': 4 * 400,
    'four_fixed_publication_graces': 4 * 30,
    'four_independent_removals': 4 * 360,
    'four_independent_readiness_attempts': 4 * 600,
    'four_independent_chat_checks': 4 * 60,
    'four_strict_idle_checks': 4 * 30,
    'four_all_node_identity_dropin_snapshots': 4 * 120,
    'four_independent_remote_owned_cleanups': 4 * 90,
    'four_lane_owned_aggregates': 4 * 120,
    'outer_owned_aggregate_and_lease_close': 120,
}
OUTER_SECONDS = sum(DEADLINE.values()) + 120  # bounded local bookkeeping


def need(value, code):
    if not value:
        raise ValueError(code)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    obj = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(obj)
    return obj


def source_contract():
    refs = json.loads((HERE / 'reference-pins.json').read_bytes())
    for row in refs.values():
        need(sha(row['path']) == row['sha256'], 'SOURCE_REFERENCE_PIN')
    for name, pin in OBSERVER_PINS.items():
        need(sha(OBSERVER / name) == pin, 'OBSERVER_SOURCE_PIN')
    return refs


def original_requests():
    refs = source_contract()
    validator = load('original_request_validator_CPU', refs['OMP_request_validator']['path'])
    return validator.validate_fixture(json.loads(Path(refs['OMP_request_ID_fixture']['path']).read_bytes()))


def derive_requests(namespace, phase):
    """Preserve every original input ID; change only fresh identities/output cap.

    Returning payloads is local preparation, never submission. The original
    fixture remains unchanged; there is no tokenizer/model import or retokenize.
    """
    need(type(namespace) is str and re.fullmatch('[0-9a-f]{32}', namespace), 'FRESH_NAMESPACE_REQUIRED')
    need(type(phase) is int and 0 <= phase < 4, 'PHASE_INDEX')
    original = original_requests()
    cohorts = []
    for case in original['cohorts']:
        warm, rids, salts, peers = [], [], [], []
        arrays = copy.deepcopy(case['native_batch']['input_ids'])
        for row, ids in enumerate(arrays):
            prefix = f'glm53-phase-whole-v2-{namespace}-p{phase}-{case["label"]}-r{row}'
            rid, warm_rid, salt = prefix + '-measure', prefix + '-warm', prefix + '-cache'
            rids.append(rid); salts.append(salt)
            warm.append(dict(input_ids=copy.deepcopy(ids), rid=warm_rid, cache_salt=salt, stream=False,
                             sampling_params=dict(temperature=1.0, top_p=.95, max_new_tokens=1)))
            peers.append(dict(rid_sha256=hashlib.sha256(rid.encode()).hexdigest(),
                warm_rid_sha256=hashlib.sha256(warm_rid.encode()).hexdigest(),
                cache_salt_sha256=hashlib.sha256(salt.encode()).hexdigest(),
                input_ids_sha256=digest(ids), prompt_tokens=len(ids)))
        bound = sum((len(ids) + MAX_NEW + 63) // 64 * 64 for ids in arrays)
        need(bound <= 196608 and all(len(ids) + MAX_NEW <= 131072 for ids in arrays), 'TOKEN_POOL_WINDOW')
        cohorts.append(dict(label=case['label'], actual_M=case['actual_M'], peers=peers, warmups=warm,
            active_tokens_64_page_bound=bound, measured_batch=dict(input_ids=arrays, rid=rids, cache_salt=salts,
                stream=True, sampling_params=dict(temperature=1.0, top_p=.95, max_new_tokens=MAX_NEW))))
    return dict(schema='GLM53_WHOLE_PHASE_REQUEST_DERIVATIVE_V2', phase=phase, mode=ORDER[phase],
                namespace=namespace, cohorts=cohorts, ordinary_EOS=True, retry=False)


def pending_bindings(binding=BINDINGS):
    need(type(binding) is dict and set(binding) == set(BINDINGS), 'BINDING_SCHEMA')
    return [key for key, value in binding.items() if value is None]


def refuse_unbound(binding=BINDINGS):
    # This guard does no source/file query, mkdir, lease, child or network work.
    pending = pending_bindings(binding)
    need(not pending, 'UNBOUND:' + ','.join(pending))


def environment_proposal(mode):
    need(mode in ('OFF', 'ON'), 'MODE')
    source_contract()
    env = json.loads((OBSERVER / 'whole-arm-handoff.json').read_bytes())['fixed_common_environment_proposal']
    env.update(SGLANG_GLM53_PHASE_CLOCK='1' if mode == 'ON' else '0',
        SGLANG_GLM53_PHASE_CLOCK_COHORT='whole', SGLANG_GLM53_PHASE_CLOCK_EVERY='4')
    return env


def launch_argv(binding, frozen_src, identity_template, mode):
    """A concrete argv recipe, only usable after root binds/reviews all inputs."""
    refuse_unbound(binding)
    env = environment_proposal(mode)
    env.update(GLM_RUNTIME=binding['runtime'], GLM_SERVE_BIN=binding['launcher'] + '/bin/glm53-serve',
        GLM_PM4_BOOTSTRAP=str(frozen_src / 'pm4-bootstrap'),
        SGLANG_GLM53_PHASE_CLOCK_LIBRARY=binding['native_helper_deployed_path'],
        SGLANG_GLM53_PHASE_CLOCK_HIP_ELF=binding['HIP_ELF'],
        SGLANG_GLM53_PHASE_CLOCK_HIP_ELF_SHA256=binding['HIP_ELF_SHA256'],
        SGLANG_GLM53_PHASE_CLOCK_IDENTITY_OUTPUT=identity_template)
    return ['env', 'GLM_COPY_PATHS=' + binding['launcher'], 'GLM_WAIT=600', 'GLM_UNIT=glm53-serve',
        'bash', str(frozen_src / 'glm_arm.sh'), binding['runtime'],
        *(key + '=' + value for key, value in sorted(env.items()) if key != 'GLM_RUNTIME')]


def quality_argv(python, frozen_src, dataset, out, reference):
    """Exact existing CLI spelling; dataset/policy binding remains required."""
    q = [python, '-B', str(frozen_src / 'glm53-generated-prefix-check.py')]
    url = 'http://strix-3:31041'
    commands = dict(
        scores=q + ['collect', '--url', url, '--fixtures', str(dataset / 'score-ids.json'),
                    '--warm-prefixes', '--out', str(out / 'scores.json')],
        full=q + ['collect', '--url', url, '--fixtures', str(dataset / 'full-ids.json'),
                  '--warm-prefixes', '--vocab-size', '154880', '--out', str(out / 'full.json')],
        exact_reference_scores=q + ['replay', '--url', url, '--trace', str(reference / 'scores.json'),
                    '--geometry', 'serial', '--out', str(out / 'reference-scores.json')],
        exact_reference_full=q + ['replay', '--url', url, '--trace', str(reference / 'full.json'),
                    '--geometry', 'serial', '--point-positions', '1,3', '--point-budget', '12',
                    '--out', str(out / 'reference-full.json')],
        c1_draws=q + ['draws', '--url', url, '--fixtures', str(out / 'laws/c1-laws.json'),
                    '--rounds', '1024', '--max-seconds', '180', '--family-alpha', '.0002',
                    '--out', str(out / 'c1-draws.json')],
        c4_draws=q + ['draws', '--url', url, '--fixtures', str(out / 'laws/c4-laws.json'),
                    '--rounds', '1024', '--max-seconds', '270', '--family-alpha', '.0008',
                    '--out', str(out / 'c4-draws.json')])
    f = [python, '-B', str(frozen_src / 'glm53-quality-fixtures.py')]
    commands.update(
        anchor_screen=q + ['collect', '--url', url, '--fixtures', str(dataset / 'anchor-screen-ids.json'),
                    '--warm-prefixes', '--out', str(out / 'anchor-screen.json')],
        select_OFF0_only=f + ['select', '--plan', str(dataset), '--trace', str(reference / 'anchor-screen.json'),
                    '--out', str(reference / 'selection')],
        confirm=q + ['collect', '--url', url, '--fixtures', str(reference / 'selection/confirm-ids.json'),
                    '--warm-prefixes', '--vocab-size', '154880', '--out', str(out / 'anchor-confirm.json')],
        freeze_laws=f + ['laws', '--selection', str(reference / 'selection'),
                    '--trace', str(out / 'anchor-confirm.json'), '--out', str(out / 'laws')])
    for kind, replay in (('scores', 'reference-scores'), ('full', 'reference-full')):
        commands['compare_' + kind] = q + ['compare', '--trace', str(reference / (kind + '.json')),
            '--replay', str(out / (replay + '.json')), '--control-trace', str(reference / (kind + '.json')),
            '--control-replay', str(reference / (replay + '.json')),
            '--absolute-floor', '.002', '--absolute-cap', '.02', '--mean-floor', '.0005', '--mean-cap', '.005',
            '--out', str(out / (kind + '-comparison.json'))]
    return commands


def context_compatible_sample_coverage(envelope, cohorts, cohort_windows):
    """Observed size/context coverage only; does not attest RID or state bytes."""
    report = envelope['filtered_report']
    need(set(cohort_windows) == set(LABELS), 'COHORT_WINDOWS')
    found = {label: [] for label in LABELS}
    ordered = []
    for case in cohorts:
        window = cohort_windows[case['label']]
        need(type(window) is tuple and len(window) == 2 and all(type(n) is int for n in window)
             and 0 < window[0] < window[1], 'COHORT_WINDOW')
        ordered.append(window)
        prompt = sorted(p['prompt_tokens'] for p in case['peers'])
        for item in report.get('sanitized_records', []):
            row = item['record']
            if row['record'] != 'sample_part' or row['status'] != 'COMPLETE':
                continue
            contexts = row['live_context_lengths']
            if (window[0] <= row['host_select_monotonic_ns'] <= window[1]
                and row['raw_batch_size'] == row['captured_key_size'] == case['actual_M']
                and type(contexts) is list and len(contexts) == len(prompt)
                and all(p <= n <= p + MAX_NEW for p, n in zip(prompt, sorted(contexts), strict=True))):
                found[case['label']].append(row['sampled_step'])
    need(all(a[1] < b[0] for a, b in zip(ordered, ordered[1:])), 'OVERLAPPING_COHORT_WINDOWS')
    complete = (report['status'] == 'PASS_COMPLETE_WHOLE_PHASE_TRACE'
        and envelope['journal_identity_matches_independent_file'] is True
        and all(len(steps) >= MIN_COMPLETE_SAMPLES_PER_COHORT_RANK for steps in found.values()))
    return dict(status='OBSERVED_CONTEXT_COMPATIBLE_COHORT_SAMPLES' if complete else 'INVALID_COHORT_SAMPLE_COVERAGE',
        per_cohort_steps=found, RID_state_physical_mapping_attested=False,
        performance_quality_PM4_clock_accuracy_qualified=False)


def collect_with_identity_file(module, binding, windows, real_start, real_end, identity_file, target_uid):
    """Node-side callable recipe inside an existing root-owned query controller.

    The independent cgroup/title snapshot supplies PID/birth/boot. This never
    derives scheduler identity from an observer record or predicts its PID.
    Native APIs are not used. Tests replace collect_node with a CPU mock.
    """
    module.binding_checked(binding); module.windows_checked(windows)
    path = Path(identity_file)
    need(path.is_absolute() and '..' not in path.parts and
         path.name == 'identity-rank%d-pid%d.json' % (binding['rank'], binding['pid']), 'IDENTITY_PATH')
    directory = os.open('/', os.O_RDONLY | os.O_DIRECTORY)
    try:
        for part in path.parent.parts[1:]:
            next_fd = os.open(part, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=directory)
            os.close(directory); directory = next_fd
        parent = os.fstat(directory)
        need(type(target_uid) is int and target_uid >= 0 and parent.st_uid == target_uid
             and parent.st_mode & 0o077 == 0, 'IDENTITY_PRIVATE_DIRECTORY')
        fd = os.open(path.name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=directory)
        try:
            stat = os.fstat(fd)
            need(stat_module.S_ISREG(stat.st_mode) and stat.st_uid == target_uid and stat.st_mode & 0o777 == 0o600
                 and stat.st_nlink == 1 and stat.st_size <= 65536, 'IDENTITY_PRIVATE_FILE')
            with os.fdopen(fd, 'rb', closefd=False) as stream:
                raw = stream.read(65537)
        finally:
            os.close(fd)
    finally:
        os.close(directory)
    need(len(raw) <= 65536, 'IDENTITY_BYTES_BOUND')
    row = module.loads(raw.decode())
    file_digest = hashlib.sha256(raw).hexdigest()
    need(module.digest(row) == file_digest, 'IDENTITY_CANONICAL_BYTES')
    expected = dict(row, startup_identity_sha256=file_digest)
    module.record_checked(expected, binding)
    report = module.collect_node(binding, windows, real_start, real_end)
    identities = [item['record'] for item in report.get('sanitized_records', [])
                  if item['record']['record'] == 'hip_identity']
    # Retain the actual invalid report; a valid file does not repair its coverage.
    return dict(schema='GLM53_WHOLE_PHASE_INDEPENDENT_IDENTITY_COLLECTION_V1',
        identity_file_sha256=file_digest, journal_identity_matches_independent_file=identities == [expected],
        filtered_report=report, raw_journal_persisted=False, retained_PM4_backend='UNASSESSED')


def local_plan():
    refs = source_contract(); data = original_requests()
    return dict(schema='GLM53_WHOLE_PHASE_ARM_CPU_HANDOFF_V2', status='UNBOUND_SOURCE_HANDOFF_NOT_RUNNABLE',
        bindings=BINDINGS, phase_order=list(ORDER), cohort_order=list(LABELS), phase_cohort='whole',
        common_environment=environment_proposal('OFF'), only_observer_mode_difference='SGLANG_GLM53_PHASE_CLOCK',
        same_request_ID_source=refs['OMP_request_ID_fixture'], max_new_tokens=MAX_NEW,
        cohorts=[dict(label=c['label'], expected_live_bs=c['actual_M'],
                      prompt_tokens=[p['origin_tokens'] for p in c['peers']],
                      active_tokens_64_page_bound=sum((p['origin_tokens']+MAX_NEW+63)//64*64 for p in c['peers']))
                 for c in data['cohorts']],
        samples_required_per_cohort_rank=MIN_COMPLETE_SAMPLES_PER_COHORT_RANK,
        ordinary_EOS_preserved=True, insufficient_observed_sample_coverage_is_invalid=True,
        max_output_cap_does_not_establish_sample_coverage=True, prefill_and_warm_samples_excluded=True,
        phase_sampling_cadence=4, prefill_decode_interval=4,
        captured_marker_count_per_forward=2, cadence_changes_collection_not_captured_launches=True,
        timing_driver_source=dict(path=str(HERE / 'timing_driver.py'), sha256=sha(HERE / 'timing_driver.py'),
            installed_owned_adapter_and_manifest_binding=None),
        timing_requests_per_phase=dict(sequential_warms=10, native_batches=4, measured_peers=10),
        total_unique_request_RIDs=80, no_request_retry=True,
        perturbation=dict(median_graph_event_regression_limit=.05,
            common_committed_token_throughput_regression_limit=.05, same_mode_drift_limit=.05,
            drift_outcome='INCONCLUSIVE', missing_coverage_outcome='INVALID', subtract_clock_fit=False),
        deadline_components_seconds=DEADLINE, outer_seconds=OUTER_SECONDS,
        quality=dict(old_protocol_cadence1_is_current_policy=False, required_new_cadence=4,
            helpers_pinned=True, static_scores=320, static_after_prefill=310, full_raw_rows=24,
            exact_generated_prefix_points=12, sampled_law_arms=[0, 1], rounds_per_prefix=1024,
            prefixes_per_arm=5, incomplete_or_unstable_law_is_failure=True,
            thresholds=dict(absolute_floor=.002, absolute_cap=.02, mean_floor=.0005, mean_cap=.005),
            full_vector_acceptance_policy=None, quality_RID_salt_adapter=None,
            finite_sampled_law_is_global_model_law_proof=False),
        raw_queried_rate_only=True, PMC_profiler_reset=False, actual_PM4_backend='UNASSESSED',
        native_load_GPU_network_fleet_lease_or_child_opened=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--execute', action='store_true')
    args = parser.parse_args()
    if args.execute:
        refuse_unbound()  # deliberately before even source/file reads
        raise ValueError('ROOT_OWNED_EXECUTION_ADAPTER_NOT_IMPLEMENTED_IN_THIS_HANDOFF')
    print(json.dumps(local_plan(), sort_keys=True, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
