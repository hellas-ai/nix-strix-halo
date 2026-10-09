#!/usr/bin/env python3
"""Prospective ordinary plain generation versus two prescribed DECODE replays.

The current runtime is unchanged. This is a numerical bridge on sealed traces,
not a sampled-law, NEXTN, performance or exclusive-fleet qualification.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
import hashlib
import json
import math
import os
from pathlib import Path
import shlex
import shutil
import signal
import sys
import time
from types import FunctionType, SimpleNamespace

sys.dont_write_bytecode = True
SELF = 'lib/bench/glm53-normal-forced-bridge-arm.py'
TEST = 'lib/bench/test-glm53-normal-forced-bridge-arm.py'
DOC = 'docs/glm53-normal-forced-bridge-v1.md'
BASE_SHA = 'aafd88434015ab17d9d640f21abdb83f62c6a14eecb305330ef24e0c09dcc1f8'
OUTER_SHA = '07cd2da9e38b05849519ce7ba7412c6206196dbb8b620f16ca45c2dc249237fd'
KINDS = ('scores', 'full')
PASSES = ('A', 'B')
VOCAB_SIZE = 154880


def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def check(value, message):
    if not value: raise RuntimeError(message)


def write(path, value):
    path = Path(path); temporary = path.with_suffix(path.suffix + '.tmp')
    with temporary.open('w') as stream:
        json.dump(value, stream, sort_keys=True, indent=2, allow_nan=False)
        stream.write('\n'); stream.flush(); os.fsync(stream.fileno())
    temporary.replace(path)


def load(path, name):
    import importlib.util
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    return module


def base(bundle):
    return load(bundle / 'src/lib/bench/glm53-forced-reference-arm-v2.py', 'bridge_immutable_duplicate_driver')


def modules(bundle): return base(bundle).modules(bundle)


def require_exclusive_lease(q, fd, lock): base_driver = load(Path(__file__).with_name('glm53-forced-reference-arm-v2.py'), 'bridge_lease'); base_driver.require_exclusive_lease(q, fd, lock)


def normal_fixture(original, quality):
    value = {'groups': [], 'kind': 'normal-bridge-fixed-inputs-v1'}
    for group in original['groups']:
        value['groups'].append([dict(quality.sampling(case['body']['sampling_params']),
            label=case['label'], input_ids=deepcopy(case['body']['input_ids'])) for case in group])
    return value


def seal_inventory(root, excluded=()):
    return {str(path.relative_to(root)): sha(path) for path in root.rglob('*')
            if path.is_file() and str(path.relative_to(root)) not in excluded}


def dependency(run, checks, outer_path):
    """Read-only admission of a restored, sealed duplicate control and health wrapper."""
    check(sha(outer_path) == OUTER_SHA, 'Wrong frozen duplicate outer source')
    outer = load(outer_path, 'bridge_dependency_outer')
    numeric = outer.control_receipt(run, 0)
    result_path = checks / 'result.json'; source_path = checks / 'source.json'
    result = json.loads(result_path.read_bytes()); source = json.loads(source_path.read_bytes())
    check(result['outer_qualified'] is True and result['wrapper_exit'] == 0
          and result['qualified_control_status'] == 'PASS_DECODE_SELF_CONTROL'
          and result['inner_driver_exit'] == 0 and not result['failures'], 'Duplicate outer control is not qualified')
    for flag in ('same_four_boots_and_benign_dropins', 'final_active_99_absent',
                 'strict_idle', 'extra_owned_cleanup_zero'):
        check(result[flag] is True, 'Missing duplicate health gate: ' + flag)
    check(result['numeric_receipt'] == numeric and outer.cleanup_zero(checks), 'Duplicate receipt/cleanup binding differs')
    check(source['parent_sha256'] == OUTER_SHA and source['duplicate_bundle_sha256'] == BASE_SHA
          and source['output_label'] == run.name, 'Duplicate outer source or namespace changed')
    assessment = json.loads((run / 'decode-control.json').read_bytes())
    calibration_configuration = json.loads((run / 'plain-arm/configuration.json').read_bytes())
    limits = {}
    for kind in KINDS:
        row = assessment['duplicate_decode_control'][kind]
        check(row['status'] == 'PASS_DECODE_SELF_CONTROL', 'Uncalibrated corpus')
        calibrated = row['calibrated_limits']; measured = row['A_minus_B']
        check(type(measured['max_abs_delta']) in (int, float) and math.isfinite(measured['max_abs_delta'])
              and measured['max_abs_delta'] >= 0 and type(measured['mean_nll_delta']) in (int, float)
              and math.isfinite(measured['mean_nll_delta']), 'Nonfinite duplicate calibration')
        expected_max = max(.002, 2 * measured['max_abs_delta'] + 1e-5)
        expected_mean = max(.0005, 2 * abs(measured['mean_nll_delta']) + 1e-5)
        check(calibrated == {'max_abs_logprob': expected_max, 'absolute_cap': .02,
                            'abs_mean_nll': expected_mean, 'mean_cap': .005}
              and math.isfinite(expected_max) and math.isfinite(expected_mean)
              and expected_max <= .02 and expected_mean <= .005, 'Changed or invalid calibrated limits')
        limits[kind] = calibrated
    return {'run': str(run), 'checks': str(checks), 'outer_source': str(outer_path),
            'outer_source_sha256': OUTER_SHA, 'inner_receipt_sha256': numeric['receipt_sha256'],
            'outer_result_sha256': sha(result_path), 'outer_source_receipt_sha256': sha(source_path),
            'assessment_sha256': sha(run / 'decode-control.json'), 'calibrated_limits': limits,
            'calibration_reference_flags': {host: row['reference_flags'] for host, row in calibration_configuration['nodes'].items()},
            'scope': 'Restored prescribed-trace duplicate-DECODE calibration; no sampled-law or fleet isolation claim.'}


def verify(bundle):
    manifest = base(bundle).verify(bundle)
    check(seal_inventory(bundle, excluded=('bundle.json',)) == manifest['files'], 'Frozen bridge file inventory changed')
    check(manifest['bridge_protocol'] == protocol(), 'Prospective bridge protocol changed')
    check(sha(bundle / 'base-v2-bundle.json') == BASE_SHA, 'Wrong inherited duplicate bundle')
    originals = json.loads((bundle / 'base-v2-bundle.json').read_bytes())['files']
    for name, digest in originals.items():
        if name != 'guards/glm_arm.sh': check(sha(bundle / name) == digest, 'Inherited duplicate source changed: ' + name)
    frozen = json.loads((bundle / 'bridge-dependency.json').read_bytes())
    current = dependency(Path(frozen['run']), Path(frozen['checks']), Path(frozen['outer_source']))
    check(current == frozen, 'Qualified calibration dependency changed')
    q, _, _, _ = modules(bundle)
    quality = q.load_module(bundle / 'src/lib/bench/glm53-generated-prefix-check.py', 'bridge_verify_quality')
    for kind in KINDS:
        original = json.loads((bundle / 'fixtures' / (kind + '-requests.json')).read_bytes())
        check(json.loads((bundle / 'normal' / (kind + '-ids.json')).read_bytes()) == normal_fixture(original, quality),
              'Original input IDs, sampling settings or group order changed')
    return manifest


def independent_control_guard(bundle, run, checks):
    """Re-execute the frozen source's coverage and assessment on local sealed data."""
    d = base(bundle); d.verify(bundle)
    q, _, _, _ = d.modules(bundle)
    initial = json.loads((run / 'plain-arm/configuration.json').read_bytes())
    final = json.loads((run / 'plain-arm/configuration-after.json').read_bytes())
    check(initial['nodes'] == final['nodes'] and len(initial['nodes']) == 4, 'Calibrated scheduler changed')
    check(json.loads((run / 'plain-arm/production-chat.json').read_bytes()) == {'answer': '42', 'status': 'PASS'},
          'Calibrated restoration did not return exact42')
    rows = {host: json.loads((run / 'plain-arm' / (host + '-forced-journal.json')).read_bytes()) for host, _ in q.HOST_RANKS}
    recomputed_coverage = d.coverage(bundle, rows, initial)
    check(recomputed_coverage == json.loads((run / 'forced-coverage.json').read_bytes()), 'Archived calibration coverage differs')
    recomputed_assessment = d.assess(bundle, run)
    check(recomputed_assessment == json.loads((run / 'decode-control.json').read_bytes()), 'Archived calibration assessment differs')
    check(recomputed_assessment['status'] == 'PASS_DECODE_SELF_CONTROL', 'Recomputed control did not pass')
    before = json.loads((run / 'plain-arm/boots-before.json').read_bytes())
    after = json.loads((run / 'plain-arm/boots-after.json').read_bytes())
    check(len(before) == 4 and before == after, 'Calibrated restoration boot identities differ')
    owner_names = {p.name.removesuffix('.owner.json') for p in (run / 'plain-arm').glob('*.owner.json')}
    cleanup = {p.name.removesuffix('.cleanup.json'): p for p in (run / 'plain-arm').glob('*.cleanup.json')}
    check(owner_names and owner_names == cleanup.keys(), 'Calibrated inner owner/cleanup bijection incomplete')
    check(all((row := json.loads(path.read_bytes()))['status'] == 'PASS' and row['remaining_owned_descendants'] == []
              for path in cleanup.values()), 'Calibrated inner child cleanup incomplete')
    outer_before = json.loads((checks / 'before.json').read_bytes()); outer_after = json.loads((checks / 'after.json').read_bytes())
    check(not outer_before['failures'] and not outer_after['failures']
          and len(outer_before['nodes']) == len(outer_after['nodes']) == 4
          and set(outer_before['nodes']) == set(outer_after['nodes']), 'Incomplete saved all-rank health snapshots')
    check(all(outer_before['nodes'][host]['boot'] == outer_after['nodes'][host]['boot']
              and outer_before['nodes'][host]['dropins'] == outer_after['nodes'][host]['dropins']
              for host in outer_before['nodes']), 'Saved boots or benign drop-ins differ')
    return {'status': 'PASS_LOCAL_RECOMPUTED_CALIBRATION', 'bundle_sha256': sha(bundle / 'bundle.json'),
        'coverage_sha256': sha(run / 'forced-coverage.json'), 'assessment_sha256': sha(run / 'decode-control.json'),
        'configuration_sha256': sha(run / 'plain-arm/configuration.json'),
        'configuration_after_sha256': sha(run / 'plain-arm/configuration-after.json'),
        'inner_cleanup_bijection': len(owner_names), 'outer_snapshot_sha256': {
            name: sha(checks / (name + '.json')) for name in ('before', 'after')},
        'all_rank_positions': 688, 'all_rank_decode_positions': 656,
        'full_points_recomputed': 12, 'sampled_law_pass': False,
        'scope': 'Read-only installed-source pins, sealed run hashes, actual position coverage and exact numerical recomputation.'}


def protocol():
    return {'runtime_changed': False, 'normal_outputs': {'scores': 320, 'full': 24},
        'positive_comparison_positions': {'scores': 310, 'full': 18},
        'full_vector_diagnostic_points': 12, 'full_vector_positions': [1, 3],
        'passes': ['NORMAL', 'A', 'B'], 'normal_sampling': 'Ordinary sampler; no custom_params or prescribed IDs.',
        'reference_switch': 'SGLANG_GLM53_FORCE_DECODE_REFERENCE=1 for every phase; ordinary no-key versus forced-key requests.',
        'reference_flag_off_equivalence_assessed': False, 'old_package_equivalence_assessed': False,
        'generated_ids': 'Seal every newly generated ID before replay; no token or position selection.',
        'normal_c4_coverage': 'All-rank phase-bracketed sampled 0038 actual DECODE batch4, score phase only; aggregate coverage.',
        'forced_c4_coverage': 'Exact unique positions/IDs/modes on every rank and positive C4 DECODE in each score group.',
        'normal_every_position_c4_assessed': False, 'full_normal_c4_assessed': False,
        'threshold_policy': 'Consume qualified duplicate-v2 limits unchanged; never recalibrate from bridge errors.',
        'collect_seconds': 300, 'cache_reset_seconds': 30, 'derive_seconds': 120,
        'reference_seconds': 2130, 'sampling_distribution_tested': False,
        'candidate_quality_tested': False, 'exclusive_fleet_assessed': False}


def prepare(args):
    original, out = args.base_bundle.resolve(), args.out.resolve()
    check(sha(original / 'bundle.json') == BASE_SHA, 'Wrong exact duplicate-v2 bundle')
    d = base(original); inherited = d.verify(original)
    admitted = dependency(args.control_run.resolve(), args.control_checks.resolve(), args.control_outer.resolve())
    independent = independent_control_guard(original, args.control_run.resolve(), args.control_checks.resolve())
    out.mkdir(parents=True, exist_ok=False)
    for name in inherited['files']:
        dest = out / name; dest.parent.mkdir(parents=True, exist_ok=True); shutil.copyfile(original / name, dest)
    shutil.copyfile(original / 'bundle.json', out / 'base-v2-bundle.json')
    for name in (SELF, TEST, DOC):
        dest = out / 'src' / name; dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(args.source_root.resolve() / name, dest)
    guard = out / 'guards/glm_arm.sh'; text = guard.read_text()
    needle = 'G=' + shlex.quote(str(original / 'guards'))
    check(text.count(needle) == 1, 'Wrong inherited private guard path')
    guard.write_text(text.replace(needle, 'G=' + shlex.quote(str(out / 'guards'))))
    q, _, _, _ = d.modules(out)
    quality = q.load_module(out / 'src/lib/bench/glm53-generated-prefix-check.py', 'bridge_prepare_quality')
    (out / 'normal').mkdir()
    for kind in KINDS:
        fixture = json.loads((out / 'fixtures' / (kind + '-requests.json')).read_bytes())
        write(out / 'normal' / (kind + '-ids.json'), normal_fixture(fixture, quality))
    write(out / 'bridge-dependency.json', admitted)
    write(out / 'bridge-independent-control-guard.json', independent)
    manifest = dict(inherited, bridge_protocol=protocol(), reference_seconds=2130,
        bridge_parent_bundle_sha256=BASE_SHA, bridge_parent_bundle_path=str(original),
        normal_unforced_hook_preservation_assessed=False,
        prospective_phases=['reset-NORMAL', 'NORMAL-scores', 'NORMAL-full', 'seal-generated-IDs',
                            'reset-A', 'A-scores', 'A-full', 'reset-B', 'B-scores', 'B-full'])
    manifest.pop('files')
    cpu_env = dict(os.environ, ROCR_VISIBLE_DEVICES='', HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', PYTHONDONTWRITEBYTECODE='1')
    q.run_owned([sys.executable, str(out / 'src' / TEST)], out / 'bridge-driver-cpu.log', 180, env=cpu_env)
    manifest['files'] = seal_inventory(out)
    write(out / 'bundle.json', manifest)
    d.verify(original); check(sha(original / 'bundle.json') == BASE_SHA, 'Immutable duplicate bundle changed')
    verify(out)
    print(json.dumps({'status': 'PREPARED_NOT_LIVE', 'bundle': str(out), 'sha256': sha(out / 'bundle.json')}))


def validate_normal(bundle, kind, trace, quality):
    numeric = base_numeric
    fixture = json.loads((bundle / 'normal' / (kind + '-ids.json')).read_bytes())
    check(trace['status'] == 'CAPTURED' and trace['server']['speculative_algorithm'] is None,
          'Normal collection must be complete plain generation')
    check([len(g) for g in trace['groups']] == [len(g) for g in fixture['groups']], 'Normal group geometry differs')
    rows = quality.load_rows(trace); cases = quality.load_rows(fixture)
    seen = set()
    for row, case in zip(rows, cases, strict=True):
        check(row['label'] == case['label'] and row['label'] not in seen, 'Reordered or duplicate normal label')
        seen.add(row['label'])
        check(row['input_ids'] == case['input_ids'] and row['sampling_params'] == quality.sampling(case),
              'Normal input prefix or sampling parameters differ')
        check('custom_params' not in row['sampling_params'] and not row.get('forced_reference', False), 'Normal collection is forced')
        quality.checked_ids(row['output_ids'])
        check(all(token < VOCAB_SIZE for token in row['output_ids'])
              and len(row['output_ids']) == case['max_new_tokens'], 'Normal output budget/IDs differ')
        check(len(row['output_logprobs']) == len(row['output_ids']) == len(row['output_top_logprobs']), 'Normal output/logprob positions differ')
        for value in row['output_logprobs']: numeric(value)
        for top in row['output_top_logprobs']:
            check(len(top) == 3 and len({pair[1] for pair in top}) == 3, 'Incomplete/duplicate normal top3')
            check(all(type(pair[1]) is int and 0 <= pair[1] < VOCAB_SIZE for pair in top), 'Invalid normal top3 IDs')
            for value, _ in top: numeric(value)
            check(all(a[0] >= b[0] for a, b in zip(top, top[1:])), 'Normal top3 order differs')
        if kind == 'full':
            check(trace['vocab_size'] == VOCAB_SIZE and len(row['output_vocab_logprobs']) == len(row['output_ids']), 'Incomplete normal full vectors')
            for token, chosen, top, vector in zip(row['output_ids'], row['output_logprobs'], row['output_top_logprobs'], row['output_vocab_logprobs'], strict=True):
                check(len(vector) == VOCAB_SIZE, 'Normal vocabulary length differs')
                for value in vector: base_numeric(value)
                check(abs(math.fsum(math.exp(value) for value in vector) - 1) < .001, 'Non-normalized normal vector')
                check(abs(vector[token] - chosen) < 2e-5, 'Normal chosen-ID/vector position differs')
                check(all(abs(vector[token_id] - lp) < 2e-5 for lp, token_id in top), 'Normal top3/vector position differs')
    expected_warm_labels = []
    seen_inputs = set()
    for case in cases:
        key = json.dumps(case['input_ids'])
        if key not in seen_inputs: expected_warm_labels.append(case['label']); seen_inputs.add(key)
    check([row['label'] for row in trace['warmups']] == expected_warm_labels
          and all(row['qualification'] is False for row in trace['warmups']), 'Normal unique-prefix preparation differs')
    check(sum(len(row['output_ids']) for row in rows) == (320 if kind == 'scores' else 24), 'Vacuous normal collection')
    return trace


def base_numeric(value):
    check(type(value) in (int, float) and math.isfinite(value) and value <= .001, 'Nonfinite/invalid raw logprob')
    return value


def collect_normal(bundle, kind, url, timeout):
    verify(bundle); q, _, _, _ = modules(bundle)
    quality = q.load_module(bundle / 'src/lib/bench/glm53-generated-prefix-check.py', 'bridge_ordinary_collect')
    q.wait_idle(url)
    args = SimpleNamespace(fixtures=bundle / 'normal' / (kind + '-ids.json'), url=url,
        timeout=timeout, expect_spec=False, warm_prefixes=True, vocab_size=VOCAB_SIZE if kind == 'full' else 0)
    value = quality.collect(args)
    q.wait_idle(url); validate_normal(bundle, kind, value, quality)
    return value


def make_derived(original, normal, pass_name, kind, trace_sha256):
    check(pass_name in PASSES and kind in KINDS, 'Unknown bridge pass/corpus')
    value = deepcopy(original)
    value.update(prospective_pass=pass_name, source_trace_sha256=trace_sha256,
                 generated_ids_scope='Every ordinary generated ID; no selection.')
    check([len(g) for g in original['groups']] == [len(g) for g in normal['groups']], 'Derived groups differ')
    for group, observed_group in zip(value['groups'], normal['groups'], strict=True):
        for case, row in zip(group, observed_group, strict=True):
            check(case['label'] == row['label'] and case['body']['input_ids'] == row['input_ids'], 'Derived conditional prefix differs')
            check(len(row['output_ids']) == len(case['expected_output_ids']), 'Derived output budget differs')
            ids = deepcopy(row['output_ids'])
            case['expected_output_ids'] = ids
            case['body']['sampling_params']['custom_params']['glm53_forced_decode_ids'] = ids
            rid = 'glm53-normal-forced-bridge-v1-' + pass_name + '-' + kind + '-' + case['label']
            case['body']['rid'] = rid
            case['expected_request_sha256'] = hashlib.sha256(rid.encode()).hexdigest()
    return value


def derive(bundle, out):
    verify(bundle); q, _, _, _ = modules(bundle)
    quality = q.load_module(bundle / 'src/lib/bench/glm53-generated-prefix-check.py', 'bridge_derive_quality')
    dest = out / 'derived'; dest.mkdir(exist_ok=False)
    for pass_name in PASSES: (dest / pass_name).mkdir()
    for kind in KINDS:
        path = out / 'plain' / 'NORMAL' / (kind + '.json')
        normal = validate_normal(bundle, kind, json.loads(path.read_bytes()), quality)
        original = json.loads((bundle / 'fixtures' / (kind + '-requests.json')).read_bytes())
        for pass_name in PASSES:
            write(dest / pass_name / (kind + '-requests.json'), make_derived(original, normal, pass_name, kind, sha(path)))
    receipt = {'status': 'SEALED_ALL_ORDINARY_IDS', 'files': seal_inventory(dest),
        'normal_trace_sha256': {kind: sha(out / 'plain' / 'NORMAL' / (kind + '.json')) for kind in KINDS},
        'selection_performed': False, 'thresholds_widened': False}
    write(dest / 'manifest.json', receipt)
    return receipt


def derived_fixture(bundle, out, pass_name, kind):
    receipt = json.loads((out / 'derived/manifest.json').read_bytes())
    check(receipt['status'] == 'SEALED_ALL_ORDINARY_IDS' and receipt['selection_performed'] is False
          and receipt['thresholds_widened'] is False, 'Invalid generated-ID seal')
    check(set(receipt['normal_trace_sha256']) == set(KINDS), 'Missing normal trace seal')
    check(seal_inventory(out / 'derived', excluded=('manifest.json',)) == receipt['files'], 'Derived files changed or extra files appeared')
    for corpus, digest in receipt['normal_trace_sha256'].items():
        check(sha(out / 'plain' / 'NORMAL' / (corpus + '.json')) == digest, 'Ordinary trace changed after sealing')
    original = json.loads((bundle / 'fixtures' / (kind + '-requests.json')).read_bytes())
    normal = json.loads((out / 'plain' / 'NORMAL' / (kind + '.json')).read_bytes())
    value = json.loads((out / 'derived' / pass_name / (kind + '-requests.json')).read_bytes())
    check(value == make_derived(original, normal, pass_name, kind, receipt['normal_trace_sha256'][kind]), 'Derived replay IDs/parameters differ')
    return value


def collect_forced(bundle, out, kind, pass_name, url, timeout):
    verify(bundle); q, _, _, _ = modules(bundle)
    quality = q.load_module(bundle / 'src/lib/bench/glm53-generated-prefix-check.py', 'bridge_forced_collect')
    fixture = derived_fixture(bundle, out, pass_name, kind)
    q.wait_idle(url)
    server = quality.snapshot(q.http_json(url + '/server_info', timeout=timeout))
    check(server['speculative_algorithm'] is None, 'Forced bridge requires plain target')
    warmups, seen = [], set()
    for case in quality.load_rows(fixture):
        key = case['input_ids_sha256']
        if key in seen: continue
        seen.add(key)
        response = q.http_json(url + '/generate', case['unscored_ordinary_warm_body'], timeout=timeout)
        check(response['meta_info']['completion_tokens'] == 1, 'Ordinary forced-pass warm incomplete')
        warmups.append({'input_ids_sha256': key, 'qualification': False, 'tokens': 1})
    def generate(case):
        body = deepcopy(case['body']); vocab = VOCAB_SIZE if kind == 'full' else 0
        if vocab: body['token_ids_logprob'] = list(range(vocab))
        parser = dict(body['sampling_params'], label=case['label'], input_ids=body['input_ids'])
        row = quality.parse_generation(q.http_json(url + '/generate', body, timeout=timeout), parser, vocab, False)
        check(row['output_ids'] == case['expected_output_ids'], 'Bridge prescribed output IDs differ')
        row.update(request_sha256=case['expected_request_sha256'], input_ids_sha256=case['input_ids_sha256'], forced_reference=True)
        return row
    groups = []
    for index, group in enumerate(fixture['groups']):
        with ThreadPoolExecutor(max_workers=len(group)) as pool: groups.append(list(pool.map(generate, group)))
        print(json.dumps({'event': 'bridge-forced-group-complete', 'pass': pass_name, 'kind': kind, 'group': index}), flush=True)
    q.wait_idle(url)
    return {'status': 'CAPTURED_FORCED_REFERENCE', 'kind': 'exact-id-generated-trace-v1', 'groups': groups,
        'server': server, 'vocab_size': VOCAB_SIZE if kind == 'full' else 0,
        'source_trace_sha256': fixture['source_trace_sha256'], 'warmups': warmups, 'prospective_pass': pass_name,
        'request_fixture_sha256': sha(out / 'derived' / pass_name / (kind + '-requests.json')), 'sampling_distribution_tested': False}


def reference_function(bundle, out, name):
    """Bind a frozen validator to derived fixtures without changing its module/files."""
    function = getattr(base(bundle), name)
    namespace = dict(function.__globals__)
    namespace['pass_fixture'] = lambda _bundle, pass_name, kind: derived_fixture(bundle, out, pass_name, kind)
    # validate_trace's fixture hash refers to the inherited passes directory.
    # Map only that exact filename to its sealed derived counterpart.
    old_sha = namespace['sha']
    def fixture_sha(path):
        relative = Path(path).relative_to(bundle) if Path(path).is_relative_to(bundle) else None
        if relative is not None and len(relative.parts) == 3 and relative.parts[0] == 'passes':
            return old_sha(out / 'derived' / relative.parts[1] / relative.parts[2])
        return old_sha(path)
    namespace['sha'] = fixture_sha
    return FunctionType(function.__code__, namespace, function.__name__, function.__defaults__, function.__closure__)


def assess(bundle, out):
    verify(bundle); q, _, _, _ = modules(bundle)
    quality = q.load_module(bundle / 'src/lib/bench/glm53-generated-prefix-check.py', 'bridge_assessment')
    limits = json.loads((bundle / 'bridge-dependency.json').read_bytes())['calibrated_limits']
    numeric, input_hashes, passed = {}, {}, True
    validator = reference_function(bundle, out, 'validate_trace')
    for kind in KINDS:
        path = out / 'plain' / 'NORMAL' / (kind + '.json')
        normal = validate_normal(bundle, kind, json.loads(path.read_bytes()), quality)
        input_hashes[str(path.relative_to(out))] = sha(path)
        forced = {}; comparisons = {}
        for pass_name in PASSES:
            path = out / 'plain' / pass_name / (kind + '.json'); input_hashes[str(path.relative_to(out))] = sha(path)
            forced[pass_name] = validator(bundle, kind, pass_name, json.loads(path.read_bytes()), quality)
            result = base(bundle).paired(normal, forced[pass_name], kind, quality)
            valid = result['max_abs_delta'] <= limits[kind]['max_abs_logprob'] and abs(result['mean_nll_delta']) <= limits[kind]['abs_mean_nll']
            passed &= valid
            comparisons[pass_name] = {'status': 'PASS_NORMAL_FORCED_BRIDGE' if valid else 'FAIL_NORMAL_FORCED_BRIDGE',
                                      'NORMAL_minus_forced': result}
        duplicate = base(bundle).paired(forced['A'], forced['B'], kind, quality)
        duplicate_valid = duplicate['max_abs_delta'] <= limits[kind]['max_abs_logprob'] and abs(duplicate['mean_nll_delta']) <= limits[kind]['abs_mean_nll']
        passed &= duplicate_valid
        numeric[kind] = {'comparisons': comparisons, 'new_A_minus_B_diagnostic': duplicate,
                         'new_A_B_within_existing_limits': duplicate_valid, 'unchanged_calibrated_limits': limits[kind]}
    return {'status': 'PASS_NORMAL_FORCED_BRIDGE' if passed else 'FAIL_NORMAL_FORCED_BRIDGE',
        'numerical_bridge': numeric, 'input_sha256': input_hashes,
        'sampling_distribution_tested': False, 'candidate_quality_tested': False, 'thresholds_widened': False,
        'normal_unforced_hook_preservation_assessed': False, 'same_hook_enabled_normal_forced_bridge_assessed': True,
        'reference_flag_off_equivalence_assessed': False, 'old_package_equivalence_assessed': False,
        'normal_every_position_c4_assessed': False,
        'limitations': ['Numerical comparison only on the newly sealed 320/24 ordinary traces and their exact prefixes.',
            'Normal C4 proof is sampled phase-aggregate timing, without request/position attribution.',
            'Full-vector TV/support diagnostics do not certify a sampled law.',
            'External activity is allowed; unchanged sources/settings/identities/boots and restoration are required.',
            'The reference flag is1 throughout; flag-off and old-package numerical equivalence remain unassessed.',
            'No NEXTN, performance, general hook neutrality or tensor immutability claim.']}


def live(args):
    bundle, out = args.bundle.resolve(), args.out.resolve()
    manifest = verify(bundle); d = base(bundle); q, n, owner_run, owner = modules(bundle)
    require_exclusive_lease(q, args.lock_fd, Path(manifest['campaign']) / 'cluster.lock')
    check(args.url.rstrip('/') == 'http://strix-3:31041', 'Fixed restoring rank0 URL required')
    out.mkdir(parents=True, exist_ok=False); (out / 'plain').mkdir(); dest = out / 'plain-arm'; dest.mkdir()
    for pass_name in ('NORMAL', *PASSES): (out / 'plain' / pass_name).mkdir()
    expected = json.loads((bundle / 'expected-env.json').read_bytes())['plain']
    write(dest / 'expected-env.json', expected)
    def event(value):
        value = dict(value, wall_time=time.time(), monotonic_ns=time.perf_counter_ns())
        with (dest / 'phases.jsonl').open('a') as stream: stream.write(json.dumps(value, sort_keys=True) + '\n')
        print(json.dumps(value), flush=True)
    def run(argv, label, seconds):
        event({'event': 'phase-start', 'phase': label, 'timeout': seconds})
        result = owner_run.run_owned(argv, dest / (label + '.jsonl'), seconds, owner)
        event({'event': 'phase-complete', 'phase': label})
        return result
    def command(name, extra):
        return [sys.executable, str(bundle / 'src' / SELF), name, '--bundle', str(bundle), *extra]
    def interrupted(signum, frame): raise RuntimeError('Forced-reference parent interrupted')
    handlers = {sig: signal.signal(sig, interrupted) for sig in (signal.SIGTERM, signal.SIGINT)}
    changed, restored, status, failure = False, False, 'FAIL_STAGE', None
    before, initial, collected, start_epoch = None, None, False, int(time.time())
    try:
        q.wait_idle(args.url); before = q.boots(manifest['remote_python'], verify=True); write(dest / 'boots-before.json', before)
        verify(bundle)
        launch = ['env', 'GLM_UNIT=glm53-serve', 'GLM_COPY_PATHS=' + d.SERVE, 'GLM_WAIT=600',
                  'bash', str(bundle / 'guards/glm_arm.sh'), d.RUNTIME]
        launch.extend(key + '=' + value for key, value in sorted(expected.items()) if key != 'GLM_RUNTIME')
        changed = True; run(launch, 'launch', manifest['startup_seconds']); q.wait_idle(args.url)
        run(command('configuration', ['--url', args.url, '--out', str(dest / 'configuration.json')]), 'configuration', 120)
        initial = json.loads((dest / 'configuration.json').read_bytes())
        calibration_flags = json.loads((bundle / 'bridge-dependency.json').read_bytes())['calibration_reference_flags']
        check({host: row['reference_flags'] for host, row in initial['nodes'].items()} == calibration_flags,
              'Tracked reference flags differ from calibrated duplicate control')
        deadline = time.monotonic() + manifest['reference_seconds']
        for pass_name in ('NORMAL', *PASSES):
            remaining = deadline - time.monotonic(); check(remaining > 0, 'Normal bridge deadline exhausted')
            run(command('reset-cache', ['--url', args.url, '--out', str(dest / ('reset-' + pass_name + '.json'))]),
                'reset-' + pass_name, min(manifest['cache_reset_seconds'], remaining))
            for kind in KINDS:
                remaining = deadline - time.monotonic(); check(remaining > 0, 'Normal bridge deadline exhausted')
                if pass_name == 'NORMAL' and kind == 'scores':
                    run(command('clock-marks', ['--out', str(dest / 'normal-score-clock-before.json')]), 'normal-score-clock-before', min(60, remaining))
                remaining = deadline - time.monotonic(); check(remaining > 0, 'Normal bridge deadline exhausted')
                command_name = 'collect-normal' if pass_name == 'NORMAL' else 'collect-forced'
                extra = ['--kind', kind, '--url', args.url, '--out', str(out / 'plain' / pass_name / (kind + '.json'))]
                if pass_name != 'NORMAL': extra.extend(['--pass-name', pass_name, '--run-out', str(out)])
                run(command(command_name, extra), 'collect-' + pass_name + '-' + kind, min(manifest['phase_seconds'], remaining))
                if pass_name == 'NORMAL' and kind == 'scores':
                    remaining = deadline - time.monotonic(); check(remaining > 0, 'Normal bridge deadline exhausted')
                    run(command('clock-marks', ['--out', str(dest / 'normal-score-clock-after.json')]), 'normal-score-clock-after', min(60, remaining))
            if pass_name == 'NORMAL':
                remaining = deadline - time.monotonic(); check(remaining > 0, 'Normal bridge deadline exhausted')
                run(command('derive', ['--run-out', str(out), '--out', str(dest / 'generated-id-seal.json')]),
                    'seal-generated-IDs', min(manifest['bridge_protocol']['derive_seconds'], remaining))
        q.wait_idle(args.url)
        run(command('configuration', ['--url', args.url, '--out', str(dest / 'configuration-after.json')]), 'configuration-after', 120)
        final = json.loads((dest / 'configuration-after.json').read_bytes())
        check(final['nodes'] == initial['nodes'], 'Scheduler identity or tracked configuration changed')
        run(command('journals', ['--since', str(start_epoch), '--out', str(dest)]), 'journals', 120); collected = True
        rows = {host: json.loads((dest / (host + '-forced-journal.json')).read_bytes()) for host, _ in q.HOST_RANKS}
        write(out / 'forced-coverage.json', reference_function(bundle, out, 'coverage')(bundle, rows, initial))
        timing = {host: json.loads((dest / (host + '-journal-safe.json')).read_bytes()) for host, _ in q.HOST_RANKS}
        bracket = {side: json.loads((dest / ('normal-score-clock-' + side + '.json')).read_bytes()) for side in ('before', 'after')}
        observed = q.timing_coverage(timing, 'plain', bracket)
        observed.update(scope='Normal score-phase sampled aggregate C4 only; no request/position attribution.', normal_every_position_c4_assessed=False, full_normal_c4_assessed=False)
        write(out / 'normal-c4-coverage.json', observed)
        run(command('assess', ['--run-out', str(out), '--out', str(out / 'normal-forced-bridge.json')]), 'assess', manifest['assessment_seconds'])
        assessment = json.loads((out / 'normal-forced-bridge.json').read_bytes())
        check(assessment['status'] in ('PASS_NORMAL_FORCED_BRIDGE', 'FAIL_NORMAL_FORCED_BRIDGE'), 'Unexpected control status')
        verify(bundle); status = assessment['status']
    except Exception as error:
        status = 'FAIL_STAGE'; failure = {'type': type(error).__name__, 'reason': str(error) if isinstance(error, RuntimeError)
                                        else 'Bounded phase failed; inspect filtered receipts'}
        write(dest / 'failure.json', failure); event({'event': 'stage-failed', **failure})
    finally:
        for sig in handlers: signal.signal(sig, signal.SIG_IGN)
        try:
            if changed:
                if not collected:
                    try: run(command('journals', ['--since', str(start_epoch), '--out', str(dest)]), 'journals-failure', 120)
                    except Exception as error: write(dest / 'journal-failure.json', {'type': type(error).__name__})
                errors = []
                for label, operation in (
                    ('remove', lambda: run(['env', 'GLM_UNIT=glm53-serve', 'bash', str(bundle / 'guards/glm_arm.sh'), '--remove'], 'restore', manifest['remove_seconds'])),
                    ('chat42', lambda: q.chat42(args.url, dest / 'production-chat.json', seconds=manifest['chat_seconds'])),
                    ('idle-after-chat', lambda: q.wait_idle(args.url)),
                ):
                    try: operation()
                    except Exception as error: errors.append({'step': label, 'type': type(error).__name__})
                try:
                    after = q.boots(manifest['remote_python'], verify=True); write(dest / 'boots-after.json', after)
                    check(after == before, 'Boot IDs changed; reference evidence is VOID')
                except Exception as error: errors.append({'step': 'production-and-boots', 'type': type(error).__name__})
                try: verify(bundle)
                except Exception as error: errors.append({'step': 'frozen-source-after', 'type': type(error).__name__})
                receipts = [json.loads(path.read_bytes()) for path in dest.glob('*.cleanup.json')]
                if not receipts or len(receipts) != len(list(dest.glob('*.owner.json'))) or any(
                    row['status'] != 'PASS' or row['remaining_owned_descendants'] for row in receipts):
                    errors.append({'step': 'owned-cleanup', 'type': 'UnprovenCleanup'})
                if errors: status = 'FAIL_RESTORATION'; write(dest / 'restore-failure.json', {'errors': errors})
                else: restored = True; event({'event': 'restore-complete', 'answer': '42', 'same_four_boots': True})
        finally:
            for sig, handler in handlers.items(): signal.signal(sig, handler)
    receipt = {'status': status, 'restored': restored, 'failure': failure, 'bundle_sha256': sha(bundle / 'bundle.json'),
        'sampling_distribution_tested': False, 'thresholds_widened': False,
        'files': {str(path.relative_to(out)): sha(path) for path in out.rglob('*') if path.is_file()}}
    receipt.update(normal_unforced_hook_preservation_assessed=False, candidate_quality_tested=False, extend_recollected=False,
                   same_hook_enabled_normal_forced_bridge_assessed=(out / 'normal-forced-bridge.json').is_file(),
                   reference_switch='1 throughout; ordinary no-custom-key requests versus prescribed A/B IDs.',
                   reference_flag_off_equivalence_assessed=False, old_package_equivalence_assessed=False,
                   normal_every_position_c4_assessed=False, exclusive_fleet_assessed=False)
    write(out / 'normal-forced-bridge-receipt.json', receipt)
    print(json.dumps({'status': status, 'restored': restored, 'receipt': str(out / 'normal-forced-bridge-receipt.json')}))
    return 0 if restored and status == 'PASS_NORMAL_FORCED_BRIDGE' else 1


def main():
    parser = argparse.ArgumentParser(description=__doc__); subs = parser.add_subparsers(dest='command', required=True)
    prep = subs.add_parser('prepare')
    for name in ('base-bundle', 'control-run', 'control-checks', 'control-outer', 'out'):
        prep.add_argument('--' + name, type=Path, required=True)
    prep.add_argument('--source-root', type=Path, default=Path(__file__).resolve().parents[2])
    names = ('run', 'configuration', 'collect-normal', 'collect-forced', 'journals', 'clock-marks', 'reset-cache', 'derive', 'assess')
    for name in names:
        sub = subs.add_parser(name); sub.add_argument('--bundle', type=Path, required=True); sub.add_argument('--out', type=Path, required=True)
        if name in ('run', 'configuration', 'collect-normal', 'collect-forced', 'reset-cache'):
            sub.add_argument('--url', default='http://strix-3:31041')
    subs.choices['run'].add_argument('--lock-fd', type=int, required=True)
    for name in ('collect-normal', 'collect-forced'):
        subs.choices[name].add_argument('--kind', choices=KINDS, required=True)
        subs.choices[name].add_argument('--timeout', type=float, default=150)
    for name in ('collect-forced', 'derive', 'assess'):
        subs.choices[name].add_argument('--run-out', type=Path, required=True)
    subs.choices['collect-forced'].add_argument('--pass-name', choices=PASSES, required=True)
    subs.choices['reset-cache'].add_argument('--timeout', type=float, default=15)
    subs.choices['journals'].add_argument('--since', type=int, required=True)
    args = parser.parse_args()
    if args.command == 'prepare': prepare(args); return
    bundle = args.bundle.resolve()
    if args.command == 'run': raise SystemExit(live(args))
    manifest = verify(bundle); d = base(bundle)
    if args.command == 'configuration': value = d.configuration(bundle, args.url)
    elif args.command == 'collect-normal': value = collect_normal(bundle, args.kind, args.url, args.timeout)
    elif args.command == 'collect-forced': value = collect_forced(bundle, args.run_out.resolve(), args.kind, args.pass_name, args.url, args.timeout)
    elif args.command == 'reset-cache': value = d.reset_cache(bundle, args.url, args.timeout)
    elif args.command == 'derive': value = derive(bundle, args.run_out.resolve())
    elif args.command == 'assess': value = assess(bundle, args.run_out.resolve())
    elif args.command == 'clock-marks': value = modules(bundle)[0].clock_marks(manifest)
    else:
        d.journals(bundle, args.since, args.out)
        modules(bundle)[0].collect_journals(manifest, args.since, args.out)
        return
    write(args.out, value)


if __name__ == '__main__': main()
