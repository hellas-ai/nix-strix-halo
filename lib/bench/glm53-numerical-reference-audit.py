#!/usr/bin/env python3
"""Reproduce numerical-reference source/position checks using local files only.

This audit neither generates nor samples tokens and never contacts the cluster.
PASS means frozen local evidence/source checks passed, not candidate quality.
"""
import argparse
import ast
import hashlib
import importlib.util
import json
import math
from pathlib import Path
from types import SimpleNamespace
import sys
from unittest.mock import patch
import urllib.request

sys.dont_write_bytecode = True
OLD_RUNTIME = '/nix/store/96558ww9zkpjw9igr00m6lhabva6xjj2-sglang-rocm-gfx1151-0.5.20'
FORCED_RUNTIME = '/nix/store/zm7d3v2fi4wn4xswc0b5pxsj8wy896gx-sglang-rocm-gfx1151-0.5.20'
PARENT_SHA = 'f75f8cf81c270f2f4207815e23b2d701dab09216b94b2edde0063182fa8acaa4'
BUNDLES = {'numeric-control-pm4-off-v2': '42caa9c243ee643472ec85ba9eb1b5976a06f918e9eda9de4bff5febf9bd289b',
    'numeric-control-shadow-off-v2': 'e8b54c39dc212652731fdd910956eebd1b2e5227218dbd0b8b5970adac228b6f',
    'forced-reference-arm-v1': 'f2ab4b1c3d4d09686a0d72bcebe55932b3295a7f3879f79455f9c06f29720165'}
TRACES = {'scores': '4383ba7aa80b5ed4bc96bb9d5867cfdbf905d8c144b82e73b479386663a4c1ab',
    'full': 'fb1c7edefaf4f1a2202993165257d3986dad64657422905564cfdf537848e3ac'}
FIXTURE_SHA = 'dcff3266df023376e21904e548bc2533e2080c02adc30c60174617a415ee00e4'
SAFE_SHA = '436ab874c9bb2bb7f436fd51d0d3e372759bc3396357fc21e30e2bfcad5b2fb0'


def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    return module


def verify_bundle(path, name, expected):
    assert sha(path / name) == expected, 'Reviewed manifest changed'
    manifest = json.loads((path / name).read_bytes())
    for relative, digest in manifest['files'].items(): assert sha(path / relative) == digest, 'Frozen source changed'
    return {'manifest_sha256': expected, 'verified_files': len(manifest['files'])}


def extracted(function):
    # Execute actual installed pure-Python methods with annotations postponed.
    # Avoid importing runtime packages or initializing any accelerator backend.
    module = ast.Module(body=[ast.ImportFrom(module='__future__', names=[ast.alias(name='annotations')], level=0), function], type_ignores=[])
    namespace = {}; exec(compile(ast.fix_missing_locations(module), '<installed-source-position-method>', 'exec'), namespace)
    return namespace[function.name]


def positions(source, fixtures):
    processor_file = source / 'srt/managers/scheduler_components/logprob_result_processor.py'
    batch_file = source / 'srt/managers/schedule_batch.py'
    cls = next(node for node in ast.parse(processor_file.read_text()).body
        if isinstance(node, ast.ClassDef) and node.name == 'SchedulerLogprobResultProcessor')
    process = extracted(next(node for node in cls.body if isinstance(node, ast.FunctionDef) and node.name == '_process_input_token_logprobs'))
    resolve = extracted(next(node for node in ast.parse(batch_file.read_text()).body
        if isinstance(node, ast.FunctionDef) and node.name == 'compute_extend_logprob_start_len'))
    processor = SimpleNamespace(model_config=SimpleNamespace(vocab_size=154880), _is_multi_item_scoring=lambda req: False)
    counts = {}
    for kind, fixture in fixtures.items():
        count = 0
        for group in fixture['groups']:
            for case in group:
                prompt, output = case['body']['input_ids'], case['expected_output_ids']; full = prompt + output
                assert max(full) < 154879, 'Fixture reaches processor last-vocabulary-ID clipping branch'
                for prefix in (0, len(prompt) - 1):
                    start = resolve(logprob_start_len=len(prompt)-1, prefix_len=prefix,
                        extend_len=len(full)-prefix, full_untruncated_fill_len=len(full))
                    assert prefix + start == len(prompt)-1
                    req = SimpleNamespace(logprob_start_len=len(prompt)-1, origin_input_ids=full, logprob=SimpleNamespace())
                    sentinel = [-(index+1)/100 for index in range(len(output))] + [-999.]
                    process(processor, req, sentinel)
                    assert req.logprob.input_token_logprobs_idx == [prompt[-1]] + output
                    assert req.logprob.input_token_logprobs_val == [None] + sentinel[:-1]
                    count += 1
                for index in case['expected_positions']['DECODE']:
                    assert full[:len(prompt)+index] == prompt + output[:index]
        counts[kind] = count
    names = ('srt/managers/schedule_batch.py', 'srt/managers/scheduler_components/logprob_result_processor.py',
        'srt/layers/logits_processor.py', 'srt/layers/sampler.py', 'srt/layers/quantization/fp8_utils.py')
    return {'status': 'PASS_INSTALLED_SOURCE_POSITION_CHECKS', 'cache_boundary_cases': counts,
        'source_sha256': {name: sha(source/name) for name in names}}


def archive_checks(campaign, fixture, quality):
    baseline = campaign / 'runs/codex-nextn-quality-v1/plain'
    report = {}; replay_hashes = {}
    for kind, replay_name in (('scores', 'score-self-replay'), ('full', 'full-self-replay')):
        trace_path, replay_path = baseline/(kind+'.json'), baseline/(replay_name+'.json')
        assert sha(trace_path) == TRACES[kind]
        trace, replay = json.loads(trace_path.read_bytes()), json.loads(replay_path.read_bytes())
        assert replay['trace_sha256'] == TRACES[kind] and replay['geometry'] == 'serial'
        rows, replay_rows = quality.load_rows(trace), {row['label']: row for row in quality.load_rows(replay)}
        fixed = {row['label']: row for row in quality.load_rows(fixture[kind])}
        vectors = []
        for row in rows:
            case = fixed[row['label']]
            assert row['input_ids'] == case['body']['input_ids'] and row['output_ids'] == case['expected_output_ids']
            values = replay_rows[row['label']]['input_logprobs']
            assert len(values) == len(row['output_ids']) == len(row['output_logprobs'])
            assert all(math.isfinite(value) for value in values + row['output_logprobs'])
            if kind == 'full':
                for token, value, vector in zip(row['output_ids'], row['output_logprobs'], row['output_vocab_logprobs'], strict=True):
                    assert abs(vector[token]-value) < 2e-5
                    vectors.append(vector)
        expected = {(row['label'], index) for row in rows for index in (1, 3)} if kind == 'full' else set()
        assert {(point['label'], point['position']) for point in replay['points']} == expected
        assert len(replay['points']) == len(expected)
        vectors.extend(point['logprobs'] for point in replay['points'])
        assert all(len(vector) == 154880 and all(math.isfinite(value) for value in vector) for vector in vectors)
        errors = [abs(math.fsum(math.exp(value) for value in vector)-1) for vector in vectors]
        assert all(error < .001 for error in errors)
        metric = quality.compare(SimpleNamespace(trace=trace_path, replay=replay_path,
            control_trace=trace_path, control_replay=replay_path,
            absolute_floor=.002, absolute_cap=.02, mean_floor=.0005, mean_cap=.005))
        assert metric['status'] == 'INCONCLUSIVE_CONTROL', 'Archived failure must not become PASS'
        report[kind] = {'trace_sha256': TRACES[kind], 'groups': [len(group) for group in trace['groups']],
            'exact_outputs': sum(len(row['output_ids']) for row in rows),
            'decode_scores': metric['candidate']['tokens_after_prefill'], 'full_points': len(expected),
            'finite_aligned_vectors': len(vectors), 'max_normalization_error': max(errors, default=0),
            'historical_control': {key: metric[key] for key in ('status', 'thresholds')},
            'historical_numeric': {key: metric['candidate'][key] for key in
                ('max_abs_delta', 'mean_nll_delta', 'rms_delta', 'prefill_max_abs_delta')},
            'historical_full_raw_tv_max': max((point['raw_tv'] for point in metric['full_vocab_points']), default=None),
            'full_vector_metrics_are_diagnostic': True}
        replay_hashes[replay_name+'.json'] = sha(replay_path)
    return report, replay_hashes


def parent_review(path, campaign):
    assert sha(path) == PARENT_SHA, 'Extra-parent source changed since review'
    source = path.read_text()
    required = ('fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)', 'result = driver.live(',
        'lock_fd=lease.fileno()', "after, errors = snapshots(safe, checks, 'after')",
        "after[h]['dropins'] == before[h]['dropins']", "safe.wait_idle(checks / 'idle-after.json')",
        "c['remaining_owned_descendants'] == []", "if errors or not (preserved and idle and zero):")
    assert all(needle in source for needle in required)
    safe = campaign/'prefill/codex/safe-gate-fixture-v3'
    verified = verify_bundle(safe, 'manifest.json', SAFE_SHA)
    helper = (safe/'parent-arm.py').read_text()
    assert "subprocess.run(['systemctl','is-active','--quiet',unit],check=True)" in helper
    assert "assert not any(p.name=='99-glm53.conf' for p in paths)" in helper
    return {'reviewed_source_sha256': PARENT_SHA, 'snapshot_support': verified,
        'conclusion': 'No source launch blocker: same-process exclusive lease covers driver and extra snapshots; every host attempted; boot and full benign drop-in path/hash equality; remotely active service/99 absence; strict final idle and owned cleanup required.',
        'runtime_verification_performed': False, 'numerical_pass_claimed': False}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--campaign', type=Path, default=Path('/mnt/Home/src/nixos-config/artifacts/glm53-campaign'))
    parser.add_argument('--source', type=Path, default=Path(OLD_RUNTIME+'/lib/python3.13/site-packages/sglang'))
    parser.add_argument('--forced-source', type=Path, default=Path(FORCED_RUNTIME+'/lib/python3.13/site-packages/sglang'))
    parser.add_argument('--parent-source', type=Path, default=Path('/mnt/Home/src/nix-strix-halo-glm53-roofline/lib/bench/glm53-numeric-control-parent.py'))
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args(); campaign = args.campaign
    bundles = {name: verify_bundle(campaign/'codex'/name, 'bundle.json', digest) for name, digest in BUNDLES.items()}
    directory = campaign/'codex/forced-decode-reference-v4'
    assert sha(directory/'manifest.json') == FIXTURE_SHA
    manifest = json.loads((directory/'manifest.json').read_bytes())
    fixture = {kind: json.loads((directory/(kind+'-requests.json')).read_bytes()) for kind in TRACES}
    for kind in TRACES: assert sha(directory/(kind+'-requests.json')) == manifest['fixtures'][kind]['fixture_sha256']
    quality_path = campaign/'codex/numeric-control-pm4-off-v2/src/lib/bench/glm53-generated-prefix-check.py'
    quality = load(quality_path, 'local_frozen_quality_audit')
    original, hashes = archive_checks(campaign, fixture, quality)
    report = {'status': 'PASS_LOCAL_SOURCE_AND_ARCHIVE_AUDIT', 'audit_script_sha256': sha(Path(__file__)),
        'bundles': bundles, 'fixture_manifest_sha256': FIXTURE_SHA, 'original': original,
        'replay_source_sha256': sha(quality_path), 'archived_replay_sha256': hashes,
        'installed_source_positions': {'numeric_runtime': positions(args.source, fixture),
            'forced_runtime': positions(args.forced_source, fixture)},
        'extra_parent_review': parent_review(args.parent_source, campaign),
        'control_policy': {'absolute_floor': .002, 'absolute_cap': .02, 'mean_floor': .0005, 'mean_cap': .005,
            'max_self_control_error_for_noninconclusive': .009995, 'max_abs_self_mean_nll_for_noninconclusive': .002495,
            'own_generation_control': 'Calibrates own generated trace versus its serial suffix replay; output IDs may differ between unseeded arms.',
            'common_original': 'Uses the same archived output IDs across configurations. Historical-generation versus current-prefill is diagnostic; comparing old and new common-prefix prefill probes separately avoids changed generated IDs.',
            'forced_reference': 'Every original output ID is prescribed after raw logsoftmax, with all-rank EXTEND0/DECODE position evidence. Structural coverage is not a numeric or sampled-law PASS.',
            'full_tv_support': 'Diagnostic and independently reviewed; outside PASS_NUMERIC_CONTROL.', 'thresholds_widened': False},
        'interpretation': [
            'Correct trace SHA, response token/null alignment and point-prefix construction exclude a client off-by-one mapping in these fixtures; installed pure-source cold/warm boundary cases reproduce that mapping.',
            'Close original/forced decode at exact IDs with larger forced/suffix-prefill error supports a geometry/arithmetic explanation. Correct CPU positions alone do not prove GPU state contents.',
            'Dense BF16 shadow minimum16 changes qualifying noncaptured prefill arithmetic while decode remains FP8; PM4-off retains this branch, so shadow-off is a separate prospective control.',
            'If exact-ID forced decode differs materially from historical decode, investigate pinned-runtime changes, cache/state or arithmetic before attributing the discrepancy to reference positions.',
            'Full-vector C4 submission is not actual C4 proof; forced driver reports full C4 counts separately and requires actual C4 only in the two score groups.'],
        'sampling_distribution_tested': False, 'candidate_quality_pass_claimed': False,
        'http_gpu_ssh_services_used': False}
    args.out.write_text(json.dumps(report, sort_keys=True, indent=2, allow_nan=False)+'\n')
    print(json.dumps({'status': report['status'], 'receipt_sha256': sha(args.out), 'sampling_distribution_tested': False}))


if __name__ == '__main__':
    with patch.object(urllib.request, 'urlopen', side_effect=AssertionError('Local audit prohibits network calls')): main()
