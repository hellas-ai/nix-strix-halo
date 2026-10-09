#!/usr/bin/env python3
"""Freeze prescribed IDs from existing plain traces; offline only."""
import argparse
import hashlib
import json
from pathlib import Path

TRACES = {'scores': '4383ba7aa80b5ed4bc96bb9d5867cfdbf905d8c144b82e73b479386663a4c1ab',
          'full': 'fb1c7edefaf4f1a2202993165257d3986dad64657422905564cfdf537848e3ac'}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(path, value):
    path.write_text(json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + '\n')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--baseline-run', type=Path, required=True)
    p.add_argument('--source', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--proposal-root', type=Path, help='Read corrected patch/test inventory from this worktree')
    p.add_argument('--expected-patch-sha')
    p.add_argument('--expected-test-sha')
    a = p.parse_args()
    root = Path(__file__).resolve().parents[2]
    proposal_root = a.proposal_root.resolve() if a.proposal_root else root
    a.out.mkdir(parents=True, exist_ok=False)
    evidence = {}
    for kind, expected_sha in TRACES.items():
        trace_path = a.baseline_run / 'plain' / (kind + '.json')
        assert sha(trace_path) == expected_sha, 'Original exact-ID trace changed'
        trace = json.loads(trace_path.read_bytes())
        assert trace['server']['speculative_algorithm'] is None
        groups = []
        for group in trace['groups']:
            cases = []
            for row in group:
                ids = row['output_ids']
                assert len(ids) == (32 if kind == 'scores' else 4)
                assert all(type(token) is int and 0 <= token < 154880 for token in row['input_ids'] + ids)
                params = dict(row['sampling_params'], max_new_tokens=len(ids))
                assert params['temperature'] in (0, 1) and params['top_p'] == .95 and params['ignore_eos']
                assert not params.get('custom_params')
                # Match the original quality helper's unscored T1 prefix warm.
                warm = {'input_ids': row['input_ids'], 'sampling_params': dict(params, max_new_tokens=1, temperature=1),
                    'return_logprob': True, 'logprob_start_len': -1,
                    'top_logprobs_num': 3, 'return_text_in_logprobs': False}
                params['custom_params'] = {'glm53_forced_decode_ids': list(ids)}
                rid = 'glm53-forced-reference-' + kind + '-' + row['label']
                body = {'rid': rid, 'input_ids': row['input_ids'], 'sampling_params': params,
                        'return_logprob': True, 'logprob_start_len': -1,
                        'top_logprobs_num': 3, 'return_text_in_logprobs': False}
                cases.append({'label': row['label'], 'body': body, 'unscored_ordinary_warm_body': warm,
                    'expected_output_ids': ids, 'full_vocab_logprob_id_range': [0, 154880] if kind == 'full' else None,
                    'expected_positions': {'EXTEND': [0], 'DECODE': list(range(1, len(ids)))},
                    'expected_request_sha256': hashlib.sha256(rid.encode()).hexdigest(),
                    'input_ids_sha256': hashlib.sha256(json.dumps(row['input_ids'], separators=(',', ':')).encode()).hexdigest()})
            groups.append(cases)
        assert [len(group) for group in groups] == ([1, 1, 4, 4] if kind == 'scores' else [1, 1, 4])
        value = {'status': 'PREPARED_FORCED_REFERENCE_NOT_RUN', 'source_trace_sha256': expected_sha,
            'vocab_size': 154880, 'groups': groups,
            'committed_outputs': 320 if kind == 'scores' else 24,
            'decode_outputs_after_prefill': 310 if kind == 'scores' else 18,
            'full_compare_positions': [1, 3] if kind == 'full' else [],
            'full_compare_budget': 12 if kind == 'full' else 0}
        path = a.out / (kind + '-requests.json')
        write(path, value)
        evidence[kind] = {'fixture_sha256': sha(path), 'source_trace_path': str(trace_path.resolve()),
                         'source_trace_sha256': expected_sha}
    paths = ['pkgs/sglang/glm53/patches/0061-glm53-forced-decode-reference.patch',
             'pkgs/sglang/glm53/tests/test-forced-decode-reference.py',
             'lib/bench/glm53-forced-decode-fixtures.py']
    (a.out / 'src').mkdir()
    import shutil
    inventory = {}
    for name in paths:
        source = Path(__file__).resolve() if name == 'lib/bench/glm53-forced-decode-fixtures.py' else proposal_root / name
        inventory[name] = {'path': str(source), 'sha256': sha(source)}
        dest = a.out / 'src' / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, dest)
    if a.expected_patch_sha:
        assert inventory[paths[0]]['sha256'] == a.expected_patch_sha, 'Corrected patch inventory changed'
    if a.expected_test_sha:
        assert inventory[paths[1]]['sha256'] == a.expected_test_sha, 'Corrected test inventory changed'
    source_paths = ['srt/sampling/sampling_batch_info.py', 'srt/layers/sampler.py',
                    'srt/model_executor/model_runner.py', 'srt/sampling/sampling_params.py',
                    'srt/managers/io_struct.py']
    installed = (a.source / 'srt/sampling/glm53_forced_decode_reference.py').is_file()
    if installed:
        source_paths.append('srt/sampling/glm53_forced_decode_reference.py')
    manifest = {'status': 'PREPARED_HOOK_INSTALLED_NOT_RUN' if installed else 'PREPARED_HOOK_NOT_INTEGRATED_NOT_RUN', 'fixtures': evidence,
        'installed_hook': installed,
        'source': str(a.source.resolve()), 'source_sha256': {name: sha(a.source / name) for name in source_paths},
        'proposal_sources_sha256': {name: row['sha256'] for name, row in inventory.items()},
        'proposal_source_paths': {name: row['path'] for name, row in inventory.items()},
        'warm_semantics': 'Original quality helper: ordinary T1/.95 one-output prefix warm, raw logprobs/top3 requested; no full vocabulary and no forced IDs.',
        'required_env': {'SGLANG_GLM53_FORCE_DECODE_REFERENCE': '1'},
        'preconditions': ['Parent-reviewed runtime containing0061; plain only, no draft/DLLM/grammar/logit bias/custom processor.',
            'Use original matched plain settings; collect under inherited exclusive lease with production restoration.',
            'Full requests append token_ids_logprob=list(range(154880)); ordinary warm requests carry no forced-ID parameter.',
            'Output IDs must equal every prescribed ID; raw output logprobs/top3/full-vector rows align to the forced ID.',
            'Per-step all-rank GLM53_FORCED_DECODE records must show EXTEND0 and nonzero DECODE positions, including C4.',
            'Forced-reference generation follows prescribed IDs; it does not draw from or qualify the target sampling law.']}
    write(a.out / 'manifest.json', manifest)
    print(json.dumps({'status': manifest['status'], 'path': str(a.out.resolve()), 'manifest_sha256': sha(a.out / 'manifest.json')}))


if __name__ == '__main__':
    main()
