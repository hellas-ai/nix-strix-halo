#!/usr/bin/env python3
"""CPU-only frozen-ID integrity, selection and law preparation regression tests."""
import argparse
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import shutil
import tempfile
from types import SimpleNamespace
from unittest.mock import patch
import urllib.request

path = Path(__file__).with_name('glm53-quality-fixtures.py')
spec = importlib.util.spec_from_file_location('fixtures', path)
fixtures = importlib.util.module_from_spec(spec)
spec.loader.exec_module(fixtures)
quality = fixtures.quality_module()


def fails(function):
    try:
        function()
    except (AssertionError, KeyError):
        return
    raise AssertionError('Invalid fixture/coverage accepted')


def run(plan_dir):
    plan = json.loads((plan_dir / 'plan.json').read_bytes())
    for name, meta in plan['files'].items():
        assert hashlib.sha256((plan_dir / name).read_bytes()).hexdigest() == meta['sha256']
    score = json.loads((plan_dir / 'score-ids.json').read_bytes())
    full = json.loads((plan_dir / 'full-ids.json').read_bytes())
    screen = json.loads((plan_dir / 'anchor-screen-ids.json').read_bytes())
    assert [len(group) for group in score['groups']] == [1, 1, 4, 4]
    assert sum(row['max_new_tokens'] for row in quality.load_rows(score)) == 320
    assert sum(row['max_new_tokens'] - 1 for row in quality.load_rows(score)) == 310
    assert all(2048 < len(row['input_ids']) < 16384 for row in quality.load_rows(score))
    assert sum(row['max_new_tokens'] for row in quality.load_rows(full)) == 24
    assert len(screen['groups']) == 32 and all(len(group) == 1 for group in screen['groups'])
    assert all(len(row['input_ids']) == 1025 and row['max_new_tokens'] == 2 for row in quality.load_rows(screen))
    assert plan['draw_budget']['c1_seconds'] + plan['draw_budget']['c4_seconds'] == 450
    assert plan['required_arm']['SGLANG_GLM53_ADAPTIVE_PREFILL'] == plan['required_arm']['SGLANG_GLM53_INDEXER_16K_GRAPH'] == '0'
    with tempfile.TemporaryDirectory() as directory:
        directory = Path(directory)
        source_rows = quality.load_rows(screen)
        rows = []
        for index, row in enumerate(source_rows):
            rows.append({'label': row['label'], 'input_ids': row['input_ids'], 'output_ids': [0, 1],
                'sampling_params': quality.sampling(row),
                'output_logprobs': [math.log(.99 if index % 2 == 0 else .5), math.log(.28)],
                'output_top_logprobs': [[(math.log(.99), 0)], [(math.log(.5), 0)]]})
        trace = {'server': {'speculative_algorithm': None}, 'groups': [[row] for row in rows]}
        trace_path = directory / 'screen.json'
        fixtures.save(trace_path, trace)
        selection_dir = directory / 'selected'
        selection_dir.mkdir()
        args = SimpleNamespace(plan=plan_dir, trace=trace_path, out=selection_dir)
        fixtures.select(args)
        selection = json.loads((selection_dir / 'selection.json').read_bytes())
        assert [row['label'] for row in selection['anchors']] == ['anchor-00', 'anchor-02', 'anchor-04', 'anchor-06']
        assert selection['status'] == 'FROZEN_BEFORE_CANDIDATE'
        confirm = json.loads((selection_dir / 'confirm-ids.json').read_bytes())
        assert [len(group) for group in confirm['groups']] == [1, 4]
        for index, row in enumerate(rows):
            row['output_logprobs'][0] = math.log(.99 if index < 3 else .5)
        fixtures.save(trace_path, trace)
        bad_dir = directory / 'bad-selected'
        bad_dir.mkdir()
        fails(lambda: fixtures.select(SimpleNamespace(plan=plan_dir, trace=trace_path, out=bad_dir)))
        rows[0]['input_ids'] = [42] * 1025
        fixtures.save(trace_path, trace)
        fails(lambda: fixtures.select(SimpleNamespace(plan=plan_dir, trace=trace_path, out=bad_dir)))
        # Exercise actual-vocabulary law preparation once, with tiny positive
        # tail probabilities and a stable cutoff. No model logits are claimed.
        vocab = 154880
        tail = 1e-5 / (vocab - 4)
        first = [math.log(value) for value in [.99, .005, .003, .00199]] + [math.log(tail)] * (vocab - 4)
        second = [math.log(value) for value in [.5, .28, .18, .03999]] + [math.log(tail)] * (vocab - 4)
        groups = []
        for group_index, group in enumerate(confirm['groups']):
            converted = []
            for row in group:
                width = 4 if group_index == 0 else 2
                hist = [0] * (width + 1)
                hist[width] = 1
                converted.append({**row, 'output_ids': [0, 1], 'sampling_params': quality.sampling(row),
                    'output_vocab_logprobs': [first, second],
                    'spec': {'spec_verify_ct': 1, 'spec_num_correct_drafts': 0,
                        'spec_num_proposed_drafts': width - 1, 'spec_cap_lens_histogram': hist,
                        'spec_accept_rate': 0}})
            groups.append(converted)
        native = {'server': {'speculative_algorithm': 'EAGLE', 'speculative_use_rejection_sampling': True},
            'vocab_size': vocab, 'groups': groups}
        native_path = directory / 'confirm.json'
        fixtures.save(native_path, native)
        laws_dir = directory / 'laws'
        laws_dir.mkdir()
        fixtures.laws(SimpleNamespace(selection=selection_dir, trace=native_path, out=laws_dir))
        report = json.loads((laws_dir / 'law-manifest.json').read_bytes())
        assert report['status'] == 'FROZEN_REFERENCE_LAWS'
        assert len(json.loads((laws_dir / 'c4-laws.json').read_bytes())['cases']) == 4
        native['groups'][0][0]['spec']['spec_num_proposed_drafts'] = 0
        fixtures.save(native_path, native)
        bad_laws = directory / 'bad-laws'
        bad_laws.mkdir()
        fails(lambda: fixtures.laws(SimpleNamespace(selection=selection_dir, trace=native_path, out=bad_laws)))
        assert not (bad_laws / 'law-manifest.json').exists()
    print('PASS: frozen file hashes and budgets, exact ID geometry, deterministic plain-only anchor selection, missing-anchor/ID failure, full-vocabulary law freeze and zero-proposal rejection; no HTTP/GPU')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--plan', type=Path, required=True)
    args = parser.parse_args()
    with patch.object(urllib.request, 'urlopen', side_effect=AssertionError('Offline fixture preparation must not use HTTP')):
        run(args.plan)
