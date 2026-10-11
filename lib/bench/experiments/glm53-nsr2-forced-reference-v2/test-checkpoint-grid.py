#!/usr/bin/env python3
"""Exact existing static checkpoint fixture subset; CPU slot metadata only."""
import ast
import hashlib
from pathlib import Path
import sys


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def qualify(runtime, baseline, fixture, profile):
    runtime, baseline, fixture = map(Path, (runtime, baseline, fixture))
    selected = profile['checkpoint_grid_fix']
    assert not sys.flags.optimize
    assert sha(fixture) == selected['cpu_fixture_sha256']
    assert sha(Path(__file__)) == selected['cpu_test_sha256']
    roots = {}
    trees = []
    for phase, root in (('baseline', baseline), ('candidate', runtime)):
        matches = list(root.glob('lib/python*/site-packages/sglang/srt'))
        assert len(matches) == 1
        roots[phase] = matches[0]
        path = matches[0] / 'managers/schedule_batch.py'
        assert sha(path) == selected[('baseline' if phase == 'baseline' else 'patched') + '_source_sha256']
        tree = ast.parse(path.read_text())
        methods = [n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)
                   and n.name == '_mamba_radix_cache_v2_req_prepare_for_extend']
        assert len(methods) == 1
        methods[0].body = [ast.Pass()]
        trees.append(tree)
    assert ast.dump(trees[0], include_attributes=False) == ast.dump(trees[1], include_attributes=False)
    # Select exact definitions before the original adaptive-inclusive rows.
    # NSR2 has no0020: do not run or claim that original full adaptive suite.
    tree = ast.parse(fixture.read_text())
    nodes = []
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == 'rows' for t in node.targets):
            break
        nodes.append(node)
    nodes.append(next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'boundary_case'))
    module = ast.Module(body=nodes, type_ignores=[])
    fixture_ast_sha = hashlib.sha256(ast.dump(module, include_attributes=False).encode()).hexdigest()
    original_argv = sys.argv
    ns = {'__file__': str(fixture)}
    try:
        sys.argv = [str(fixture), '--runtime-root', str(baseline)]
        exec(compile(ast.fix_missing_locations(module), str(fixture), 'exec'), ns)
    finally:
        sys.argv = original_argv
    assert not ns['torch'].cuda.is_initialized()
    cases, boundaries, inventory = [], [], {}
    for phase in ('baseline', 'candidate'):
        ns['ROOT'] = roots[phase]
        ns['corrected'] = phase == 'candidate'
        ns['inventory'].clear()
        for finished in (True, False):
            for label, kwargs in (
                ('offgrid_no_branch', {'branch': None}),
                ('offgrid_valid_branch', {'branch': 1024}),
                ('aligned_1024', {'branch': None, 'prefix': 0, 'length': 1024, 'expected_depth': 1024}),
                ('non_GLM_preserved', {'branch': None, 'model_type': 'qwen3_5_moe_text'}),
            ):
                row = ns['check'](adaptive=False, finished_mode=finished, **kwargs)
                cases.append({'phase': phase, 'control': label, **row})
            if phase == 'candidate':
                row = ns['check'](False, None, finished, prefix=576, length=448, expected_depth=1024)
                assert row['marker'] == 1024 and row['checkpoint_depth_matches_key']
                cases.append({'phase': phase, 'control': 'short_crossing_insert', **row})
        for model, prefix, length, expected in (
            ('glm5_next_text', 576, 448, (True, 1024, 1024) if phase == 'candidate' else (False, -1, None)),
            ('glm5_next_text', 1024, 1024, (True, 2048, 2048)),
            ('qwen3_5_moe_text', 576, 448, (False, -1, None)),
        ):
            row = ns['boundary_case'](model, False, prefix, length)
            assert (row['mask'], row['marker'], row['depth']) == expected
            boundaries.append({'phase': phase, **row})
        inventory[phase] = dict(ns['inventory'])
    for mode in ('finished_clone', 'unfinished_donate'):
        pair = [r for r in cases if r['control'] == 'non_GLM_preserved' and r['mode'] == mode]
        assert len(pair) == 2
        assert {k:v for k,v in pair[0].items() if k != 'phase'} == {k:v for k,v in pair[1].items() if k != 'phase'}
    negative = []
    for prefix, length, branch in ((575, 449, None), (576, 2048, 1536)):
        try:
            ns['boundary_case']('glm5_next_text', False, prefix, length, branch)
        except AssertionError:
            negative.append({'prefix': prefix, 'extend': length, 'branch': branch, 'rejected': True})
        else:
            raise AssertionError('UNSUPPORTED_SNAPSHOT_GEOMETRY_ACCEPTED')
    assert not ns['torch'].cuda.is_initialized()
    return {'enabled': True, 'status': 'PASS_STATIC_ACTUAL_METHOD_METADATA_CONTROLS',
        'cases': cases, 'boundary_cases': boundaries, 'negative_controls': negative,
        'counts': {'insert': len(cases), 'boundary': len(boundaries), 'negative': len(negative)},
        'actual_method_source_inventory': inventory, 'selected_fixture_AST_sha256': fixture_ast_sha,
        'outside_checkpoint_method_AST_unchanged': True, 'gpu_initialized': False,
        'scope': 'Actual source bodies with synthetic CPU request/pool; insert intercepted before persistent effects. Grid1024 fixture, not live grid/state/bridge-trigger/kernel/numerical evidence. Non-GLM legacy mismatch deliberately preserved.'}
