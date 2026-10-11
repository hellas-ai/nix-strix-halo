#!/usr/bin/env python3
"""Installed CPU/source gate; explicit dependencies work as standalone Nix files."""
import argparse
from array import array
import hashlib
import importlib.machinery
import importlib.util
from contextlib import redirect_stdout
import io
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
from unittest.mock import patch

sys.dont_write_bytecode = True


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def forbidden(*args, **kwargs):
    raise AssertionError('GPU_INITIALIZATION_SELECTION_OR_SYNC_FORBIDDEN')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--runtime', type=Path, required=True)
    p.add_argument('--baseline', type=Path, required=True)
    p.add_argument('--profile', type=Path, required=True)
    p.add_argument('--auditor', type=Path, required=True)
    p.add_argument('--patch', type=Path, required=True)
    p.add_argument('--reviewed-test', type=Path, required=True)
    p.add_argument('--admission-fix', action='store_true')
    p.add_argument('--admission-patch', type=Path)
    p.add_argument('--admission-test', type=Path)
    p.add_argument('--checkpoint-grid-fix', action='store_true')
    p.add_argument('--checkpoint-grid-patch', type=Path)
    p.add_argument('--checkpoint-grid-test', type=Path)
    p.add_argument('--checkpoint-fixture', type=Path)
    p.add_argument('--cache-depth-diagnostic', action='store_true')
    p.add_argument('--cache-depth-patch', type=Path)
    p.add_argument('--cache-depth-test', type=Path)
    p.add_argument('--out', type=Path, required=True)
    a = p.parse_args()
    audit = load(a.auditor, 'installed_nsr2_source_correspondence')
    profile = json.loads(a.profile.read_bytes())
    audit.check(audit.digest(a.patch.read_bytes()) == profile['patch_sha256'], 'PATCH_CHANGED')
    audit.check(audit.digest(a.reviewed_test.read_bytes()) == profile['reviewed_test_sha256'],
                'REVIEWED_TEST_CHANGED')
    audit.admission_inputs(profile, a.admission_fix, a.admission_patch)
    audit.checkpoint_inputs(profile, a.checkpoint_grid_fix, a.checkpoint_grid_patch)
    audit.diagnostic_inputs(profile, a.cache_depth_diagnostic, a.cache_depth_patch)
    if a.admission_fix:
        audit.check(a.admission_test is not None and audit.digest(a.admission_test.read_bytes()) ==
                    profile['admission_fix']['cpu_test_sha256'], 'ADMISSION_CPU_TEST_CHANGED_OR_MISSING')
    else:
        audit.check(a.admission_test is None, 'ADMISSION_CPU_TEST_WITH_OPTION_OFF')
    if a.checkpoint_grid_fix:
        for path, pin in ((a.checkpoint_grid_test, 'cpu_test_sha256'), (a.checkpoint_fixture, 'cpu_fixture_sha256')):
            audit.check(path is not None and audit.digest(path.read_bytes()) == profile['checkpoint_grid_fix'][pin],
                        'CHECKPOINT_CPU_SOURCE_CHANGED_OR_MISSING')
    else:
        audit.check(a.checkpoint_grid_test is None and a.checkpoint_fixture is None,
                    'CHECKPOINT_CPU_SOURCE_WITH_OPTION_OFF')
    if a.cache_depth_diagnostic:
        audit.check(a.cache_depth_test is not None and audit.digest(a.cache_depth_test.read_bytes()) ==
                    profile['cache_depth_diagnostic']['cpu_test_sha256'], 'DIAGNOSTIC_CPU_SOURCE_CHANGED_OR_MISSING')
    else:
        audit.check(a.cache_depth_test is None, 'DIAGNOSTIC_CPU_SOURCE_WITH_OPTION_OFF')
    correspondence = audit.correspondence(a.baseline, a.runtime, profile, a.admission_fix, a.checkpoint_grid_fix,
                                         a.cache_depth_diagnostic)
    source = a.runtime / audit.SITE / 'sglang'
    # Probe the real wrapper's module resolution without initializing the model.
    spec = importlib.machinery.PathFinder.find_spec('sglang', sys.path)
    audit.check(spec is not None and spec.origin == str(source / '__init__.py'),
                'WRAPPER_IMPORTS_OLD_OR_DIFFERENT_PACKAGE')
    audit.check(str(a.baseline / audit.SITE) not in sys.path,
                'OLD_BASELINE_MODULE_PATH_RETAINED')
    audit.check(Path(sys.executable).resolve() == Path(profile['python']['path']).resolve(),
                'INTERPRETER_CHANGED')
    audit.check(audit.digest(Path(sys.executable).read_bytes()) == profile['python']['sha256'],
                'INTERPRETER_BYTES_CHANGED')
    audit.check(os.environ.get('SGLANG_CACHE_NUMERICS_ID') == str(a.runtime),
                'CACHE_BUILD_ID_IS_OLD_PACKAGE')
    os.environ.update(ROCR_VISIBLE_DEVICES='', HIP_VISIBLE_DEVICES='', CUDA_VISIBLE_DEVICES='')
    import torch
    assert not torch.cuda.is_initialized()
    with patch.object(torch.cuda, '_lazy_init', forbidden), \
         patch.object(torch.cuda, 'init', forbidden), \
         patch.object(torch.cuda, 'set_device', forbidden), \
         patch.object(torch.cuda, 'synchronize', forbidden), \
         patch.object(torch._C, '_cuda_init', forbidden):
        reviewed = load(a.reviewed_test, 'installed_nsr2_actual0061_CPU')
        reviewed.qualify(source)
        with patch.dict(os.environ, {'SGLANG_GLM53_FORCE_DECODE_REFERENCE': '1'}):
            reference = reviewed.load(source / audit.ADDED.removeprefix('sglang/'),
                                      'installed_nsr2_C3_CPU')
        cls = reviewed.actual_batch_class(source, reference)
        requests = [reviewed.req([2, 1, 0, 2], prompt=n, rid='C3-' + str(i))
                    for i, n in enumerate((14500, 7586, 7586))]
        for req in requests:
            req.origin_input_ids = array('i', req.origin_input_ids)
        view = reviewed.batch(cls, requests).copy_for_forward()
        selected = reference.prepare_reference(reviewed.runner(),
            reviewed.forward(view, 'DECODE', [14501, 7587, 7587]))
        assert selected['raw_batch_size'] == 3
        assert [(r['row'], r['position'], r['seq_len'], r['token_id']) for r in selected['rows']] \
            == [(0, 1, 14501, 1), (1, 1, 7587, 1), (2, 1, 7587, 1)]
        raw = reference.capture_raw_logprobs(torch.tensor([[.1, .3, .5]] * 3), selected)
        ordinary = torch.zeros(3, dtype=torch.long)
        with patch.object(reference.logger, 'info'):
            reference.commit_reference(ordinary, raw, selected)
        assert ordinary.tolist() == [1, 1, 1]
        reviewed.fails(lambda: reference.capture_raw_logprobs(torch.ones(3, 3),
                                                             dict(selected, raw_batch_size=4)))
        for mode in ('TARGET_VERIFY', 'DRAFT_EXTEND'):
            reviewed.fails(lambda mode=mode: reference.prepare_reference(reviewed.runner(),
                reviewed.forward(view, mode, [14501, 7587, 7587])))
        if a.admission_fix:
            admission = load(a.admission_test, 'installed_nsr2_actual_admission_CPU')
            with patch.object(sys, 'argv', [str(a.admission_test), '--source', str(source)]):
                admission.main()
        if a.checkpoint_grid_fix:
            checkpoint = load(a.checkpoint_grid_test, 'installed_nsr2_actual_checkpoint_CPU')
            checkpoint_result = checkpoint.qualify(a.runtime, a.baseline, a.checkpoint_fixture, profile)
        if a.cache_depth_diagnostic:
            # Execute the unchanged reviewed diagnostic CPU fixture against
            # this installed package, under the existing CUDA-init guards.
            with tempfile.TemporaryDirectory(prefix='nsr2-installed-diagnostic-CPU-') as tmp:
                out = Path(tmp) / 'diagnostic.json'
                with patch.object(sys, 'argv', [str(a.cache_depth_test), '--runtime-root', str(a.runtime), '--out', str(out)]), \
                     redirect_stdout(io.StringIO()):
                    load(a.cache_depth_test, 'installed_nsr2_cache_depth_actual_CPU')
                diagnostic_result = json.loads(out.read_bytes())
                assert diagnostic_result['status'] == 'PASS' and diagnostic_result['gpu_initialized'] is False
                assert len(diagnostic_result['cases']) == 13 and len(diagnostic_result['guarded_actual_call_sites']) == 4
        assert not torch.cuda.is_initialized()
    # Reverse installed bytes, not a guessed baseline generated by a mock.
    with tempfile.TemporaryDirectory(prefix='nsr2-installed-reverse-CPU-') as tmp:
        root = Path(tmp)
        for name in (*audit.changed_sources(a.admission_fix, a.checkpoint_grid_fix, a.cache_depth_diagnostic),
                     *audit.added_sources(a.cache_depth_diagnostic)):
            dest = root / audit.SITE / name
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(a.runtime / audit.SITE / name, dest)
        if a.admission_fix:
            audit.exact_admission_patch(root, a.admission_patch, profile, reverse=True)
        if a.checkpoint_grid_fix:
            audit.exact_checkpoint_patch(root, a.checkpoint_grid_patch, profile, reverse=True)
        if a.cache_depth_diagnostic:
            audit.exact_diagnostic_patch(root, a.cache_depth_patch, profile, reverse=True)
        audit.exact_patch(root, a.patch, reverse=True)
        assert all(not (root / audit.SITE / name).exists() for name in audit.added_sources(a.cache_depth_diagnostic))
        for name in audit.changed_sources(a.admission_fix, a.checkpoint_grid_fix, a.cache_depth_diagnostic):
            assert (root / audit.SITE / name).read_bytes() == (a.baseline / audit.SITE / name).read_bytes()
    value = dict(schema='GLM53_NSR2_FORCED_REFERENCE_INSTALLED_CPU_V1',
        status='PASS_INSTALLED_ACTUAL_METHOD_AND_EXACT_NSR2_SOURCE_CPU',
        source_mode='installed store-overlay candidate',
        runtime=str(a.runtime), baseline=str(a.baseline),
        correspondence=correspondence,
        wrapper_module_origin=spec.origin, interpreter=str(Path(sys.executable).resolve()),
        wrapper_cache_numerics_id=os.environ['SGLANG_CACHE_NUMERICS_ID'],
        groups=['complete baseline/package source, binary and wrapper byte closure',
            'actual wrapper module origin, interpreter and cache identity',
            'exact installed hooks reversed to production nsr2',
            'actual constructor/filter/merge/copy and sampler raw/ordinary/force/gather/sync order',
            'actual runner CPU positions and inactive legacy API',
            'real three-array-origin rows and speculative/padded-logits refusals'],
        source_sha256={name: hashlib.sha256(path.read_bytes()).hexdigest() for name, path in
            {'test': Path(__file__), 'auditor': a.auditor, 'profile': a.profile,
             'patch': a.patch, 'reviewed_test': a.reviewed_test}.items()},
        no_model_graph_padding_numerical_or_sampling_law_qualification=True,
        GPU_initialization_selection_sync_forbidden=True)
    if a.admission_fix:
        value['admission_fix'] = {'enabled': True,
            'scheduler_exact_reverse_to_baseline': True,
            'existing_actual_source_C3_to_C4_regression': True}
        value['groups'].extend(['exact0053 scheduler reversal to NSR2',
                               'actual installed admission/pool/PP/beam/chunk regression'])
        value['source_sha256'].update(admission_patch=audit.digest(a.admission_patch.read_bytes()),
                                      admission_test=audit.digest(a.admission_test.read_bytes()))
    if a.checkpoint_grid_fix:
        value['checkpoint_grid_fix'] = checkpoint_result
        value['groups'].append('actual installed GLM absolute-grid and preserved non-GLM static cache metadata')
        value['source_sha256'].update(checkpoint_patch=audit.digest(a.checkpoint_grid_patch.read_bytes()),
            checkpoint_test=audit.digest(a.checkpoint_grid_test.read_bytes()),
            checkpoint_fixture=audit.digest(a.checkpoint_fixture.read_bytes()))
    if a.cache_depth_diagnostic:
        value['cache_depth_diagnostic'] = {'enabled': True, 'installed_actual_CPU': diagnostic_result}
        value['groups'].append('existing0060 actual flag/callsite/finished/unfinished/empty diagnostic CPU controls')
        value['source_sha256'].update(cache_depth_patch=audit.digest(a.cache_depth_patch.read_bytes()),
                                      cache_depth_test=audit.digest(a.cache_depth_test.read_bytes()))
    with a.out.open('x') as stream:
        json.dump(value, stream, sort_keys=True, indent=2, allow_nan=False)
        stream.write('\n')
    print(json.dumps({'status': value['status'], 'out': str(a.out)}))


if __name__ == '__main__':
    main()
