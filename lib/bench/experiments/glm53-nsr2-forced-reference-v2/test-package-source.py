#!/usr/bin/env python3
"""Small exact correspondence policy fixtures; not installed/native evidence."""
import argparse
from contextlib import redirect_stdout
import importlib.util
import io
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from unittest.mock import patch
sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
HISTORICAL_AUDITOR = '88cc102753f027c9b09bf7067474f8105af0cdd0b4b0c30edf26f00fc56af90d'
HISTORICAL_COMMIT = 'e8bdcf335cefd8dfc954ef0dce43ae989fbf48b8'
BASELINE_CANDIDATE = Path('/nix/store/ajv2h3162fr88r4cwp15hhfszk18g00l-sglang-rocm-gfx1151-nsr2-forced-reference-0.5.20')

def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m); return m

def fails(fn):
    try: fn()
    except (ValueError, KeyError): return
    raise AssertionError('NEGATIVE_ACCEPTED')

def main():
    p = argparse.ArgumentParser(); p.add_argument('--out', type=Path, required=True); a = p.parse_args()
    m = load(HERE / 'package-source.py', 'nsr2_overlay_policy_CPU')
    real = json.loads((HERE / 'profile.json').read_bytes())
    rows = m.baseline(Path(real['baseline_runtime']), real)
    assert len(rows) == 12088 and real['baseline_python_files'] == 3729
    assert len(real['wrappers']) == 12 and len(real['stale_hook_bytecode']) == 6
    admission_patch = HERE.parents[3] / 'pkgs/sglang/glm53/patches/0053-glm53-chunked-owned-row-admission.patch'
    admission_test = HERE.parents[1] / 'test-glm53-chunked-admission.py'
    m.admission_inputs(real, True, admission_patch)
    assert m.digest(admission_test.read_bytes()) == real['admission_fix']['cpu_test_sha256']
    assert m.changed_sources() == m.CHANGED
    assert m.changed_sources(True) == (*m.CHANGED, m.ADMISSION_SOURCE)
    for option in (None, 0, 1, 'true'):
        fails(lambda option=option: m.changed_sources(option))
    fails(lambda: m.admission_inputs(real, False, admission_patch))
    fails(lambda: m.admission_inputs(real, True, None))
    checkpoint_patch = HERE / '0039-nsr2-absolute-checkpoint-grid.patch'
    checkpoint_test = HERE / 'test-checkpoint-grid.py'
    checkpoint_fixture = HERE.parents[1] / 'glm53-checkpoint-grid-cpu.py'
    m.checkpoint_inputs(real, True, checkpoint_patch)
    assert m.digest(checkpoint_test.read_bytes()) == real['checkpoint_grid_fix']['cpu_test_sha256']
    assert m.digest(checkpoint_fixture.read_bytes()) == real['checkpoint_grid_fix']['cpu_fixture_sha256']
    assert m.changed_sources(False, True) == (*m.CHANGED, m.CHECKPOINT_SOURCE)
    assert m.changed_sources(True, True) == (*m.CHANGED, m.ADMISSION_SOURCE, m.CHECKPOINT_SOURCE)
    for option in (None, 0, 1, 'true'):
        fails(lambda option=option: m.changed_sources(False, option))
    fails(lambda: m.checkpoint_inputs(real, False, checkpoint_patch))
    fails(lambda: m.checkpoint_inputs(real, True, None))
    diagnostic_patch = HERE.parents[3] / 'pkgs/sglang/glm53/patches/0060-glm53-cache-depth-diagnostic.patch'
    diagnostic_test = HERE.parents[1] / 'glm53-cache-depth-diagnostic-cpu.py'
    m.diagnostic_inputs(real, True, diagnostic_patch)
    assert m.digest(diagnostic_test.read_bytes()) == real['cache_depth_diagnostic']['cpu_test_sha256']
    for option in (None, 0, 1, 'true'):
        fails(lambda option=option: m.changed_sources(False, False, option))
    fails(lambda: m.diagnostic_inputs(real, False, diagnostic_patch))
    fails(lambda: m.diagnostic_inputs(real, True, None))
    nix_bindings = []
    for admission, checkpoint, diagnostic in ((a,c,d) for a in (False,True) for c in (False,True) for d in (False,True)):
        expr = 'import ' + str(HERE / 'default.nix') + ''' {
            python3 = "/CPU/python"; patch = "/CPU/patch";
            runCommand = name: attrs: script: { inherit name script;
                inherit (attrs.passthru) admissionFix checkpointGridFix cacheDepthDiagnostic; };
            admissionFix = ''' + str(admission).lower() + '; checkpointGridFix = ' + str(checkpoint).lower() + \
            '; cacheDepthDiagnostic = ' + str(diagnostic).lower() + '; }'
        evaluated = subprocess.run(['nix-instantiate','--eval','--strict','--json','--expr',expr],
            capture_output=True, text=True, check=True)
        binding = json.loads(evaluated.stdout)
        assert binding['admissionFix'] is admission and binding['checkpointGridFix'] is checkpoint
        assert ('--admission-fix' in binding['script']) is admission
        assert ('--checkpoint-grid-fix' in binding['script']) is checkpoint
        assert ('--checkpoint-fixture' in binding['script']) is checkpoint
        assert binding['cacheDepthDiagnostic'] is diagnostic
        assert ('--cache-depth-diagnostic' in binding['script']) is diagnostic
        assert ('--cache-depth-test' in binding['script']) is diagnostic
        assert binding['name'] == 'sglang-rocm-gfx1151-nsr2-forced-reference' + \
            ('-admission' if admission else '') + ('-checkpoint-grid' if checkpoint else '') + \
            ('-cache-depth' if diagnostic else '') + '-0.5.20'
        nix_bindings.append({k:binding[k] for k in ('name','admissionFix','checkpointGridFix','cacheDepthDiagnostic')})
    with tempfile.TemporaryDirectory(prefix='nsr2-overlay-policy-CPU-') as tmp:
        root = Path(tmp); base = root / 'base'; base.mkdir(); candidate = root / 'candidate'
        # Construct actual source overlays (not Nix builds), preserving all
        # installed binaries. Exercise each independent checkpoint selection
        # through its actual rewritten wrapper and installed CPU entrypoint.
        checkpoint_overlays = []
        diagnostic_overlays = []
        baseline = Path(real['baseline_runtime'])
        forced_patch = HERE.parent / 'glm53-nsr2-forced-reference-v1/assets/0061.patch'
        reviewed_test = forced_patch.parent / 'reviewed-test.py'
        historical = subprocess.check_output(['git','show','8337a737:' +
            'lib/bench/experiments/glm53-nsr2-forced-reference-v2/package-source.py'], cwd=HERE)
        assert m.digest(historical) == '09b385f22dd04e548005d9dd69f8a7f53057f5f02b6e156bfbd0a1222ceba387'
        previous = root / 'checkpoint-policy.py'; previous.write_bytes(historical)
        previous_policy = load(previous, 'previous_checkpoint_policy_CPU')
        for admission in (False, True):
            selected = root / ('actual-checkpoint-admission' if admission else 'actual-checkpoint')
            closure = m.construct(baseline, selected, forced_patch, real, admission,
                admission_patch if admission else None, True, checkpoint_patch)
            assert len(closure['changed_python_files']) == 4 + int(admission)
            assert len(closure['removed_stale_hook_bytecode']) == 8 + 2 * int(admission)
            assert closure['checkpoint_grid_fix']['enabled'] is True
            assert closure == previous_policy.correspondence(baseline, selected, real, admission, True)
            assert m.digest((selected / m.SITE / m.ADMISSION_SOURCE).read_bytes()) == \
                real['admission_fix']['patched_source_sha256' if admission else 'baseline_source_sha256']
            installed_out = root / ('installed-both.json' if admission else 'installed-checkpoint.json')
            cmd = [str(selected / 'bin/sglang-python'), str(HERE / 'test-installed.py'),
                '--runtime', str(selected), '--baseline', str(baseline), '--profile', str(HERE / 'profile.json'),
                '--auditor', str(HERE / 'package-source.py'), '--patch', str(forced_patch),
                '--reviewed-test', str(reviewed_test), '--checkpoint-grid-fix',
                '--checkpoint-grid-patch', str(checkpoint_patch), '--checkpoint-grid-test', str(checkpoint_test),
                '--checkpoint-fixture', str(checkpoint_fixture), '--out', str(installed_out)]
            if admission:
                cmd += ['--admission-fix', '--admission-patch', str(admission_patch), '--admission-test', str(admission_test)]
            from os import environ
            execution = subprocess.run(cmd, capture_output=True, text=True,
                env={**environ, 'PYTHONDONTWRITEBYTECODE':'1', 'NIX_PYTHONPATH':'', 'PYTHONPATH':'',
                     'ROCP_TOOL_LIBRARIES':'', 'HIP_VISIBLE_DEVICES':'', 'ROCR_VISIBLE_DEVICES':'',
                     'CUDA_VISIBLE_DEVICES':'', 'OMP_NUM_THREADS':'1'}, timeout=180)
            assert execution.returncode == 0, execution.stderr
            installed = json.loads(installed_out.read_bytes())
            assert installed['checkpoint_grid_fix']['counts'] == {'insert':18,'boundary':6,'negative':2}
            assert installed['checkpoint_grid_fix']['gpu_initialized'] is False
            assert ('admission_fix' in installed) is admission
            fails(lambda: m.correspondence(baseline, selected, real, admission, False))
            schedule = selected / m.SITE / m.CHECKPOINT_SOURCE
            saved = schedule.read_bytes(); schedule.write_bytes(saved + b'\n')
            fails(lambda: m.correspondence(baseline, selected, real, admission, True))
            schedule.write_bytes(saved)
            stale = selected / real['checkpoint_grid_fix']['stale_bytecode'][0]
            stale.write_bytes(b'stale')
            fails(lambda: m.correspondence(baseline, selected, real, admission, True)); stale.unlink()
            checkpoint_overlays.append({'admission_fix':admission, 'correspondence':closure,
                'installed_CPU':installed, 'installed_CPU_exit':execution.returncode})
        # Actual matched diagnostic packages: admission on, grid off/on.
        for checkpoint in (False, True):
            selected = root / ('actual-diagnostic-grid' if checkpoint else 'actual-diagnostic')
            closure = m.construct(baseline, selected, forced_patch, real, True, admission_patch,
                checkpoint, checkpoint_patch if checkpoint else None, True, diagnostic_patch)
            assert len(closure['changed_python_files']) == 6 + int(checkpoint)
            assert len(closure['added_python_files']) == 2
            assert len(closure['removed_stale_hook_bytecode']) == 12 + 2 * int(checkpoint)
            assert closure['cache_depth_diagnostic']['enabled'] is True
            installed_out = root / ('diagnostic-grid.json' if checkpoint else 'diagnostic.json')
            cmd = [str(selected / 'bin/sglang-python'), str(HERE / 'test-installed.py'),
                '--runtime', str(selected), '--baseline', str(baseline), '--profile', str(HERE / 'profile.json'),
                '--auditor', str(HERE / 'package-source.py'), '--patch', str(forced_patch),
                '--reviewed-test', str(reviewed_test), '--admission-fix', '--admission-patch', str(admission_patch),
                '--admission-test', str(admission_test), '--cache-depth-diagnostic',
                '--cache-depth-patch', str(diagnostic_patch), '--cache-depth-test', str(diagnostic_test),
                '--out', str(installed_out)]
            if checkpoint:
                cmd += ['--checkpoint-grid-fix', '--checkpoint-grid-patch', str(checkpoint_patch),
                        '--checkpoint-grid-test', str(checkpoint_test), '--checkpoint-fixture', str(checkpoint_fixture)]
            execution = subprocess.run(cmd, capture_output=True, text=True,
                env={**environ, 'PYTHONDONTWRITEBYTECODE':'1', 'NIX_PYTHONPATH':'', 'PYTHONPATH':'',
                     'ROCP_TOOL_LIBRARIES':'', 'HIP_VISIBLE_DEVICES':'', 'ROCR_VISIBLE_DEVICES':'',
                     'CUDA_VISIBLE_DEVICES':'', 'OMP_NUM_THREADS':'1'}, timeout=180)
            assert execution.returncode == 0, execution.stderr
            installed = json.loads(installed_out.read_bytes())
            actual = installed['cache_depth_diagnostic']['installed_actual_CPU']
            assert actual['status'] == 'PASS' and actual['gpu_initialized'] is False and len(actual['cases']) == 13
            # All pre-existing source receipts/fields retain exact policy
            # semantics when diagnostic is off, including combined grid.
            off = root / ('actual-checkpoint-admission' if checkpoint else 'actual-admission-policy')
            if not checkpoint:
                m.construct(baseline, off, forced_patch, real, True, admission_patch)
            assert m.correspondence(baseline, off, real, True, checkpoint) == \
                previous_policy.correspondence(baseline, off, real, True, checkpoint)
            fails(lambda: m.correspondence(baseline, selected, real, True, checkpoint, False))
            helper = selected / m.SITE / m.DIAGNOSTIC_ADDED
            saved = helper.read_bytes(); helper.write_bytes(saved + b'\n')
            fails(lambda: m.correspondence(baseline, selected, real, True, checkpoint, True)); helper.write_bytes(saved)
            stale = selected / real['cache_depth_diagnostic']['stale_bytecode'][0]; stale.write_bytes(b'stale')
            fails(lambda: m.correspondence(baseline, selected, real, True, checkpoint, True)); stale.unlink()
            diagnostic_overlays.append({'checkpoint_grid_fix':checkpoint, 'correspondence':closure,
                'installed_CPU':installed, 'installed_CPU_exit':execution.returncode})
        wrong_diagnostic = root / 'wrong-diagnostic.patch'; wrong_diagnostic.write_bytes(diagnostic_patch.read_bytes() + b'\n')
        fails(lambda: m.exact_diagnostic_patch(selected, wrong_diagnostic, real, reverse=True))
        bad = root / 'bad-checkpoint.patch'; bad.write_bytes(checkpoint_patch.read_bytes() + b'\n')
        fails(lambda: m.exact_checkpoint_patch(selected, bad, real, reverse=True))
        historical = subprocess.run(['git', 'show', HISTORICAL_COMMIT + ':' +
            'lib/bench/experiments/glm53-nsr2-forced-reference-v2/package-source.py'],
            cwd=HERE, capture_output=True, check=True).stdout
        assert m.digest(historical) == HISTORICAL_AUDITOR
        saved_auditor = root / 'historical-auditor.py'; saved_auditor.write_bytes(historical)
        old_policy = load(saved_auditor, 'historical_nsr2_overlay_policy_CPU')
        actual_candidate_rows = m.inventory(BASELINE_CANDIDATE)
        def saved_inventory(path):
            assert path in (Path(real['baseline_runtime']), BASELINE_CANDIDATE)
            return rows if path == Path(real['baseline_runtime']) else actual_candidate_rows
        with patch.object(m, 'inventory', side_effect=saved_inventory), \
             patch.object(old_policy, 'inventory', side_effect=saved_inventory):
            default_result = m.correspondence(Path(real['baseline_runtime']), BASELINE_CANDIDATE, real)
            assert default_result == old_policy.correspondence(
                Path(real['baseline_runtime']), BASELINE_CANDIDATE, real)
        assert 'admission_fix' not in default_result
        assert 'checkpoint_grid_fix' not in default_result
        assert 'cache_depth_diagnostic' not in default_result
        scheduler_root = root / 'scheduler-only'
        scheduler = scheduler_root / m.SITE / m.ADMISSION_SOURCE
        scheduler.parent.mkdir(parents=True)
        scheduler.write_bytes((Path(real['baseline_runtime']) / m.SITE / m.ADMISSION_SOURCE).read_bytes())
        actual_test = load(admission_test, 'actual_nsr2_admission_option_CPU')
        outputs = []
        for old in (True, False):
            if not old:
                m.exact_admission_patch(scheduler_root, admission_patch, real)
            out = io.StringIO()
            argv = [str(admission_test), '--source', str(Path(real['baseline_runtime']) / m.SITE / 'sglang'),
                    '--scheduler', str(scheduler)] + (['--expect-bug'] if old else [])
            with patch.object(sys, 'argv', argv), redirect_stdout(out):
                actual_test.main()
            outputs.append(out.getvalue().strip())
        m.exact_admission_patch(scheduler_root, admission_patch, real, reverse=True)
        assert scheduler.read_bytes() == (Path(real['baseline_runtime']) / m.SITE / m.ADMISSION_SOURCE).read_bytes()
        bad_patch = root / 'bad.patch'; bad_patch.write_bytes(admission_patch.read_bytes() + b'\n')
        fails(lambda: m.exact_admission_patch(scheduler_root, bad_patch, real))
        scheduler.write_bytes(scheduler.read_bytes() + b'\n')
        fails(lambda: m.exact_admission_patch(scheduler_root, admission_patch, real))
        def put(name, b):
            dest = base / name; dest.parent.mkdir(parents=True, exist_ok=True); dest.write_bytes(b)
        for name in m.CHANGED: put(m.SITE + '/' + name, b'old CPU policy fixture')
        put(m.SITE + '/' + m.ADMISSION_SOURCE, b'old scheduler CPU policy fixture')
        for suffix in ('cpython-313.pyc', 'cpython-313.opt-1.pyc'):
            put(m.SITE + '/sglang/srt/managers/__pycache__/scheduler.' + suffix, b'old scheduler cache')
        put(m.SITE + '/sglang/models/unchanged.py', b'unchanged model')
        put(m.SITE + '/sglang/kernels/test.py', b'unchanged kernel')
        put(m.SITE + '/sglang/libtest.so', b'unchanged ELF fixture')
        put('bin/entry', str(base).encode() + b'/lib/python3.13/site-packages')
        for name in m.CHANGED:
            source = Path(m.SITE) / name
            put(str(source.parent / '__pycache__' / (source.stem + '.cpython-313.pyc')), b'stale fixture')
        old = m.inventory(base)
        profile = dict(baseline_runtime=str(base), baseline_files=len(old),
            baseline_tree_sha256=m.digest(m.canonical(old)),
            stale_hook_bytecode=sorted(m.stale_bytecode(old)),
            wrappers={'bin/entry': {'sha256':old['bin/entry']['sha256'], 'old_root_occurrences':1}},
            patched_sources={name.removeprefix('sglang/'):m.digest(b'new CPU policy fixture')
                for name in (*m.CHANGED, m.ADDED)})
        profile['admission_fix'] = dict(default_enabled=False, source=m.ADMISSION_SOURCE,
            baseline_source_sha256=m.digest(b'old scheduler CPU policy fixture'),
            patched_source_sha256=m.digest(b'new scheduler CPU policy fixture'),
            stale_bytecode=sorted(m.stale_bytecode(old, True) - m.stale_bytecode(old)))
        shutil.copytree(base, candidate)
        for name in (*m.CHANGED, m.ADDED):
            target = candidate / m.SITE / name; target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(b'new CPU policy fixture')
        for name in profile['stale_hook_bytecode']: (candidate / name).unlink()
        (candidate / 'bin/entry').write_bytes((base / 'bin/entry').read_bytes().replace(str(base).encode(), str(candidate).encode()))
        valid = m.correspondence(base, candidate, profile)
        assert valid['other_python_files_byte_identical'] == 3
        assert len(valid['library_bytes_identical']) == 1
        selected = candidate / m.SITE / m.ADMISSION_SOURCE
        selected.write_bytes(b'new scheduler CPU policy fixture')
        for name in profile['admission_fix']['stale_bytecode']: (candidate / name).unlink()
        profile['admission_fix']['patch_sha256'] = real['admission_fix']['patch_sha256']
        variant = m.correspondence(base, candidate, profile, True)
        assert len(variant['changed_python_files']) == 4 and len(variant['removed_stale_hook_bytecode']) == 5
        assert variant['admission_fix']['enabled'] is True
        assert variant['library_bytes_identical'] == valid['library_bytes_identical']
        fails(lambda: m.correspondence(base, candidate, profile))
        selected.write_bytes(b'wrong scheduler')
        fails(lambda: m.correspondence(base, candidate, profile, True))
        selected.write_bytes(b'new scheduler CPU policy fixture')
        cached = candidate / profile['admission_fix']['stale_bytecode'][0]; cached.write_bytes(b'old scheduler cache')
        fails(lambda: m.correspondence(base, candidate, profile, True)); cached.unlink()
        selected.write_bytes(b'old scheduler CPU policy fixture')
        for name in profile['admission_fix']['stale_bytecode']: (candidate / name).write_bytes(b'old scheduler cache')
        assert m.correspondence(base, candidate, profile) == valid
        for name in [m.SITE + '/sglang/models/unchanged.py', m.SITE + '/sglang/kernels/test.py',
                     m.SITE + '/sglang/libtest.so', m.SITE + '/' + m.CHANGED[0], 'bin/entry']:
            target = candidate / name; saved = target.read_bytes(); target.write_bytes(saved + b'wrong')
            fails(lambda: m.correspondence(base, candidate, profile)); target.write_bytes(saved)
        added = candidate / m.SITE / m.ADDED; saved = added.read_bytes(); added.unlink()
        fails(lambda: m.correspondence(base, candidate, profile)); added.write_bytes(saved)
        cached = candidate / profile['stale_hook_bytecode'][0]; cached.write_bytes(b'stale')
        fails(lambda: m.correspondence(base, candidate, profile)); cached.unlink()
        extra = candidate / m.SITE / 'sglang/extra.py'; extra.write_bytes(b'extra')
        fails(lambda: m.correspondence(base, candidate, profile)); extra.unlink()
        target = candidate / m.SITE / 'sglang/models/unchanged.py'
        saved = target.read_bytes(); target.unlink(); target.symlink_to(base / m.SITE / 'sglang/models/unchanged.py')
        fails(lambda: m.correspondence(base, candidate, profile)); target.unlink(); target.write_bytes(saved)
        wrong = dict(profile, baseline_runtime=str(root/'other'))
        fails(lambda: m.baseline(base, wrong))
    value = {'schema':'GLM53_NSR2_FORCED_REFERENCE_PACKAGE_SOURCE_CPU_V4',
        'status':'PASS_SAVED_BASELINE_AND_SOURCE_OVERLAY_CPU_CONTROLS',
        'baseline_tree_sha256':real['baseline_tree_sha256'],
        'groups':['actual12088 baseline file closure and12 wrapper/six bytecode scope',
            'small positive source/binary/wrapper correspondence fixture',
            'model/kernel/ELF/changed-hook/wrapper byte mutation refusals',
            'missing helper/stale bytecode/extra source/symlink refusals',
            'wrong production store base refusal',
            'default actual ajv2 closure equals pinned historical auditor policy',
            'actual NSR2 scheduler0053 zero-fuzz forward/reverse and old/new admission methods',
            'opt-in four-source/two-extra-bytecode scope, mode/source/cache/input refusals',
            'actual Nix expression binds eight independent option combinations without builds',
            'actual checkpoint-only and combined overlays, rewritten wrappers and installed CPU gates',
            'static finished/unfinished/branch/short/aligned/non-GLM metadata, reverse and option/hash/cache refusals',
            'actual diagnostic admission/grid-off and admission/grid-on overlays and installed0060 CPU gates',
            'all diagnostic-off default/admission/grid policy fields preserved; logger/hash/cache/option refusals'],
        'admission_regression_outputs':outputs,
        'default_policy_historical_auditor_sha256':HISTORICAL_AUDITOR,
        'admission_sources':{'patch':m.digest(admission_patch.read_bytes()),
                             'existing_actual_source_test':m.digest(admission_test.read_bytes())},
        'checkpoint_grid_fix_source_overlays':checkpoint_overlays,
        'cache_depth_diagnostic_source_overlays':diagnostic_overlays,
        'actual_Nix_source_option_bindings':nix_bindings,
        'source_overlays_constructed':5,
        'CPU_wrappers_executed':4,
        'no_Nix_build_native_or_model_execution':True,
        'installed_gate_pending_root_build':True,
        'GPU_network_lease_build_calls':0,
        'source_sha256':{n:m.digest((HERE/n).read_bytes()) for n in
            ['package-source.py','test-installed.py','test-package-source.py','default.nix','profile.json',
             'test-checkpoint-grid.py','0039-nsr2-absolute-checkpoint-grid.patch']}}
    with a.out.open('x') as stream:
        json.dump(value,stream,sort_keys=True,indent=2);stream.write('\n')
    print(json.dumps({'status':value['status'],'sha256':m.digest(a.out.read_bytes())}))
if __name__ == '__main__': main()
