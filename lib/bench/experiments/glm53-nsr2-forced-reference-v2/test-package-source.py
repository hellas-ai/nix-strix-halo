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
PRE_WMMA_COMMIT = '5ec77397fdfc95f1da718e5a6548c98126bebaa1'
PRE_WMMA_AUDITOR_SHA256 = '12761e747836d87acdb5f9ac4cae6151468c7d27ebe8a26f1f42d9ddf75c3f67'
PRE_MHC_COMMIT = 'bd3e191ee7e839fa2b0cec80db9bc7d04c7b0cb0'
PRE_MHC_AUDITOR_SHA256 = '731371876e69ee80704e902601bc0fbcd159d95d5309696d0c67a038d7e10cbd'
BASELINE_CANDIDATE = Path('/nix/store/ajv2h3162fr88r4cwp15hhfszk18g00l-sglang-rocm-gfx1151-nsr2-forced-reference-0.5.20')

def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m); return m

def fails(fn):
    try: fn()
    except (ValueError, KeyError): return
    raise AssertionError('NEGATIVE_ACCEPTED')

def wmma_controls(out):
    """Focused source construction/dispatch, without installed native imports."""
    m = load(HERE / 'package-source.py', 'nsr2_wmma_policy_CPU')
    real = json.loads((HERE / 'profile.json').read_bytes())
    base = Path(real['baseline_runtime'])
    wmma_patch = HERE.parents[3] / 'pkgs/sglang/glm53/patches/0016-glm53-moe-wmma-prefill.patch'
    admission_patch = HERE.parents[3] / 'pkgs/sglang/glm53/patches/0053-glm53-chunked-owned-row-admission.patch'
    forced_patch = HERE.parent / 'glm53-nsr2-forced-reference-v1/assets/0061.patch'
    qualifier = load(HERE / 'test-installed.py', 'nsr2_wmma_actual_dispatch_CPU')
    m.wmma_inputs(real, True, wmma_patch)
    for value in (None, 0, 1, 'true'):
        fails(lambda value=value: m.changed_sources(False, False, False, value))
    fails(lambda: m.wmma_inputs(real, True, None))
    fails(lambda: m.wmma_inputs(real, False, wmma_patch))
    bindings = []
    for enabled in (False, True):
        expr = 'import ' + str(HERE / 'default.nix') + ''' {
            python3 = "/CPU/python"; patch = "/CPU/patch";
            runCommand = name: attrs: script: { inherit name script;
                inherit (attrs.passthru) moeWmma newArithmeticOrRecompiledLibraries; };
            moeWmma = ''' + str(enabled).lower() + '; }'
        row = json.loads(subprocess.check_output(['nix-instantiate','--eval','--strict','--json','--expr',expr]))
        assert row['moeWmma'] is enabled and row['newArithmeticOrRecompiledLibraries'] is enabled
        assert ('--moe-wmma ' in row['script']) is enabled
        assert row['name'] == 'sglang-rocm-gfx1151-nsr2-forced-reference' + ('-moe-wmma' if enabled else '') + '-0.5.20'
        bindings.append({k: row[k] for k in ('name','moeWmma','newArithmeticOrRecompiledLibraries')})
    historical = subprocess.check_output(['git', 'show', PRE_WMMA_COMMIT + ':' +
        'lib/bench/experiments/glm53-nsr2-forced-reference-v2/package-source.py'], cwd=HERE)
    assert m.digest(historical) == PRE_WMMA_AUDITOR_SHA256
    with tempfile.TemporaryDirectory(prefix='nsr2-0016-source-CPU-') as tmp:
        root = Path(tmp)
        # Historical default candidate remains checked with the actual old
        # policy, not a newly manufactured default baseline.
        previous = root / 'previous-policy.py'
        previous.write_bytes(historical)
        old = load(previous, 'nsr2_pre_wmma_policy_CPU')
        prior_default = old.correspondence(base, BASELINE_CANDIDATE, real)
        assert m.correspondence(base, BASELINE_CANDIDATE, real) == prior_default
        candidate = root / 'common-admission-wmma'
        proof = m.construct(base, candidate, forced_patch, real, True, admission_patch,
                            moe_wmma=True, wmma_patch=wmma_patch)
        assert len(proof['changed_python_files']) == 6 and len(proof['added_python_files']) == 2
        assert len(proof['removed_stale_hook_bytecode']) == 12
        assert proof['kernel_source_files_byte_identical'] == prior_default['kernel_source_files_byte_identical'] - 1
        assert proof['library_bytes_identical'] == prior_default['library_bytes_identical']
        dispatch = qualifier.qualify_moe_wmma(candidate, real)
        fails(lambda: m.correspondence(base, candidate, real, True))
        for name in (*m.WMMA_SOURCES, m.WMMA_ADDED):
            file = candidate / m.SITE / name; saved = file.read_bytes(); file.write_bytes(saved + b'\n')
            fails(lambda: m.correspondence(base, candidate, real, True, moe_wmma=True)); file.write_bytes(saved)
        stale = candidate / real['moe_wmma']['stale_bytecode'][0]; stale.write_bytes(b'stale')
        fails(lambda: m.correspondence(base, candidate, real, True, moe_wmma=True)); stale.unlink()
        bad = root / 'wrong.patch'; bad.write_bytes(wmma_patch.read_bytes() + b'\n')
        fails(lambda: m.exact_wmma_patch(candidate, bad, real, reverse=True))
        reversed_root = root / 'reverse'
        for name in (*m.WMMA_SOURCES, m.WMMA_ADDED):
            file = reversed_root / m.SITE / name; file.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(candidate / m.SITE / name, file)
        m.exact_wmma_patch(reversed_root, wmma_patch, real, reverse=True)
        assert not (reversed_root / m.SITE / m.WMMA_ADDED).exists()
        assert all((reversed_root / m.SITE / name).read_bytes() == (base / m.SITE / name).read_bytes()
                   for name in m.WMMA_SOURCES)
        # Existing launcher evidence consumes changed/added pins dynamically;
        # this is a CPU fixture receipt, never a claim of an actual build.
        save = candidate / 'share/nsr2-forced-reference'; save.mkdir(parents=True)
        (save / 'correspondence.json').write_text(json.dumps(proof))
        cpu = dict(schema='GLM53_NSR2_FORCED_REFERENCE_INSTALLED_CPU_V1',
            status='PASS_INSTALLED_ACTUAL_METHOD_AND_EXACT_NSR2_SOURCE_CPU', runtime=str(candidate),baseline=str(base),
            GPU_initialization_selection_sync_forbidden=True,
            wrapper_module_origin=str(candidate/m.SITE/'sglang/__init__.py'),wrapper_cache_numerics_id=str(candidate),
            moe_wmma=dispatch)
        (save / 'installed-cpu.json').write_text(json.dumps(cpu))
        launcher = load(HERE.parent/'glm53-nsr2-diagnostic-launcher-v1/launcher-source.py','wmma_launcher_union_CPU')
        evidence = launcher.ordinary_runtime_evidence(candidate, {'production_baseline':str(base)})
        for name in (*m.WMMA_SOURCES,m.WMMA_ADDED):
            path = candidate/m.SITE/name
            assert evidence['file_pins'][str(path)] == m.digest(path.read_bytes())
    value = dict(schema='GLM53_NSR2_MOE_WMMA_PACKAGE_SOURCE_CPU_V1', status='PASS_SOURCE_CPU_ONLY',
        default_correspondence_exactly_preserved=True, default_OFF_numerical_equivalence_assessed=False,
        source_constructed_common_variant=proof, actual_source_dispatch_CPU=dispatch,
        existing_launcher_dynamic_pin_union=True, Nix_expression_bindings=bindings,
        historical_auditor_commit=PRE_WMMA_COMMIT, historical_auditor_sha256=m.digest(historical),
        source_sha256={name:m.digest((HERE/name).read_bytes()) for name in
            ('default.nix','package-source.py','profile.json','test-installed.py','test-package-source.py')},
        package_build_native_GPU_network_lease_model_or_service_actions=False)
    with out.open('x') as stream: json.dump(value,stream,sort_keys=True,indent=2);stream.write('\n')
    print(json.dumps({'status':value['status'],'out':str(out)}))


def mhc_controls(out):
    """Pure source overlays and actual dispatch stubs; no runtime imports."""
    m = load(HERE / 'package-source.py','nsr2_mhc_policy_CPU')
    qualifier = load(HERE / 'test-installed.py','nsr2_mhc_actual_dispatch_CPU')
    real = json.loads((HERE / 'profile.json').read_bytes())
    base = Path(real['baseline_runtime'])
    patches = HERE.parents[3] / 'pkgs/sglang/glm53/patches'
    mhc_patch = patches / '0017-glm53-mhc-prefill.patch'
    wmma_patch = patches / '0016-glm53-moe-wmma-prefill.patch'
    admission_patch = patches / '0053-glm53-chunked-owned-row-admission.patch'
    forced_patch = HERE.parent / 'glm53-nsr2-forced-reference-v1/assets/0061.patch'
    m.mhc_inputs(real,True,mhc_patch)
    for value in (None,0,1,'true'):
        fails(lambda value=value:m.changed_sources(False,False,False,False,value))
    fails(lambda:m.mhc_inputs(real,True,None))
    fails(lambda:m.mhc_inputs(real,False,mhc_patch))
    bad_profile = json.loads(json.dumps(real));bad_profile['mhc_prefill']['source'] = m.WMMA_SOURCES[0]
    fails(lambda:m.mhc_inputs(bad_profile,True,mhc_patch))
    for a in (False,True):
        for c in (False,True):
            for d in (False,True):
                for w in (False,True):
                    assert m.changed_sources(a,c,d,w,True) == (*m.changed_sources(a,c,d,w),m.MHC_SOURCE)
    bindings = []
    for wmma in (False,True):
        for mhc in (False,True):
            expr = 'import ' + str(HERE / 'default.nix') + ''' {
                python3 = "/CPU/python"; patch = "/CPU/patch";
                runCommand = name: attrs: script: { inherit name script;
                    inherit (attrs.passthru) mhcPrefill newArithmeticOrRecompiledLibraries; };
                moeWmma = ''' + str(wmma).lower() + '; mhcPrefill = ' + str(mhc).lower() + '; }'
            row = json.loads(subprocess.check_output(['nix-instantiate','--eval','--strict','--json','--expr',expr]))
            assert row['mhcPrefill'] is mhc and row['newArithmeticOrRecompiledLibraries'] is (wmma or mhc)
            assert ('--mhc-prefill ' in row['script']) is mhc
            assert row['name'] == 'sglang-rocm-gfx1151-nsr2-forced-reference' + \
                ('-moe-wmma' if wmma else '') + ('-mhc-prefill' if mhc else '') + '-0.5.20'
            bindings.append({k:row[k] for k in ('name','mhcPrefill','newArithmeticOrRecompiledLibraries')})
    historical = subprocess.check_output(['git','show',PRE_MHC_COMMIT + ':' +
        'lib/bench/experiments/glm53-nsr2-forced-reference-v2/package-source.py'],cwd=HERE)
    assert m.digest(historical) == PRE_MHC_AUDITOR_SHA256
    original_patch = subprocess.check_output(['git','show',PRE_MHC_COMMIT + ':' +
        'pkgs/sglang/glm53/patches/0017-glm53-mhc-prefill.patch'],cwd=HERE)
    assert m.digest(original_patch) == real['mhc_prefill']['original0017_patch_sha256']
    assert mhc_patch.read_bytes() == original_patch.replace(b'@@ -1899,6 +1981,22 @@',b'@@ -1899,6 +1987,22 @@')
    proofs = []; dispatch = None
    with tempfile.TemporaryDirectory(prefix='nsr2-0017-source-CPU-') as tmp:
        root = Path(tmp); prior = root / 'prior-policy.py';prior.write_bytes(historical)
        old = load(prior,'nsr2_pre_mhc_policy_CPU')
        default_proof = old.correspondence(base,BASELINE_CANDIDATE,real)
        assert m.correspondence(base,BASELINE_CANDIDATE,real) == default_proof
        common = Path('/nix/store/lfbvgfjnchn2vlyivb1xvsyqcmgrkcy3-sglang-rocm-gfx1151-nsr2-forced-reference-admission-moe-wmma-0.5.20')
        assert m.correspondence(base,common,real,True,moe_wmma=True) == \
            old.correspondence(base,common,real,True,moe_wmma=True)
        for wmma in (False,True):
            candidate = root / ('common-mhc' if wmma else 'mhc-only')
            proof = m.construct(base,candidate,forced_patch,real,wmma,admission_patch if wmma else None,
                moe_wmma=wmma,wmma_patch=wmma_patch if wmma else None,mhc_prefill=True,mhc_patch=mhc_patch)
            assert len(proof['changed_python_files']) == (7 if wmma else 4)
            assert len(proof['added_python_files']) == (2 if wmma else 1)
            assert len(proof['removed_stale_hook_bytecode']) == (14 if wmma else 8)
            assert proof['kernel_source_files_byte_identical'] == default_proof['kernel_source_files_byte_identical'] - (2 if wmma else 1)
            assert proof['library_bytes_identical'] == default_proof['library_bytes_identical']
            dispatch = qualifier.qualify_mhc_prefill(candidate,real)
            fails(lambda:m.correspondence(base,candidate,real,wmma,moe_wmma=wmma))
            selected = candidate/m.SITE/m.MHC_SOURCE;saved = selected.read_bytes();selected.write_bytes(saved+b'\n')
            fails(lambda:m.correspondence(base,candidate,real,wmma,moe_wmma=wmma,mhc_prefill=True));selected.write_bytes(saved)
            stale = candidate/real['mhc_prefill']['stale_bytecode'][0];stale.write_bytes(b'stale')
            fails(lambda:m.correspondence(base,candidate,real,wmma,moe_wmma=wmma,mhc_prefill=True));stale.unlink()
            unrelated = candidate/m.SITE/'sglang/kernels/ops/attention/fla/kda.py'
            untouched = unrelated.read_bytes();unrelated.chmod(unrelated.stat().st_mode|0o200);unrelated.write_bytes(untouched+b'\n')
            fails(lambda:m.correspondence(base,candidate,real,wmma,moe_wmma=wmma,mhc_prefill=True));unrelated.write_bytes(untouched)
            bad = root/'wrong.patch';bad.write_bytes(mhc_patch.read_bytes()+b'\n')
            fails(lambda:m.exact_mhc_patch(candidate,bad,real,reverse=True));bad.unlink()
            reverse = root/('reverse-common' if wmma else 'reverse-mhc')
            for name in (*m.changed_sources(wmma,moe_wmma=wmma,mhc_prefill=True),*m.added_sources(moe_wmma=wmma)):
                path=reverse/m.SITE/name;path.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(candidate/m.SITE/name,path)
            if wmma:
                m.exact_admission_patch(reverse,admission_patch,real,reverse=True)
                m.exact_wmma_patch(reverse,wmma_patch,real,reverse=True)
            m.exact_mhc_patch(reverse,mhc_patch,real,reverse=True)
            m.exact_patch(reverse,forced_patch,reverse=True)
            assert all((reverse/m.SITE/name).read_bytes()==(base/m.SITE/name).read_bytes()
                       for name in m.changed_sources(wmma,moe_wmma=wmma,mhc_prefill=True))
            assert all(not (reverse/m.SITE/name).exists() for name in m.added_sources(moe_wmma=wmma))
            # Verify historical0017 produces exactly the same changed source;
            # normalization changes only patch metadata, never model code.
            if not wmma:
                original = root/'original.patch';original.write_bytes(original_patch)
                m.exact_mhc_patch(reverse,mhc_patch,real)
                normalized_bytes=(reverse/m.SITE/m.MHC_SOURCE).read_bytes()
                m.exact_mhc_patch(reverse,mhc_patch,real,reverse=True)
                import_result=subprocess.run(['patch','--batch','--fuzz=0','-p1','--input',str(original)],
                    cwd=reverse/m.SITE,capture_output=True,text=True)
                assert import_result.returncode==0 and import_result.stdout=='patching file '+m.MHC_SOURCE+'\n' and import_result.stderr==''
                assert (reverse/m.SITE/m.MHC_SOURCE).read_bytes()==normalized_bytes
            proofs.append(proof)
    assert 'torch' not in sys.modules and 'triton' not in sys.modules
    value = dict(schema='GLM53_NSR2_MHC_PREFILL_PACKAGE_SOURCE_CPU_V1',status='PASS_SOURCE_CPU_ONLY',
        default_correspondence_exactly_preserved=True,existing_common_WMMA_correspondence_exactly_preserved=True,
        original0017_applied_source_exactly_preserved=True,normalized_patch_forward_reverse_zero_offset=True,
        source_constructed_variants=proofs,actual_source_dispatch_CPU=dispatch,Nix_expression_bindings=bindings,
        historical_auditor_commit=PRE_MHC_COMMIT,historical_auditor_sha256=m.digest(historical),
        source_sha256={name:m.digest((HERE/name).read_bytes()) for name in
            ('default.nix','package-source.py','profile.json','test-installed.py','test-package-source.py')},
        patch_sha256=m.digest(mhc_patch.read_bytes()),original0017_patch_sha256=m.digest(original_patch),
        package_build_native_GPU_network_lease_model_or_service_actions=False,
        default_OFF_numerical_equivalence_assessed=False,native_or_numerical_qualification=False)
    with out.open('x') as stream:json.dump(value,stream,sort_keys=True,indent=2);stream.write('\n')
    print(json.dumps({'status':value['status'],'out':str(out)}))


def main():
    p = argparse.ArgumentParser(); p.add_argument('--out', type=Path, required=True)
    modes = p.add_mutually_exclusive_group()
    modes.add_argument('--moe-wmma-only',action='store_true')
    modes.add_argument('--mhc-prefill-only',action='store_true'); a = p.parse_args()
    if a.mhc_prefill_only:
        mhc_controls(a.out); return
    if a.moe_wmma_only:
        wmma_controls(a.out); return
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
