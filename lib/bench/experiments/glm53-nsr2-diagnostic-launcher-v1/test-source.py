#!/usr/bin/env python3
"""Focused actual-source checks; no launcher build, native import or owned child."""
import argparse
import copy
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import stat
import sys
import tempfile
from unittest.mock import patch

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    return module


def forbid(event, args):
    if event in ('subprocess.Popen', 'socket.connect', 'ctypes.dlopen', 'os.system'):
        raise AssertionError('BUILD_FLEET_LEASE_OR_NATIVE_ACTION_FORBIDDEN')
    if event == 'import' and args[0].split('.')[0] in ('torch', 'triton'):
        raise AssertionError('NATIVE_LIBRARY_IMPORT_FORBIDDEN')


def fails(call, code=None):
    try:
        call()
    except (ValueError, AssertionError) as error:
        assert code is None or code in str(error)
    else:
        raise AssertionError('EXPECTED_REFUSAL')


def mhc_controls():
    """Real package bytes; CPU-only source negatives, no launcher/stage claim."""
    import subprocess
    from types import ModuleType
    previous = subprocess.check_output(['git','show','bd3e191ee7e839fa2b0cec80db9bc7d04c7b0cb0:'+
        'lib/bench/experiments/glm53-nsr2-diagnostic-launcher-v1/launcher-source.py'],cwd=HERE)
    assert hashlib.sha256(previous).hexdigest() == '5cb415c9adedc7d60ca6796ab92485d39fc5f78c8620195cdcafe075fd895e89'
    sys.addaudithook(forbid)
    reader = load(HERE/'launcher-source.py','actual0017_launcher_source_CPU')
    old = ModuleType('immutable_pre0017_launcher');old.__file__=str(HERE/'launcher-source.py')
    exec(compile(previous,old.__file__,'exec'),old.__dict__)
    runtime = Path('/nix/store/8j7hmswnk40m27lgc05cx4n92ffr6yz6-sglang-rocm-gfx1151-nsr2-forced-reference-admission-moe-wmma-mhc-prefill-0.5.20')
    plan={'production_baseline':'/nix/store/nsr2b0ff9ddc2zsgkgj0pyrf8i4jmz68-sglang-rocm-gfx1151-0.5.20'}
    proof_path=runtime/'share/nsr2-forced-reference/correspondence.json'
    cpu_path=runtime/'share/nsr2-forced-reference/installed-cpu.json'
    assert reader.sha(proof_path)=='83a0f18aa0451525b34d66848df58615c62976c6a0b78fbd59a474fd0fa4631c'
    assert reader.sha(cpu_path)=='b28b9b2142bdc033711d8a9ed7d02739f7c09c83556f6010a7bf229f72cce5b3'
    evidence=reader.ordinary_runtime_evidence(runtime,plan);proof=evidence['proof'];cpu=evidence['cpu']
    assert evidence['mhc_prefill']==proof['mhc_prefill']
    source=runtime/'lib/python3.13/site-packages/sglang/kernels/ops/layernorm/mhc.py'
    assert evidence['file_pins'][str(source)]==reader.MHC_PREFILL_PROFILE['patched_source_sha256']
    for ordinary in ('/nix/store/ajv2h3162fr88r4cwp15hhfszk18g00l-sglang-rocm-gfx1151-nsr2-forced-reference-0.5.20',
        '/nix/store/lfbvgfjnchn2vlyivb1xvsyqcmgrkcy3-sglang-rocm-gfx1151-nsr2-forced-reference-admission-moe-wmma-0.5.20'):
        assert reader.ordinary_runtime_evidence(Path(ordinary),plan)==old.ordinary_runtime_evidence(Path(ordinary),plan)
    for field in ('patch_sha256','patched_source_sha256','baseline_source_sha256'):
        wrong=copy.deepcopy(proof);wrong['mhc_prefill'][field]='0'*64
        fails(lambda:reader.mhc_prefill_evidence(runtime,plan,wrong,cpu),'MHC_PREFILL_PACKAGE_PROOF_CHANGED')
    for change in (lambda c:c['mhc_prefill'].update(default_disabled=False),
                   lambda c:c['mhc_prefill'].update(native_or_numerical_qualification=True),
                   lambda c:c['source_sha256'].update(profile='0'*64),
                   lambda c:c.pop('mhc_prefill')):
        wrong=copy.deepcopy(cpu);change(wrong)
        fails(lambda:reader.mhc_prefill_evidence(runtime,plan,proof,wrong),'MHC_PREFILL_INSTALLED_CPU_CHANGED')
    cached={Path(plan['production_baseline']):reader.inventory(Path(plan['production_baseline'])),runtime:reader.inventory(runtime)}
    unrelated='lib/python3.13/site-packages/sglang/kernels/ops/attention/fla/kda.py'
    library=next(iter(proof['library_bytes_identical']))
    for name in (unrelated,library):
        changed=copy.deepcopy(cached[runtime]);changed[name]['sha256']='0'*64
        with patch.object(reader,'inventory',lambda root:changed if root==runtime else cached[root]):
            fails(lambda:reader.mhc_prefill_evidence(runtime,plan,proof,cpu),'MHC_PREFILL_OTHER_KERNEL_OR_ELF_CHANGED')
    exists=Path.exists;stale=runtime/reader.MHC_PREFILL_BYTECODE[0]
    with patch.object(Path,'exists',lambda p:True if p==stale else exists(p)):
        fails(lambda:reader.mhc_prefill_evidence(runtime,plan,proof,cpu),'MHC_PREFILL_SOURCE_OR_BYTECODE_CHANGED')
    return dict(real_package_correspondence_sha256=reader.sha(proof_path),real_installed_CPU_sha256=reader.sha(cpu_path),
        default_and_existing_WMMA_evidence_equal_immutable_bd3=True,exact0017_source_and_two_pycs_checked=True,
        other_kernels_and_same_five_ELFs_checked=True,wrong_proof_CPU_kernel_ELF_and_stale_bytecode_refused=True,
        launcher_stage_native_or_model_qualification=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--mhc-prefill-only',action='store_true')
    args = parser.parse_args()
    if args.mhc_prefill_only:
        checks=mhc_controls()
        value=dict(schema='GLM53_NSR2_MHC_PREFILL_LAUNCH_SOURCE_CPU_V1',status='PASS_SOURCE_CPU_ONLY',
            checks=checks,source_sha256={name:hashlib.sha256((HERE/name).read_bytes()).hexdigest()
                for name in ('launcher-source.py','test-source.py')},build_native_network_fleet_or_lease_actions=False)
        with args.out.open('x') as stream:json.dump(value,stream,sort_keys=True,indent=2);stream.write('\n')
        print(json.dumps({'status':value['status'],'out':str(args.out)}));return
    sys.addaudithook(forbid)
    reader = load(HERE / 'launcher-source.py', 'actual_nsr2_launch_source')
    stage = load(HERE / 'stage.py', 'actual_nsr2_source_stage')
    plan = json.loads((HERE / 'plan-unbound.json').read_bytes())
    actual_sources = reader.sources(plan)
    assert len(actual_sources) == 13
    runtime = Path(plan['bindings']['runtime'])
    build = plan['bindings']['runtime_build_receipt']
    assert reader.sha(build['path']) == build['sha256']
    built = json.loads(Path(build['path']).read_bytes())
    assert built['actual_tool_exit'] == 0 and type(built['actual_tool_exit']) is int
    assert built['runtime'] == str(runtime)
    bad = copy.deepcopy(plan); bad['reviewed_sources']['bootstrap']['sha256'] = '0' * 64
    fails(lambda: reader.sources(bad), 'ORIGINAL_LAUNCH_SOURCE_CHANGED_bootstrap')
    groups = ['actual thirteen launcher/PM4/module/MSAR dependency source pins and completed root runtime receipt']

    # This is a byte fixture, not a built or executed launcher. All package and
    # original dependency reads are real completed immutable source artifacts.
    fake_launcher = Path('/nix/store/00000000000000000000000000000000-CPU-script-fixture-only')
    script = fake_launcher / 'bin/glm53-serve'
    expected = reader.script_expected(plan, runtime)
    original_read = Path.read_bytes
    def read(path):
        return expected if path == script else original_read(path)
    with patch.object(Path, 'read_bytes', read):
        evidence = reader.qualify(runtime, fake_launcher, plan)
    assert evidence['runtime'] == str(runtime)
    assert evidence['observed_running_scheduler_module_or_mapped_library_identity'] is False
    assert evidence['source_asserted_cache_ID'] == str(runtime) + '-pm4'
    for before, after in ((b'GLM_MAX_REQUESTS:-4', b'GLM_MAX_REQUESTS:-3'),
                          (b'DEBUG_HIP_GRAPH_PM4=1', b'DEBUG_HIP_GRAPH_PM4=0'),
                          (b'libamdhip64.so.7', b'libamdhip64.so.BAD')):
        assert before in expected
        changed = expected.replace(before, after)
        with patch.object(Path, 'read_bytes', lambda path: changed if path == script else original_read(path)):
            fails(lambda: reader.qualify(runtime, fake_launcher, plan), 'LAUNCHER_NOT_EXACT_RUNTIME_PATH_REBASE')
    cpu_path = runtime / 'share/nsr2-forced-reference/installed-cpu.json'
    cpu = json.loads(original_read(cpu_path)); cpu['wrapper_cache_numerics_id'] = plan['production_baseline']
    with patch.object(Path, 'read_bytes', lambda path: expected if path == script else (
            json.dumps(cpu).encode() if path == cpu_path else original_read(path))):
        fails(lambda: reader.qualify(runtime, fake_launcher, plan), 'WRONG_INSTALLED_RUNTIME_CPU_GATE')
    groups.append('actual qualifier body with virtual script bytes plus wrong control/library/cache-identity refusals')

    module = stage.controller(); source = module.reused_run_source
    for before, after in {
        stage.SCHEMA + '_RESULT_V1': 'GLM53_LAYER_CAPTURE_RUNTIME_STAGE_RESULT_V2',
        'PINNED_NSR2_DIAGNOSTIC_RUNTIME_STAGED': 'PINNED_LAYER_CAPTURE_RUNTIME_STAGED',
        'FAILED_NSR2_DIAGNOSTIC_RUNTIME_STAGE': 'FAILED_LAYER_CAPTURE_RUNTIME_STAGE',
        "'binding_plan_sha256':COMPILE_SHA": "'build_receipt_sha256':COMPILE_SHA",
    }.items(): source = source.replace(before, after)
    assert source == module.reused_run_original
    assert 'owners==certs' in source and 'same_open_description_EX' in source
    assert 'op.close()' in source and 'after==before' in source
    assert stage.sha(stage.BASE) == stage.BASE_SHA
    local = module.plan()
    assert local['unbound_fields'] == ['launcher', 'launcher_build_receipt']
    with patch.object(module, 'load', side_effect=AssertionError('NO_OWNED_LOADER')) as loaded:
        fails(module.run, 'UNBOUND_NSR2_LAUNCHER_BEFORE_LEASE_OR_CHILD'); loaded.assert_not_called()
    groups.append('exact retained EX/health/dropin/owned lifecycle and actual run pre-lease null refusal')

    value = {'file_pins': {'/CPU/source-only': '0' * 64}}
    row = dict(schema=stage.SCHEMA + '_VERIFY_V1', files={'/CPU/source-only': True},
               GPU_or_RDMA_initialization=False, serving_mutations=False)
    assert stage.verified(row, value) is row
    for key, changed in (('files', {'/CPU/source-only': 1}), ('files', {}),
                         ('files', {'/CPU/source-only': True, 'extra': True}),
                         ('serving_mutations', 0), ('GPU_or_RDMA_initialization', 0)):
        bad = copy.deepcopy(row); bad[key] = changed; fails(lambda: stage.verified(bad, value))
    groups.append('fresh remote verification schema exact keys and bool domain')

    # Real completed observer bytes and full inventories; no observer import,
    # build, launcher construction or execution occurs in this check.
    observed = Path('/nix/store/0hi60l7y8vfbzffg6a0z0a6rd69kq8mm-sglang-rocm-gfx1151-nsr2-kda-cache-boundary-0.5.20')
    immediate = Path('/nix/store/d41w9z0hjcrkklvg8vh7bip0q2shkswf-sglang-rocm-gfx1151-nsr2-forced-reference-admission-cache-depth-0.5.20')
    shared = Path('/mnt/Home/src/nixos-config/artifacts/glm53-campaign/codex/nsr2-cache-depth-bridge-root')
    source_ref = dict(path=str(shared / 'nsr2-kda-packed-plan-v1.json'),
        sha256='50ef3e506d3f4c1657bb6e55ebc12f770020039e06cb265fb142874981b74a1d')
    cpu_ref = dict(path=str(shared / 'nsr2-kda-packed-installed-cpu-v1.json'),
        sha256='12b96987f18dfbfde6d0dccbba167e40d2d1bccde065dc2af23cd4a15f12eed3')
    observer = copy.deepcopy(plan)
    observer['kda_observer'] = dict(enabled=True, immediate_base=str(immediate), plan=source_ref, installed_cpu=cpu_ref)
    actual_inventory = reader.inventory
    cached = {}
    def inventory(root):
        if root not in cached:cached[root] = actual_inventory(root)
        return cached[root]
    with patch.object(reader, 'inventory', inventory):
        chain = reader.runtime_evidence(observed, observer)
    assert chain['proof_runtime'] == chain['inherited_CPU_qualified_runtime'] == str(immediate)
    assert chain['proof']['candidate_runtime'] == chain['cpu']['runtime'] == str(immediate)
    assert chain['observer_correspondence']['candidate_runtime'] == str(observed)
    assert chain['observer_correspondence']['baseline_files'] == 12080
    assert chain['observer_correspondence']['candidate_files'] == 12075
    assert chain['observer_correspondence']['unchanged_entries'] == 12057
    assert chain['observer_loaded_runtime_or_model_qualified'] is False
    hooked = 'srt/mem_cache/unified_cache/components/mamba.py'
    assert chain['runtime_file_pins'][str(observed / reader.SITE / hooked)] != chain['proof']['cache_depth_diagnostic']['patched_sources_sha256']['sglang/' + hooked]
    assert not set(row['path'] for row in chain['evidence_refs'].values()) & set(chain['runtime_file_pins'])
    assert chain['proof']['admission_fix']['enabled'] is True and chain['proof']['cache_depth_diagnostic']['enabled'] is True
    groups.append('actual observer immediate/upstream full byte inventory, restored hook ASTs, kernels/ELFs and unchanged d41 CPU identities')

    for mutate, code in (
        (lambda p:p['kda_observer'].__setitem__('enabled', 1), 'OBSERVER_MARKER_SCHEMA'),
        (lambda p:p['kda_observer'].__setitem__('extra', True), 'OBSERVER_MARKER_SCHEMA'),
        (lambda p:p['kda_observer']['plan'].__setitem__('sha256', '0' * 64), 'OBSERVER_PLAN_BYTES'),
        (lambda p:p['kda_observer']['installed_cpu'].__setitem__('sha256', '0' * 64), 'OBSERVER_CPU_BYTES'),
        (lambda p:p['kda_observer'].__setitem__('immediate_base', str(runtime)), 'OBSERVER_EXACT_BASE_PLAN'),
    ):
        bad = copy.deepcopy(observer); mutate(bad)
        fails(lambda:reader.runtime_evidence(observed, bad), code)
    fails(lambda:reader.runtime_evidence(observed, plan), 'WRONG_RUNTIME_CORRESPONDENCE')
    fails(lambda:reader.runtime_evidence(runtime, plan, Path(source_ref['path'])), 'UNMARKED_OBSERVER_INPUTS')
    groups.append('missing/extra/nonboolean observer markers, wrong base and unmarked asset/observer-runtime refusals')

    # Corrupt recomputed inventories independently of the recorded CPU proof.
    # The complete positive inventories above were read from actual store bytes.
    library = next(iter(chain['observer_correspondence']['library_bytes_identical']))
    for name, change, code in (
        (library, lambda rows,n:rows[n].__setitem__('sha256', '0' * 64), 'OBSERVER_UNEXPECTED_PACKAGE_BYTE_CHANGE'),
        ('extra-unattested', lambda rows,n:rows.__setitem__(n, dict(sha256='0' * 64, executable=False)), 'OBSERVER_EXACT_ADDED_REMOVED_INVENTORY'),
        (chain['observer_correspondence']['removed_stale_bytecode'][0], lambda rows,n:rows.__setitem__(n, cached[immediate][n]), 'OBSERVER_EXACT_ADDED_REMOVED_INVENTORY'),
    ):
        corrupt = copy.deepcopy(cached[observed]);change(corrupt, name)
        with patch.object(reader, 'inventory', lambda root:corrupt if root==observed else cached[root]):
            fails(lambda:reader.runtime_evidence(observed, observer), code)
    wrapper = observed / chain['observer_correspondence']['self_path_only_wrapper_rebases'][0]
    with patch.object(reader, 'inventory', lambda root:cached[root]), patch.object(Path, 'read_bytes', lambda path:(
            original_read(immediate / wrapper.relative_to(observed)) if path==wrapper else original_read(path))):
        fails(lambda:reader.runtime_evidence(observed, observer), 'OBSERVER_WRAPPER_NOT_SELF_PATH_ONLY')
    groups.append('independent ELF/extra/stale-bytecode/wrapper corruption refuses observer closure')

    with tempfile.TemporaryDirectory() as temporary:
        changed = json.loads(original_read(Path(cpu_ref['path'])))
        changed['package_correspondence']['candidate_runtime'] = str(immediate)
        path = Path(temporary) / 'wrong-cpu.json';path.write_text(json.dumps(changed))
        bad = copy.deepcopy(observer)
        bad['kda_observer']['installed_cpu'] = dict(path=str(path), sha256=reader.sha(path))
        with patch.object(reader, 'inventory', lambda root:cached[root]):
            fails(lambda:reader.runtime_evidence(observed, bad), 'OBSERVER_INSTALLED_CPU_NOT_EXACT_RECOMPUTED_CLOSURE')
    groups.append('self-consistent altered CPU asset cannot relabel inherited runtime or replace recomputed observer closure')

    # Nix copies are qualified under their immutable launcher paths. This is a
    # virtual script/asset fixture, not a launcher build or store write.
    stored_plan = fake_launcher / 'share/nsr2-forced-reference/kda-observer-plan.json'
    stored_cpu = fake_launcher / 'share/nsr2-forced-reference/kda-observer-installed-cpu.json'
    virtual = {script:reader.script_expected(observer, observed),
        stored_plan:original_read(Path(source_ref['path'])), stored_cpu:original_read(Path(cpu_ref['path']))}
    original_stat = Path.stat
    def virtual_stat(path, *a, **kw):
        return os.stat_result((stat.S_IFREG|0o444,0,0,1,0,0,len(virtual[path]),0,0,0)) if path in virtual else original_stat(path,*a,**kw)
    with patch.object(reader, 'inventory', lambda root:cached[root]), patch.object(Path, 'stat', virtual_stat), patch.object(
            Path, 'read_bytes', lambda path:virtual[path] if path in virtual else original_read(path)):
        observer_evidence = reader.qualify(observed, fake_launcher, observer)
        assert observer_evidence['observer_source_plan']['path'] == str(stored_plan)
        assert observer_evidence['observer_installed_CPU']['path'] == str(stored_cpu)
        assert observer_evidence['file_pins'][str(stored_plan)] == source_ref['sha256']
        assert observer_evidence['file_pins'][str(stored_cpu)] == cpu_ref['sha256']
        assert not set((source_ref['path'],cpu_ref['path'])) & set(observer_evidence['file_pins'])
        assert observer_evidence['kda_observer']['upstream_CPU']['runtime'] == str(immediate)
        virtual[stored_cpu] += b' '
        fails(lambda:reader.qualify(observed, fake_launcher, observer), 'OBSERVER_CPU_BYTES')
    groups.append('actual qualifier default immutable launcher asset copies and changed-copy rejection; virtual bytes only')
    receipt = dict(schema='GLM53_NSR2_DIAGNOSTIC_LAUNCHER_STAGE_SOURCE_CPU_V1',
        status='PASS_SOURCE_AND_VIRTUAL_SCRIPT_FIXTURE_ONLY', groups=groups,
        source_sha256={path.name: reader.sha(path) for path in sorted(HERE.iterdir()) if path.is_file()},
        actual_runtime_build_receipt_sha256=build['sha256'],
        virtual_qualifier_file_pin_count=evidence['file_pin_count'],
        original_PM4_bootstrap_sha256=actual_sources['bootstrap']['sha256'],
        observer_virtual_qualifier_file_pin_count=observer_evidence['file_pin_count'],
        observer_runtime=str(observed), observer_immediate_base=str(immediate),
        observer_plan_sha256=source_ref['sha256'], observer_installed_CPU_sha256=cpu_ref['sha256'],
        launcher_constructed_built_executed_or_staged=False,
        fleet_GPU_network_lease_actions=0, numerical_or_loaded_module_qualification=False)
    with args.out.open('x') as stream:
        json.dump(receipt, stream, sort_keys=True, indent=2, allow_nan=False); stream.write('\n')
    print(json.dumps({'status': receipt['status'], 'groups': len(groups), 'sha256': reader.sha(args.out)}))


if __name__ == '__main__':
    main()
