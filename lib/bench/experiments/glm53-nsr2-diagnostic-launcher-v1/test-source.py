#!/usr/bin/env python3
"""Focused actual-source checks; no launcher build, native import or owned child."""
import argparse
import copy
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args(); sys.addaudithook(forbid)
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
    receipt = dict(schema='GLM53_NSR2_DIAGNOSTIC_LAUNCHER_STAGE_SOURCE_CPU_V1',
        status='PASS_SOURCE_AND_VIRTUAL_SCRIPT_FIXTURE_ONLY', groups=groups,
        source_sha256={path.name: reader.sha(path) for path in sorted(HERE.iterdir()) if path.is_file()},
        actual_runtime_build_receipt_sha256=build['sha256'],
        virtual_qualifier_file_pin_count=evidence['file_pin_count'],
        original_PM4_bootstrap_sha256=actual_sources['bootstrap']['sha256'],
        launcher_constructed_built_executed_or_staged=False,
        fleet_GPU_network_lease_actions=0, numerical_or_loaded_module_qualification=False)
    with args.out.open('x') as stream:
        json.dump(receipt, stream, sort_keys=True, indent=2, allow_nan=False); stream.write('\n')
    print(json.dumps({'status': receipt['status'], 'groups': len(groups), 'sha256': reader.sha(args.out)}))


if __name__ == '__main__':
    main()
