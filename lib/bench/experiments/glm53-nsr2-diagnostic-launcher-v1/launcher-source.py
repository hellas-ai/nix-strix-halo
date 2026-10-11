#!/usr/bin/env python3
"""Read-only source/package evidence; never imports serving or native libraries."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
SCHEMA = 'GLM53_NSR2_DIAGNOSTIC_LAUNCHER_SOURCE_V1'


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def require(value, code):
    if not value:
        raise ValueError(code)


def sources(plan, builder=None, node_source=None):
    result = {}
    for name, row in plan['reviewed_sources'].items():
        path = Path(row['path'])
        if name in ('builder', 'node_source'):
            path = Path(builder if name == 'builder' else node_source) if (
                builder if name == 'builder' else node_source) else HERE.parents[3] / path
        require(sha(path) == row['sha256'], 'ORIGINAL_LAUNCH_SOURCE_CHANGED_' + name)
        result[name] = {'path': str(path), 'sha256': row['sha256']}
    require(Path(result['node_source']['path']).read_bytes() == Path(result['node']['path']).read_bytes(),
            'FROZEN_NODE_SOURCE_CHANGED')
    require(not (Path(plan['wheels']) / 'lib/python3.13/site-packages/sglang').exists(),
            'WHEEL_SITE_SHADOWS_SGLANG')
    return result


def script_expected(plan, runtime):
    old = Path(plan['reviewed_sources']['ordinary_launcher']['path']).read_bytes()
    baseline = plan['production_baseline'].encode()
    require(old.count(baseline) == 1, 'ORDINARY_RUNTIME_OCCURRENCE_CHANGED')
    return old.replace(baseline, str(runtime).encode())


def qualify(runtime, launcher, plan, builder=None, node_source=None):
    require(plan['schema'] == 'GLM53_NSR2_DIAGNOSTIC_LAUNCHER_STAGE_PLAN_V1', 'WRONG_LAUNCH_PLAN')
    require(str(runtime).startswith('/nix/store/') and str(launcher).startswith('/nix/store/'),
            'IMMUTABLE_STORE_OUTPUT_REQUIRED')
    require(str(runtime) != plan['production_baseline'], 'DIAGNOSTIC_OVERLAY_REQUIRED')
    evidence = sources(plan, builder, node_source)
    script = launcher / 'bin/glm53-serve'
    require(script.read_bytes() == script_expected(plan, runtime), 'LAUNCHER_NOT_EXACT_RUNTIME_PATH_REBASE')
    package = runtime / 'share/nsr2-forced-reference'
    proof = json.loads((package / 'correspondence.json').read_bytes())
    cpu = json.loads((package / 'installed-cpu.json').read_bytes())
    require(proof['schema'] == 'GLM53_NSR2_FORCED_REFERENCE_PACKAGE_CORRESPONDENCE_V1'
        and proof['status'] == 'PASS_EXACT_STORE_OVERLAY_SOURCE_AND_BYTE_CLOSURE'
        and proof['candidate_runtime'] == str(runtime)
        and proof['baseline_runtime'] == plan['production_baseline'], 'WRONG_RUNTIME_CORRESPONDENCE')
    require(cpu['schema'] == 'GLM53_NSR2_FORCED_REFERENCE_INSTALLED_CPU_V1'
        and cpu['status'] == 'PASS_INSTALLED_ACTUAL_METHOD_AND_EXACT_NSR2_SOURCE_CPU'
        and cpu['runtime'] == str(runtime) and cpu['baseline'] == plan['production_baseline']
        and cpu['GPU_initialization_selection_sync_forbidden'] is True
        and cpu['wrapper_module_origin'] == str(runtime / 'lib/python3.13/site-packages/sglang/__init__.py')
        and cpu['wrapper_cache_numerics_id'] == str(runtime), 'WRONG_INSTALLED_RUNTIME_CPU_GATE')
    pins = {row['path']: row['sha256'] for key, row in evidence.items()
            if key not in ('builder', 'node_source')}
    pins[str(script)] = sha(script)
    for name, row in proof['wrapper_rebase_only'].items():
        pins[str(runtime / name)] = row['new_sha256']
    for name, pin in proof['library_bytes_identical'].items():
        pins[str(runtime / name)] = pin
    for name in proof['changed_python_files'] + proof['added_python_files']:
        pins[str(runtime / name)] = sha(runtime / name)
    for name in ('correspondence.json', 'installed-cpu.json'):
        pins[str(package / name)] = sha(package / name)
    require(all(sha(name) == pin for name, pin in pins.items()), 'BOUND_LAUNCH_FILE_CHANGED')
    return dict(schema=SCHEMA, status='PASS_EXACT_NSR2_OVERLAY_LAUNCH_SOURCE_ONLY',
        runtime=str(runtime), launcher=str(launcher), baseline_runtime=plan['production_baseline'],
        launcher_script={'path': str(script), 'sha256': sha(script)},
        original_sources=evidence, file_pins=pins, file_pin_count=len(pins),
        correspondence_sha256=sha(package / 'correspondence.json'),
        installed_CPU_sha256=sha(package / 'installed-cpu.json'),
        observed_running_scheduler_module_or_mapped_library_identity=False,
        source_asserted_PM4_preload_order=['HSA', 'amd_comgr', 'HIP'],
        source_asserted_cache_ID=str(runtime) + '-pm4',
        activated_staged_built_by_this_reader=False,
        numerical_model_sampling_law_performance_roofline_assessed=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--runtime', type=Path, required=True)
    parser.add_argument('--launcher', type=Path, required=True)
    parser.add_argument('--plan', type=Path, required=True)
    parser.add_argument('--builder', type=Path)
    parser.add_argument('--node-source', type=Path)
    parser.add_argument('--out', type=Path, required=True)
    a = parser.parse_args()
    value = qualify(a.runtime, a.launcher, json.loads(a.plan.read_bytes()), a.builder, a.node_source)
    with a.out.open('x') as stream:
        json.dump(value, stream, sort_keys=True, indent=2, allow_nan=False); stream.write('\n')
    print(json.dumps({'status': value['status'], 'file_pin_count': value['file_pin_count']}))


if __name__ == '__main__':
    main()
