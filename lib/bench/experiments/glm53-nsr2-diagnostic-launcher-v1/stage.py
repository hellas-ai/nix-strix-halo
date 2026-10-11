#!/usr/bin/env python3
"""Default read-only source plan; root alone stages after actual launcher binding."""
import argparse
import hashlib
import importlib.util
import inspect
import json
from pathlib import Path
import re
import sys

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
CONTRACT = HERE / 'plan-unbound.json'
BASE = Path('/mnt/Home/src/nix-strix-halo-glm53-roofline/lib/bench/glm53-layer-input-runtime-stage-v2.py')
BASE_SHA = '7f81ee4190eb1b9e83824502aa0c5baccd4ce5f598036ff30249511453bfb25c'
LABEL = 'codex-nsr2-diagnostic-runtime-stage-v1'
SCHEMA = 'GLM53_NSR2_DIAGNOSTIC_RUNTIME_STAGE'


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    return module


def plan(module, require_frozen=False):
    value = json.loads(CONTRACT.read_bytes())
    assert value['schema'] == 'GLM53_NSR2_DIAGNOSTIC_LAUNCHER_STAGE_PLAN_V1'
    assert sha(BASE) == BASE_SHA and sha(module.BASE) == module.BASE_SHA
    assert sha(module.OPS) == module.OPS_SHA and sha(module.HEALTH) == module.HEALTH_SHA
    assert sha(module.F / 'manifest.json') == module.MANIFEST
    manifest = module.read(module.F / 'manifest.json')
    assert all(sha(module.F / name) == pin for name, pin in manifest['files'].items())
    reader = load('nsr2_launch_source', HERE / 'launcher-source.py')
    reader.sources(value)
    binding = value['bindings']
    pending = [name for name in ('runtime', 'runtime_build_receipt', 'launcher', 'launcher_build_receipt')
               if binding[name] is None]
    if pending:
        assert not require_frozen, 'UNBOUND_NSR2_LAUNCHER_BEFORE_LEASE_OR_CHILD'
        return dict(schema=SCHEMA + '_PLAN_V1', status='LOCAL_PLAN_UNBOUND',
            label=LABEL, unbound_fields=pending, runtime=binding['runtime'],
            source_sha256=sha(__file__), binding_plan_sha256=sha(CONTRACT),
            whole_root_outer_bound_seconds=1000, lease_or_child_opened=False,
            serving_mutations=False, GPU_or_RDMA_initialization=False)
    runtime_build = binding['runtime_build_receipt']
    assert sha(runtime_build['path']) == runtime_build['sha256']
    built = module.read(runtime_build['path'])
    observer = value.get('kda_observer') is not None
    if observer:
        marker = value['kda_observer']
        chain = reader.runtime_evidence(Path(binding['runtime']), value)
        assert built['schema'] == 'GLM53_NSR2_KDA_PACKED_SOURCE_BUILD_ACTUAL_V1'
        assert built['status'] == 'PASS_NIX_BUILD_INSTALLED_SOURCE_AND_BOUND_PACKED_CPU_CONTROLS_ONLY'
        assert type(built['actual_build']['exit']) is int and built['actual_build']['exit'] == 0
        assert built['runtime'] == binding['runtime'] and built['immediate_observer_base'] == marker['immediate_base']
        assert built['artifacts']['nsr2-kda-packed-plan-v1.json'] == marker['plan']
        assert built['artifacts']['nsr2-kda-packed-installed-cpu-v1.json'] == marker['installed_cpu']
        upstream = built['upstream_package_correspondence']
        assert sha(upstream['path']) == upstream['sha256'] and module.read(upstream['path']) == chain['proof']
        assert upstream['candidate_runtime'] == chain['proof_runtime'] == marker['immediate_base']
        assert upstream['baseline_runtime'] == value['production_baseline']
        assert upstream['status'] == 'PASS_EXACT_STORE_OVERLAY_SOURCE_AND_BYTE_CLOSURE'
    elif built.get('schema') == 'GLM53_NSR2_MHC_PREFILL_ROOT_BUILD_ACTUAL_V1':
        assert built['status'] == 'PASS_CPU_NIX_BUILD_AND_EXACT_NSR2_PACKAGE_CLOSURE'
        assert type(built['actual_tool_exit']) is int and built['actual_tool_exit'] == 0
        assert type(built['runtime']) is str and built['runtime'] == binding['runtime']
        proof_ref = built['construction_correspondence']
        assert proof_ref == {'path':str(Path(binding['runtime'])/'share/nsr2-forced-reference/correspondence.json'),
            'sha256':'83a0f18aa0451525b34d66848df58615c62976c6a0b78fbd59a474fd0fa4631c'}
        assert sha(proof_ref['path']) == proof_ref['sha256']
        proof = module.read(proof_ref['path'])
        assert proof['schema'] == 'GLM53_NSR2_FORCED_REFERENCE_PACKAGE_CORRESPONDENCE_V1'
        assert proof['status'] == 'PASS_EXACT_STORE_OVERLAY_SOURCE_AND_BYTE_CLOSURE'
        assert proof['candidate_runtime'] == binding['runtime']
        assert proof['baseline_runtime'] == value['production_baseline'] == '/nix/store/nsr2b0ff9ddc2zsgkgj0pyrf8i4jmz68-sglang-rocm-gfx1151-0.5.20'
        assert built['mhc_prefill'] == proof['mhc_prefill'] == reader.MHC_PREFILL_PROFILE
        assert built['mhc_prefill']['enabled'] is True
    else:
        assert built['schema'] == 'GLM53_NSR2_FORCED_REFERENCE_ROOT_BUILD_ACTUAL_V1'
        assert built['status'] == 'PASS_CPU_NIX_BUILD_AND_EXACT_NSR2_PACKAGE_CLOSURE'
        assert type(built['actual_tool_exit']) is int and built['actual_tool_exit'] == 0
        assert built['runtime'] == binding['runtime'] and built['production_baseline'] == value['production_baseline']
    launcher_build = binding['launcher_build_receipt']
    assert sha(launcher_build['path']) == launcher_build['sha256']
    compiled = module.read(launcher_build['path'])
    assert compiled['schema'] == 'GLM53_NSR2_DIAGNOSTIC_LAUNCHER_ROOT_BUILD_ACTUAL_V1'
    assert compiled['status'] == 'PASS_CPU_NIX_LAUNCHER_BUILD_AND_SOURCE_GATE'
    assert type(compiled['actual_tool_exit']) is int and compiled['actual_tool_exit'] == 0
    assert compiled['runtime'] == binding['runtime'] and compiled['launcher'] == binding['launcher']
    if observer:
        assert compiled['runtime_build_receipt'] == runtime_build, 'OBSERVER_LAUNCHER_RUNTIME_BUILD_MISMATCH'
    runtime, launcher = Path(binding['runtime']), Path(binding['launcher'])
    evidence = reader.qualify(runtime, launcher, value)
    stored = launcher / 'share/nsr2-forced-reference/launcher-source.json'
    archived = module.read(stored)
    assert archived['schema'] == reader.SCHEMA and archived['status'] == evidence['status']
    assert archived['file_pins'] == evidence['file_pins']
    assert compiled['launcher_source'] == {'path': str(stored), 'sha256': sha(stored)}
    pins = dict(evidence['file_pins']); pins[str(stored)] = sha(stored)
    if observer:
        exact = dict(chain['runtime_file_pins'])
        exact.update({row['path']:row['sha256'] for name,row in evidence['original_sources'].items()
                      if name not in ('builder','node_source')})
        for row in (evidence['launcher_script'],evidence['observer_source_plan'],evidence['observer_installed_CPU']):
            exact[row['path']] = row['sha256']
        exact[str(stored)] = sha(stored)
        assert pins == exact, 'WRONG_OBSERVER_STAGE_PIN_UNION'
    namespace = module.G / 'runs' / LABEL
    assert not namespace.exists() and not namespace.is_symlink()
    return dict(schema=SCHEMA + '_PLAN_V1', status='LOCAL_PLAN_ONLY', label=LABEL,
        source_sha256=sha(__file__), binding_plan_sha256=sha(CONTRACT),
        base_helper_sha256=module.BASE_SHA, predecessor_stage_sha256=BASE_SHA,
        ops_sha256=module.OPS_SHA, health_sha256=module.HEALTH_SHA,
        bootstrap_manifest_sha256=module.MANIFEST,
        runtime_build_receipt_sha256=runtime_build['sha256'],
        launcher_build_receipt_sha256=launcher_build['sha256'],
        copy_store_path=str(launcher), runtime=str(runtime), file_pins=pins,
        rank_hosts=list(module.HOSTS), copy_bound_per_host_seconds=120,
        whole_root_outer_bound_seconds=1000, lease_or_child_opened=False,
        serving_mutations=False, GPU_or_RDMA_initialization=False,
        qualification_scope='Closure/source staging only; no activation, loaded-module or model qualification')


def verified(row, value):
    assert type(row) is dict and set(row) == {'schema', 'files', 'GPU_or_RDMA_initialization', 'serving_mutations'}
    assert row['schema'] == SCHEMA + '_VERIFY_V1'
    assert row['GPU_or_RDMA_initialization'] is False and row['serving_mutations'] is False
    assert type(row['files']) is dict and set(row['files']) == set(value['file_pins'])
    assert all(v is True for v in row['files'].values())
    return row


def controller():
    assert sha(BASE) == BASE_SHA
    module = load('nsr2_reviewed_stage_owned', BASE)
    module.__file__ = __file__
    # The unchanged run body checks this whole binding file again before closing.
    module.COMPILE, module.COMPILE_SHA, module.LABEL = CONTRACT, sha(CONTRACT), LABEL
    module.REMOTE = module.REMOTE.replace('GLM53_LAYER_CAPTURE_STAGE_VERIFY_V2', SCHEMA + '_VERIFY_V1')
    module.plan = lambda require_frozen=False: plan(module, require_frozen)
    module.verified = verified
    original = inspect.getsource(module.run)
    changed = original
    for before, after in {
        'GLM53_LAYER_CAPTURE_RUNTIME_STAGE_RESULT_V2': SCHEMA + '_RESULT_V1',
        'PINNED_LAYER_CAPTURE_RUNTIME_STAGED': 'PINNED_NSR2_DIAGNOSTIC_RUNTIME_STAGED',
        'FAILED_LAYER_CAPTURE_RUNTIME_STAGE': 'FAILED_NSR2_DIAGNOSTIC_RUNTIME_STAGE',
        "'build_receipt_sha256':COMPILE_SHA": "'binding_plan_sha256':COMPILE_SHA",
    }.items():
        assert before in changed; changed = changed.replace(before, after)
    module.reused_run_original, module.reused_run_source = original, changed
    exec(compile(changed, '<nsr2-stage-unchanged-owned-lifecycle>', 'exec'), module.__dict__)
    return module


def main():
    global CONTRACT, LABEL
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', action='store_true')
    parser.add_argument('--plan', type=Path, help='Fresh source-bound launcher/stage plan')
    parser.add_argument('--label', help='Fresh codex- stage namespace')
    args = parser.parse_args()
    if args.label is not None:
        if re.fullmatch(r'codex-[a-z0-9][a-z0-9_-]{0,63}', args.label) is None:
            raise ValueError('INVALID_STAGE_LABEL')
        LABEL = args.label
    if args.plan is not None:
        CONTRACT = args.plan.resolve()
    module = controller()
    if args.run:
        return module.run()
    print(json.dumps(module.plan(), sort_keys=True, indent=2)); return 0


if __name__ == '__main__':
    raise SystemExit(main())
