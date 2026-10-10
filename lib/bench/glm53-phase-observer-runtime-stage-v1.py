#!/usr/bin/env python3
"""Stage the explicit observer closure with the reviewed owned lifecycle."""
import argparse
import hashlib
import importlib.util
import inspect
import json
from pathlib import Path
import sys

sys.dont_write_bytecode = True
BENCH = Path(__file__).resolve().parent
BASE = Path('/mnt/Home/src/nix-strix-halo-glm53-roofline/lib/bench/glm53-layer-input-runtime-stage-v2.py')
BASE_SHA = '7f81ee4190eb1b9e83824502aa0c5baccd4ce5f598036ff30249511453bfb25c'
BUILD = BENCH / 'results/glm53-phase-observer-build-v1.json'
BUILD_SHA = '0607e15804a0df266b63f17556103a9b745596bb050ae899895324c1be43a09b'
LABEL = 'codex-glm53-phase-observer-runtime-stage-v1'
SCHEMA = 'GLM53_PHASE_OBSERVER_RUNTIME_STAGE'


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def plan(module, require_frozen=False):
    if BUILD_SHA is None:
        assert not require_frozen, 'ACTUAL_PHASE_OBSERVER_BUILD_NOT_BOUND'
        return dict(schema=SCHEMA + '_PLAN_V1', status='LOCAL_PLAN_UNBOUND',
                    binding_pending=True, unbound_fields=['BUILD_SHA'],
                    label=LABEL, whole_root_outer_bound_seconds=1000,
                    lease_or_child_opened=False, serving_mutations=False,
                    GPU_or_RDMA_initialization=False)
    assert isinstance(BUILD_SHA, str) and len(BUILD_SHA) == 64
    assert all(c in '0123456789abcdef' for c in BUILD_SHA)
    assert sha(BUILD) == BUILD_SHA
    assert sha(BASE) == BASE_SHA
    assert sha(module.BASE) == module.BASE_SHA and sha(module.OPS) == module.OPS_SHA
    assert sha(module.HEALTH) == module.HEALTH_SHA
    assert sha(module.F / 'manifest.json') == module.MANIFEST
    manifest = module.read(module.F / 'manifest.json')
    assert all(sha(module.F / n) == h for n, h in manifest['files'].items())
    build = module.read(BUILD)
    assert build['schema'] == 'GLM53_PHASE_OBSERVER_BUILD_V1'
    assert build['status'] == 'PASS_CPU_PACKAGE_BUILD_AND_SOURCE_PINS'
    assert type(build['actual_build_exit']) is int and build['actual_build_exit'] == 0
    assert build['phase_observer_enabled_by_default'] is False
    assert build['fleet_staging_or_activation_performed'] is False
    assert build['phase_marker_ELF_built_by_this_runtime'] is False
    assert build['phase_marker_ELF_provider_identity_and_output_bindings'] == 'UNBOUND'
    correspondence = build['source_correspondence']
    assert correspondence['schema'] == 'GLM53_PHASE_OBSERVER_INSTALLED_PYTHON_INVENTORY_V1'
    assert correspondence['status'] == 'PASS_EXACT_OBSERVER_SOURCE_DIFF'
    assert type(correspondence['source_pin_count']) is int and correspondence['source_pin_count'] == 24
    sources = correspondence['installed_source_pins']
    assert type(sources) is dict and len(sources) == 24
    assert all(isinstance(n, str) and not Path(n).is_absolute() and '..' not in Path(n).parts for n in sources)
    assert all(isinstance(h, str) and len(h) == 64 and all(c in '0123456789abcdef' for c in h) for h in sources.values())
    artifact = build['source_correspondence_artifact']
    assert sha(artifact['path']) == artifact['sha256']
    assert module.read(artifact['path']) == correspondence
    runtime, launcher = Path(build['runtime']), Path(build['launcher'])
    assert str(runtime).startswith('/nix/store/') and str(launcher).startswith('/nix/store/')
    site = runtime / 'lib/python3.13/site-packages/sglang'
    pins = {str(site / n): h for n, h in sources.items()}
    for key in ('runtime_derivation', 'launcher_derivation', 'launcher_script',
                'native_msar', 'native_msar_source'):
        assert sha(build[key]['path']) == build[key]['sha256']
    assert build['launcher_script']['path'] == str(launcher / 'bin/glm53-serve')
    assert str(runtime) in Path(build['launcher_script']['path']).read_text()
    assert build['native_msar']['path'] == str(site / 'srt/distributed/device_communicators/libdsv41_msar.so')
    for key in ('launcher_script', 'native_msar'):
        pins[build[key]['path']] = build[key]['sha256']
    pins['/nix/store/b61p3g78rkw9xyzgmcf53zbildc44gcc-mscclpp-gfx1151-0.9.0/lib/libmscclpp.so.0'] = '1766e76e9ceed8d7a2df97d8c1f8b5edd4d738b05951fe9d860dab25e8d49b30'
    pins[module.PYTHON] = sha(module.PYTHON)
    assert len(pins) == 28 and all(sha(n) == h for n, h in pins.items())
    namespace = module.G / 'runs' / LABEL
    assert not namespace.exists() and not namespace.is_symlink()
    return dict(schema=SCHEMA + '_PLAN_V1', status='LOCAL_PLAN_ONLY',
                source_sha256=sha(__file__), base_helper_sha256=module.BASE_SHA,
                predecessor_stage_sha256=BASE_SHA, ops_sha256=module.OPS_SHA,
                health_sha256=module.HEALTH_SHA, bootstrap_manifest_sha256=module.MANIFEST,
                compile_receipt_sha256=BUILD_SHA, copy_store_path=str(launcher),
                runtime=str(runtime), file_pins=pins, label=LABEL,
                rank_hosts=list(module.HOSTS), copy_bound_per_host_seconds=120,
                qualification_scope='Package/source staging only; no observer activation or live timing qualification',
                external_marker_ELF_HIP_output_identity_live_qualification='UNBOUND',
                whole_root_outer_bound_seconds=1000, lease_or_child_opened=False,
                serving_mutations=False, GPU_or_RDMA_initialization=False)


def verified(row, value):
    assert type(row) is dict and set(row) == {
        'schema', 'files', 'GPU_or_RDMA_initialization', 'serving_mutations'}
    assert row['schema'] == SCHEMA + '_VERIFY_V1'
    assert row['GPU_or_RDMA_initialization'] is False and row['serving_mutations'] is False
    assert type(row['files']) is dict and set(row['files']) == set(value['file_pins'])
    assert all(v is True for v in row['files'].values())
    return row


def controller():
    assert sha(BASE) == BASE_SHA
    module = load('phase_stage_reviewed_owned_v2', BASE)
    module.__file__ = __file__
    module.COMPILE, module.COMPILE_SHA, module.LABEL = BUILD, BUILD_SHA, LABEL
    module.REMOTE = module.REMOTE.replace('GLM53_LAYER_CAPTURE_STAGE_VERIFY_V2', SCHEMA + '_VERIFY_V1')
    module.plan = lambda require_frozen=False: plan(module, require_frozen)
    module.verified = verified
    original = inspect.getsource(module.run)
    substitutions = {
        'GLM53_LAYER_CAPTURE_RUNTIME_STAGE_RESULT_V2': SCHEMA + '_RESULT_V1',
        'PINNED_LAYER_CAPTURE_RUNTIME_STAGED': 'PINNED_PHASE_OBSERVER_RUNTIME_STAGED',
        'FAILED_LAYER_CAPTURE_RUNTIME_STAGE': 'FAILED_PHASE_OBSERVER_RUNTIME_STAGE',
    }
    changed = original
    for before, after in substitutions.items():
        assert before in changed
        changed = changed.replace(before, after)
    module.reused_run_original, module.reused_run_source = original, changed
    exec(compile(changed, '<phase-stage-unchanged-owned-lifecycle>', 'exec'), module.__dict__)
    return module


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', action='store_true')
    args = parser.parse_args()
    module = controller()
    if args.run:
        return module.run()
    print(json.dumps(module.plan(), sort_keys=True, indent=2))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
