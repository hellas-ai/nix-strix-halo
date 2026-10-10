#!/usr/bin/env python3
"""Prepare an UNSEALED, local-only B3 -> 0064 serial-control review candidate.

This does not promote a bundle, import the installed package, or execute a
subprocess. Existing transport.verify rejects the resulting manifest status.
"""
import argparse
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import shlex
import sys

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
G = Path('/mnt/Home/src/nixos-config/artifacts/glm53-campaign')
BASE = G / 'codex/serial-prefix-control-arm-v3'
BASE_SHA = '1d61ecc25d69ee5c81f2c329c0e8f87c944a54da7d0ec35d8bad3e6a06be7549'
PLAN_SHA = '25b6ecc6e4997f735805ec7d092411fcfe6ed994c6518a36bb1a4d1c00ed5e9b'
OLD_RUNTIME = '/nix/store/5m3ik9zgcdfks27k2zzpjbs7nx7pdrcb-sglang-rocm-gfx1151-0.5.20'
OLD_SERVE = '/nix/store/i03zhxwxvbdd45g3hmvpdmy61q1wkh2s-glm53-serve'
RUNTIME = '/nix/store/ixij0z28hx9j656rk2vw6l71aj4hi94d-sglang-rocm-gfx1151-0.5.20'
SERVE = '/nix/store/h3a3jwwr71z9ii7m2lwyy55mj7cd59b6-glm53-serve'
UNIFIED = 'srt/mem_cache/unified_radix_cache.py'
UNSEALED = 'UNSEALED_0064_SERIAL_CANDIDATE_ROOT_REVIEW_REQUIRED'
PROOFS = {
    'installed_cpu': ('codex/unified-cache-geometry-installed-built-output-root-v1.json',
        '326655a78089f5194c51b03f0fe01c8ce0a9decc0f812cc4ce6b8eb308e1ca10'),
    'correspondence': ('codex/unified-cache-package-correspondence-root-v1.json',
        '2976d5b9c257e2a8bec2bbb5f12726181a4f30b644bed4f93be85f3ae5b08dbf'),
    'independent': ('codex/unified-cache-package-correspondence-vk-independent-source-v1.json',
        '1a93d0f6896a52186950c75eaf9d4a8fa1bb4912b882503fad6d6f2e3e20722d'),
    'historical_cache_class': ('runs/codex-serial-prefix-control-v3-diagnostic-v9/result.json',
        'cbe9aae300744efab0cb89ab4757fa02047b73684a34aee8783cf1d07cdf8a7d'),
}


def check(value, code):
    if not value: raise ValueError(code)


def digest(data): return hashlib.sha256(data).hexdigest()
def sha(path): return digest(Path(path).read_bytes())
def encoded(value): return (json.dumps(value, sort_keys=True, indent=2) + '\n').encode()


def closure(base, manifest):
    check(manifest['status'] == 'ROOT_REVIEWED_RUNTIME_SOURCE_BOUND_NOT_EXECUTED'
        and len(manifest['files']) == 42 and manifest['plan_sha256'] == PLAN_SHA,
        'ORIGINAL_B3_BINDING_REQUIRED')
    check(not base.is_symlink() and all(not p.is_symlink() for p in base.rglob('*')), 'BASE_SYMLINK')
    actual = {str(p.relative_to(base)) for p in base.rglob('*') if p.is_file()}
    check(actual == set(manifest['files']) | {'manifest.json'}, 'BASE_EXACT_INVENTORY')
    data = {}
    for name, pin in manifest['files'].items():
        p = Path(name)
        check(not p.is_absolute() and '..' not in p.parts, 'BASE_RELATIVE_PATH')
        data[name] = (base / p).read_bytes()
        check(digest(data[name]) == pin, 'BASE_FILE_PIN')
    check(digest(data['plan.json']) == PLAN_SHA, 'BASE_PLAN_PIN')
    return data


def validate_cpu(cpu):
    check(cpu['status'] == 'PASS_CPU_SOURCE_ENTRYPOINTS_NATIVE_UNTESTED'
        and cpu['version'] == 2 and cpu['source_mode'] == 'installed_candidate_reverse_patch'
        and cpu['installed_binding']['source'] == RUNTIME + '/lib/python3.13/site-packages/sglang'
        and cpu['installed_binding']['actual_candidate_method_bodies_executed'] is True,
        'INSTALLED_ACTUAL_METHOD_CPU_PROOF_REQUIRED')
    check(all(cpu[k] is False for k in ('GPU_initialized', 'GPU_qualified', 'deployed',
        'numeric_policy_changed', 'old_bundle_or_run_changed')), 'CPU_PROOF_SCOPE')
    pins = cpu['proposed_pins']
    check(len(pins) == 9 and UNIFIED in pins
        and all(cpu['installed_binding']['pins'][k] == v for k, v in pins.items()), 'CPU_SOURCE_PINS')
    return pins


def validate_correspondence(value, cpu):
    check(value['schema'] == 'glm53-unified-cache-package-correspondence-v1'
        and value['status'] == 'PASS_COMPLETE_INCREMENTAL_SOURCE_CORRESPONDENCE'
        and (value['baseline_runtime'], value['baseline_serve'], value['candidate_runtime'], value['candidate_serve'])
            == (OLD_RUNTIME, OLD_SERVE, RUNTIME, SERVE)
        and value['source_delta'] == {'added': [], 'deleted': [], 'changed': [UNIFIED]}
        and value['zero_fuzz_no_offset_patch_reproduces_every_changed_source'] is True,
        'EXACT_INCREMENTAL_CORRESPONDENCE_REQUIRED')
    check(value['unchanged_numerical_source']['files'] == 2088
        and value['reviewed_inputs']['patch_sha256'] == cpu['patch_sha256']
        and value['reviewed_inputs']['installed_cpu_test_sha256'] == cpu['test_sha256']
        and all(value[k] is False for k in ('gpu_initialization_or_execution',
            'installed_package_imported_or_executed', 'network_or_fleet_actions',
            'numerical_control_pass', 'sampled_law_pass')), 'CORRESPONDENCE_SCOPE')
    elf = value['shared_objects']
    check(elf['files'] == 5 and elf['all_elf_bytes_identical'] is False
        and elf['all_host_and_available_gfx1151_text_rodata_identical'] is True,
        'SCOPED_ELF_CORRESPONDENCE_REQUIRED')
    msar = next(x for x in elf['libraries'] if x['path'].endswith('/libdsv41_msar.so'))
    check(msar['byte_identical'] is False and {x['level'] for x in msar['levels']} == {'host', 'gfx1151'}
        and all(x['text_and_rodata_identical'] is True and x['unexplained_changes'] == []
            for x in msar['levels']), 'MSAR_GENERATED_METADATA_SCOPE')
    check(len(value['runtime_entrypoints']) == 12 and len(value['launcher_entrypoints']) == 1
        and all(x['runtime_path_only_change'] is True
            for x in value['runtime_entrypoints'] + value['launcher_entrypoints']), 'WRAPPER_PATH_ONLY_CHANGE')


def validate_observation(value):
    check(value['status'] == 'PASS_DIAGNOSTIC_COLLECTION' and value['numerical_control_qualified'] is False,
        'HISTORICAL_DIAGNOSTIC_SCOPE')
    rows = []
    for host, rank in (('strix-1', 3), ('strix-2', 2), ('strix-3', 0), ('strix-4', 1)):
        node = value['nodes'][host][0]['node_diagnostic']
        records = node['journal']['candidate_cache_startup']
        check(len(records) == 1, 'HISTORICAL_CACHE_CLASS_COUNT')
        r = records[0]; c = node['candidate']
        check(c['rank'] == rank and r['pid'] == c['pid'] and node['current_boot'] == c['boot']
            and r['source'] == 'default' and r['impl'] == 'UnifiedRadixCache'
            and r['hybrid_ssm'] is True and all(r[k] is False for k in
                ('hybrid_swa', 'hicache_attached', 'streaming_wrapped')), 'HISTORICAL_CACHE_CLASS_IDENTITY')
        rows.append({'host': host, 'rank': rank, 'candidate': c, 'timestamp_us': r['timestamp_us'],
                     'registry_source_sha256': r['registry_source_sha256'], 'impl': r['impl']})
    return rows


def prepare(out):
    out = out.absolute()
    check(not out.exists() and not any(p.is_symlink() for p in (out, *out.parents))
        and not any(out.is_relative_to(p) for p in (BASE, HERE, Path('/nix/store'), G / 'runs')),
        'FRESH_UNSEALED_NAMESPACE_REQUIRED')
    check(sha(BASE / 'manifest.json') == BASE_SHA, 'BASE_MANIFEST_PIN')
    original = json.loads((BASE / 'manifest.json').read_bytes()); data = closure(BASE, original)
    proofs = {}; proof_bytes = {}
    for key, (name, pin) in PROOFS.items():
        b = (G / name).read_bytes(); check(digest(b) == pin, 'PROOF_PIN_' + key)
        proof_bytes[key] = b; proofs[key] = json.loads(b)
    cpu = proofs['installed_cpu']; additions = validate_cpu(cpu)
    corr = proofs['correspondence']; validate_correspondence(corr, cpu)
    independent = proofs['independent']
    check(independent['status'] == 'PASS_SCOPED_SOURCE_CPU_AND_SAVED_CORRESPONDENCE_BINDING_REVIEW'
        and independent['candidate_runtime'] == RUNTIME and independent['candidate_serve'] == SERVE
        and independent['completed_root_correspondence_binding']['receipt']['sha256'] == PROOFS['correspondence'][1]
        and independent['numerical_control_pass'] is False and independent['sampled_law_pass'] is False,
        'INDEPENDENT_INCREMENTAL_PROOF')
    observed = validate_observation(proofs['historical_cache_class'])
    binding = deepcopy(original['binding'])
    check((binding['runtime'], binding['serve']) == (OLD_RUNTIME, OLD_SERVE), 'BASE_OUTPUTS')
    for name, pin in additions.items():
        check(name not in binding['runtime_source_inventory'] or binding['runtime_source_inventory'][name] == pin,
            'RETAINED_TRACE_SOURCE_CHANGED')
        binding['runtime_source_inventory'][name] = pin
    source = Path(RUNTIME) / 'lib/python3.13/site-packages/sglang'
    for name, pin in binding['runtime_source_inventory'].items():
        check(sha(source / name) == pin, 'ACTUAL_CANDIDATE_SOURCE_PIN')
    for name, pin in corr['unchanged_numerical_source']['trace_sampler_reference_pins'].items():
        check(binding['runtime_source_inventory'][name] == pin, 'TRACE_SAMPLER_REFERENCE_UNCHANGED')
    check('ENABLED = os.environ.get("SGLANG_GLM53_PREFILL_GEOMETRY_TRACE", "0") == "1"'
        in (source / 'srt/managers/glm53_prefill_geometry_trace.py').read_text(), 'OBSERVER_DEFAULT_OFF')
    binding.update(runtime=RUNTIME, serve=SERVE, revision=None,
        status='CPU_SOURCE_CORRESPONDENCE_ONLY_ROOT_REVIEW_PENDING', root_review_receipt=None,
        runtime_wrapper_sha256=sha(Path(RUNTIME) / 'bin/sglang-python'),
        launcher_sha256=sha(Path(SERVE) / 'bin/glm53-serve'),
        installed_cpu_receipt={'path': str(out / 'installed_cpu_receipt.json'), 'sha256': PROOFS['installed_cpu'][1]},
        source_binary_correspondence={'path': str(out / 'source_binary_correspondence.json'), 'sha256': PROOFS['correspondence'][1]})
    for key in ('local_python', 'remote_python'):
        check(sha(binding[key]) == original['interpreters'][key]['sha256'], 'INTERPRETER_CHANGED')
    provenance = deepcopy(original['launcher_provenance'])
    for key, row in provenance.items():
        if type(row) is not dict: continue
        path = row['path'].replace(OLD_SERVE, SERVE).replace(OLD_RUNTIME, RUNTIME)
        if key != 'launcher': check(sha(path) == row['sha256'], 'LAUNCHER_DEPENDENCY_CHANGED')
        row.update(path=path, sha256=sha(path))
        if 'resolved_path' in row: row['resolved_path'] = str(Path(path).resolve())
    check((Path(SERVE) / 'bin/glm53-serve').read_bytes()
        == (Path(OLD_SERVE) / 'bin/glm53-serve').read_bytes().replace(OLD_RUNTIME.encode(), RUNTIME.encode()),
        'ACTUAL_LAUNCHER_PATH_ONLY_CHANGE')
    plan = json.loads(data['plan.json']); plan['runtime'] = RUNTIME
    env = json.loads(data['expected-env.json']); env['plain'].update(GLM_RUNTIME=RUNTIME, GLM_SERVE_BIN=SERVE + '/bin/glm53-serve')
    arm = data['guards/glm_arm.sh'].decode(); old_g = 'G=' + str(BASE / 'guards')
    check(arm.count(old_g) == 1, 'PRIVATE_GUARD_REWRITE_COUNT')
    arm = arm.replace(old_g, 'G=' + shlex.quote(str(out / 'guards')))
    historical = {'historical/b3-manifest.json': (BASE / 'manifest.json').read_bytes(),
        'historical/b3-installed_cpu_receipt.json': data['installed_cpu_receipt.json'],
        'historical/b3-source_binary_correspondence.json': data['source_binary_correspondence.json']}
    data.update(historical)
    data.update({'plan.json': encoded(plan), 'expected-env.json': encoded(env), 'guards/glm_arm.sh': arm.encode(),
        'launcher-provenance.json': encoded(provenance), 'installed_cpu_receipt.json': proof_bytes['installed_cpu'],
        'source_binary_correspondence.json': proof_bytes['correspondence'],
        'proofs/independent_incremental_review.json': proof_bytes['independent'],
        'proofs/historical_b3_cache_class.json': proof_bytes['historical_cache_class'],
        'src/prepare-candidate-v4.py': Path(__file__).read_bytes()})
    proposal = {'schema': 'glm53-serial-prefix-0064-candidate-v4', 'status': UNSEALED,
        'base_manifest_sha256': BASE_SHA, 'base_plan_sha256': PLAN_SHA,
        'base_binding': original['binding'], 'proofs': {k: {'path': str(G / p), 'sha256': h} for k, (p, h) in PROOFS.items()},
        'historical_B3_observed_cache_class': observed, 'future_B4_cache_class_observed': False,
        'retained_B3_runtime_source_pins': original['binding']['runtime_source_inventory'],
        'added_runtime_source_pins': {k: v for k, v in additions.items() if k not in original['binding']['runtime_source_inventory']},
        'original_numeric_policy_dataset_phase_order_RIDs_bounds_and_strict42_restoration_preserved': True,
        'plan_change': ['runtime'], 'environment_changes': ['GLM_RUNTIME', 'GLM_SERVE_BIN'],
        'root_binding_review': 'PENDING; historical root_review_receipt.json applies only to B3',
        'promotion': 'Root must prepare a separate reviewed fresh bundle with its final private guard path; this candidate cannot launch.',
        'source_only': True, 'installed_package_imported': False, 'GPU_actions': False, 'network_actions': False,
        'runtime_deployed': False, 'trace_completeness_qualified': False, 'numerical_control_pass': False,
        'model_quality_pass': False, 'C4_qualified': False, 'sampled_law_pass': False}
    data['migration-proposal.json'] = encoded(proposal)
    manifest = deepcopy(original)
    manifest.update(status=UNSEALED, binding=binding, launcher_provenance=provenance, plan_sha256=digest(data['plan.json']),
        files={name: digest(b) for name, b in data.items()}, reference_sources={name: {
            **row, 'path': row['path'].replace(OLD_RUNTIME, RUNTIME)} for name, row in original['reference_sources'].items()},
        source_binary_correspondence={'receipt_sha256': PROOFS['correspondence'][1],
            'status': corr['status'], 'rebuilt_ELF_byte_identity': False,
            'rebuilt_MSAR_host_and_gfx1151_text_and_rodata_identity': True,
            'scope': 'Incremental exact source and scoped text/rodata correspondence only; no execution or numerical qualification'},
        migration_proposal_sha256=digest(data['migration-proposal.json']))
    for name, row in manifest['reference_sources'].items(): check(sha(row['path']) == row['sha256'], 'REFERENCE_SOURCE_CHANGED')
    # All validation precedes namespace creation. Never overwrite any file.
    out.mkdir(parents=True, exist_ok=False)
    for name, b in data.items():
        path = out / name; path.parent.mkdir(parents=True, exist_ok=True)
        with path.open('xb') as stream: stream.write(b)
    with (out / 'manifest.json').open('xb') as stream: stream.write(encoded(manifest))
    return {'status': UNSEALED, 'candidate': str(out), 'manifest_sha256': sha(out / 'manifest.json'),
        'plan_sha256': manifest['plan_sha256'], 'listed_files': len(data),
        'runtime_source_pins': len(binding['runtime_source_inventory']), 'source_only': True}


def main():
    parser = argparse.ArgumentParser(description=__doc__); parser.add_argument('--out', type=Path, required=True)
    print(json.dumps(prepare(parser.parse_args().out), sort_keys=True))


if __name__ == '__main__': main()
