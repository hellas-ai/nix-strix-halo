#!/usr/bin/env python3
"""Read-only source/package evidence; never imports serving or native libraries."""
import argparse
import ast
import hashlib
import json
import os
from pathlib import Path
import re
import sys

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
SCHEMA = 'GLM53_NSR2_DIAGNOSTIC_LAUNCHER_SOURCE_V1'
SITE = 'lib/python3.13/site-packages/sglang'
OBSERVER_HELPER = 'srt/managers/glm53_kda_cache_boundary.py'
OBSERVER_HOOKS = {
    'srt/model_executor/forward_batch_info.py', 'srt/models/glm5_next.py',
    'srt/layers/attention/linear/kda_backend.py', 'srt/model_executor/model_runner.py',
    'srt/mem_cache/unified_cache/components/mamba.py',
}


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


def ordinary_runtime_evidence(runtime, plan):
    """The historical proof is qualified only for its actual candidate runtime."""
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
    pins = {}
    for name, row in proof['wrapper_rebase_only'].items():
        pins[str(runtime / name)] = row['new_sha256']
    for name, pin in proof['library_bytes_identical'].items():
        pins[str(runtime / name)] = pin
    for name in proof['changed_python_files'] + proof['added_python_files']:
        pins[str(runtime / name)] = sha(runtime / name)
    for name in ('correspondence.json', 'installed-cpu.json'):
        pins[str(package / name)] = sha(package / name)
    require(all(sha(name) == pin for name, pin in pins.items()), 'BOUND_LAUNCH_FILE_CHANGED')
    return dict(proof=proof, cpu=cpu, proof_runtime=str(runtime),
        file_pins=pins, runtime_file_pins=pins,
        correspondence_sha256=sha(package / 'correspondence.json'),
        installed_CPU_sha256=sha(package / 'installed-cpu.json'))


def inventory(root):
    """Same byte/executable/symlink domain as the installed observer CPU gate."""
    result = {}
    for item in sorted(root.rglob('*')):
        name = str(item.relative_to(root))
        if item.is_symlink():
            result[name] = {'symlink': os.readlink(item)}
        elif item.is_file():
            result[name] = {'sha256': sha(item), 'executable': bool(item.stat().st_mode & 0o111)}
        else:
            require(item.is_dir(), 'OBSERVER_NONREGULAR_PACKAGE_ENTRY')
    return result


def canonical_sha(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def observer_asset(row, override, code):
    require(isinstance(row, dict) and set(row) == {'path', 'sha256'}
        and isinstance(row['path'], str) and Path(row['path']).is_absolute()
        and isinstance(row['sha256'], str) and re.fullmatch('[0-9a-f]{64}', row['sha256']) is not None,
        code + '_REF')
    path = Path(override) if override is not None else Path(row['path'])
    require(path.is_absolute() and '..' not in path.parts and path.is_file()
        and not any(p.is_symlink() for p in (path, *path.parents))
        and 0 < path.stat().st_size <= 1024 * 1024 and sha(path) == row['sha256'], code + '_BYTES')
    return json.loads(path.read_bytes()), {'path': str(path), 'sha256': row['sha256']}


class StripObserver(ast.NodeTransformer):
    def visit_ImportFrom(self, node):
        if node.module == 'sglang.srt.managers' and any(n.name == 'glm53_kda_cache_boundary' for n in node.names):
            return None
        return self.generic_visit(node)

    def visit_If(self, node):
        if ast.dump(node.test, include_attributes=False) == ast.dump(
                ast.parse('_glm53_boundary.ENABLED', mode='eval').body, include_attributes=False):
            return None
        return self.generic_visit(node)

    def visit_AnnAssign(self, node):
        if isinstance(node.target, ast.Name) and node.target.id == 'glm53_kda_cache_boundary':
            return None
        return self.generic_visit(node)


def observer_correspondence(base, runtime, source_plan):
    require(source_plan['schema'] == 'GLM53_KDA_CACHE_BOUNDARY_PLAN_V2'
        and source_plan['mode'] == 'packed_range'
        and source_plan['source_package'] == str(base / SITE), 'OBSERVER_EXACT_BASE_PLAN')
    original = source_plan['original_source_sha256']; applied = source_plan['applied_source_sha256']
    context = source_plan['context_source_sha256']; ast_pins = source_plan['original_source_ast_sha256']
    require(set(original) == OBSERVER_HOOKS and set(ast_pins) == OBSERVER_HOOKS
        and set(applied) == OBSERVER_HOOKS | {OBSERVER_HELPER} and not set(context) & set(applied),
        'OBSERVER_EXACT_HOOK_INVENTORY')
    for rows in (original, applied, context, ast_pins):
        require(isinstance(rows, dict) and rows and all(isinstance(n, str) and n
            and not Path(n).is_absolute() and '..' not in Path(n).parts
            and isinstance(p, str) and re.fullmatch('[0-9a-f]{64}', p) is not None for n, p in rows.items()),
            'OBSERVER_SOURCE_PIN_DOMAIN')
    require(not (base / SITE / OBSERVER_HELPER).exists(), 'OBSERVER_ALREADY_IN_BASE')
    for name, pin in (original | context).items():
        require(sha(base / SITE / name) == pin, 'OBSERVER_BASE_SOURCE_CHANGED')
    for name, pin in (applied | context).items():
        require(sha(runtime / SITE / name) == pin, 'OBSERVER_CANDIDATE_SOURCE_CHANGED')
    for name in original:
        before = ast.dump(ast.parse((base / SITE / name).read_text()), include_attributes=False)
        after = ast.dump(StripObserver().visit(ast.parse((runtime / SITE / name).read_text())), include_attributes=False)
        require(before == after and hashlib.sha256(before.encode()).hexdigest() == ast_pins[name],
                'OBSERVER_FULL_AST_RESTORATION')
    old, new = inventory(base), inventory(runtime)
    removed = set()
    for name in original:
        source = Path(SITE) / name
        prefix = str(source.parent / '__pycache__' / (source.stem + '.'))
        removed.update(n for n in old if n.startswith(prefix) and n.endswith('.pyc'))
    require(old.keys() - new.keys() == removed and new.keys() - old.keys() == {SITE + '/' + OBSERVER_HELPER},
            'OBSERVER_EXACT_ADDED_REMOVED_INVENTORY')
    wrappers = {n for n in old if n.startswith('bin/') and 'sha256' in old[n]
                and str(base).encode() in (base / n).read_bytes()}
    changed = {n for n in old.keys() & new.keys() if old[n] != new[n]}
    source_changes = {SITE + '/' + n for n in original}
    require(changed == source_changes | wrappers, 'OBSERVER_UNEXPECTED_PACKAGE_BYTE_CHANGE')
    for name in wrappers:
        before = (base / name).read_bytes(); after = (runtime / name).read_bytes()
        require(before.startswith(b'#!') and after == before.replace(str(base).encode(), str(runtime).encode())
            and str(base).encode() not in after and old[name]['executable'] == new[name]['executable'],
            'OBSERVER_WRAPPER_NOT_SELF_PATH_ONLY')
    for name in source_changes:
        require(old[name]['executable'] == new[name]['executable'], 'OBSERVER_SOURCE_EXECUTABLE_CHANGED')
    kernels = [n for n in old if '/kernels/' in n and not n.endswith('.pyc')]
    libraries = [n for n in old if n.endswith('.so')]
    require(all(old[n] == new[n] for n in kernels + libraries), 'OBSERVER_KERNEL_OR_ELF_CHANGED')
    upstream_path = base / 'share/nsr2-forced-reference/correspondence.json'
    prior = json.loads(upstream_path.read_bytes())
    unchanged = {n: old[n] for n in old.keys() & new.keys() if n not in changed}
    return dict(schema='GLM53_KDA_CACHE_BOUNDARY_OBSERVER_CORRESPONDENCE_V1',
        status='PASS_EXACT_OBSERVER_OVERLAY_RELATIVE_TO_IMMEDIATE_BASE', baseline_runtime=str(base),
        immediate_observer_base=str(base), candidate_runtime=str(runtime),
        upstream_package_correspondence=dict(path=str(upstream_path), sha256=sha(upstream_path),
            baseline_runtime=prior['baseline_runtime'], candidate_runtime=prior['candidate_runtime'], status=prior['status']),
        baseline_inventory_sha256=canonical_sha(old), candidate_inventory_sha256=canonical_sha(new),
        unchanged_entries=len(unchanged), unchanged_inventory_sha256=canonical_sha(unchanged),
        baseline_files=len(old), candidate_files=len(new), changed_sources=sorted(source_changes),
        observer_sources={n: dict(baseline_sha256=original[n], patched_sha256=applied[n],
            original_ast_sha256=ast_pins[n]) for n in original},
        added_observer_helper=dict(path=OBSERVER_HELPER, sha256=applied[OBSERVER_HELPER]),
        self_path_only_wrapper_rebases=sorted(wrappers), removed_stale_bytecode=sorted(removed),
        kernel_source_files_byte_identical=len(kernels), library_bytes_identical={n: old[n] for n in libraries},
        all_other_package_entries_byte_identical=True, loaded_runtime_or_model_qualified=False)


def runtime_evidence(runtime, plan, observer_plan=None, observer_cpu=None):
    """Prove runtime bytes; retain upstream CPU evidence under its original identity."""
    runtime = Path(runtime)
    require(plan['schema'] == 'GLM53_NSR2_DIAGNOSTIC_LAUNCHER_STAGE_PLAN_V1', 'WRONG_LAUNCH_PLAN')
    if 'kda_observer' not in plan:
        require(observer_plan is None and observer_cpu is None, 'UNMARKED_OBSERVER_INPUTS')
        return ordinary_runtime_evidence(runtime, plan)
    marker = plan['kda_observer']
    require(isinstance(marker, dict) and set(marker) == {'enabled', 'immediate_base', 'plan', 'installed_cpu'}
        and marker['enabled'] is True, 'OBSERVER_MARKER_SCHEMA')
    require(isinstance(marker['immediate_base'], str), 'OBSERVER_IMMUTABLE_IMMEDIATE_BASE')
    base = Path(marker['immediate_base'])
    require(base.parent == runtime.parent == Path('/nix/store')
        and base != runtime and str(base) != plan['production_baseline'], 'OBSERVER_IMMUTABLE_IMMEDIATE_BASE')
    source_plan, source_ref = observer_asset(marker['plan'], observer_plan, 'OBSERVER_PLAN')
    cpu, cpu_ref = observer_asset(marker['installed_cpu'], observer_cpu, 'OBSERVER_CPU')
    upstream = ordinary_runtime_evidence(base, plan)
    closure = observer_correspondence(base, runtime, source_plan)
    require(cpu['schema'] == 'GLM53_KDA_CACHE_BOUNDARY_INSTALLED_CPU_V1'
        and cpu['status'] == 'PASS_INSTALLED_SOURCE_DEFAULT_OFF_CPU_ONLY'
        and cpu['explicit_base_verified'] is True and cpu['native_imports'] is False
        and cpu['gpu_execution'] is False and cpu['model_numerical_qualification'] is False
        and type(cpu['source_pins']) is int and cpu['source_pins'] == len(source_plan['applied_source_sha256'] | source_plan['context_source_sha256'])
        and cpu['source_package'] == str(base / SITE) and cpu['plan_sha256'] == source_ref['sha256']
        and cpu['package_correspondence'] == closure, 'OBSERVER_INSTALLED_CPU_NOT_EXACT_RECOMPUTED_CLOSURE')
    # These copies deliberately retain d41 identities. They are never presented
    # as installed-CPU or ordinary correspondence evidence for the observer.
    for name in ('correspondence.json', 'installed-cpu.json'):
        require((runtime / 'share/nsr2-forced-reference' / name).read_bytes()
            == (base / 'share/nsr2-forced-reference' / name).read_bytes(), 'OBSERVER_INHERITED_PROOF_CHANGED')
    pins = dict(upstream['file_pins'])
    for name, pin in (source_plan['applied_source_sha256'] | source_plan['context_source_sha256']).items():
        pins[str(runtime / SITE / name)] = pin
    for name in closure['self_path_only_wrapper_rebases']:
        pins[str(runtime / name)] = sha(runtime / name)
    for name, row in closure['library_bytes_identical'].items():
        pins[str(runtime / name)] = row['sha256']
    for name in ('correspondence.json', 'installed-cpu.json'):
        pins[str(runtime / 'share/nsr2-forced-reference' / name)] = sha(runtime / 'share/nsr2-forced-reference' / name)
    require(all(sha(name) == pin for name, pin in pins.items()), 'BOUND_OBSERVER_RUNTIME_FILE_CHANGED')
    return dict(upstream, file_pins=pins, runtime_file_pins=pins, observer_correspondence=closure,
        observer_source_plan=source_ref, observer_installed_CPU=cpu_ref,
        evidence_refs=dict(observer_plan=source_ref, observer_installed_cpu=cpu_ref),
        inherited_CPU_qualified_runtime=str(base), observer_loaded_runtime_or_model_qualified=False)


def qualify(runtime, launcher, plan, builder=None, node_source=None, observer_plan=None, observer_cpu=None):
    require(plan['schema'] == 'GLM53_NSR2_DIAGNOSTIC_LAUNCHER_STAGE_PLAN_V1', 'WRONG_LAUNCH_PLAN')
    require(str(runtime).startswith('/nix/store/') and str(launcher).startswith('/nix/store/'),
            'IMMUTABLE_STORE_OUTPUT_REQUIRED')
    require(str(runtime) != plan['production_baseline'], 'DIAGNOSTIC_OVERLAY_REQUIRED')
    evidence = sources(plan, builder, node_source)
    script = launcher / 'bin/glm53-serve'
    require(script.read_bytes() == script_expected(plan, runtime), 'LAUNCHER_NOT_EXACT_RUNTIME_PATH_REBASE')
    if 'kda_observer' in plan:
        root = launcher / 'share/nsr2-forced-reference'
        observer_plan = observer_plan or root / 'kda-observer-plan.json'
        observer_cpu = observer_cpu or root / 'kda-observer-installed-cpu.json'
    chain = runtime_evidence(runtime, plan, observer_plan, observer_cpu)
    pins = {row['path']: row['sha256'] for key, row in evidence.items()
            if key not in ('builder', 'node_source')}
    pins[str(script)] = sha(script)
    pins.update(chain['runtime_file_pins'])
    if 'kda_observer' in plan:
        pins.update({row['path']: row['sha256'] for row in chain['evidence_refs'].values()})
    return dict(schema=SCHEMA, status='PASS_EXACT_NSR2_OVERLAY_LAUNCH_SOURCE_ONLY',
        runtime=str(runtime), launcher=str(launcher), baseline_runtime=plan['production_baseline'],
        launcher_script={'path': str(script), 'sha256': sha(script)},
        original_sources=evidence, file_pins=pins, file_pin_count=len(pins),
        correspondence_sha256=chain['correspondence_sha256'],
        installed_CPU_sha256=chain['installed_CPU_sha256'],
        observed_running_scheduler_module_or_mapped_library_identity=False,
        source_asserted_PM4_preload_order=['HSA', 'amd_comgr', 'HIP'],
        source_asserted_cache_ID=str(runtime) + '-pm4',
        activated_staged_built_by_this_reader=False,
        numerical_model_sampling_law_performance_roofline_assessed=False,
        **(dict(proof_runtime=chain['proof_runtime'], runtime_file_pins=chain['runtime_file_pins'],
            observer_source_plan=chain['observer_source_plan'], observer_installed_CPU=chain['observer_installed_CPU'],
            observer_correspondence=chain['observer_correspondence'], kda_observer=dict(immediate_base=chain['proof_runtime'],
            candidate_runtime=str(runtime), upstream_proof=chain['proof'], upstream_CPU=chain['cpu'],
            observer_correspondence=chain['observer_correspondence'],
            observer_source_plan=chain['observer_source_plan'], observer_installed_CPU=chain['observer_installed_CPU'],
            inherited_CPU_qualified_runtime=chain['proof_runtime'],
            observer_loaded_runtime_or_model_qualified=False)) if 'kda_observer' in plan else {}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--runtime', type=Path, required=True)
    parser.add_argument('--launcher', type=Path, required=True)
    parser.add_argument('--plan', type=Path, required=True)
    parser.add_argument('--builder', type=Path)
    parser.add_argument('--node-source', type=Path)
    parser.add_argument('--observer-plan', type=Path)
    parser.add_argument('--observer-cpu', type=Path)
    parser.add_argument('--out', type=Path, required=True)
    a = parser.parse_args()
    value = qualify(a.runtime, a.launcher, json.loads(a.plan.read_bytes()), a.builder, a.node_source,
                    a.observer_plan, a.observer_cpu)
    with a.out.open('x') as stream:
        json.dump(value, stream, sort_keys=True, indent=2, allow_nan=False); stream.write('\n')
    print(json.dumps({'status': value['status'], 'file_pin_count': value['file_pin_count']}))


if __name__ == '__main__':
    main()
