#!/usr/bin/env python3
"""Read-only 5m3 -> 0064 artifact correspondence; no installed package execution."""
import sys
sys.dont_write_bytecode = True
import argparse
import hashlib
import importlib.util
import json
import marshal
from pathlib import Path
import re
import shutil
import subprocess
import tempfile

BASELINE_RUNTIME = Path('/nix/store/5m3ik9zgcdfks27k2zzpjbs7nx7pdrcb-sglang-rocm-gfx1151-0.5.20')
BASELINE_SERVE = Path('/nix/store/i03zhxwxvbdd45g3hmvpdmy61q1wkh2s-glm53-serve')
HISTORICAL_RECEIPT_SHA = 'e1543115c08c1f8ece76331aaeff9d5597989d59712e20f0b7663ac4a107bca5'
HISTORICAL_AUDITOR_SHA = 'd7dfbc069cf4b0db8a6c0470720ad3de75fb9962100b47ed2e674d73842d8b2c'
PATCH_SHA = '4af18bc8897f26c293dccb548adb4b915feec1392935c6fc41a9d3b09e88fa16'
MODE_TEST_SHA = '1a747d7360762b940086c88050b63bd66d45d315afa646b2854460328b0cd148'
UNIFIED = 'srt/mem_cache/unified_radix_cache.py'
UNIFIED_BASELINE_SHA = '92744ae4876479c3bf7838cb6c55888d2416629f9ea1b3b37a8d0c5288a3214b'
UNIFIED_CANDIDATE_SHA = '4f2ea48f6db04b835b3e0994f5f7aebd05d49841cca744a74798d7ea2876fe76'
MSAR = 'srt/distributed/device_communicators/libdsv41_msar.so'
PROTECTED = ('kernels/', 'srt/layers/', 'srt/models/', 'srt/sampling/', 'srt/speculative/')
UNCHANGED = {
    'srt/managers/glm53_prefill_geometry_trace.py': '3d97933c30cda988a5a469693c4fe5462cf5896d17386329ef00b5dce703a80d',
    'srt/layers/sampler.py': '5ac36528a7de48a5796c376d3ee307e9ce1bb57d306eff70827f6fb169b58e5e',
    'srt/sampling/glm53_forced_decode_reference.py': 'd7c98eef773093a5f97175b0523d24cd7687dfa28c5c903c92cd9fa084b4d8d5',
}


def sha(data):
    return hashlib.sha256(data).hexdigest()


def load_helpers(path):
    assert sha(path.read_bytes()) == HISTORICAL_AUDITOR_SHA, 'Historical auditor source changed'
    spec = importlib.util.spec_from_file_location('pinned_glm53_correspondence_helpers', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def load_history(path):
    encoded = path.read_bytes()
    assert sha(encoded) == HISTORICAL_RECEIPT_SHA, 'Historical receipt changed'
    history = json.loads(encoded)
    assert history['status'] == 'PASS_COMPLETE_SOURCE_CORRESPONDENCE'
    assert Path(history['candidate_runtime']) == BASELINE_RUNTIME
    assert Path(history['candidate_serve']) == BASELINE_SERVE
    assert history['auditor_sha256'] == HISTORICAL_AUDITOR_SHA
    return history


def require_patch(path):
    encoded = path.read_bytes()
    assert sha(encoded) == PATCH_SHA, '0064 patch source changed'
    assert re.findall(rb'^\+\+\+ b/sglang/(.+)$', encoded, re.M) == [UNIFIED.encode()]


def require_source_delta(a, b, helpers):
    change = helpers.delta(a, b)
    assert change == {'added': [], 'deleted': [], 'changed': [UNIFIED]}, change
    assert a[UNIFIED]['kind'] == b[UNIFIED]['kind'] == 'file'
    assert a[UNIFIED]['mode'] == b[UNIFIED]['mode']
    assert a[UNIFIED]['sha256'] == UNIFIED_BASELINE_SHA
    assert b[UNIFIED]['sha256'] == UNIFIED_CANDIDATE_SHA
    for name, expected in UNCHANGED.items():
        assert a[name] == b[name] and a[name]['sha256'] == expected, name
    return change


def require_baseline(a, source, history, helpers):
    recorded = history['inventory']
    assert len(a) == recorded['new_all_files'] == 12083
    assert sha(helpers.canonical(a)) == recorded['new_all_manifest_sha256']
    assert len(source) == recorded['new_source_and_data_files'] == 4633
    assert sha(helpers.canonical(source)) == recorded['new_source_manifest_sha256']


def reproduce_patch(old_root, new_root, path):
    require_patch(path)
    with tempfile.TemporaryDirectory(prefix='glm53-0064-source-correspondence-') as scratch:
        target = Path(scratch) / 'sglang' / UNIFIED
        target.parent.mkdir(parents=True)
        shutil.copyfile(old_root / UNIFIED, target)
        result = subprocess.run(['patch', '--batch', '--fuzz=0', '-p1', '--input', str(path.resolve())],
                                cwd=scratch, capture_output=True, check=True)
        messages = (result.stdout + result.stderr).lower()
        assert b'offset' not in messages and b'fuzz' not in messages
        assert target.read_bytes() == (new_root / UNIFIED).read_bytes()


def normalized_code_equal(first, second, old_runtime, new_runtime, helpers):
    assert first[:4] == second[:4] == importlib.util.MAGIC_NUMBER
    a = helpers.code_normalized(marshal.loads(first[16:]), old_runtime)
    b = helpers.code_normalized(marshal.loads(second[16:]), new_runtime)
    aa, bb = marshal.dumps(a), marshal.dumps(b)
    assert aa == bb, 'Bytecode changes beyond co_filename'
    return sha(aa)


def require_cache_semantics(old, new, *, edited):
    assert old['checked'] and new['checked'], 'Unchecked bytecode cache refused'
    assert old['flags'] == new['flags'], 'Bytecode cache validation flags changed'
    if edited:
        assert not new['matches_source'], 'Candidate edited-source cache must be invalidated'
    else:
        assert old['matches_source'] == new['matches_source'], 'Unedited source cache validity changed'


def compare_bytecode(old_root, new_root, old_runtime, new_runtime, a, b, helpers):
    aa = {name: row for name, row in a.items() if name.endswith('.pyc')}
    bb = {name: row for name, row in b.items() if name.endswith('.pyc')}
    assert aa.keys() == bb.keys() and len(aa) == 7445
    normalized, semantics, headers = {}, {}, []
    for name in sorted(aa):
        assert aa[name]['kind'] == bb[name]['kind'] == 'file'
        assert aa[name]['mode'] == bb[name]['mode']
        first, second = (old_root / name).read_bytes(), (new_root / name).read_bytes()
        normalized[name] = normalized_code_equal(first, second, old_runtime, new_runtime, helpers)
        source_name = str(Path(importlib.util.source_from_cache(str(old_root / name))).relative_to(old_root))
        old_header = helpers.pyc_header(old_root / name, old_root / source_name)
        new_header = helpers.pyc_header(new_root / name, new_root / source_name)
        require_cache_semantics(old_header, new_header, edited=source_name == UNIFIED)
        semantics[name] = {'source': source_name, 'flags': old_header['flags'],
                           'old_matches_source': old_header['matches_source'], 'new_matches_source': new_header['matches_source']}
        if first[:16] != second[:16]:
            headers.append({'path': name, 'old_header_hex': first[:16].hex(), 'new_header_hex': second[:16].hex()})
    cache_validation = []
    for root in (old_root, new_root):
        source = root / UNIFIED
        cached = Path(importlib.util.cache_from_source(str(source)))
        header = helpers.pyc_header(cached, source)
        assert header['checked']
        if root == new_root:
            assert not header['matches_source'], 'Candidate edited-source cache must be invalidated'
        cache_validation.append({'root': str(root), 'source': UNIFIED, **header})
    return {'files': len(aa), 'normalized_code_manifest_sha256': sha(helpers.canonical(normalized)),
            'all_code_equal_after_only_co_filename_normalization': True, 'changed_headers': headers,
            'all_caches_checked_and_validation_flags_unchanged': True,
            'unedited_source_cache_validity_unchanged': True,
            'cache_semantics_manifest_sha256': sha(helpers.canonical(semantics)),
            'candidate_unified_cache_checked_and_invalid': True, 'edited_source_cache_validation': cache_validation,
            'scope': 'Artifact code comparison only. Checked stale caches do not identify executed Python code; no installed package is imported.'}


def compare_msar(first, second, helpers):
    if first != second:
        result = helpers.compare_msar(first, second)
        assert result['byte_identical'] is False
        return result
    host = helpers.elf(first)
    _, device_bytes = helpers.device_bundle(host['.hip_fatbin']['data'])
    levels = []
    for name, sections in (('host', host), ('gfx1151', helpers.elf(device_bytes))):
        helpers.validate_symbol_hashes(sections)
        levels.append({'level': name, 'text_sha256': sha(sections['.text']['data']),
                       'rodata_sha256': sha(sections['.rodata']['data']), 'text_and_rodata_identical': True,
                       'changed_sections': [], 'unexplained_changes': []})
    return {'byte_identical': True, 'old_sha256': sha(first), 'new_sha256': sha(second),
            'levels': levels, 'scope': 'Entire ELF byte identity including host and gfx1151. No execution qualification.'}


def compare_libraries(old_root, new_root, a, b, helpers):
    aa = {name: row for name, row in a.items() if name.endswith('.so')}
    bb = {name: row for name, row in b.items() if name.endswith('.so')}
    assert aa.keys() == bb.keys() and len(aa) == 5
    change = helpers.delta(aa, bb)
    assert change['added'] == change['deleted'] == []
    assert change['changed'] in ([], [MSAR]), 'Unreviewed shared object delta'
    rows = []
    for name in sorted(aa):
        assert aa[name]['kind'] == bb[name]['kind'] == 'file'
        assert aa[name]['mode'] == bb[name]['mode']
        first, second = (old_root / name).read_bytes(), (new_root / name).read_bytes()
        if name == MSAR:
            proof = compare_msar(first, second, helpers)
        else:
            assert first == second
            host = helpers.elf(first)
            proof = {'byte_identical': True, 'old_sha256': sha(first), 'new_sha256': sha(second),
                     'levels': [{'level': 'host', 'text_sha256': sha(host['.text']['data']),
                                 'rodata_sha256': sha(host['.rodata']['data']), 'text_and_rodata_identical': True}],
                     'scope': 'Entire host ELF byte identity. No gfx1151 bundle or execution claim.'}
        rows.append({'path': name, **proof})
    return {'files': len(aa), 'delta': change, 'libraries': rows,
            'all_elf_bytes_identical': all(row['byte_identical'] for row in rows),
            'all_host_and_available_gfx1151_text_rodata_identical': True}


def executable_binding(path):
    assert path.is_file(), str(path)
    resolved = path.resolve()
    return {'path': str(path), 'resolved': str(resolved), 'sha256': sha(resolved.read_bytes()),
            'mode': resolved.stat().st_mode & 0o777}


def entrypoint_interpreters(runtime, serve):
    paths = set()
    for root in (runtime / 'bin', serve):
        for path in sorted(root.rglob('*')):
            if not path.is_file():
                continue
            text = path.read_text()
            first = text.splitlines()[0]
            match = re.fullmatch(r'#!\s*(/nix/store/\S+/bin/(?:bash|python3(?:\.\d+)?))(?: -e)?', first)
            assert match, ('Unrecognized entrypoint interpreter', str(path))
            paths.add(Path(match[1]))
            for item in re.findall(r'/nix/store/[^\s\x22\x27$\\]+/bin/python3(?:\.\d+)?', text):
                paths.add(Path(item))
    return [executable_binding(path) for path in sorted(paths)]


def launcher_dependencies(serve, history, helpers):
    text = (serve / 'bin/glm53-serve').read_text()
    bootstrap = Path(re.search(r'export PYTHONPATH=(/nix/store/[^$\n]+)', text).group(1))
    node = Path(re.search(r'exec bash (/nix/store/[^ ]+-glm53-node.sh)', text).group(1))
    old = history['unchanged_launcher_dependencies']
    assert str(bootstrap) == old['pm4_bootstrap'] and helpers.inventory(bootstrap) == old['pm4_bootstrap_inventory']
    assert str(node) == old['node_script'] and sha(node.read_bytes()) == old['node_script_sha256']
    pm4 = {}
    for flag, filename in (('DS41_PM4_CLR', 'libamdhip64.so.7'), ('DS41_PM4_ROCR', 'libhsa-runtime64.so.1')):
        matches = re.findall(r'export ' + flag + r'=(/nix/store/[^\s]+/lib/' + re.escape(filename) + r')', text)
        assert len(matches) == 1
        pm4[flag] = executable_binding(Path(matches[0]))
    return {'pm4_bootstrap': str(bootstrap), 'pm4_bootstrap_inventory': helpers.inventory(bootstrap),
            'node_script': str(node), 'node_script_sha256': sha(node.read_bytes()), 'pm4_libraries': pm4}


def main():
    if sys.flags.optimize:
        raise RuntimeError('Correspondence qualification requires unoptimized Python assertions')
    root = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--candidate-runtime', type=Path, required=True)
    parser.add_argument('--candidate-serve', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--historical-auditor', type=Path, default=Path(__file__).with_name('glm53-package-source-correspondence.py'))
    parser.add_argument('--historical-receipt', type=Path, default=Path(__file__).parent / 'results/glm53-package-source-correspondence-v1.json')
    parser.add_argument('--patch', type=Path, default=root / 'pkgs/sglang/glm53/patches/0064-glm53-unified-cache-geometry-lifecycle.patch')
    parser.add_argument('--installed-cpu-test', type=Path, default=root / 'pkgs/sglang/glm53/tests/test-unified-cache-geometry-lifecycle-v2.py')
    args = parser.parse_args()
    assert sys.version_info[:2] == (3, 13), 'Installed pyc audit requires CPython 3.13'
    assert not args.out.exists(), 'Refuse to overwrite a saved receipt'
    assert sha(args.installed_cpu_test.read_bytes()) == MODE_TEST_SHA
    require_patch(args.patch)
    helpers, history = load_helpers(args.historical_auditor), load_history(args.historical_receipt)
    old, new = BASELINE_RUNTIME, args.candidate_runtime.resolve()
    old_serve, new_serve = BASELINE_SERVE, args.candidate_serve.resolve()
    assert new != old and new_serve != old_serve
    relative = 'lib/python3.13/site-packages/sglang'
    old_root, new_root = old / relative, new / relative
    a, b = helpers.inventory(old_root), helpers.inventory(new_root)
    source_a = {name: row for name, row in a.items() if not name.endswith(('.pyc', '.so'))}
    source_b = {name: row for name, row in b.items() if not name.endswith(('.pyc', '.so'))}
    require_baseline(a, source_a, history, helpers)
    change = require_source_delta(source_a, source_b, helpers)
    reproduce_patch(old_root, new_root, args.patch)
    numerical = {name: row for name, row in source_a.items() if name.startswith(PROTECTED)}
    assert numerical == {name: row for name, row in source_b.items() if name.startswith(PROTECTED)}
    assert len(numerical) == history['unchanged_numerical_source']['files'] == 2088
    assert sha(helpers.canonical(numerical)) == history['unchanged_numerical_source']['manifest_sha256']
    bytecode = compare_bytecode(old_root, new_root, old, new, a, b, helpers)
    libraries = compare_libraries(old_root, new_root, a, b, helpers)
    wrappers = helpers.compare_wrappers(old / 'bin', new / 'bin', old, new)
    launcher = helpers.compare_wrappers(old_serve, new_serve, old, new)
    assert len(wrappers) == len(history['runtime_entrypoints']) == 12
    assert [{'path': row['path'], 'sha256': row['old_sha256']} for row in wrappers] == [
        {'path': row['path'], 'sha256': row['new_sha256']} for row in history['runtime_entrypoints']]
    assert len(launcher) == 1 and launcher[0]['path'] == 'bin/glm53-serve'
    assert launcher[0]['old_sha256'] == history['launcher_entrypoints'][0]['new_sha256']
    interpreters = entrypoint_interpreters(old, old_serve)
    assert interpreters == entrypoint_interpreters(new, new_serve)
    dependencies = launcher_dependencies(old_serve, history, helpers)
    assert dependencies == launcher_dependencies(new_serve, history, helpers)
    receipt = {'schema': 'glm53-unified-cache-package-correspondence-v1',
        'status': 'PASS_COMPLETE_INCREMENTAL_SOURCE_CORRESPONDENCE',
        'baseline_runtime': str(old), 'candidate_runtime': str(new),
        'baseline_serve': str(old_serve), 'candidate_serve': str(new_serve),
        'auditor_sha256': sha(Path(__file__).read_bytes()), 'python_optimize': sys.flags.optimize,
        'historical_closure': {'receipt': str(args.historical_receipt), 'receipt_sha256': HISTORICAL_RECEIPT_SHA,
            'auditor': str(args.historical_auditor), 'auditor_sha256': HISTORICAL_AUDITOR_SHA,
            'scope': 'Pinned zm7 -> 5m3 correspondence plus exact 5m3 full inventory, not a numerical qualification.'},
        'reviewed_inputs': {'patch_sha256': PATCH_SHA, 'installed_cpu_test_sha256': MODE_TEST_SHA,
                           'installed_cpu_test_executed_by_this_auditor': False},
        'inventory': {'old_all_files': len(a), 'new_all_files': len(b),
            'old_all_manifest_sha256': sha(helpers.canonical(a)), 'new_all_manifest_sha256': sha(helpers.canonical(b)),
            'old_source_and_data_files': len(source_a), 'new_source_and_data_files': len(source_b),
            'old_source_manifest_sha256': sha(helpers.canonical(source_a)), 'new_source_manifest_sha256': sha(helpers.canonical(source_b))},
        'source_delta': change, 'all_source_deltas': [{'path': UNIFIED, 'old': source_a[UNIFIED], 'new': source_b[UNIFIED]}],
        'zero_fuzz_no_offset_patch_reproduces_every_changed_source': True,
        'unchanged_numerical_source': {'files': len(numerical), 'manifest_sha256': sha(helpers.canonical(numerical)),
                                       'prefixes': list(PROTECTED), 'trace_sampler_reference_pins': UNCHANGED},
        'generated_bytecode': bytecode, 'shared_objects': libraries,
        'runtime_entrypoints': wrappers, 'launcher_entrypoints': launcher,
        'unchanged_interpreters': interpreters, 'unchanged_launcher_dependencies': dependencies,
        'network_or_fleet_actions': False, 'gpu_initialization_or_execution': False,
        'installed_package_imported_or_executed': False, 'numerical_control_pass': False, 'sampled_law_pass': False,
        'limits': ['Source/artifact correspondence does not prove model repeatability, numerical equivalence or trace completeness.',
                   'ELF byte identity is reported per library. Any permitted MSAR metadata difference has exact code/data correspondence, not physical execution evidence.',
                   'Bytecode normalization removes only co_filename build roots; stale checked caches are inspected, never executed.']}
    with args.out.open('x') as stream:
        stream.write(json.dumps(receipt, indent=2, sort_keys=True) + '\n')
    print(json.dumps({'status': receipt['status'], 'receipt': str(args.out), 'receipt_sha256': sha(args.out.read_bytes()),
        'source_delta': change, 'numerical_sources_unchanged': len(numerical), 'elf_byte_identity': libraries['all_elf_bytes_identical']}, sort_keys=True))


if __name__ == '__main__':
    main()
