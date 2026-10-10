#!/usr/bin/env python3
"""CPU-only policy tests using sealed old ELF/source fixtures; no new runtime execution."""
import sys
sys.dont_write_bytecode = True
import argparse
import builtins
from copy import deepcopy
import hashlib
import importlib.util
import json
import marshal
from pathlib import Path
import struct
import subprocess
import tempfile
from unittest.mock import patch


def rejected(action):
    try:
        action()
    except AssertionError:
        return
    raise AssertionError('Unexpected correspondence accepted')


def main():
    if sys.flags.optimize:
        raise RuntimeError('CPU qualification requires unoptimized Python assertions')
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--auditor', type=Path, default=Path(__file__).with_name('glm53-unified-cache-package-correspondence-v1.py'))
    parser.add_argument('--candidate-runtime', type=Path,
                        default=Path('/nix/store/ixij0z28hx9j656rk2vw6l71aj4hi94d-sglang-rocm-gfx1151-0.5.20'))
    parser.add_argument('--candidate-serve', type=Path,
                        default=Path('/nix/store/h3a3jwwr71z9ii7m2lwyy55mj7cd59b6-glm53-serve'))
    parser.add_argument('--receipt', type=Path)
    args = parser.parse_args()
    root = args.auditor.resolve().parents[2]
    blocked, child_commands = [], []
    original_import, original_run = builtins.__import__, subprocess.run

    def guarded_import(name, *a, **kw):
        if name.split('.')[0] in ('torch', 'triton', 'sglang', 'requests', 'urllib', 'http'):
            blocked.append(name)
            raise AssertionError('Installed package/GPU/network import forbidden')
        return original_import(name, *a, **kw)

    def guarded_run(command, *a, **kw):
        assert isinstance(command, list) and not kw.get('shell', False)
        assert command[0] == 'patch' or command == [sys.executable, '-O', str(args.auditor), '--help']
        child_commands.append(command[0])
        return original_run(command, *a, **kw)

    with patch.object(builtins, '__import__', guarded_import), patch.object(subprocess, 'run', guarded_run):
        spec = importlib.util.spec_from_file_location('incremental_correspondence_under_test', args.auditor)
        audit = importlib.util.module_from_spec(spec); spec.loader.exec_module(audit)
        legacy_path = args.auditor.with_name('glm53-package-source-correspondence.py')
        history_path = args.auditor.parent / 'results/glm53-package-source-correspondence-v1.json'
        helpers, history = audit.load_helpers(legacy_path), audit.load_history(history_path)
        patch_path = root / 'pkgs/sglang/glm53/patches/0064-glm53-unified-cache-geometry-lifecycle.patch'
        audit.require_patch(patch_path)
        assert audit.sha((root / 'pkgs/sglang/glm53/tests/test-unified-cache-geometry-lifecycle-v2.py').read_bytes()) == audit.MODE_TEST_SHA
        optimized = subprocess.run([sys.executable, '-O', str(args.auditor), '--help'], capture_output=True)
        assert optimized.returncode != 0 and b'requires unoptimized Python assertions' in optimized.stderr
        old = audit.BASELINE_RUNTIME
        old_root = old / 'lib/python3.13/site-packages/sglang'
        a = helpers.inventory(old_root)
        source = {name: row for name, row in a.items() if not name.endswith(('.pyc', '.so'))}
        audit.require_baseline(a, source, history, helpers)
        changed_baseline = deepcopy(a); changed_baseline[audit.UNIFIED]['bytes'] += 1
        rejected(lambda: audit.require_baseline(changed_baseline, source, history, helpers))
        modified = deepcopy(source)
        modified[audit.UNIFIED]['sha256'] = audit.UNIFIED_CANDIDATE_SHA
        modified[audit.UNIFIED]['bytes'] += 1  # source-delta policy only; patch proof follows below.
        assert audit.require_source_delta(source, modified, helpers)['changed'] == [audit.UNIFIED]
        for operation in ('added', 'deleted', 'other_source', 'unified_mode', 'unified_sha'):
            bad = deepcopy(modified)
            if operation == 'added': bad['extra.py'] = dict(modified[audit.UNIFIED])
            elif operation == 'deleted': del bad[next(iter(audit.UNCHANGED))]
            elif operation == 'other_source': bad['srt/layers/sampler.py']['bytes'] += 1
            elif operation == 'unified_mode': bad[audit.UNIFIED]['mode'] ^= 0o100
            else: bad[audit.UNIFIED]['sha256'] = '0' * 64
            rejected(lambda bad=bad: audit.require_source_delta(source, bad, helpers))
        with tempfile.TemporaryDirectory(prefix='glm53-incremental-correspondence-cpu-') as temporary:
            scratch = Path(temporary)
            for name, operation in (('history.json', audit.load_history), ('historical.py', audit.load_helpers), ('0064.patch', audit.require_patch)):
                original = {'history.json': history_path, 'historical.py': legacy_path, '0064.patch': patch_path}[name]
                bad = scratch / name; bad.write_bytes(original.read_bytes() + b'\n')
                rejected(lambda bad=bad, operation=operation: operation(bad))
            target = scratch / 'sglang' / audit.UNIFIED
            target.parent.mkdir(parents=True); target.write_bytes((old_root / audit.UNIFIED).read_bytes())
            result = subprocess.run(['patch', '--batch', '--fuzz=0', '-p1', '--input', str(patch_path)],
                                    cwd=scratch, capture_output=True, check=True)
            assert b'offset' not in result.stdout + result.stderr and b'fuzz' not in result.stdout + result.stderr
            assert audit.sha(target.read_bytes()) == audit.UNIFIED_CANDIDATE_SHA
            audit.reproduce_patch(old_root, scratch / 'sglang', patch_path)
            target.write_bytes(target.read_bytes() + b'\n')
            rejected(lambda: audit.reproduce_patch(old_root, scratch / 'sglang', patch_path))
            # Marshal normalization changes only co_filename, including nested functions.
            new_root = Path('/nix/store/prospective-source-cpu-fixture')
            def bytecode(text, runtime):
                code = compile(text, str(runtime / 'source.py'), 'exec')
                return importlib.util.MAGIC_NUMBER + struct.pack('<III', 0, 0, 0) + marshal.dumps(code)
            first = bytecode('def f():\n return 1\n', old)
            same = bytecode('def f():\n return 1\n', new_root)
            audit.normalized_code_equal(first, same, old, new_root, helpers)
            rejected(lambda: audit.normalized_code_equal(first, bytecode('def f():\n return 2\n', new_root), old, new_root, helpers))
            rejected(lambda: audit.normalized_code_equal(bytecode('x=' + repr(str(old)), old), bytecode('x=' + repr(str(new_root)), new_root), old, new_root, helpers))
            rejected(lambda: audit.normalized_code_equal(first, b'XXXX' + same[4:], old, new_root, helpers))
            cache_header = {'checked': True, 'flags': 3, 'matches_source': True}
            audit.require_cache_semantics(cache_header, dict(cache_header), edited=False)
            audit.require_cache_semantics(cache_header, {**cache_header, 'matches_source': False}, edited=True)
            rejected(lambda: audit.require_cache_semantics(cache_header, {**cache_header, 'checked': False, 'flags': 1}, edited=False))
            rejected(lambda: audit.require_cache_semantics(cache_header, {**cache_header, 'flags': 0}, edited=False))
            rejected(lambda: audit.require_cache_semantics(cache_header, {**cache_header, 'matches_source': False}, edited=False))
            rejected(lambda: audit.require_cache_semantics(cache_header, dict(cache_header), edited=True))
            aa, bb = scratch / 'wrappers-old', scratch / 'wrappers-new'
            aa.mkdir(); bb.mkdir()
            (aa / 'entry').write_text(str(old) + ' --overlap=true\n')
            (bb / 'entry').write_text(str(new_root) + ' --overlap=true\n')
            helpers.compare_wrappers(aa, bb, old, new_root)
            (bb / 'entry').write_text(str(new_root) + ' --overlap=false\n')
            rejected(lambda: helpers.compare_wrappers(aa, bb, old, new_root))
            (bb / 'entry').write_text(str(new_root) + ' --overlap=true\n')
            (bb / 'extra').write_text('extra\n')
            rejected(lambda: helpers.compare_wrappers(aa, bb, old, new_root))
            fake_runtime, fake_serve = scratch / 'fake-runtime', scratch / 'fake-serve'
            (fake_runtime / 'bin').mkdir(parents=True); fake_serve.mkdir()
            (fake_runtime / 'bin/entry').write_text('#!/bin/sh\n')
            rejected(lambda: audit.entrypoint_interpreters(fake_runtime, fake_serve))
        self_libraries = audit.compare_libraries(old_root, old_root, a, a, helpers)
        assert self_libraries['all_elf_bytes_identical'] and len(self_libraries['libraries']) == 5
        bad_so = deepcopy(a)
        rust_so = next(name for name in a if name.endswith('.so') and name != audit.MSAR)
        bad_so[rust_so]['sha256'] = '0' * 64
        rejected(lambda: audit.compare_libraries(old_root, old_root, a, bad_so, helpers))
        old_msar = (old_root / audit.MSAR).read_bytes()
        # Both files predate this audit and are only read, never dlopen'ed/executed.
        metadata_fixture = (Path(history['baseline_runtime']) / 'lib/python3.13/site-packages/sglang' / audit.MSAR).read_bytes()
        generated = audit.compare_msar(old_msar, metadata_fixture, helpers)
        assert not generated['byte_identical'] and all(row['text_and_rodata_identical'] for row in generated['levels'])
        sections = helpers.elf(metadata_fixture)
        def mutate(offset, value=None):
            data = bytearray(metadata_fixture)
            if value is None: data[offset] ^= 1
            else: data[offset:offset + len(value)] = value
            return bytes(data)
        for name in ('.text', '.rodata'):
            rejected(lambda name=name: audit.compare_msar(old_msar, mutate(sections[name]['header'][4]), helpers))
        descriptors, device = helpers.device_bundle(sections['.hip_fatbin']['data'])
        bundle_start = sections['.hip_fatbin']['header'][4]
        device_start = next(row[0] for row in descriptors if row[1])
        for name in ('.text', '.rodata'):
            offset = helpers.elf(device)[name]['header'][4]
            rejected(lambda offset=offset: audit.compare_msar(old_msar, mutate(bundle_start + device_start + offset), helpers))
        rejected(lambda: audit.compare_msar(old_msar, mutate(bundle_start + 512), helpers))
        rejected(lambda: audit.compare_msar(old_msar, mutate(sections['.gnu.hash']['header'][4] + 16, b'\0' * 8), helpers))
        relocation = sections['.rela.dyn']['header'][4] + 16
        value = struct.unpack_from('<q', metadata_fixture, relocation)[0]
        rejected(lambda: audit.compare_msar(old_msar, mutate(relocation, struct.pack('<q', value + 1)), helpers))
        rejected(lambda: audit.compare_msar(old_msar, mutate(0), helpers))
        candidate_msar = (args.candidate_runtime / 'lib/python3.13/site-packages/sglang' / audit.MSAR).read_bytes()
        candidate_native = audit.compare_msar(old_msar, candidate_msar, helpers)
        assert all(row['text_and_rodata_identical'] for row in candidate_native['levels'])
        bindings = audit.entrypoint_interpreters(old, audit.BASELINE_SERVE)
        dependencies = audit.launcher_dependencies(audit.BASELINE_SERVE, history, helpers)
        assert len(bindings) == 3 and len(dependencies['pm4_libraries']) == 2
        assert bindings == audit.entrypoint_interpreters(args.candidate_runtime, args.candidate_serve)
        assert dependencies == audit.launcher_dependencies(args.candidate_serve, history, helpers)
        assert not blocked and not any(name.split('.')[0] in ('torch', 'triton', 'sglang') for name in sys.modules)
    receipt = {'schema': 'glm53-unified-cache-package-correspondence-cpu-v2',
        'status': 'PASS_INCREMENTAL_CORRESPONDENCE_CPU_POLICY',
        'auditor_sha256': hashlib.sha256(args.auditor.read_bytes()).hexdigest(),
        'test_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'historical_receipt_sha256': audit.HISTORICAL_RECEIPT_SHA, 'historical_auditor_sha256': audit.HISTORICAL_AUDITOR_SHA,
        'patch_sha256': audit.PATCH_SHA, 'installed_mode_test_sha256': audit.MODE_TEST_SHA,
        'checks': ['pinned complete 5m3 inventory', 'baseline tampering refused', 'exact one-source delta',
            'added/deleted/unrelated/mode/hash source changes refused', 'historical receipt/helper and patch changes refused',
            'zero-fuzz physical patch replay and mutated candidate refusal', 'only co_filename bytecode normalization',
            'code constants/literal paths/magic changes refused', 'all-five ELF identity branch',
            'unchecked/changed-validation/changed-unedited-validity/still-valid-edited caches refused',
            'unreviewed Rust ELF delta refused', 'generated MSAR metadata branch from sealed historical files',
            'host and gfx1151 text/rodata mutations refused', 'bundle padding/hash/relocation/header mutations refused',
            'wrapper flag/extra-entrypoint mutations refused', 'unrecognized interpreter refused',
            'three interpreter and two PM4-library bindings read', 'optimized auditor refused',
            'actual new MSAR code/data and interpreter/PM4 dependency partial correspondence'],
        'unchanged_interpreters': bindings, 'launcher_dependency_pins': dependencies,
        'child_commands_only': sorted(set(child_commands)), 'forbidden_import_attempts': blocked,
        'new_candidate_runtime_audited': False, 'installed_package_imported_or_executed': False,
        'actual_candidate_partial_artifacts': {'runtime': str(args.candidate_runtime), 'serve': str(args.candidate_serve),
            'msar': candidate_native, 'scope': 'Read-only MSAR/interpreter/PM4 fixture checks only; not the complete package audit.'},
        'network_or_fleet_actions': False, 'gpu_library_imported': False,
        'numerical_control_pass': False, 'sampled_law_pass': False}
    encoded = json.dumps(receipt, indent=2, sort_keys=True) + '\n'
    if args.receipt:
        with args.receipt.open('x') as stream: stream.write(encoded)
    print(json.dumps({'status': receipt['status'], 'checks': len(receipt['checks']),
        'auditor_sha256': receipt['auditor_sha256'], 'test_sha256': receipt['test_sha256'],
        'receipt_sha256': hashlib.sha256(encoded.encode()).hexdigest(), 'new_candidate_runtime_audited': False}, sort_keys=True))


if __name__ == '__main__':
    main()
