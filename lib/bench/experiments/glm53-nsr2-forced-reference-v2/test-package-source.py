#!/usr/bin/env python3
"""Small exact correspondence policy fixtures; not installed/native evidence."""
import argparse
import importlib.util
import json
from pathlib import Path
import shutil
import sys
import tempfile
sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent

def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m); return m

def fails(fn):
    try: fn()
    except (ValueError, KeyError): return
    raise AssertionError('NEGATIVE_ACCEPTED')

def main():
    p = argparse.ArgumentParser(); p.add_argument('--out', type=Path, required=True); a = p.parse_args()
    m = load(HERE / 'package-source.py', 'nsr2_overlay_policy_CPU')
    real = json.loads((HERE / 'profile.json').read_bytes())
    rows = m.baseline(Path(real['baseline_runtime']), real)
    assert len(rows) == 12088 and real['baseline_python_files'] == 3729
    assert len(real['wrappers']) == 12 and len(real['stale_hook_bytecode']) == 6
    with tempfile.TemporaryDirectory(prefix='nsr2-overlay-policy-CPU-') as tmp:
        root = Path(tmp); base = root / 'base'; base.mkdir(); candidate = root / 'candidate'
        def put(name, b):
            dest = base / name; dest.parent.mkdir(parents=True, exist_ok=True); dest.write_bytes(b)
        for name in m.CHANGED: put(m.SITE + '/' + name, b'old CPU policy fixture')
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
        shutil.copytree(base, candidate)
        for name in (*m.CHANGED, m.ADDED):
            target = candidate / m.SITE / name; target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(b'new CPU policy fixture')
        for name in profile['stale_hook_bytecode']: (candidate / name).unlink()
        (candidate / 'bin/entry').write_bytes((base / 'bin/entry').read_bytes().replace(str(base).encode(), str(candidate).encode()))
        valid = m.correspondence(base, candidate, profile)
        assert valid['other_python_files_byte_identical'] == 2
        assert len(valid['library_bytes_identical']) == 1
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
    value = {'schema':'GLM53_NSR2_FORCED_REFERENCE_PACKAGE_SOURCE_CPU_V1',
        'status':'PASS_SAVED_BASELINE_AND_SMALL_POLICY_FIXTURES_ONLY',
        'baseline_tree_sha256':real['baseline_tree_sha256'],
        'groups':['actual12088 baseline file closure and12 wrapper/six bytecode scope',
            'small positive source/binary/wrapper correspondence fixture',
            'model/kernel/ELF/changed-hook/wrapper byte mutation refusals',
            'missing helper/stale bytecode/extra source/symlink refusals',
            'wrong production store base refusal'],
        'no_new_package_constructed_or_executed':True,
        'installed_gate_pending_root_build':True,
        'GPU_network_lease_build_calls':0,
        'source_sha256':{n:m.digest((HERE/n).read_bytes()) for n in
            ['package-source.py','test-installed.py','test-package-source.py','default.nix','profile.json']}}
    with a.out.open('x') as stream:
        json.dump(value,stream,sort_keys=True,indent=2);stream.write('\n')
    print(json.dumps({'status':value['status'],'sha256':m.digest(a.out.read_bytes())}))
if __name__ == '__main__': main()
