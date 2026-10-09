#!/usr/bin/env python3
"""CPU-only outer lease, namespace, receipt and independent health checks."""
import ast
from copy import deepcopy
import fcntl
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace as NS
from unittest.mock import patch
import urllib.request

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parent


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    return module


m = load(ROOT / 'glm53-duplicate-decode-parent.py', 'duplicate_health_test')
q = load(ROOT / 'glm53-quality-arm.py', 'actual_outer_lease_attestation')
d = load(ROOT / 'glm53-forced-reference-arm-v2.py', 'actual_outer_ex_guard')


def fails(function, exception):
    try: function()
    except exception: return
    raise AssertionError('Unsafe parent accepted')


def atom(path, value): path.write_text(json.dumps(value))


def inner(out, status='PASS_DECODE_SELF_CONTROL'):
    out.mkdir()
    files = ('forced-coverage.json', 'decode-control.json', 'plain-arm/configuration.json',
             'plain-arm/configuration-after.json', 'plain-arm/reset-A.json', 'plain-arm/reset-B.json',
             'plain/A/scores.json', 'plain/A/full.json', 'plain/B/scores.json', 'plain/B/full.json')
    nodes = {f'strix-{rank+1}': {'pid': 100+rank, 'birth': 456} for rank in range(4)}
    for name in files:
        path = out / name; path.parent.mkdir(exist_ok=True, parents=True)
        data = {'synthetic_cpu_fixture': True}
        if name == 'decode-control.json':
            data = {'status': status, 'normal_unforced_hook_preservation_assessed': False,
                    'sampling_distribution_tested': False, 'candidate_quality_tested': False}
        if 'configuration' in name: data = {'nodes': deepcopy(nodes)}
        atom(path, data)
    reseal(out, status)


def reseal(out, status):
    files = {str(p.relative_to(out)): m.sha(p) for p in out.rglob('*') if p.is_file() and p.name != m.RECEIPT}
    atom(out / m.RECEIPT, {'status': status, 'restored': True, 'bundle_sha256': m.BUNDLE_SHA, 'files': files,
        'sampling_distribution_tested': False, 'thresholds_widened': False,
        'normal_unforced_hook_preservation_assessed': False, 'candidate_quality_tested': False, 'extend_recollected': False})


def test_receipt(directory):
    out = directory / 'inner'; inner(out)
    receipt = out / m.RECEIPT; saved = receipt.read_bytes()
    assert m.control_receipt(out, 0)['valid_completed_control']
    for change in ({'bundle_sha256': '0'*64}, {'restored': False}, {'status': 'FAIL_STAGE'},
                   {'status': 'PASS_STRUCTURAL_FORCED_REFERENCE'}, {'sampling_distribution_tested': True}):
        value = json.loads(saved); value.update(change); atom(receipt, value)
        fails(lambda: m.control_receipt(out, 0), AssertionError); receipt.write_bytes(saved)
    fails(lambda: m.control_receipt(out, 1), AssertionError)
    path = out / 'plain/A/scores.json'; original = path.read_bytes(); path.write_text('{}')
    fails(lambda: m.control_receipt(out, 0), AssertionError); path.write_bytes(original)
    path = out / 'plain-arm/configuration-after.json'; original = path.read_bytes()
    value = json.loads(original); value['nodes']['strix-4']['birth'] += 1; atom(path, value); reseal(out, 'PASS_DECODE_SELF_CONTROL')
    fails(lambda: m.control_receipt(out, 0), AssertionError); path.write_bytes(original); receipt.write_bytes(saved)
    path = out / 'decode-control.json'; original = path.read_bytes(); value = json.loads(original); value['status'] = 'INCONCLUSIVE_CONTROL'; atom(path, value)
    reseal(out, 'INCONCLUSIVE_CONTROL'); assert m.control_receipt(out, 1)['status'] == 'INCONCLUSIVE_CONTROL'
    fails(lambda: m.control_receipt(out, 0), AssertionError); path.write_bytes(original); receipt.write_bytes(saved)
    value = json.loads(saved); value['files'].pop('plain/A/full.json'); atom(receipt, value)
    fails(lambda: m.control_receipt(out, 0), AssertionError); receipt.write_bytes(saved)


def test_source():
    old = Path('/mnt/Home/src/nixos-config/artifacts/glm53-campaign/codex/forced-reference-parent-extra-checks-v1.py')
    assert m.sha(old) == m.BASE_PARENT_SHA
    a, b = ast.parse(old.read_text()), ast.parse((ROOT / 'glm53-duplicate-decode-parent.py').read_text())
    fn = lambda tree, name: next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == name)
    for name in ('sha', 'load', 'verify', 'snapshots'):
        assert ast.dump(fn(a,name)) == ast.dump(fn(b,name)), name
    for bundle, name, digest in ((m.G/'codex/forced-reference-arm-v2', 'bundle.json', m.BUNDLE_SHA),
                                (m.SAFE, 'manifest.json', m.SAFE_MANIFEST_SHA)):
        m.verify(bundle, name, digest)


def test_labels(directory):
    campaign = directory / 'labels'; campaign.mkdir(); (campaign / 'runs').mkdir()
    with patch.object(m, 'G', campaign):
        out, checks = m.output_paths()
        assert out.name == 'codex-duplicate-decode-control-v2' and checks.name == out.name+'-root-checks'
        repeat, _ = m.output_paths('codex-duplicate-decode-control-v2-repeat1'); assert repeat != out
        for label in ('', '../codex-x', 'codex-x/y', 'codex-x;id', 'Codex-x', 'codex-Ä', 'codex-', 'codex-'+('a'*65)):
            fails(lambda: m.output_paths(label), ValueError)
        for path in (out, checks):
            path.write_text('sealed'); fails(m.output_paths, FileExistsError)
            assert path.read_text() == 'sealed'; path.unlink()


def test_parent(directory, case):
    campaign = directory / 'campaign'; campaign.mkdir(); (campaign / 'runs').mkdir()
    label = 'codex-duplicate-decode-control-v2'; out = campaign / 'runs' / label
    checks = campaign / 'runs' / (label + '-root-checks'); lock = campaign / 'cluster.lock'; lock.touch()
    events, passed_fd = [], [None]
    hosts = tuple(f'strix-{rank+1}' for rank in range(4))
    def held():
        d.require_exclusive_lease(q, passed_fd[0], lock)
        with lock.open('a') as probe: fails(lambda: fcntl.flock(probe, fcntl.LOCK_SH|fcntl.LOCK_NB), BlockingIOError)
    def idle(path): events.append('idle-before'); atom(path, {'strict_idle': True})
    def run(command, log, seconds, record_mode):
        events.append(log.name); host = command[1]
        if passed_fd[0] is not None: held()
        assert seconds == 12 and record_mode == 'snapshot'
        atom(log.with_suffix(log.suffix+'.owner.json'), {'pid': 123, 'birth': 456})
        atom(log.with_suffix(log.suffix+'.cleanup.json'), {'status': 'PASS', 'remaining_owned_descendants': []})
        final = log.name.startswith('after')
        if final and host == 'strix-4' and case == 'missing-final': raise RuntimeError('Private-secret not persisted')
        row = {'pid': 123, 'birth': 456, 'boot': 'same', 'dropins': [{'path': '50-path.conf', 'sha256': '0'*64}]}
        if final and host == 'strix-4' and case == 'boot': row['boot'] = 'changed'
        if final and host == 'strix-4' and case == 'dropin': row['dropins'] = []
        if final and host == 'strix-4' and case == 'missing-cleanup': log.with_suffix(log.suffix+'.cleanup.json').unlink()
        if final and host == 'strix-4' and case == 'extra-cleanup':
            atom(checks / 'orphan.cleanup.json', {'status':'PASS', 'remaining_owned_descendants':[]})
        if final and host == 'strix-4' and case == 'renamed-cleanup':
            log.with_suffix(log.suffix+'.cleanup.json').rename(checks / 'wrong-name.cleanup.json')
        return [row]
    def wait_idle(path):
        held(); events.append('idle-after')
        if case == 'busy-final': raise RuntimeError('Strict idle failed')
        atom(path, {'strict_idle': True})
    def live(args):
        passed_fd[0] = args.lock_fd; held()
        assert args.out == out and args.bundle == campaign/'codex/forced-reference-arm-v2'
        status = 'INCONCLUSIVE_CONTROL' if case == 'inconclusive' else 'PASS_DECODE_SELF_CONTROL'
        inner(out, status)
        if case in ('bad-bundle', 'not-restored', 'missing-receipt'):
            path = out / m.RECEIPT
            if case == 'missing-receipt': path.unlink()
            else:
                row = json.loads(path.read_bytes()); row['restored' if case == 'not-restored' else 'bundle_sha256'] = False if case == 'not-restored' else '0'*64
                atom(path, row)
        if case == 'driver-raises': raise RuntimeError('Synthetic driver failure')
        return 1 if case == 'inconclusive' else 0
    safe = NS(HOSTS=hosts, SSH=['ssh'], PYTHON='/python', SNAPSHOT='pinned-guard', atom=atom,
              idle=idle, run=run, wait_idle=wait_idle)
    driver = NS(live=live, modules=lambda bundle:(q,None,None,None), require_exclusive_lease=d.require_exclusive_lease)
    helpers = [safe, driver]
    def helper(*args):
        if case == 'raced-label' and len(helpers) == 1: out.mkdir()
        return helpers.pop(0)
    external = None
    arguments = ['parent']
    if case.startswith('inherited-') or case in ('ex-held', 'sh-held'):
        external = lock.open('a')
        if case in ('inherited-ex', 'ex-held'): fcntl.flock(external, fcntl.LOCK_EX)
        if case in ('inherited-sh', 'sh-held'): fcntl.flock(external, fcntl.LOCK_SH)
        if case.startswith('inherited-'): arguments += ['--lock-fd', str(external.fileno())]
    if case in ('out-exists', 'checks-exists'): (out if case == 'out-exists' else checks).mkdir()
    if case == 'dangling': out.symlink_to(campaign/'missing')
    try:
        with patch.object(m,'G',campaign), patch.object(m,'verify') as verification, patch.object(m,'load',side_effect=helper), patch.object(sys,'argv',arguments):
            if case in ('out-exists', 'checks-exists', 'dangling'):
                fails(m.main, FileExistsError); assert not verification.called
            elif case in ('ex-held','sh-held'): fails(m.main, BlockingIOError)
            elif case in ('inherited-sh','inherited-unheld'): fails(m.main, RuntimeError)
            elif case == 'raced-label': fails(m.main, FileExistsError)
            else:
                if case == 'driver-raises': fails(m.main, RuntimeError)
                else:
                    code = m.main(); assert code == (0 if case in ('success','inherited-ex') else 1)
                result = json.loads((checks/'result.json').read_bytes())
                assert sum(isinstance(e,str) and e.endswith('.log') for e in events) == 8
                assert 'idle-after' in events
                if case in ('success','inherited-ex','inconclusive'):
                    assert result['outer_qualified'] and result['numeric_receipt']['valid_completed_control']
                else:
                    assert not result['outer_qualified'] and result['qualified_control_status'] is None and result['wrapper_exit'] == 1
                assert result['numeric_receipt']['sampled_law_pass'] is False
            if case in ('out-exists','checks-exists','dangling','ex-held','sh-held','inherited-sh','inherited-unheld','raced-label'): assert not events
        if case == 'inherited-ex':
            d.require_exclusive_lease(q, external.fileno(), lock)
        if case == 'inherited-sh':
            # Refusal preserves SH and allows another SH probe.
            with lock.open('a') as probe: fcntl.flock(probe, fcntl.LOCK_SH|fcntl.LOCK_NB)
    finally:
        if external: external.close()
    with lock.open('a') as probe: fcntl.flock(probe, fcntl.LOCK_EX|fcntl.LOCK_NB)


def main():
    test_source()
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp); test_receipt(root); test_labels(root)
        for case in ('success','inconclusive','out-exists','checks-exists','dangling','raced-label',
                     'ex-held','sh-held','inherited-ex','inherited-sh','inherited-unheld',
                     'missing-final','boot','dropin','busy-final','missing-cleanup','extra-cleanup','renamed-cleanup',
                     'bad-bundle','not-restored','missing-receipt','driver-raises'):
            directory = root/case; directory.mkdir(); test_parent(directory,case)
    print('PASS CPU: pinned frozen v2/safe manifests; exact namespace refusal; self/inherited EX retained through all4 final checks; SH/unheld refused without upgrade; sealed inner status/restoration/bundle/data/identity binding; missing/extra/renamed cleanup counterpart refusal; boot/dropin/idle/final-node failures invalidate outer qualification. No live calls.')


if __name__ == '__main__':
    with patch.object(urllib.request,'urlopen',side_effect=AssertionError('CPU tests prohibit HTTP')): main()
