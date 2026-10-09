#!/usr/bin/env python3
"""Local-only typed preflight failures; inherit the reviewed health cases."""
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


base = load(ROOT/'test-glm53-duplicate-decode-parent.py', 'reviewed_outer_cpu_cases')
m = load(ROOT/'glm53-duplicate-decode-parent-v2.py', 'typed_preflight_parent')


def preflight(root, kind):
    campaign = root/kind; campaign.mkdir(); (campaign/'runs').mkdir()
    lock = campaign/'cluster.lock'; lock.touch()
    events = []
    def idle(path):
        events.append('idle-before')
        if kind == 'idle-refused': raise ConnectionRefusedError('Synthetic secret must never persist')
        base.atom(path, {'strict_idle': True})
    def run(command, log, seconds, record_mode):
        events.append(log.name)
        if command[1] == 'strix-4': raise RuntimeError('Another synthetic secret')
        return [{'boot':'same', 'dropins':[]}]
    safe = NS(HOSTS=tuple(f'strix-{i+1}' for i in range(4)), SSH=['ssh'], PYTHON='/python',
              SNAPSHOT='guard', atom=base.atom, idle=idle, run=run)
    driver = NS(modules=lambda bundle:(base.q,None,None,None),
                require_exclusive_lease=base.d.require_exclusive_lease,
                live=lambda args: (_ for _ in ()).throw(AssertionError('Driver must not start')))
    with lock.open('a') as lease:
        import fcntl
        fcntl.flock(lease, fcntl.LOCK_EX)
        with patch.object(m,'G',campaign), patch.object(m,'verify'), \
             patch.object(m,'load',side_effect=[safe,driver]), \
             patch.object(sys,'argv',['parent','--label','codex-new-preflight','--lock-fd',str(lease.fileno())]):
            assert m.main() == 1
        base.d.require_exclusive_lease(base.q,lease.fileno(),lock)
    out=campaign/'runs/codex-new-preflight'
    checks=campaign/'runs/codex-new-preflight-root-checks'
    assert not out.exists()
    result=json.loads((checks/'result.json').read_text())
    assert result['status']=='FAIL_PREFLIGHT' and not result['driver_started']
    assert not result['launch_attempted'] and not result['outer_qualified']
    assert result['inner_driver_exit'] is None and result['qualified_control_status'] is None
    assert result['restoration_assessed'] is result['production_health_assessed'] is False
    assert 'secret' not in (checks/'result.json').read_text().lower()
    assert result['phase']==('strict-idle-before' if kind=='idle-refused' else 'all-four-initial-snapshots')
    assert result['error_type']==('ConnectionRefusedError' if kind=='idle-refused' else 'AssertionError')
    assert events==(['idle-before'] if kind=='idle-refused' else
                    ['idle-before',*(f'before-strix-{i+1}.log' for i in range(4))])
    with patch.object(m,'G',campaign): base.fails(lambda:m.output_paths('codex-new-preflight'),FileExistsError)


def main():
    # The original source and frozen entrypoint stay unchanged.
    old=ROOT/'glm53-duplicate-decode-parent.py'
    assert m.sha(old)=='e1eed524a37ed900e662b78decdd0dac591277dde5f12559d34c3603f2cc4bad'
    base.m=m
    base.main()
    with tempfile.TemporaryDirectory() as tmp:
        preflight(Path(tmp),'idle-refused'); preflight(Path(tmp),'snapshot-refused')
    print('PASS CPU: typed preflight failure, no launch, all four initial snapshot attempts, consumed namespace, inherited EX retained. No live calls.')


if __name__=='__main__':
    with patch.object(urllib.request,'urlopen',side_effect=AssertionError('No HTTP in CPU checks')): main()
