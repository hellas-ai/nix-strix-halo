#!/usr/bin/env python3
"""Copy only a fresh local CPU-bootstrap closure; never launch a child or acquire a lease."""
import argparse, importlib.util, json, shutil, sys
from pathlib import Path
sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location('bootstrap_supervisor_source', HERE / 'bootstrap-supervisor-v2.py')
M = importlib.util.module_from_spec(spec); spec.loader.exec_module(M)

def prepare(freeze=False):
    assert not M.F.exists() and not M.F.is_symlink()
    assert M.sha(HERE / 'bootstrap-parent-v2.py') == M.PARENT_SHA and M.sha(HERE / 'remote-guardian.py') == M.GUARDIAN_SHA
    assert M.sha(M.OPS) == M.OPS_SHA and M.sha(M.COMPILE) == M.COMPILE_SHA and M.sha(M.EXE) == M.EXE_SHA
    manifest = {'schema': 'GLM53_MSAR_TCP_BOOTSTRAP_FROZEN_V2',
        'files': {n: M.sha(HERE/n) for n in sorted(M.FILES)},
        'external_pins': {str(M.OPS): M.OPS_SHA, str(M.COMPILE): M.COMPILE_SHA, str(M.EXE): M.EXE_SHA}}
    if freeze:
        M.F.mkdir(mode=0o700)
        for name in sorted(M.FILES): shutil.copyfile(HERE/name, M.F/name)
        with (M.F/'manifest.json').open('x') as f: f.write(json.dumps(manifest, sort_keys=True, indent=2)+'\n')
        assert {p.name for p in M.F.iterdir()} == M.FILES | {'manifest.json'}
        assert all(M.sha(M.F/n) == pin for n,pin in manifest['files'].items())
    return {'schema': 'GLM53_MSAR_TCP_BOOTSTRAP_FREEZE_PREPARATION_V2',
        'status': 'LOCAL_FROZEN_ONLY' if freeze else 'LOCAL_SOURCE_CHECKS_ONLY',
        'out': str(M.F), 'manifest_sha256': M.sha(M.F/'manifest.json') if freeze else None,
        'supervisor_sha256': manifest['files']['bootstrap-supervisor-v2.py'], 'inventory': manifest,
        'lease_or_child_opened': False, 'peer_or_gpu_action': False}
if __name__ == '__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--freeze',action='store_true');a=p.parse_args()
    print(json.dumps(prepare(a.freeze),sort_keys=True,indent=2))
