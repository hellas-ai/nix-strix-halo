#!/usr/bin/env python3
"""Freeze prospective metadata parent only; never executes it or connects nodes."""
import argparse
import hashlib
import json
import re
import shutil
from pathlib import Path
HERE = Path(__file__).parent
PINS = {
    'systemctl': '9067859e3ac1513b7b9b22d1d6a2e4ad1ecd5935ea5d98e14bdfa11c2336bdbe',
    'busctl': '1b01b6b919588e4ed7bf1adad98d4b6df4c8cd0fd1b40c458d465973b87176e3',
    'setsid': 'ee6b28b5c1516d80a89c15b7371b249c8b3b6ca3821309ca708883e632f375e7',
}
HELPERS = {
    'service': ('service-inspect-frozen-v1', 'c73423b8fd92ab81cd6371f547a3c9bb857ae0af1c929404c4f9502059e5d72d', 'src/inspect-service.py'),
    'watchdog': ('watchdog-inspect-frozen-v1', '2f978334c9c04850e14fc1a9685869ef379adf69d00dceaa3196ff41fe7e5c10', 'src/collector.py'),
}
PYTHON = '/nix/store/d64q19q1xjdwfhqx6czvrjgrhq0n3lcc-python3-3.14.7/bin/python3'
def digest(path): return hashlib.sha256(path.read_bytes()).hexdigest()
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--campaign',required=True,type=Path)
    p.add_argument('--freeze-name',required=True)
    p.add_argument('--label',required=True)
    a=p.parse_args()
    assert a.campaign.is_absolute()
    assert all(re.fullmatch('[a-z0-9][a-z0-9-]{1,100}', x) for x in (a.label,a.freeze_name))
    root=a.campaign/'codex'/a.freeze_name; out=a.campaign/'runs'/a.label
    if root.exists() or out.exists():raise ValueError('Frozen bundle and output label must be fresh')
    helpers={}
    for mode,(name,sha,entry) in HELPERS.items():
        b=a.campaign/'codex'/name
        if digest(b/'manifest.json')!=sha:raise ValueError('Reviewed helper manifest differs')
        for rel,wanted in json.loads((b/'manifest.json').read_text())['files'].items():
            r=Path(rel);assert not r.is_absolute() and '..' not in r.parts
            if digest(b/r)!=wanted:raise ValueError('Reviewed helper source differs')
        helpers[mode]=dict(bundle=str(b),manifest_sha256=sha,entry=entry,entry_sha256=digest(b/entry))
    tools={}
    for name,sha in PINS.items():
        path=Path('/run/current-system/sw/bin')/name
        if digest(path)!=sha:raise ValueError('Root-approved local tool SHA differs')
        tools[name]=dict(path=str(path),sha256=sha)
    plan=dict(schema=1,label=a.label,out=str(out),node_out=str(out/'nodes'),
        python=PYTHON,python_sha256=digest(Path(PYTHON)),tools=tools,helpers=helpers,
        ssh=['ssh','-o','BatchMode=yes','-o','ConnectTimeout=5','-o','ControlMaster=no','-o','ControlPath=none'],
        cases=[dict(mode='service',hostname='strix-'+str(i)) for i in range(1,5)]+
              [dict(mode='watchdog',hostname='strix-1'),dict(mode='watchdog',hostname='strix-4')],
        scope='read-only service metadata all four hosts and current manager watchdog settings hosts1/4; no tracing/API/GPU/services',
        source_binary_derivation_correspondence='UNASSESSED',
        bounds_seconds=dict(node_helper=90,local_run_ssh=120,local_stop_ssh=65,node_stop_grace=40,node_stop_kill=10))
    (root/'src').mkdir(parents=True)
    for path in sorted(HERE.rglob('*')):
        if path.is_file() and '__pycache__' not in path.parts and path.name!='frozen-bundle-receipt.json':
            target=root/'src'/path.relative_to(HERE);target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(path,target)
    (root/'plan.json').write_text(json.dumps(plan,indent=2,sort_keys=True)+'\n')
    files={str(path.relative_to(root)):digest(path) for path in sorted(root.rglob('*')) if path.is_file()}
    manifest=dict(schema=1,files=files,scope='source and mocked CPU qualified; no live execution',source_binary_derivation_correspondence='UNASSESSED')
    (root/'manifest.json').write_text(json.dumps(manifest,indent=2,sort_keys=True)+'\n')
    print(json.dumps(dict(bundle=str(root),manifest_sha256=digest(root/'manifest.json'),plan_sha256=digest(root/'plan.json'),files=len(files)),sort_keys=True))
if __name__=='__main__':main()
