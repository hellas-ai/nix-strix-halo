#!/usr/bin/env python3
"""Print a compile-only candidate manifest; root may explicitly freeze it later."""
import argparse, hashlib, importlib.util, json, shutil, sys
from pathlib import Path
sys.dont_write_bytecode=True
HERE=Path(__file__).resolve().parent
G=Path('/mnt/Home/src/nixos-config/artifacts/glm53-campaign')
PROVEN=G/'codex/msar-native-b61p-arm-v1/manifest.json'
PROVEN_SHA='82885346dea4d3a6e35976abce668a3ae01ed3d951568f0b24a4cfa1d0de0d98'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def candidate():
    spec=importlib.util.spec_from_file_location('tc_outer_plan',HERE/'outer.py')
    m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
    P,plan,outer=m.checked()
    assert sha(PROVEN)==PROVEN_SHA
    original=json.loads(PROVEN.read_text())
    assert all(sha(PROVEN.parent/n)==v for n,v in original['files'].items())
    assert sha(HERE/'baseline.hip.cpp')==original['files']['baseline.hip.cpp']
    assert sha(HERE/'proxy-affinity.h')==original['files']['proxy-affinity.h']
    return {'schema':'GLM53_MSAR_TC_FROZEN_V1','files':{n:sha(HERE/n) for n in sorted(P.FROZEN_FILES)},
        'compile_receipt_sha256':P.RECEIPT,'external_pins':outer['external_pins'],
        'preparer_sha256':sha(__file__),'proven_native_manifest':{'path':str(PROVEN),'sha256':PROVEN_SHA},
        'source_only_preparation':True,'GPU_or_fleet_executed':False,'native_result':'UNMEASURED',
        'TC_order':[0,106,106,0],'hidden_size':4096,'qos_policy_changed':False}
def main():
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument('--freeze',type=Path,help='Root-reviewed explicit fresh destination; never overwrite')
    args=a.parse_args();v=candidate()
    if args.freeze:
        dest=args.freeze.absolute();assert not dest.exists() and not any(p.is_symlink() for p in (dest,*dest.parents))
        assert dest.parent==G/'codex' and dest.name=='msar-tc-abba-arm-v1'
        dest.mkdir(mode=0o700)
        for n in v['files']:shutil.copyfile(HERE/n,dest/n)
        (dest/'manifest.json').write_text(json.dumps(v,sort_keys=True,indent=2)+'\n')
        print(json.dumps({'frozen':str(dest),'manifest_sha256':sha(dest/'manifest.json')}))
    else:print(json.dumps(v,sort_keys=True,indent=2))
if __name__=='__main__':main()
