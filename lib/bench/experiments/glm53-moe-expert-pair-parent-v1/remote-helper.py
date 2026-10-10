#!/usr/bin/env python3
"""Guardian-compatible adapter; native imports occur only after strict preflight."""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
from types import SimpleNamespace

sys.dont_write_bytecode = True

def sha(raw):return hashlib.sha256(raw).hexdigest()

def run(args):
    raw=args.plan.read_bytes();wrapper=json.loads(raw)
    assert set(wrapper)=={'schema','runtime','remote_helper_sha256','component_source','component_plan','rank','mode','input_id'}
    assert wrapper['schema']=='GLM53_MOE_REPLAY_GUARDIAN_PLAN_V1'
    assert wrapper['remote_helper_sha256']==sha(Path(__file__).read_bytes())
    assert type(wrapper['rank']) is int and wrapper['rank'] in range(4)
    assert wrapper['mode'] in ('baseline','candidate')
    for ref in (wrapper['component_source'],wrapper['component_plan']):
        assert set(ref)=={'path','sha256'} and Path(ref['path']).is_absolute()
        assert not any(p.is_symlink() for p in (Path(ref['path']),*Path(ref['path']).parents))
        assert sha(Path(ref['path']).read_bytes())==ref['sha256']
    spec=importlib.util.spec_from_file_location('captured_component',wrapper['component_source']['path'])
    component=importlib.util.module_from_spec(spec);spec.loader.exec_module(component)
    plan=component.parse(Path(wrapper['component_plan']['path']).read_bytes())
    assert plan['runtime']==wrapper['runtime']
    prepared=component.preflight(plan,candidate=wrapper['mode']=='candidate')
    assert prepared['input_id']==wrapper['input_id']
    assert args.out.is_absolute() and not args.out.exists()
    assert not any(p.is_symlink() for p in (args.out,*args.out.parents))
    native_out=args.out.parent/'native-output';assert not native_out.exists() and not native_out.is_symlink()
    native=component.load(Path(component.__file__).with_name('native.py'),'captured_native')
    success=native.run(SimpleNamespace(rank=wrapper['rank'],mode=wrapper['mode'],out=native_out),plan,prepared)
    result=(native_out/'result.json').read_bytes()
    with args.out.open('xb') as file:file.write(result)
    return 0 if success is True else 1

def main():
    p=argparse.ArgumentParser();p.add_argument('mode',choices=('run',))
    p.add_argument('--campaign-lock-held',action='store_true',required=True)
    p.add_argument('--plan',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    args=p.parse_args()
    try:return run(args)
    except BaseException as error:
        if not args.out.exists():
            with args.out.open('x') as file:json.dump(dict(status='FAIL_COMPONENT_ADAPTER',error_class=type(error).__name__,error_sha256=sha(str(error).encode())),file)
        return 1

if __name__=='__main__':raise SystemExit(main())
