#!/usr/bin/env python3
"""Unbound projection adapter for the unchanged reviewed BF16 owned lifecycle."""
import argparse
import faulthandler
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import re
import sys

sys.dont_write_bytecode=True
HERE=Path(__file__).resolve().parent
SCHEMA='GLM53_BF16_PROJECTION_PLACEMENT_OWNED_PLAN_V1'
BOUNDS=dict(fixture_seconds=600,guardian_seconds=630,parent_seconds=660,max_allocated_bytes_exclusive=1<<30,max_reserved_bytes_exclusive=1<<30)
MODULES={'projection.py','projection-cpu.json','provenance.json','data/input-row-bf16.bin','bf16-reference.py','native-v5-helper.py','provider-evidence.json'}


def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load(name):
    spec=importlib.util.spec_from_file_location('owned_placement_'+name.replace('-','_'),HERE/(name+'.py'))
    obj=importlib.util.module_from_spec(spec);spec.loader.exec_module(obj);return obj


def verify(plan):
    # All None bindings refuse before output creation or native imports.
    assert plan['schema']==SCHEMA and isinstance(plan['runtime'],str) and plan['runtime'].startswith('/nix/store/'), 'UNBOUND_PLACEMENT_RUNTIME'
    assert all(v is not None for v in plan['bindings'].values()), 'UNBOUND_PLACEMENT_PROVIDER'
    assert set(plan['bindings'])=={'native_environment','HIP_library'}, 'PROVIDER_BINDING_SCHEMA'
    assert plan['remote_helper_sha256']==sha(__file__) and plan['bounds']==BOUNDS
    assert set(plan['modules'])==MODULES
    for name,pin in plan['modules'].items():
        assert sha(HERE/name)==pin, 'PLACEMENT_DEPENDENCY_HASH'
    assert plan['model_requests'] is False and plan['hardware_counters'] is False and plan['timings'] is False
    projection=load('projection')
    cpu=json.loads((HERE/'projection-cpu.json').read_text())
    assert cpu['status']=='SOURCE_CPU_ONLY_NATIVE_UNBOUND' and cpu['GPU_initialized'] is False and cpu['native_run'] is False
    assert projection.ORDERS==((1024,448),(448,1024),(448,1024),(1024,448))
    assert cpu['orders']==[list(row) for row in projection.ORDERS] and cpu['calls']==32
    assert sha(HERE/'data/input-row-bf16.bin')==cpu['input_row_sha256']==projection.INPUT_SHA
    for rank in range(4):
        _,actual=projection.segment_bytes(projection.MODEL,rank)
        assert actual==cpu['checkpoint_shards'][rank], 'CHECKPOINT_BYTES_CHANGED'
    envref=plan['bindings']['native_environment']
    assert envref=={'path':'provider-evidence.json','sha256':plan['modules']['provider-evidence.json']}
    env=json.loads((HERE/envref['path']).read_text())
    assert env['schema']=='GLM53_MOE_NATIVE_ENVIRONMENT_V1' and env['architecture']=='gfx1151'
    assert set(env['modules'])=={'torch','triton'}
    for ref in [env['python'],*env['modules'].values(),plan['bindings']['HIP_library']]:
        assert set(ref)=={'path','sha256'} and Path(ref['path']).is_absolute()
        assert re.fullmatch('[0-9a-f]{64}',ref['sha256']) and sha(ref['path'])==ref['sha256']
    return projection,env


def mapped_libraries():
    """Loaded-image metadata only: no symbols, native load or BLAS solution claim."""
    paths=set()
    for line in Path('/proc/self/maps').read_text().splitlines():
        fields=line.split(maxsplit=5)
        if len(fields)==6 and fields[5].startswith('/'):
            path=Path(fields[5])
            if re.fullmatch(r'lib(?:amdhip64|hipblas(?:lt)?|rocblas)\.so(?:\.[0-9.]+)?',path.name):
                assert path.is_file(), 'MAPPED_PROVIDER_UNREADABLE'
                paths.add(path.resolve())
    return [{'path':str(p),'sha256':sha(p)} for p in sorted(paths)]


class RowWriter:
    """Exclusive bounded raw snapshots; fsync before returning row references."""
    def __init__(self,path):
        self.path=path;self.fd=os.open(path,os.O_WRONLY|os.O_CREAT|os.O_EXCL|os.O_NOFOLLOW,0o600)
        self.offset=0;self.rows=[];self.digest=hashlib.sha256()
    def save(self,rank,repetition,m,physical_rows,raw_rows):
        assert len(physical_rows)==len(raw_rows) and len(self.rows)+len(raw_rows)<=48
        refs=[]
        for physical_row,raw in zip(physical_rows,raw_rows,strict=True):
            assert len(raw)==6416*2 and self.offset+len(raw)<=615936
            remaining=memoryview(raw)
            while remaining:
                written=os.write(self.fd,remaining);assert written>0;remaining=remaining[written:]
            self.digest.update(raw)
            row=dict(rank=rank,repetition=repetition,call_rows=m,physical_row=physical_row,
                file='rows.bin',offset=self.offset,bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest(),
                QKV_sha256=hashlib.sha256(raw[:6144*2]).hexdigest(),
                Q_sha256=hashlib.sha256(raw[:2048*2]).hexdigest(),
                K_sha256=hashlib.sha256(raw[2048*2:4096*2]).hexdigest(),
                V_sha256=hashlib.sha256(raw[4096*2:6144*2]).hexdigest())
            self.rows.append(row);refs.append(row);self.offset+=len(raw)
        os.fsync(self.fd)
        return refs
    def receipt(self):
        return dict(file='rows.bin',rows=len(self.rows),bytes=self.offset,sha256=self.digest.hexdigest(),
                    fsynced_before_following_call=True,inventory=self.rows)
    def close(self): os.close(self.fd)


def run(plan,out):
    projection,env=verify(plan)
    reference=load('bf16-reference');native=load('native-v5-helper')
    out=reference.run_outputs(out,HERE);reference.fresh_output(out.parent/'rows.bin',HERE)
    reference.fresh_json(out,{'status':'GPU_NOT_INITIALIZED'})
    reference.fresh_json(out.parent/'progress.json',{'status':'NOT_STARTED'})
    fd=os.open(out.parent/'progress.jsonl',os.O_WRONLY|os.O_CREAT|os.O_EXCL|os.O_NOFOLLOW,0o600);os.close(fd)
    rows=RowWriter(out.parent/'rows.bin');progress=native.Progress(out)
    report={'status':'RUNNING','memory':{},'provider_environment':env,'identity_scope':'Own component Torch/HIP image; model loaded weights and BLAS solution remain UNOBSERVED'}
    def persist(path,value):
        value['selected_output_rows_file']=rows.receipt();reference.atom(path,value)
    progress.emit('START','projection-placement');faulthandler.dump_traceback_later(60,repeat=True)
    try:
        with progress.stage('Torch-import'):
            import torch
            assert Path(sys.executable).resolve()==Path(env['python']['path']).resolve() and sha(sys.executable)==env['python']['sha256']
            assert Path(torch.__file__).resolve()==Path(env['modules']['torch']['path']).resolve() and sha(torch.__file__)==env['modules']['torch']['sha256']
        with progress.stage('GPU-initialization'):
            report['gpu_arch']=native.initialize(torch);report['memory']['startup']=native.check_memory(torch)
            torch.backends.cuda.matmul.allow_tf32=False
            libraries=mapped_libraries();hip=plan['bindings']['HIP_library']
            expected={'path':str(Path(hip['path']).resolve()),'sha256':hip['sha256']}
            assert [r for r in libraries if Path(r['path']).name.startswith('libamdhip64.so')]==[expected], 'ACTUAL_HIP_PROVIDER'
            report['loaded_provider_libraries_before']=libraries
        projection.native_cases(torch,native,report,progress,out,persist,rows.save)
        assert rows.offset==615936 and len(rows.rows)==48, 'RAW_SNAPSHOT_INVENTORY'
        report['memory']['current']=report['memory']['final']=native.check_memory(torch)
        report['loaded_provider_libraries_after']=mapped_libraries()
        assert [r for r in report['loaded_provider_libraries_after'] if Path(r['path']).name.startswith('libamdhip64.so')]==[expected], 'HIP_PROVIDER_MAP_DRIFT'
        report['status']='NUMERICAL_COMPONENT_COLLECTED'
        persist(out,report);progress.emit('COMPLETE','projection-placement');return 0
    except BaseException as error:
        report.update(status='FAILED_PROJECTION_PLACEMENT',error_type=type(error).__name__)
        if 'torch' in locals() and torch.cuda.is_initialized():report['memory']['failed']=native.memory(torch)
        persist(out,report);reference.atom(out.parent/'failure.json',{'error_type':type(error).__name__,'native_partial':True})
        raise
    finally: rows.close();faulthandler.cancel_dump_traceback_later()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode',choices=('cpu','run'));parser.add_argument('--plan',type=Path,required=True)
    parser.add_argument('--out',type=Path);parser.add_argument('--campaign-lock-held',action='store_true')
    args=parser.parse_args();plan=json.loads(args.plan.read_text())
    verify(plan)
    if args.mode=='cpu':print(json.dumps({'status':'CPU_SOURCE_PROVIDER_AND_PLACEMENT_PASS','native_run':False}));return 0
    assert args.campaign_lock_held and args.out is not None, 'OWNED_PARENT_INTERFACE_REQUIRED'
    return run(plan,args.out)


if __name__=='__main__':raise SystemExit(main())
