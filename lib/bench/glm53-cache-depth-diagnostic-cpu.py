#!/usr/bin/env python3
"""CPU checks of actual packaged numeric cache-depth diagnostic/guard sites.

Execute installed method bodies with finite synthetic CPU pool handles.
No network, model load, GPU tensors, runtime mutations or service actions.
"""
import argparse
import ast
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
from array import array
from pathlib import Path
from types import ModuleType, SimpleNamespace as NS

import torch

parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--runtime-root',type=Path,required=True)
parser.add_argument('--apply-candidate',action='store_true')
parser.add_argument('--out',type=Path)
parser.add_argument('--frozen-requests',type=Path,help='Optional saved request plan: map full RID digests to request labels offline')
args=parser.parse_args()
roots=list(args.runtime_root.glob('lib/python*/site-packages/sglang/srt'))
assert len(roots)==1
root=roots[0]
workspace=None
patch_digest=None
if args.apply_candidate:
    workspace=tempfile.TemporaryDirectory(prefix='glm-cache-diagnostic-cpu-')
    copied=Path(workspace.name)/'sglang/srt'
    for relative in ('mem_cache/unified_radix_cache.py','mem_cache/unified_cache/components/mamba.py','mem_cache/radix_cache.py'):
        destination=copied/relative
        destination.parent.mkdir(parents=True,exist_ok=True)
        shutil.copy2(root/relative,destination)
        destination.chmod(0o644)
    patch=Path(__file__).resolve().parents[2]/'pkgs/sglang/glm53/patches/0060-glm53-cache-depth-diagnostic.patch'
    patch_digest=hashlib.sha256(patch.read_bytes()).hexdigest()
    subprocess.run(['patch','--batch','--silent','-p1','-i',str(patch)],cwd=workspace.name,check=True)
    root=copied
assert not torch.cuda.is_initialized()
inventory={}


def actual(relative,name,namespace,kind=ast.FunctionDef):
    path=root/relative
    inventory[relative]=hashlib.sha256(path.read_bytes()).hexdigest()
    nodes=[node for node in ast.walk(ast.parse(path.read_text())) if isinstance(node,kind) and node.name==name]
    assert len(nodes)==1
    node=nodes[0]
    node.decorator_list=[]
    module=ast.Module(body=[ast.ImportFrom(module='__future__',names=[ast.alias(name='annotations')],level=0),node],type_ignores=[])
    exec(compile(ast.fix_missing_locations(module),str(path),'exec'),namespace)
    return namespace[name]


path=root/'mem_cache/glm53_cache_depth_diagnostic.py'
source=path.read_text()
inventory['mem_cache/glm53_cache_depth_diagnostic.py']=hashlib.sha256(path.read_bytes()).hexdigest()
saved=os.environ.pop('SGLANG_GLM53_CACHE_DEPTH_DIAGNOSTIC',None)
try:
    diagnostic=ModuleType('actual_cache_depth_diagnostic')
    exec(compile(source,str(path),'exec'),diagnostic.__dict__)
    for flag in ('0','1','unexpected'):
        os.environ['SGLANG_GLM53_CACHE_DEPTH_DIAGNOSTIC']=flag
        tested=ModuleType('flag_check')
        exec(compile(source,str(path),'exec'),tested.__dict__)
        assert tested.ENABLED==(flag=='1')
finally:
    if saved is not None:os.environ['SGLANG_GLM53_CACHE_DEPTH_DIAGNOSTIC']=saved
    else:os.environ.pop('SGLANG_GLM53_CACHE_DEPTH_DIAGNOSTIC',None)
assert diagnostic.ENABLED is False


class Forbidden:
    def __getattribute__(self,name):
        raise AssertionError('OFF diagnostic touched data/hash/log/clock: '+name)


original_hashlib,original_logger,original_time=diagnostic.hashlib,diagnostic.logger,diagnostic.time
diagnostic.hashlib=diagnostic.logger=diagnostic.time=Forbidden()
diagnostic.emit(Forbidden(),Forbidden(),stage='OFF',finished=False,available_raw_token_count=0,
    effective_cache_depth=0,raw_key_token_count=0)
# Assert every real call site is inside an ENABLED guard; execute the same
# source bodies below to ensure OFF still traverses caching without hashing.
guarded_calls=[]
for relative in ('mem_cache/unified_radix_cache.py','mem_cache/unified_cache/components/mamba.py'):
    tree=ast.parse((root/relative).read_text())
    def walk(node,guards):
        if isinstance(node,ast.Call) and ast.unparse(node.func)=='glm53_cache_depth_diagnostic.emit':
            assert any(isinstance(guard,ast.If) and 'glm53_cache_depth_diagnostic.ENABLED' in ast.unparse(guard.test) for guard in guards)
            guarded_calls.append({'source':relative,'line':node.lineno})
        for child in ast.iter_child_nodes(node):walk(child,guards+[node])
    walk(tree,[])
assert len(guarded_calls)==4
assert not any(isinstance(node,ast.Call) and isinstance(node.func,ast.Attribute)
    and node.func.attr in ('item','tolist','cpu','numpy','synchronize') for node in ast.walk(ast.parse(source)))
RadixKey=actual('mem_cache/radix_cache.py','RadixKey',{'array':array,'torch':torch},ast.ClassDef)
namespace={'torch':torch,'InsertParams':NS,'RadixKey':RadixKey,'glm53_cache_depth_diagnostic':diagnostic,
    'envs':NS(SGLANG_OPT_UNIFIED_CACHE_FREE_OUT_OF_WINDOW_SLOTS=NS(get=lambda:False))}
finished=actual('mem_cache/unified_radix_cache.py','cache_finished_req',namespace)
unfinished=actual('mem_cache/unified_radix_cache.py','cache_unfinished_req',namespace)
prepare=actual('mem_cache/unified_cache/components/mamba.py','prepare_for_caching_req',namespace)


class InsertReached(Exception):pass


def case(depth,completed,enabled,branch=None,prefix=576,extend=1024):
    timeline=[]
    rows=[]
    class Logger:
        def info(self,fmt,value):
            assert fmt=='GLM53_CACHE_DEPTH %s'
            row=json.loads(value)
            rows.append(row);timeline.append(row['stage'])
    diagnostic.ENABLED=enabled
    diagnostic.hashlib=original_hashlib if enabled else Forbidden()
    diagnostic.logger=Logger() if enabled else Forbidden()
    diagnostic.time=NS(monotonic_ns=lambda:5301024) if enabled else Forbidden()
    total=prefix+extend
    req=NS(rid='frozen-Req-5301024',prefix_indices=range(prefix),extend_range=NS(start=prefix,end=total,length=extend),
        mamba_branching_seqlen=branch,origin_input_ids=array('q',range(total)),output_ids=array('q',[total+1]),
        kv=NS(req_pool_idx=0,mamba_last_track_seqlen=depth,mamba_ping_pong_track_buffer=torch.tensor([100,101]),cache_protected_len=0),
        get_fill_ids=lambda:array('q',range(total)),extra_key=None,cache_salt='cpu-only',session_id=None,kv_rotation_base=None)
    def keep(request):timeline.append('clone_start');return 0
    def donate(request,new):timeline.append('donate_start');return torch.tensor([100])
    pool=NS(req_to_token=torch.arange(total).unsqueeze(0),get_mamba_ping_pong_keep_idx=keep,
        donate_mamba_ping_pong_slot=donate)
    cache=NS(session=NS(try_cache_finished_req=lambda *a,**k:False,try_cache_unfinished_req=lambda *a,**k:False),
        disable=False,enable_mamba_extra_buffer=True,is_mamba_enabled=True,page_size=1024,req_to_token_pool=pool,
        tree_core=NS(is_eagle=False))
    def allocate():timeline.append('allocate_start');return torch.tensor([200])
    component=NS(cache=cache,int8_ckpt_pool=None,_alloc_mamba_slot=allocate)
    component.prepare_for_caching_req=lambda **kwargs:prepare(component,**kwargs)
    component.cleanup_after_caching_req=lambda *a,**k:None
    cache._components_tuple=(component,)
    def insert(params):timeline.append('insert_start');raise InsertReached()
    cache.insert=insert
    try:
        finished(cache,req,kv_len_to_handle=total) if completed else unfinished(cache,req,chunked=True)
    except InsertReached:pass
    else:assert depth is None and not completed
    if enabled:
        assert len(rows)==2
        assert rows[0]['stage']=='before_mamba_prepare'
        assert rows[1]['stage']==('skip_insert' if depth is None and not completed else 'before_insert')
        expected_digest=original_hashlib.sha256(req.rid.encode()).hexdigest()
        for row in rows:
            assert row['rid_sha256']==expected_digest and req.rid not in json.dumps(row)
            assert row['prefix_tokens']==prefix and row['extend_start']==prefix and row['extend_end']==total
            assert row['branching_depth']==branch and row['raw_tracked_depth']==depth
            assert row['effective_cache_depth']==(depth or 0) and row['page_size']==1024 and row['is_bigram'] is False
            assert row['finished']==completed and row['raw_key_token_count']==(depth or 0)
            assert row['key_floor']==(1024 if depth else 0) and row['host_monotonic_ns']==5301024
            assert set(row)=={'rid_sha256','host_monotonic_ns','stage','finished','prefix_tokens','extend_start','extend_end',
                'branching_depth','raw_tracked_depth','effective_cache_depth','available_raw_token_count_at_stage',
                'raw_key_token_count','key_floor','key_floor_basis','page_size','is_bigram'}
        assert timeline[0]=='before_mamba_prepare'
        assert rows[0]['key_floor_basis']=='mamba_effective_bound'
        assert rows[1]['key_floor_basis']=='actual_aligned_key'
        if depth or completed:
            middle=['clone_start'] if completed else ['allocate_start','donate_start']
            assert timeline==['before_mamba_prepare',*middle,'before_insert','insert_start']
        else:assert timeline==['before_mamba_prepare','skip_insert']
    else:
        assert rows==[] and all(stage not in ('before_mamba_prepare','before_insert','skip_insert') for stage in timeline)
    return {'enabled':enabled,'raw_tracked_depth':depth,'finished':completed,'branch':branch,
        'prefix':prefix,'extend':extend,'timeline':timeline,'rows':rows}


cases=[case(depth,completed,enabled) for enabled in (False,True) for depth in (1600,1024)
    for completed in (False,True)]
cases.extend(case(None,False,enabled) for enabled in (False,True))
cases.extend(case(None,True,enabled,prefix=0,extend=448) for enabled in (False,True))
cases.append(case(1024,False,True,branch=1024))
for off in cases:
    if off['enabled']:continue
    on=next(row for row in cases if row['enabled'] and all(row[key]==off[key]
        for key in ('raw_tracked_depth','finished','prefix','extend','branch')))
    stripped=[stage for stage in on['timeline'] if stage not in ('before_mamba_prepare','before_insert','skip_insert')]
    assert off['timeline']==stripped, 'Diagnostic must not change caching operations'
diagnostic.hashlib,diagnostic.logger,diagnostic.time=original_hashlib,original_logger,original_time
rid_map={}
if args.frozen_requests:
    requests=json.loads(args.frozen_requests.read_text())['requests']
    labelled=requests.items() if isinstance(requests,dict) else ((row['label'],row['payload']) for row in requests)
    for label,request in labelled:
        rid=request['rid']
        assert isinstance(rid,str)
        digest=diagnostic.request_digest(rid)
        assert digest not in rid_map
        rid_map[digest]=label
assert not torch.cuda.is_initialized()
result={'status':'PASS','runtime':str(args.runtime_root),'source_inventory':inventory,
    'helper_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'candidate_patch_sha256':patch_digest,
    'guarded_actual_call_sites':guarded_calls,'cases':cases,'frozen_rid_digest_to_label':rid_map,
    'flag_values_checked':{'absent':False,'0':False,'1':True,'unexpected':False},
    'gpu_initialized':False,'no_network_service_or_model_calls':True,
    'scope':'Actual installed diagnostic and cache method bodies; finite synthetic CPU slot handles; stop before persistent insertion.',
    'limits':['Depth1600 and corrected1024 are synthetic request metadata inputs; no real KDA state values or live Req geometry are measured.',
        'before_mamba_prepare key_floor is the Mamba component-bound prediction; before_insert/skip_insert key_floor is actual unified decision geometry.',
        'Diagnostic records establish chronology/geometry only, not performance.']}
if args.out:args.out.write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps({'status':'PASS','receipt':str(args.out) if args.out else result,'cases':len(cases),'GPU':False}))
if workspace:workspace.cleanup()
