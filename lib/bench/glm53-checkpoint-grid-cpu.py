#!/usr/bin/env python3
"""CPU-only actual installed checkpoint/donation/key-geometry receipt.

No model imports, network, services or GPU tensors. We stop actual cache
methods at insert(), recording the exact key and synthetic state-slot handle.
"""
import ast
import argparse
import hashlib
import json
import math
import sys
import shutil
import subprocess
import tempfile
from array import array
from collections import namedtuple
from enum import Enum, auto
from pathlib import Path
from types import SimpleNamespace as NS

import torch

parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--runtime-root',type=Path,required=True)
parser.add_argument('--apply-candidate',action='store_true',help='Patch copied installed source with0039 before executing actual methods')
parser.add_argument('--expect-corrected',action='store_true',help='Require the GLM fix in the packaged source')
parser.add_argument('--out',type=Path)
parser.add_argument('--journal',type=Path,help='Optional frozen actual-run implementation evidence')
args=parser.parse_args()
RUNTIME=args.runtime_root
matches=list(RUNTIME.glob('lib/python*/site-packages/sglang/srt'))
assert len(matches)==1
ROOT=matches[0]
workspace=None
patch_sha256=None
if args.apply_candidate:
    workspace=tempfile.TemporaryDirectory(prefix='glm-checkpoint-source-cpu-')
    copied=Path(workspace.name)/'sglang/srt'
    for relative in ('mem_cache/radix_cache.py','mem_cache/unified_radix_cache.py',
        'mem_cache/unified_cache/components/mamba.py','mem_cache/unified_cache/unified_tree_core.py',
        'mem_cache/unified_cache/component_type.py',
        'managers/schedule_batch.py','configs/model_config.py','speculative/spec_info.py',
        'speculative/spec_registry.py','mem_cache/kv_cache_builder.py'):
        destination=copied/relative
        destination.parent.mkdir(parents=True,exist_ok=True)
        shutil.copy2(ROOT/relative,destination)
        destination.chmod(0o644)
    patch=Path(__file__).resolve().parents[2]/'pkgs/sglang/glm53/patches/0039-glm53-absolute-checkpoint-grid.patch'
    patch_sha256=hashlib.sha256(patch.read_bytes()).hexdigest()
    subprocess.run(['patch','--batch','--silent','-p1','-i',str(patch)],cwd=workspace.name,check=True)
    ROOT=copied
corrected=args.apply_candidate or args.expect_corrected
inventory={}


def actual(relative,name,namespace,kind=ast.FunctionDef):
    path=ROOT/relative
    inventory[relative]=hashlib.sha256(path.read_bytes()).hexdigest()
    nodes=[node for node in ast.walk(ast.parse(path.read_text())) if isinstance(node,kind) and node.name==name]
    assert len(nodes)==1
    node=nodes[0]
    node.decorator_list=[]
    body=[ast.ImportFrom(module='__future__',names=[ast.alias(name='annotations')],level=0),node]
    exec(compile(ast.fix_missing_locations(ast.Module(body=body,type_ignores=[])),str(path),'exec'),namespace)
    return namespace[name]


assert not sys.flags.optimize and not torch.cuda.is_initialized()
RadixKey=actual('mem_cache/radix_cache.py','RadixKey',{'array':array,'torch':torch},ast.ClassDef)
diagnostic_off=NS(ENABLED=False)
finished=actual('mem_cache/unified_radix_cache.py','cache_finished_req',{'torch':torch,'InsertParams':NS,'RadixKey':RadixKey,
    'glm53_cache_depth_diagnostic':diagnostic_off})
unfinished=actual('mem_cache/unified_radix_cache.py','cache_unfinished_req',{
    'torch':torch,'InsertParams':NS,'RadixKey':RadixKey,
    'glm53_cache_depth_diagnostic':diagnostic_off,
    'envs':NS(SGLANG_OPT_UNIFIED_CACHE_FREE_OUT_OF_WINDOW_SLOTS=NS(get=lambda:False))})
prepare=actual('mem_cache/unified_cache/components/mamba.py','prepare_for_caching_req',{'torch':torch,
    'glm53_cache_depth_diagnostic':diagnostic_off})
commit=actual('mem_cache/unified_cache/components/mamba.py','commit_insert_component_data',{'torch':torch})
begin_insert=actual('mem_cache/unified_cache/unified_tree_core.py','begin_insert',{'torch':torch,'InsertStepResult':NS,'InsertResult':NS})
Track=namedtuple('Track','track_mask track_index track_seqlen')


class InsertReached(Exception):
    pass


def model_config(model_type):
    # Execute the installed ModelConfig constructor's actual text-config
    # assignment, establishing the property used by the candidate guard.
    path=ROOT/'configs/model_config.py'
    inventory['configs/model_config.py']=hashlib.sha256(path.read_bytes()).hexdigest()
    cls=next(node for node in ast.parse(path.read_text()).body if isinstance(node,ast.ClassDef) and node.name=='ModelConfig')
    init=next(node for node in cls.body if isinstance(node,ast.FunctionDef) and node.name=='__init__')
    assignments=[node for node in init.body if isinstance(node,ast.Assign)
        and any(ast.unparse(target)=='self.hf_text_config' for target in node.targets)]
    assert len(assignments)==1
    config=NS(hf_config=NS(text_config=NS(model_type=model_type,mamba_chunk_size=64)))
    exec(compile(ast.fix_missing_locations(ast.Module(body=assignments,type_ignores=[])),str(path),'exec'),
        {'self':config,'get_hf_text_config':lambda value:value.text_config})
    assert config.hf_text_config is config.hf_config.text_config
    return config


def check(adaptive,branch,finished_mode,model_type='glm5_next_text',bigram=False,prefix=576,length=1024,expected_depth=None):
    boundary=actual('managers/schedule_batch.py','_mamba_radix_cache_v2_req_prepare_for_extend',{
        'glm53_adaptive_prefill':NS(ENABLED=adaptive,CACHE_GRID=1024,COLD_BUDGET=4096),
        'mamba_cache_chunk_size':lambda:64,'mamba_checkpoint_grid':lambda page:math.lcm(64,page),
        'get_exec':lambda:NS(mamba=NS(enable_mamba_extra_buffer_lazy=False)),
        '_MambaRadixCacheV2TrackEntry':Track})
    total=prefix+length
    token_ids=array('q',range(total))
    kv=NS(req_pool_idx=0,mamba_ping_pong_track_buffer=torch.tensor([100,101]),
        mamba_next_track_idx=0,mamba_last_track_seqlen=None,cache_protected_len=0)
    req=NS(prefix_indices=torch.arange(prefix),extend_range=NS(length=length),kv=kv,
        mamba_branching_seqlen=branch,origin_input_ids=token_ids,output_ids=array('q',[total+1]),
        get_fill_ids=lambda:token_ids,extra_key=None,cache_salt='cpu-fixture',session_id=None,kv_rotation_base=None)
    batch=NS(tree_cache=NS(page_size=1024),model_config=model_config(model_type),
        req_to_token_pool=NS(get_mamba_ping_pong_other_idx=lambda index:1-index))
    entry=boundary(batch,req)
    depth=req.kv.mamba_last_track_seqlen
    pool=NS(req_to_token=torch.arange(total).unsqueeze(0),
        get_mamba_ping_pong_keep_idx=lambda request:0,
        donate_mamba_ping_pong_slot=lambda request,new:torch.tensor([100]))
    cache=NS(session=NS(try_cache_finished_req=lambda *a,**k:False,try_cache_unfinished_req=lambda *a,**k:False),
        disable=False,enable_mamba_extra_buffer=True,page_size=1024,req_to_token_pool=pool,
        tree_core=NS(is_eagle=bigram))
    component=NS(cache=cache,int8_ckpt_pool=None,_alloc_mamba_slot=lambda:torch.tensor([200]))
    component.prepare_for_caching_req=lambda **kwargs:prepare(component,**kwargs)
    cache._components_tuple=(component,)
    receipt={}
    def stop_at_insert(params):
        receipt.update(key_len=len(params.key),value_len=params.value.numel(),
            synthetic_state_slot=params.mamba_value.tolist(),
            synthetic_slot_recorded_checkpoint_depth=depth,
            slot_content_recomputed_or_rebased=False)
        if len(params.key):
            ct='synthetic_mamba_component'
            node=NS(id=1,key=params.key,component_data={ct:NS(value=None)})
            component.component_type=ct
            component.tree_core=NS(lru_lists={ct:NS(insert_mru=lambda node:None)},component_evictable_size_={ct:0})
            component._emit_excess_path_states_eviction=lambda *a:None
            commit(component,node,True,params,NS(mamba_exist=False),[])
            assert node.component_data[ct].value is params.mamba_value
            receipt['actual_new_leaf_component_commits_same_slot']=True
        else:
            tree=NS(_ongoing_insert_walk_state=None,is_eagle=bigram,page_size=1024,
                root_node=NS(id=0,priority=0),_touch_node=lambda node:None)
            result=begin_insert(tree,params)
            assert result.result.mamba_exist and result.result.prefix_len==0 and result.result.last_device_node==0
            receipt['actual_empty_tree_insert_declines_new_state']=True
        raise InsertReached()
    cache.insert=stop_at_insert
    try:
        finished(cache,req,kv_len_to_handle=total) if finished_mode else unfinished(cache,req,chunked=True)
    except InsertReached:
        pass
    else:
        raise AssertionError('Did not reach actual unified insertion')
    expected_key=(depth-int(bigram))//1024*1024
    assert receipt['key_len']==receipt['value_len']==expected_key and receipt['synthetic_state_slot']==[100]
    assert req.kv.mamba_last_track_seqlen==depth
    expected=expected_depth if expected_depth is not None else (1024 if adaptive or branch==1024 or (corrected and model_type=='glm5_next_text') else 1600)
    assert depth==expected
    return dict(adaptive=adaptive,branch=branch,model_type=model_type,bigram=bigram,
        synthetic_override_of_actual_hybrid_constructor=bigram,
        mode='finished_clone' if finished_mode else 'unfinished_donate',
        prefix=prefix,extend=length,marker=entry.track_seqlen,tracked_depth=depth,**receipt,
        key_nonempty=bool(receipt['key_len']),checkpoint_depth_matches_key=depth==receipt['key_len'])


rows=[check(adaptive,branch,mode) for adaptive,branch in ((False,None),(True,None),(False,1024)) for mode in (True,False)]
rows.extend(check(False,None,mode,model_type=model_type) for model_type in ('qwen3_5_moe_text',None) for mode in (True,False))
rows.extend(check(adaptive,branch,mode,bigram=True) for adaptive,branch in ((False,None),(True,None),(False,1024)) for mode in (True,False))
rows.extend(check(False,None,mode,bigram=bigram,prefix=0,length=2048,expected_depth=2048)
    for mode in (True,False) for bigram in (False,True))
boundary_checks=[]
def boundary_case(model_type,adaptive,prefix,length,branch=None):
    fn=actual('managers/schedule_batch.py','_mamba_radix_cache_v2_req_prepare_for_extend',{
        'glm53_adaptive_prefill':NS(ENABLED=adaptive,CACHE_GRID=1024,COLD_BUDGET=4096),
        'mamba_cache_chunk_size':lambda:64,'mamba_checkpoint_grid':lambda page:math.lcm(64,page),
        'get_exec':lambda:NS(mamba=NS(enable_mamba_extra_buffer_lazy=False)),
        '_MambaRadixCacheV2TrackEntry':Track})
    batch=NS(tree_cache=NS(page_size=1024),model_config=model_config(model_type),
        req_to_token_pool=NS(get_mamba_ping_pong_other_idx=lambda index:1-index))
    req=NS(prefix_indices=range(prefix),extend_range=NS(length=length),mamba_branching_seqlen=branch,
        kv=NS(mamba_ping_pong_track_buffer=torch.tensor([100,101]),mamba_next_track_idx=0,mamba_last_track_seqlen=None))
    entry=fn(batch,req)
    return {'model_type':model_type,'adaptive':adaptive,'prefix':prefix,'extend':length,'branch':branch,
        'mask':entry.track_mask,'marker':entry.track_seqlen,'depth':req.kv.mamba_last_track_seqlen}
if corrected:
    for prefix,length,depth,marker in ((576,448,1024,1024),(576,1024,1024,1025),
        (4096,3484,7168,7169),(4032,64,4096,4096),(1024,1024,2048,2048)):
        for adaptive in (False,True):
            row=boundary_case('glm5_next_text',adaptive,prefix,length)
            assert row['mask'] and row['depth']==depth and row['marker']==marker
            boundary_checks.append(row)
    row=boundary_case('glm5_next_text',False,576,2048,1024)
    assert row['depth']==1024 and row['marker']==1025
    boundary_checks.append(row)
    for prefix,length,branch in ((575,449,None),(576,2048,1536)):
        try:boundary_case('glm5_next_text',False,prefix,length,branch)
        except AssertionError:boundary_checks.append({'unsupported_relative_chunk_or_offgrid_branch_rejected':True,
            'prefix':prefix,'extend':length,'branch':branch})
        else:raise AssertionError('Unsupported snapshot/key geometry must be rejected')
for model_type in ('qwen3_5_moe_text',None):
    row=boundary_case(model_type,False,576,448)
    assert not row['mask'] and row['depth'] is None and row['marker']==-1
    boundary_checks.append(row)
lookahead_controls=[]
for depth in (1024,2048):
    short=RadixKey(array('q',range(depth)),is_bigram=True).page_aligned(1024)
    correct=RadixKey(array('q',range(depth+1)),is_bigram=True).page_aligned(1024)
    assert len(short)==depth-1024 and len(correct)==depth
    lookahead_controls.append({'state_depth':depth,'raw_tokens_without_lookahead':depth,
        'key_without_lookahead':len(short),'raw_tokens_with_lookahead':depth+1,'key_with_lookahead':len(correct)})
# Follow the actual NEXTN alias and builder expression, rather than assuming
# that the algorithm name directly implies a bigram cache.
registry=ROOT/'speculative/spec_registry.py'
registry_tree=ast.parse(registry.read_text())
alias_node=next(node for node in registry_tree.body if isinstance(node,ast.Assign)
    and any(isinstance(target,ast.Name) and target.id=='_RESERVED_ALIASES' for target in node.targets))
aliases=eval(compile(ast.Expression(alias_node.value),str(registry),'eval'),{'frozenset':frozenset})
spec_path=ROOT/'speculative/spec_info.py'
spec=next(node for node in ast.parse(spec_path.read_text()).body if isinstance(node,ast.ClassDef) and node.name=='SpeculativeAlgorithm')
spec.body=[node for node in spec.body if isinstance(node,ast.Assign)
    or isinstance(node,ast.FunctionDef) and node.name in ('from_string','is_eagle')]
namespace={'Enum':Enum,'auto':auto,'_RESERVED_ALIASES':aliases,'_get_registered_spec':lambda name:None}
exec(compile(ast.fix_missing_locations(ast.Module(body=[ast.ImportFrom(module='__future__',names=[ast.alias(name='annotations')],level=0),spec],type_ignores=[])),str(spec_path),'exec'),namespace)
algorithm=namespace['SpeculativeAlgorithm'].from_string('NEXTN')
assert algorithm.name=='EAGLE' and algorithm.is_eagle()
builder=ROOT/'mem_cache/kv_cache_builder.py'
keyword=next(node for node in ast.walk(ast.parse(builder.read_text())) if isinstance(node,ast.keyword) and node.arg=='is_eagle')
assert eval(compile(ast.Expression(keyword.value),str(builder),'eval'),{'spec_algorithm':algorithm}) is True
ComponentType=actual('mem_cache/unified_cache/component_type.py','ComponentType',{'Enum':Enum},ast.ClassDef)
tree_path=ROOT/'mem_cache/unified_cache/unified_tree_core.py'
tree_class=next(node for node in ast.parse(tree_path.read_text()).body if isinstance(node,ast.ClassDef) and node.name=='UnifiedTreeCore')
tree_init=next(node for node in tree_class.body if isinstance(node,ast.FunctionDef) and node.name=='__init__')
assignment=next(node for node in tree_init.body if isinstance(node,ast.Assign)
    and any(ast.unparse(target)=='self.is_eagle' for target in node.targets))
constructor_receipts=[]
for enabled in (False,True):
    for has_mamba in (False,True):
        components={ComponentType.FULL:NS()}
        if has_mamba:components[ComponentType.MAMBA]=NS()
        holder=NS()
        exec(compile(ast.fix_missing_locations(ast.Module(body=[assignment],type_ignores=[])),str(tree_path),'exec'),
            {'self':holder,'params':NS(is_eagle=enabled),'ComponentType':ComponentType,'components':components})
        assert holder.is_eagle==(enabled and not has_mamba)
        constructor_receipts.append({'params_is_eagle':enabled,'MAMBA_component':has_mamba,'actual_tree_is_eagle':holder.is_eagle})
for relative in ('speculative/spec_registry.py','speculative/spec_info.py','mem_cache/kv_cache_builder.py'):
    inventory[relative]=hashlib.sha256((ROOT/relative).read_bytes()).hexdigest()
assert not torch.cuda.is_initialized()
journal=args.journal.read_text() if args.journal else ''
if args.journal:assert 'impl=UnifiedRadixCache' in journal and 'Tree Core: UnifiedTreeCore' in journal
result={'status':'PASS','runtime':str(RUNTIME),'source_inventory':inventory,'python_optimize':sys.flags.optimize,
    'helper_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'candidate_patch_sha256':patch_sha256,
    'gpu_initialized':False,'scope':'Actual installed method bodies with synthetic CPU request/pool; interrupted at insert before persistent side effects.',
    'candidate_applied':args.apply_candidate,'GLM_absolute_grid_required':corrected,
    'cache_implementation_under_test':'UnifiedRadixCache/UnifiedTreeCore + MAMBA component',
    'actual_run_implementation_evidence':[line for line in journal.splitlines() if 'Init Unified Radix Cache' in line or 'Tree cache initialized:' in line],
    'cases':rows,'boundary_cases':boundary_checks,'bigram_lookahead_controls':lookahead_controls,
    'actual_NEXTN_alias_and_builder':{'canonical_algorithm':algorithm.name,'CacheInitParams_is_eagle':True,
        'FULL_MAMBA_UnifiedTreeCore_is_eagle':False,'constructor_receipts':constructor_receipts},
    'conclusion':'Actual Unified methods independently page-floor the key while retaining the same synthetic state-slot handle. GLM absolute checkpoint boundaries fix the static off-grid continuation when corrected source is required. Actual UnifiedTreeCore disables bigram keys for MAMBA, including canonical EAGLE/NEXTN; synthetic manually-enabled bigram cases do not represent this model path.',
    'limits':['No real KDA state values are computed; synthetic slot provenance establishes metadata flow only.',
        'Saved aggregate batch logs do not reveal per-Req prefix/extend/branch/track depth. They do not prove the actual seed took the synthetic static branchNone case.',
        'Empty bigram key insertion is an attempted insert only: UnifiedTreeCore declines an empty key and cleanup frees the unused slot; it does not persist root state.',
        'Bigram lookahead positive controls establish actual RadixKey semantics, not a implemented cache-path correction.',
        'Manual bigram+MAMBA negative cases override the actual constructor; no current GLM/NEXTN bigram bug is claimed.',
        'Adaptive absolute-depth1024 and static explicit branching-depth1024 retain matching plain key/depth in this fixture.']}
if args.out:args.out.write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps({'status':'PASS','receipt':str(args.out) if args.out else result,'cases':len(rows),'GPU':False}))
if workspace:workspace.cleanup()
