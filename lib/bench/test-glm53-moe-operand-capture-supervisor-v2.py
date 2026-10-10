#!/usr/bin/env python3
"""Focused local-only schema, ownership-body and pre-lease controls for v2."""
import argparse,ast,copy,hashlib,importlib.util,json,sys,tempfile
from pathlib import Path
from unittest.mock import patch
sys.dont_write_bytecode=True
B=Path(__file__).resolve().parent
ROOT=Path('/mnt/Home/src/nix-strix-halo-glm53-roofline/lib/bench')
BUILD=ROOT/'results/glm53-moe-decode-observer-build-v2.json'
BUILD_SHA='57681128f9c3cda58fe3ae47147fa410e21b66a7de8f2e3e08d0ed567d036c32'

def load(name,path):
    spec=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m
def refuse(fn):
    try:fn()
    except (AssertionError,ValueError,TypeError,KeyError):return
    raise AssertionError('NEGATIVE_ACCEPTED')
def forbidden(*a,**k):raise AssertionError('LIVE_ACTION_FORBIDDEN')

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--out',type=Path);args=parser.parse_args();groups=[]
    assert 'torch' not in sys.modules and 'triton' not in sys.modules
    S=load('scoped_v2_outer_test',B/'glm53-moe-operand-capture-supervisor-v2.py')
    A=load('scoped_v2_arm_test',S.PARENT)
    assert A.sha(BUILD)==BUILD_SHA;build=json.loads(BUILD.read_bytes())
    with tempfile.TemporaryDirectory(prefix='glm53-MoE-v2-schema-only-CPU-') as d:
        root=Path(d);(root/'runs').mkdir();stage=root/'CPU-synthetic-stage.json'
        with patch.multiple(A,RUNTIME=build['runtime'],SERVE=build['launcher'],SERVE_BIN_SHA=build['launcher_script']['sha256'],
          BUILD=BUILD,BUILD_SHA=BUILD_SHA,G=root,CAPTURE_ROOT=str(root/'runs/codex-moe-operands-raw-v2-cpu')):
            pins=A.build_binding();assert len(pins)==28
            wrong=copy.deepcopy(build);wrong['schema']='GLM53_MOE_DECODE_OBSERVER_BUILD_V1'
            old=root/'CPU-wrong-build.json';old.write_text(json.dumps(wrong))
            with patch.multiple(A,BUILD=old,BUILD_SHA=A.sha(old)):refuse(A.build_binding)
            # Domain fixture only: not an actual fleet staging/health receipt.
            staged=dict(schema='GLM53_MOE_OBSERVER_RUNTIME_STAGE_RESULT_V2',status='PINNED_MOE_OBSERVER_RUNTIME_STAGED',
              failures=[],copy_store_path=build['launcher'],build_receipt_sha256=BUILD_SHA,same_four_production_identities=True,
              owned_closure=dict(cleanup=dict(status='PASS',remaining_owned_descendants=[])),
              verified_hosts={host:dict(files={path:True for path in pins}) for host in A.RANKS})
            stage.write_text(json.dumps(staged))
            with patch.multiple(A,STAGE=stage,STAGE_SHA=A.sha(stage)):A.stage_binding()
            staged['schema']='GLM53_MOE_OBSERVER_RUNTIME_STAGE_RESULT_V1';stage.write_text(json.dumps(staged))
            with patch.multiple(A,STAGE=stage,STAGE_SHA=A.sha(stage)):refuse(A.stage_binding)
    assert A.binding_status()['binding_pending'] and A.RUNTIME is None and A.STAGE is None
    groups.append('actual_build_v2_28_file_binding_and_old_schema_refusals_synthetic_stage_domain_only')
    outer=S.supervisor();h=outer.helper()
    with patch.object(outer.os,'open',side_effect=forbidden) as opened:
        value=outer.plan(h);refuse(lambda:outer.run(h));assert opened.call_count==0
    assert value['parent_plan']['binding_pending'] and value['lease_or_child_opened']is False
    assert value['out'].endswith('/codex-moe-operand-capture-v2-supervisor')
    assert value['lanes'][0]['label']=='codex-moe-operand-capture-v2' and value['lanes'][0]['argv'][-1]=='--run'
    assert len(value['lanes'])==1 and sum(value['phase_upper_bounds_seconds'].values())==6339
    assert value['phase_upper_bounds_seconds']['continuation_request']==2400 and value['phase_upper_bounds_seconds']['partial_queries']==60
    assert value['phase_upper_bounds_seconds']['idle']==100 and value['phase_upper_bounds_seconds']['owned_cleanup']==779
    assert value['typed_whole_bound_seconds']==6600 and value['parent_plan']['setup_headroom_seconds']==261
    with patch.object(S,'PARENT_SHA','0'*64):refuse(S.supervisor)
    groups.append('default_local_plan_and_pending_or_source_drift_refuse_before_ex_open')
    old=load('historical_v1_outer_source_only',ROOT/'glm53-moe-operand-capture-supervisor-v1.py').supervisor()
    assert ast.dump(ast.parse(old.reused_run_source),include_attributes=False)==ast.dump(ast.parse(outer.reused_run_source),include_attributes=False)
    assert old.reused_run_original==outer.reused_run_original
    for code in ('inherited_fds=(fd,)','closing.close()','S.aggregate_cleanup(O)','owners == certs','os.close(fd)',
      'same_open_description_exclusive','leader_reserved_until_cleanup'):
        assert code in outer.reused_run_source
    assert outer.SECONDS==old.SECONDS==6600
    assert 'torch' not in sys.modules and 'triton' not in sys.modules
    groups.append('exact_historical_one_lane_run_ast_owned_inherited_ex_and_final_cleanup_unchanged')
    result=dict(schema='GLM53_MOE_CAPTURE_SUPERVISOR_V2_CPU_V1',status='PASS_SCOPED_SOURCE_CPU',groups=groups,
      source_sha256={name:A.sha(B/name) for name in ('glm53-moe-operand-capture-arm-v2.py','glm53-moe-operand-capture-supervisor-v2.py',
        'test-glm53-moe-operand-capture-supervisor-v2.py')},actual_local_build_receipt=dict(path=str(BUILD),sha256=BUILD_SHA),
      historical_run_body_sha256=hashlib.sha256(old.reused_run_source.encode()).hexdigest(),
      phase_upper_bounds_seconds=value['phase_upper_bounds_seconds'],actual_fleet_stage='PENDING',
      synthetic_stage_scope='Exact new/old schema domain; no actual fleet receipt or health attestation',
      fleet_GPU_HTTP_SSH_lease_library_load_actions=False,numerical_or_capture_completeness='UNASSESSED')
    text=json.dumps(result,sort_keys=True,indent=2)+'\n'
    if args.out:
        with args.out.open('x') as f:f.write(text)
    print(text,end='')
if __name__=='__main__':main()
