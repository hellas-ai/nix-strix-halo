#!/usr/bin/env python3
"""Synthetic parser/bookkeeping controls only; never actual tool or GPU evidence."""
import argparse
import ast
import builtins
import copy
import ctypes
import hashlib
import importlib.util
import json
from pathlib import Path
import socket
import struct
import subprocess
import sys
import tempfile
from unittest.mock import patch
sys.dont_write_bytecode=True
HERE=Path(__file__).resolve().parent
ROOT=Path('/mnt/Home/src/nix-strix-halo-glm53-roofline/lib/bench/experiments')
DEPS={
    ROOT/'glm53-moe-replay-parent-v4/test.py':'663f9577021578f993ef66fac8f003a47931537308fc95f6b6baccd3b4f2039a',
    ROOT/'glm53-moe-replay-parent-v4/parent.py':'d3acab679dbb4f551cc8c0608a32f4833019f0b8a913b2a7f758c6ed4ddc324a',
    ROOT/'glm53-moe-replay-parent-v4/supervisor.py':'50b6869baa56b017532d0e698ee1fbc1fd58ac172f3c1ffaf31c72ba31403425',
    ROOT/'glm53-moe-operand-route-axis-v4/plan-unbound.json':'3b72fd2ab754deaafa93c485fedb50d2321ac1d0faf09814e22970321cb8e33e',
}


def sha(raw):return hashlib.sha256(raw).hexdigest()
def load(path,name):
    spec=importlib.util.spec_from_file_location(name,path)
    m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m

def refuse(job):
    try:job()
    except (AssertionError,ValueError,KeyError,TypeError):return
    raise AssertionError('MISSING_REFUSAL')


def fixture(F,P,calls,controls,candidate=True):
    # Reuse the reviewed synthetic source fixture, never active native reports.
    report,prepared,_=F.fixture(candidate)
    plan=json.loads(P.COMPONENT.with_name('plan-unbound.json').read_text())
    prepared=copy.deepcopy(prepared)
    for packets in prepared['packets']:
        for packet in packets:
            m=1 if packet['key'][0] in ('a','b') else 4
            ids=list(range(8)) if m==1 else [i%10 for i in range(32)]
            packet.update(M=m,ids=ids,expert_ids=sorted(set(ids)))
            packet['fields'].update(topk_ids={'raw':struct.pack('<'+str(len(ids))+'i',*ids)},
                topk_weights={'raw':struct.pack('<'+str(len(ids))+'f',*([1.]*len(ids)))})
            packet['route_geometry']=dict(active_slots=len(ids),unique_experts=len(set(ids)),
                expert_multiplicity=[[e,ids.count(e)] for e in sorted(set(ids))])
    packets=prepared['packets'][0]
    report.update(graph_events=plan['graph_events'],graph_api_sources=plan['graph_api_sources'],timing_contract=plan['timing'])
    report['compiled_kernels']=dict(schema='GLM53_MOE_COMPILED_HOST_EVIDENCE_V1',kernels=[],
        unavailable_launch_result_roles=['baseline','metadata','paired'] if candidate else ['baseline'],
        occupancy='UNASSESSED',native_counters_used=False,extra_native_queries=False,
        bytes_bound=67108864,specialization_bound=12)
    for rows in (report['packets'],report['graph_baseline_packets']):
        for row,packet in zip(rows,packets,strict=True):row['route_geometry']=packet['route_geometry']
    if candidate:
        report.update(schema='GLM53_MOE_CAPTURED_EXPERT_PAIR_REPLAY_V1',status='PASS_REPEAT16_CAPTURED_EXPERT_PAIR_COMPONENT')
        for row,packet in zip(report['candidate_packets'],packets,strict=True):row['metadata_evidence']=calls.expected_evidence(packet)
        for row,packet in zip(report['graph_candidate_packets'],packets,strict=True):
            n=16*calls.CandidateCall.kernel_nodes_per_call(packet)
            row.update(route_geometry=packet['route_geometry'],metadata_evidence=calls.expected_evidence(packet),
                metadata_sentinel_overwritten=True if packet['M']==4 else None,
                logical_call_average_microseconds=row.pop('kernel_average_microseconds'),
                topology=dict(node_count=n+2,event_record_nodes=2,kernel_nodes=n,edges=n+1,
                    retained_event_handles_match=True,linear_event_kernel_event_chain=True))
        report['route_controls']=[]
        for packet in controls.make(next(p for p in packets if p['M']==4)):
            zeros=controls.zero_slots(bytes(65536),packet)
            report['route_controls'].append(dict(schema='GLM53_MOE_PAIR_SYNTHETIC_CONTROL_V1',case=packet['control_case'],key=packet['key'],
                reference_scope='ORIGINAL_BASELINE_ON_CLONED_ROUTES',input_sha256=controls.input_hash(packet),
                output_sentinel_overwritten=True,inactive_positive_zero_elements=zeros,reference_inactive_positive_zero_elements=zeros,
                metadata_evidence=calls.expected_evidence(packet),bitwise_equal=True,mismatched_elements=0,nonfinite_elements=0,
                first_differences=[],baseline_reference_sha256='1'*64,actual_sha256='1'*64))
        table={tuple(p['key']):p for p in packets}
        for group in report['timings']:
            for row in group['samples']:
                if row['label']=='B':row.update(metadata_evidence=calls.expected_evidence(table[tuple(group['key'])]),
                    logical_call_average_microseconds=row.pop('kernel_average_microseconds'))
    progress=[]
    for name,phase in [('packets','baseline'),('graph_baseline_packets','graph_baseline')]+([('candidate_packets','candidate_correctness'),('graph_candidate_packets','graph_candidate_correctness')] if candidate else []):
        progress.extend(dict(phase=phase,**row) for row in report[name])
    if candidate:
        progress.extend(dict(phase='synthetic_route_control',**row) for row in report['route_controls'])
        table={(tuple(g['key']),g['condition']):g for g in report['timings']}
        for i,packet in enumerate(packets):
            k=tuple(packet['key'])
            progress.extend(dict(phase='timing_graph_freshness',label=label,**copy.deepcopy(report[name][i]))
                for label,name in [('A','graph_baseline_packets'),('B','graph_candidate_packets')])
            for order in range(16):
                row=copy.deepcopy(table[(k,plan['timing']['conditions'][0])]['samples'][order%2])
                row.pop('quartet');row.update(order=order)
                progress.append(dict(phase='graph_warmup',key=list(k),**row))
            for condition in plan['timing']['conditions']:
                g=table[(k,condition)]
                progress.extend(dict(phase='timing',key=list(k),condition=condition,**r) for r in g['samples'])
                for c in g['controls']:
                    for j,r in enumerate(c['samples']):
                        row=dict(phase='control',key=list(k),condition=condition,kind=c['kind'],pair=c['pair'],**r)
                        if c['kind']=='AA':row['order']=j
                        progress.append(row)
    raw=b''.join(json.dumps(r,sort_keys=True,allow_nan=False).encode()+b'\n' for r in progress)
    return report,prepared,plan,raw


def run():
    results={}
    original_import=builtins.__import__
    def guard(name,*args,**kwargs):
        assert name.split('.')[0] not in ('torch','triton'),'NATIVE_IMPORT_FORBIDDEN'
        return original_import(name,*args,**kwargs)
    with patch('builtins.__import__',guard),patch.object(ctypes,'CDLL',side_effect=AssertionError('LIBRARY_LOAD_FORBIDDEN')),\
         patch.object(subprocess,'Popen',side_effect=AssertionError('CHILD_FORBIDDEN')),\
         patch.object(socket,'create_connection',side_effect=AssertionError('NETWORK_FORBIDDEN')):
        A=load(HERE/'analyze.py','saved_pair_analysis_test');S=load(HERE/'summarize.py','saved_pair_summary_test')
        for path,pin in DEPS.items():assert sha(path.read_bytes())==pin,'TEST_DEPENDENCY_CHANGED'
        F=load(next(iter(DEPS)),'reviewed_synthetic_graph_fixture')
        P=load(ROOT/'glm53-moe-expert-pair-bn1-parent-v1/parent.py','saved_actual_pair_validator')
        calls=load(P.COMPONENT.with_name('call-adapter.py'),'saved_pair_metadata')
        controls=load(P.COMPONENT.with_name('route-controls.py'),'saved_pair_route_controls')
        template=A.parse((HERE/'binding-unbound.json').read_bytes())
        inventory=A.source_check(template);assert all(v is None for v in template['bindings'].values())
        refuse(lambda:A.bind(template))
        drift=copy.deepcopy(template);drift['policy']['B_C4_kernels']=16;refuse(lambda:A.source_check(drift))
        drift=copy.deepcopy(template);nextkey=next(iter(drift['required_source_pins']));drift['required_source_pins'][nextkey]='0'*64;refuse(lambda:A.source_check(drift))
        old=A.load(A.ROOT/'glm53-moe-replay-graph-analysis-v1/analyze.py','reviewed_saved_graph_analyzer')
        def body(path,name):
            return next(n for n in ast.parse(path.read_text()).body if isinstance(n,ast.FunctionDef) and n.name==name)
        before=body(Path(old.__file__),'lifecycle');after=body(HERE/'analyze.py','lifecycle')
        class Relocate(ast.NodeTransformer):
            def visit_Constant(self,node):
                if isinstance(node.value,str):node.value=node.value.replace('glm53-moe-replay-parent-v4','glm53-moe-expert-pair-bn1-parent-v1')
                return node
        assert ast.dump(Relocate().visit(before),include_attributes=False)==ast.dump(after,include_attributes=False)
        results['unbound_source_closure_and_retained_reviewed_health_ownership_body']='PASS'

        # Actual completed capture/component CPU preflight, not synthetic
        # projection markers. This exercises the reader's real rank-list API.
        preflight_path=Path('/mnt/Home/src/nixos-config/artifacts/glm53-campaign/codex/moe-observer-build-v2/expert-pair-bn1-bound-plan-v1.json')
        preflight_pin='74ffcfee52acbd61e8779719905e96ba9f91488d90bd5ca8e06f7d7d6865095b'
        assert sha(preflight_path.read_bytes())==preflight_pin
        component=load(P.COMPONENT,'completed_pair_cpu_preflight')
        actual_plan=component.parse(preflight_path.read_bytes());actual=component.preflight(actual_plan)
        cfg=A.configuration(actual_plan)
        assert cfg['baseline_A_and_C1_call']['BLOCK_N']==2 and cfg['paired_C4_call']['BLOCK_N']==1
        assert cfg['paired_C4_grid']==[1024,32] and cfg['B_C4_kernel_nodes']==32
        for mutation in (lambda p:p['paired_call'].update(BLOCK_N=2),lambda p:p['paired_call'].update(BLOCK_N=True),
            lambda p:p['call'].update(BLOCK_N=1),lambda p:p['paired_call'].update(KG=8)):
            bad=copy.deepcopy(actual_plan);mutation(bad);refuse(lambda:A.configuration(bad))
        results['actual_bound_BN1_BN2_configuration_typed_exact_scope']='PASS'
        cp=component.parse(component.read(actual_plan['bindings']['capture_plan']))
        capture_pins=A.capture_files(actual['structure'],Path(cp['capture_root']))
        assert len(capture_pins)==8 and len(actual['packets'])==4 and all(len(rows)==48 for rows in actual['packets'])
        for path,pin in capture_pins.items():assert sha(Path(path).read_bytes())==pin
        for mutation in (lambda s:s.update(ranks={str(i):r for i,r in enumerate(s['ranks'])}),
            lambda s:s['ranks'].reverse(),lambda s:s['ranks'].pop(),lambda s:s['ranks'][0].update(rank=False),
            lambda s:s['ranks'][0]['file_sha256'].pop('operands.bin'),
            lambda s:s['ranks'][0]['file_sha256'].update(extra='0'*64)):
            bad=copy.deepcopy(actual['structure']);mutation(bad);refuse(lambda:A.capture_files(bad,Path(cp['capture_root'])))
        results['actual_completed_preflight_rank_list_order_and_complete_eight_capture_pins']='PASS'

        A.PARENT=P
        for candidate,count in ((False,96),(True,5284)):
            report,prepared,plan,raw=fixture(F,P,calls,controls,candidate)
            A.PREPARED=prepared;A.PLAN=plan
            assert len(raw.splitlines())==count
            A.validate_progress(report,raw,'candidate' if candidate else 'baseline')
        # Both synthetic graph node counts are parsed through the actual parent.
        assert {r['topology']['kernel_nodes'] for r in report['graph_candidate_packets']}=={16,32}
        for mutation in (lambda r:r['graph_candidate_packets'][24]['topology'].update(kernel_nodes=16),
            lambda r:r['candidate_packets'][24]['metadata_evidence'].update(original_slot_bijection=False),
            lambda r:r['route_controls'].pop(),lambda r:r['route_controls'][0].update(reference_scope='CAPTURED_C'),
            lambda r:r['timings'][0]['samples'][1].update(kernel_average_microseconds=1.),
            lambda r:r['timings'][0]['samples'][1].update(logical_call_average_microseconds=2.)):
            bad=copy.deepcopy(report);mutation(bad);refuse(lambda:A.validate_progress(bad,raw,'candidate'))
        refuse(lambda:A.validate_progress(report,raw.rsplit(b'\n',2)[0]+b'\n','candidate'))
        refuse(lambda:A.validate_progress(report,raw+raw.splitlines()[-1]+b'\n','candidate'))
        results['actual_parent_96_5284_schema_metadata_control_topology_and_loss_refusals']='PASS'

        group=copy.deepcopy(report['timings'][0])
        for q in range(8):
            spans=[100,500,550,100] if q==0 else [20,10,10,20]
            for row,value in zip(group['samples'][q*4:q*4+4],spans,strict=True):
                row['graph_microseconds']=value
                row['logical_call_average_microseconds' if 'metadata_evidence' in row else 'kernel_average_microseconds']=value/16
        for c,values in zip(group['controls'][:4],[[2,3],[1,1],[5,1],[1,100]],strict=True):
            for row,value in zip(c['samples'],values,strict=True):row.update(graph_microseconds=value,kernel_average_microseconds=value/16)
        for c,value in zip(group['controls'][4:],[0,.1,2.5,9],strict=True):c['samples'][0]['graph_microseconds']=value
        stats=A.group(group,F.HASH)
        assert stats['quartets'][0]['raw_graph_microseconds']==[100,500,550,100]
        assert stats['quartets'][0]['raw_logical_call_average_microseconds']==[6.25,31.25,34.375,6.25]
        assert stats['A_span_mean_us']==30 and stats['B_span_mean_us']==74.375 and stats['B_minus_A_diagnostic_average_mean_us']==44.375/16
        assert (stats['faster_quartets'],stats['slower_quartets'])==(7,1) and stats['AA_span_drift_mean_us']==24
        assert [r['raw_graph_microseconds'] for r in stats['empty_controls']]==[0,.1,2.5,9]
        for mutation in (lambda r:r['samples'].pop(),lambda r:r['controls'].pop(),lambda r:r['samples'][0].update(graph_microseconds=float('nan')),
            lambda r:r['samples'][1].update(kernel_average_microseconds=1.),lambda r:r['controls'][4]['samples'][0].update(kernel_average_microseconds=0)):
            bad=copy.deepcopy(group);mutation(bad);refuse(lambda:A.group(bad,F.HASH))
        results['every_first_sample_loss_AA_empty_and_logical_call_average_retained']='PASS'

        evidence=copy.deepcopy(report['compiled_kernels'])
        row=dict(role='baseline',attributes={name:dict(status='OBSERVED_HOST_ATTRIBUTE',value=value) for name,value in
            dict(n_regs=100,n_spills=0,shared=8,num_warps=4).items()},artifacts={k:dict(status='UNAVAILABLE',ref=None) for k in ('amdgcn','hsaco')})
        evidence['kernels']=[row];evidence['unavailable_launch_result_roles']=['metadata','paired']
        with tempfile.TemporaryDirectory(prefix='pair-saved-compiler-cpu-') as temp:
            data=b'CPU_SYNTHETIC_COMPILER_ARTIFACT';pin=sha(data);folder=Path(temp)
            artifact=dict(path='compiler/baseline-'+pin+'.hsaco',sha256=pin,bytes=len(data))
            (folder/'compiler').mkdir();(folder/artifact['path']).write_bytes(data)
            row['artifacts']['hsaco']=dict(status='OBSERVED_COMPILE_ARTIFACT',ref=artifact)
            P.validate_compiler(dict(compiled_kernels=evidence),folder,True)
            table=A.compiler_rows(dict(compiled_kernels=evidence),0,'candidate')
            assert table[0]['n_regs']==100 and table[0]['occupancy']=='UNASSESSED' and table[1]['n_regs'] is None
            (folder/artifact['path']).write_bytes(b'corrupt');refuse(lambda:P.validate_compiler(dict(compiled_kernels=evidence),folder,True))
        for mutation in (lambda e:e['kernels'][0]['attributes']['n_regs'].update(value=True),
            lambda e:e.update(bytes_bound=67108865),lambda e:e['kernels'][0]['artifacts']['hsaco']['ref'].update(bytes=16777217)):
            bad=copy.deepcopy(evidence);mutation(bad);refuse(lambda:P.validate_compiler(dict(compiled_kernels=bad),candidate=True))
        results['compiler_metadata_unknowns_and_hashed_artifact_bounds']='PASS'

        A.EXECUTION=dict(actual_tool_session=1)
        outer=dict(status='COMPLETE_CAPTURED_MOE_COMPONENT',failures=[],explicit_unlock_performed=False,fd_closed_after_cleanup_attempts=True)
        parent=dict(schema='GLM53_MOE_REPLAY_PARENT_RESULT_V1',status='PASS_CAPTURED_COMPONENT_AND_HEALTH',failures=[],checks={k:True for k in A.CHECKS})
        terminal=dict(schema='GLM53_MOE_REPLAY_ROOT_TERMINAL_V1',status='ROOT_OBSERVED_COMPLETED',actual_tool_session=1,actual_tool_exit=0,
            actual_tool_result=dict(exit_code=0,output=json.dumps(outer),chunk_id='CPU_SYNTHETIC_ONLY'))
        assert A.terminal(terminal,outer)==0 and A.completion(parent,outer,0) is False
        for mutation in (lambda t:t.update(actual_tool_session=True),lambda t:t.update(actual_tool_session=2),lambda t:t.update(actual_tool_exit=1),
            lambda t:t['actual_tool_result'].update(output='{}')):
            bad=copy.deepcopy(terminal);mutation(bad);refuse(lambda:A.terminal(bad,outer))
        for k in A.CHECKS:
            bad=copy.deepcopy(parent);bad['checks'][k]=False;refuse(lambda:A.completion(bad,outer,0))
        refuse(lambda:A.zero(dict(status='PASS',remaining_owned_descendants=[1])))
        results['authoritative_terminal_binding_and_failed_health_cleanup_refusal']='PASS'

        # A synthetic analysis document in a temporary directory exercises only
        # the384→32 summarizer, neveranactual passingtool/native receipt.
        cases=[]
        for rank in range(4):
            for g in report['timings']:
                k=tuple(g['key']);m=1 if k[0] in ('a','b') else 4
                cases.append(dict(rank=rank,cohort=k[0],actual_M=m,step=k[1],layer=k[2],condition=g['condition'],
                    A_kernel_nodes=16,B_kernel_nodes=16 if m==1 else 32,**stats))
        document=dict(CPU_SYNTHETIC_FIXTURE_ONLY=True,schema='GLM53_MOE_EXPERT_PAIR_BN1_SAVED_ABBA_ANALYSIS_V1',status='COMPLETED_EXPERT_PAIR_BN1_COMPONENT_SAVED_ANALYSIS',
            actual_tool_session=1,actual_tool_exit=0,repeat_count=16,cases=cases,original_plan_sha256='0'*64,terminal_receipt_sha256='0'*64,
            counts={},health={},configuration=cfg,scope='CPU_SYNTHETIC_ONLY',intermediate_16_outputs='UNOBSERVED',exclusive_HIP_provider_attestation='UNASSESSED',
            source_scope_unattested=['online_reload','loaded_object_state'],synthetic_baseline_reference_controls=[],compiler_specialization_table=table)
        with tempfile.TemporaryDirectory(prefix='pair-saved-summary-cpu-') as temp:
            path=Path(temp)/'synthetic-only.json';rawdoc=json.dumps(document).encode();path.write_bytes(rawdoc)
            summary=S.summary(path,sha(rawdoc));assert len(summary['rank_cohort_condition_summaries'])==32
            assert all(r['slower_quartets']==12 and r['quartets']==96 for r in summary['rank_cohort_condition_summaries'])
            assert summary['compiler_specialization_table']==table
            changed=copy.deepcopy(document);changed['cases'].pop();bad=json.dumps(changed).encode();path.write_bytes(bad);refuse(lambda:S.summary(path,sha(bad)))
            path.write_bytes(rawdoc);refuse(lambda:S.summary(path,'0'*64))
        results['384_case_32_pool_exact_domains_with_all_controls_retained']='PASS'

        with tempfile.TemporaryDirectory(prefix='pair-saved-fresh-cpu-') as temp:
            out=Path(temp)/'occupied.json';out.write_bytes(b'ORIGINAL_BYTES')
            with patch.object(sys,'argv',['analyze','--binding',str(HERE/'binding-unbound.json'),'--binding-sha256',sha((HERE/'binding-unbound.json').read_bytes()),'--analyze','--out',str(out)]),\
                 patch.object(A,'analyze',side_effect=AssertionError('SAVED_RUN_READ_FORBIDDEN')) as mocked:
                refuse(A.main);mocked.assert_not_called()
            assert out.read_bytes()==b'ORIGINAL_BYTES'
        refuse(lambda:A.parse(b'{"x":1,"x":2}'));refuse(lambda:A.parse(b'{"x":NaN}'))
        assert not any(n in sys.modules for n in ('torch','triton'))
        results['fresh_output_nonfinite_duplicate_and_no_native_live_actions']='PASS'
    return dict(schema='GLM53_MOE_EXPERT_PAIR_BN1_SAVED_ANALYZER_CPU_V1',status='PASS_FOCUSED_CPU_SOURCE_CONTROLS',groups=results,
        source_sha256={p.name:sha(p.read_bytes()) for p in sorted(HERE.iterdir()) if p.is_file()},
        test_dependency_sha256={str(p):pin for p,pin in DEPS.items()},required_source_sha256=inventory,
        completed_preflight_plan=dict(path=str(preflight_path),sha256=preflight_pin),
        completed_capture_file_sha256=capture_pins,
        actual_execution_bindings='UNBOUND',GPU_initialized=False,native_libraries_loaded=False,network_or_owned_process_actions=False,
        numerical_equivalence='UNASSESSED; artificial byte/schema markers only',actual_tool_terminal_evidence='NOT_CREATED')


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--out',type=Path,required=True);args=parser.parse_args()
    assert args.out.is_absolute() and not args.out.exists()
    receipt=run()
    with args.out.open('x') as stream:stream.write(json.dumps(receipt,sort_keys=True,indent=2,allow_nan=False)+'\n')
    print(json.dumps(dict(status=receipt['status'],groups=len(receipt['groups']),sha256=sha(args.out.read_bytes()))))

if __name__=='__main__':main()
