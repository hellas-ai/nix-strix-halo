#!/usr/bin/env python3
"""Focused source/CPU phase, hashed environment and partial-reader controls."""
import argparse,ast,contextlib,copy,hashlib,importlib.util,io,json,sys,tempfile
from pathlib import Path
from unittest.mock import patch
sys.dont_write_bytecode=True
B=Path(__file__).resolve().parent

def load(name,path):
    spec=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m
A=load('moe_arm_v2_test',B/'glm53-moe-operand-capture-arm-v2.py')
R=load('moe_requests_v2_test',B/'glm53-moe-operand-requests-v2.py')

def refuse(fn):
    try:fn()
    except (AssertionError,ValueError,TypeError,KeyError):return
    raise AssertionError('NEGATIVE_ACCEPTED')
def forbidden(*a,**k):raise AssertionError('LIVE_ACTION_FORBIDDEN')
def response(rid,prompt,index=None):
    value=dict(meta_info=dict(id=rid,prompt_tokens=prompt,completion_tokens=8 if index is not None else 1,
      cached_tokens=prompt,finish_reason=dict(type='length')),text='CPU surrogate')
    if index is not None:value['index']=index
    return value

def main():
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path);args=p.parse_args();groups=[]
    assert 'torch' not in sys.modules and 'triton' not in sys.modules
    value=A.local_plan();assert value['binding_pending'] and value['owned_command_maximum']==41
    assert len(value['producer_plan']['source_sha256'])==24 and 'PINS' not in value['unbound_fields']
    assert value['primary_plus_idle_and_cleanup_envelope_seconds']==6339 and value['setup_headroom_seconds']==261
    with patch.object(A,'load',side_effect=forbidden) as called:
        refuse(lambda:A.arm('codex-moe-operand-capture-v2-cpu'));assert called.call_count==0
    with patch.object(sys,'argv',['arm','--run','--campaign-lock-held']):refuse(A.main)
    groups.append('pending_run_refuses_before_lease_or_module')
    baseline=json.loads((A.G/'runs/codex-moe-operand-capture-v1/expected-env.json').read_bytes())
    with patch.multiple(A,RUNTIME=baseline['GLM_RUNTIME'],SERVE=str(Path(baseline['GLM_SERVE_BIN']).parent.parent)):
        env=A.candidate_env(baseline,Path('/CPU/fresh-v2'))
    expected=A.scheduler_config_expected(env);assert len(expected)==29 and env['NIX_PYTHONPATH']=='' and expected['NIX_PYTHONPATH']is None
    assert expected['SGLANG_CACHE_NUMERICS_ID']==baseline['GLM_RUNTIME']+'-pm4'
    site=ast.parse(A.NIX_SITE.read_text())
    assert any(isinstance(n,ast.Assign) and ast.unparse(n.value)=="os.environ.pop('NIX_PYTHONPATH', None)" for n in site.body)
    raw=b'FOREIGN_SECRET=unpublished\0'+b'\0'.join(k.encode()+b'='+v.encode() for k,v in expected.items() if v is not None)+b'\0'
    selected=A.selected_environment(raw,expected)
    assert all(v['matches_expected'] for v in selected.values()) and not selected['NIX_PYTHONPATH']['present']
    assert 'FOREIGN_SECRET' not in json.dumps(selected) and 'unpublished' not in json.dumps(selected)
    refuse(lambda:A.selected_environment(raw+b'GLM_CUDA_GRAPH=0\0',expected))
    assert A.selected_environment(raw+b'NIX_PYTHONPATH=\0',expected)['NIX_PYTHONPATH']['matches_expected']is False
    refuse(lambda:A.selected_environment(b'x'*262145,expected))
    bad=dict(expected);bad['SGLANG_API_KEY']='must-not-publish';refuse(lambda:A.selected_environment(raw,bad))
    missing=A.selected_environment(b'',expected);assert not any(v['present'] for v in missing.values())
    assert not any(v['matches_expected'] for k,v in missing.items() if k!='NIX_PYTHONPATH')
    groups.append('fixed_environment_hash_only_domains_and_refusals')
    boot='11111111-1111-4111-8111-111111111111'
    def stat(pid,birth):return f'{pid} (CPU) S '+'0 '*18+str(birth)
    texts={'/sys/fs/cgroup/system.slice/glm53-serve.service/cgroup.procs':'10\n20\n',
      '/proc/10/stat':stat(10,101),'/proc/20/stat':stat(20,201),'/proc/sys/kernel/random/boot_id':boot}
    original_text=Path.read_text;original_open=Path.open
    def read_text(path,*a,**k):
        if str(path) in texts:return texts[str(path)]
        assert not str(path).startswith('/proc/');return original_text(path,*a,**k)
    def read_bytes(path):
        assert str(path) in ('/proc/10/cmdline','/proc/20/cmdline')
        return b'launcher\0' if str(path)=='/proc/10/cmdline' else b'sglang::scheduler_TP0\0'
    def opened(path,*a,**k):
        if str(path)=='/proc/20/environ':return io.BytesIO(raw)
        assert not str(path).startswith('/proc/');return original_open(path,*a,**k)
    system=b'MainPID=10\nActiveState=active\nControlGroup=/system.slice/glm53-serve.service\n'
    with tempfile.TemporaryDirectory(prefix='glm53-MoE-env-actual-body-CPU-') as d:
        dest=Path(d)/'identity.json'
        with patch('subprocess.check_output',return_value=system.decode()),patch.object(Path,'read_text',read_text),\
          patch.object(Path,'read_bytes',read_bytes),patch.object(Path,'open',opened),\
          patch.object(Path,'rglob',return_value=[]),patch.object(Path,'glob',return_value=[]),contextlib.redirect_stdout(io.StringIO()):
            A.identity_query(str(dest),0,expected)
        actual=json.loads(dest.read_bytes());assert actual['scheduler_configuration']==selected
        rows={h:{**copy.deepcopy(actual),'rank':rank} for h,rank in A.RANKS.items()}
        assert len(A.identities(rows,expected)['ranks'])==4
        bad=copy.deepcopy(rows);bad['strix-1']['scheduler_configuration']['NIX_PYTHONPATH']['matches_expected']=False
        refuse(lambda:A.identities(bad,expected))
    groups.append('actual_identity_query_mocked_proc_env_and_four_rank_validator')
    fixture=R.fixture();all_payloads=[p for c in fixture['cohorts'] for p in [*c['warmups'],c['native_batch']]]
    def idle(*args):return dict(loads=[{k:0 for k in R.KEYS}])
    sent=[]
    def post(payload,seconds):
        assert seconds>0;sent.append(copy.deepcopy(payload))
        if not payload['stream']:return response(payload['rid'],len(payload['input_ids']))
        return iter(response(rid,len(ids),i) for i,(rid,ids) in enumerate(zip(payload['rid'],payload['input_ids'],strict=True)))
    with tempfile.TemporaryDirectory(prefix='glm53-MoE-two-request-phases-CPU-') as d:
        out=Path(d);assert R.collect(out,post,idle,clock=lambda:100,phase='first')==0
        first=json.loads((out/'session-first.json').read_bytes());first_bytes=(out/'session-first.json').read_bytes()
        first_sha=hashlib.sha256(first_bytes).hexdigest()
        assert len(sent)==2 and first['collection_deadline_monotonic']==2500 and first['submission_rids']==2
        assert not (out/'session-long.json').exists()
        # No HTTP is sent when the previous shared deadline or ledger is invalid.
        refuse(lambda:R.collect(out,forbidden,forbidden,clock=lambda:101,phase='remaining',first_sha256='0'*64))
        refuse(lambda:R.collect(out,forbidden,forbidden,clock=lambda:2501,phase='remaining',first_sha256=first_sha))
        intent=out/'request-evidence/intent-00.json';original=intent.read_bytes();intent.write_bytes(b'{}\n')
        refuse(lambda:R.collect(out,forbidden,forbidden,clock=lambda:101,phase='remaining',first_sha256=first_sha));intent.write_bytes(original)
        assert R.collect(out,post,idle,clock=lambda:101,phase='remaining',first_sha256=first_sha)==0
        full=json.loads((out/'session-long.json').read_bytes())
        assert sent==all_payloads and len(sent)==14 and full['submission_rids']==20 and len(full['durable_intents'])==14
        assert full['collection_deadline_monotonic']==first['collection_deadline_monotonic']
        assert (out/'session-first.json').read_bytes()==first_bytes
        assert full['first_phase_sha256']==hashlib.sha256(first_bytes).hexdigest()
        refuse(lambda:R.collect(out,forbidden,forbidden,phase='remaining'))
    groups.append('exact_fixture_order_shared_deadline_durable_intents_and_no_retry')
    old=B/'experiments/glm53-moe-decode-operands-v2'
    writer=load('source_writer_fixture_for_partial',old/'test-producer.py')
    with tempfile.TemporaryDirectory(prefix='glm53-MoE-partial-real-writer-CPU-') as d:
        out=Path(d)/'fixture';previous=sys.argv
        sys.argv=['test-producer.py','--fixture-out',str(out)]
        try:
            with contextlib.redirect_stdout(io.StringIO()):writer.main()
        finally:sys.argv=previous
        assert sys.modules.get('torch')is writer.TORCH;del sys.modules['torch']
        reader=load('real_unchanged_partial_reader',old/'read-operands.py')
        plan=json.loads((out/'bound-plan.json').read_bytes());identities=json.loads((out/'identities.json').read_bytes())
        partial=A.first_cohort_reader(reader);reports=[]
        for rank in range(4):
            path=Path(plan['capture_root'])/f'rank-{rank}'
            records=path/'records.jsonl';payload=path/'operands.bin'
            records.write_bytes(b'\n'.join(records.read_bytes().splitlines()[:705])+b'\n')
            payload.write_bytes(payload.read_bytes()[:356448])
            report=partial(path,plan,identities['ranks'][str(rank)],rank);reports.append(report)
            assert report['status']=='PARTIAL_FIRST_COHORT_ONLY' and report['transfers']==196 and report['complete_steps']==4
            assert report['marked_layers_per_step']==42 and report['selected_operand_layers']==[3,24,44]
            assert report['full_capture_completeness']=='UNASSESSED'
        assert len({r['semantic_sha256'] for r in reports})==1
        path=Path(plan['capture_root'])/'rank-0';records=path/'records.jsonl';encoded=records.read_bytes()
        identity=identities['ranks']['0'];original_read=Path.read_text
        def partial_read(path,*args,**kwargs):
            if str(path)=='/proc/sys/kernel/random/boot_id':return identity['boot']
            if str(path)==f"/proc/{identity['pid']}/stat":return stat(identity['pid'],identity['birth'])
            assert not str(path).startswith('/proc/');return original_read(path,*args,**kwargs)
        partial_out=Path(d)/'partial-query.json'
        with patch.object(Path,'read_text',partial_read),contextlib.redirect_stdout(io.StringIO()):
            A.partial_query(str(out/'bound-plan.json'),str(old/'read-operands.py'),A.PINS['read-operands.py'],identity,0,str(partial_out))
        assert json.loads(partial_out.read_bytes())==reports[0]
        records.write_bytes(b'\n'.join(encoded.splitlines()[:-1])+b'\n')
        refuse(lambda:partial(path,plan,identities['ranks']['0'],0));records.write_bytes(encoded)
        bad=copy.deepcopy(identities['ranks']['0']);bad['birth']+=1;refuse(lambda:partial(path,plan,bad,0))
        wrong=copy.deepcopy(plan);wrong['source_sha256']['srt/managers/glm53_moe_decode_operands.py']='0'*64
        refuse(lambda:partial(path,wrong,identities['ranks']['0'],0))
    groups.append('actual_writer_and_unchanged_reader_first_four_full_layers_partial_only')
    # Assemble the actual retained execute body without calling it or its lease.
    template=json.loads((old/'runtime-plan-unbound.json').read_bytes())
    template['cohorts']=copy.deepcopy(fixture['collector_cohorts'])
    with patch.multiple(A,stage_binding=lambda:None,source_contract=lambda:copy.deepcopy(template),
      RUNTIME=baseline['GLM_RUNTIME'],SERVE=str(Path(baseline['GLM_SERVE_BIN']).parent.parent),
      ASSETS=old,CAPTURE_ROOT='/CPU/source-proposal-not-live'):
        parent=A.arm('codex-moe-operand-capture-v2-cpu')
    original=ast.parse(parent.reused_execute_original).body[0]
    assembled=ast.parse(parent.reused_execute_source).body[0]
    assert len([n for n in ast.walk(assembled) if isinstance(n,ast.Try)])>=len([n for n in ast.walk(original) if isinstance(n,ast.Try)])
    assert "first_capture(run)" in parent.reused_execute_source and "'session-first.jsonl', 600" in parent.reused_execute_source
    assert "'session.jsonl', 2400" in parent.reused_execute_source
    assert "support.wait_idle(out / 'idle-after-first.json')" in parent.reused_execute_source
    for body in ('if changed:',"'restore.jsonl', 360)",'deadline = time.monotonic() + 600','owned_cleanup_zero'):
        assert body in parent.reused_execute_source
    groups.append('actual_retained_execute_assembly_owned_phase_order_and_restoration')
    assert 'torch' not in sys.modules and 'triton' not in sys.modules
    result=dict(schema='GLM53_MOE_CAPTURE_ARM_V2_CPU_V1',status='PASS_SCOPED_SOURCE_CPU',groups=groups,
      producer_v3_package_binding='PENDING',partial_fixture='Actual v2 writer/reader protocol; producer/reader unchanged in proposed v3',
      v3_asset_sha256=A.PINS,installed_source_count=24,stage_file_count=28,
      source_dependencies={str(path):A.sha(path) for path in (A.BASE,A.TEMPLATE,A.STAGE_TEMPLATE,A.FIXTURE,A.NIX_SITE)},
      numerical_or_live_capture='UNASSESSED',fleet_GPU_HTTP_lease_actions=False,
      source_sha256={name:A.sha(B/name) for name in ('glm53-moe-operand-capture-arm-v2.py','glm53-moe-operand-requests-v2.py','glm53-moe-operand-capture-test-v2.py')})
    text=json.dumps(result,sort_keys=True,indent=2)+'\n'
    if args.out:
        with args.out.open('x') as f:f.write(text)
    print(text,end='')

if __name__=='__main__':main()
