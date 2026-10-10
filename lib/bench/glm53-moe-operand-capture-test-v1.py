#!/usr/bin/env python3
"""Focused local/mocked proposal controls; never emit a live health receipt."""
import ast,copy,hashlib,importlib.util,json,os,tempfile,unittest
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import patch
import sys
sys.dont_write_bytecode=True
B=Path(__file__).resolve().parent

def load(name,p):
    spec=importlib.util.spec_from_file_location(name,p);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m
A=load('moe_arm_test',B/'glm53-moe-operand-capture-arm-v1.py')
R=load('moe_requests_test',B/'glm53-moe-operand-requests-v1.py')
S=load('moe_outer_test',B/'glm53-moe-operand-capture-supervisor-v1.py')

def refuse(fn):
    try:fn()
    except (AssertionError,ValueError,KeyError,TypeError):return
    raise AssertionError('Required refusal did not occur')

def no_action(*args,**kwargs):raise AssertionError('LIVE_ACTION_FORBIDDEN')

def native_response(rid,prompt,completion=1,index=None):
    v=dict(meta_info=dict(id=rid,prompt_tokens=prompt,completion_tokens=completion,cached_tokens=prompt,
      finish_reason=dict(type='length',length=completion)),text='CPU protocol surrogate')
    if index is not None:v['index']=index
    return v

class Controls(unittest.TestCase):
    def test_unbound_before_lease_or_child(self):
        self.assertEqual(A.binding_status()['unbound_fields'],['RUNTIME','SERVE','SERVE_BIN_SHA','BUILD_SHA','STAGE_SHA','CAPTURE_ROOT'])
        self.assertEqual(A.local_plan()['requests']['warmup_prompt_tokens'],304503)
        outer=S.supervisor();h=outer.helper()
        with patch.object(outer.os,'open',side_effect=no_action) as opened:
            refuse(lambda:outer.run(h));self.assertEqual(opened.call_count,0)
        with patch.object(A,'load',side_effect=no_action) as loaded:
            refuse(lambda:A.arm('codex-moe-operand-capture-v1-cpu'));self.assertEqual(loaded.call_count,0)
        with patch.object(A,'REQUEST_SHA','0'*64):refuse(A.source_contract)
        with patch.object(A,'FIXTURE_SHA','0'*64):refuse(A.source_contract)
        producer=A.load('producer_binding_test',A.ASSETS/'producer.py');p=A.source_contract()
        self.assertEqual(len(p['source_sha256']),22);refuse(lambda:producer.validate_plan(p))
        bad=copy.deepcopy(p);bad['cohorts'][0]['peers'][0]['seq_len_range'][1]=131073
        refuse(lambda:producer.validate_plan(bad,require_bound=False))
        # Actual built bytes may be read locally, but no persistent globals bind.
        build=json.loads(A.BUILD.read_bytes())
        with patch.multiple(A,RUNTIME=build['runtime'],SERVE=build['launcher'],SERVE_BIN_SHA=build['launcher_script']['sha256'],
          BUILD_SHA=A.sha(A.BUILD),ASSETS=A.ROOT_BENCH/'experiments/glm53-moe-decode-operands-v2'):
            self.assertEqual(len(A.build_binding()),26)
            with patch.object(A,'BUILD_SHA','0'*64):refuse(A.build_binding)
        self.assertTrue(A.binding_status()['binding_pending'])

    def test_actual_batch_intents_and_protocol_refusal(self):
        fixture=R.fixture();expected=[p for c in fixture['cohorts'] for p in [*c['warmups'],c['native_batch']]]
        submitted=[];loads=lambda *a:dict(loads=[{k:0 for k in R.KEYS}])
        def post(payload,seconds):
            self.assertGreater(seconds,0);self.assertLessEqual(seconds,1000);submitted.append(copy.deepcopy(payload))
            if not payload['stream']:return native_response(payload['rid'],len(payload['input_ids']))
            return iter(native_response(rid,len(ids),8,i) for i,(rid,ids) in enumerate(zip(payload['rid'],payload['input_ids'],strict=True)))
        with tempfile.TemporaryDirectory(prefix='glm53-MoE-request-CPU-') as d:
            out=Path(d);self.assertEqual(R.collect(out,post,loads),0)
            report=json.loads((out/'session-long.json').read_bytes())
            self.assertEqual(submitted,expected);self.assertEqual(report['submission_rids'],20)
            self.assertEqual(len(list((out/'request-evidence').glob('intent-*.json'))),14)
            self.assertEqual(report['four_step_capture_coverage'],'REQUIRES_INDEPENDENT_SAVED_OPERAND_READER')
            self.assertEqual(sum(r['kind']=='measured' for r in report['rows']),4)
            refuse(lambda:R.collect(out,no_action,no_action))
        rid=fixture['cohorts'][0]['native_batch']['rid'][0];prompt=14500
        for changed in (native_response('wrong',prompt,8,0),native_response(rid,prompt+1,8,0),native_response(rid,prompt,8,1)):
            refuse(lambda:R.validate_response(changed,rid,prompt,0))
        bad=native_response(rid,prompt,8,0);bad['meta_info']['finish_reason']={'type':'abort'}
        refuse(lambda:R.validate_response(bad,rid,prompt,0))
        # A measured failure is sent once; the helper never retries the batch.
        calls=[]
        def wrong(payload,seconds):
            calls.append(payload)
            if not payload['stream']:return native_response(payload['rid'],len(payload['input_ids']))
            return iter([native_response('unbound',len(payload['input_ids'][0]),8,0)])
        with tempfile.TemporaryDirectory(prefix='glm53-MoE-request-failed-CPU-') as d:
            self.assertEqual(R.collect(Path(d),wrong,loads),1)
            self.assertEqual(sum(p['stream'] for p in calls),1)
            self.assertEqual(json.loads((Path(d)/'session-long.json').read_bytes())['status'],'FAILED_REQUESTS')

    def test_actual_execute_prefix_asset_order(self):
        build=json.loads(A.BUILD.read_bytes());stage=json.loads(A.STAGE.read_bytes())
        observed=[]
        def prefix(parent,source,args):
            function=ast.parse(source).body[0]
            end=next(i for i,n in enumerate(function.body) if isinstance(n,ast.Expr)
              and isinstance(n.value,ast.Call) and isinstance(n.value.func,ast.Attribute)
              and isinstance(n.value.func.value,ast.Name) and n.value.func.value.id=='helper'
              and n.value.func.attr=='plan')
            # This is the complete actual prefix, not hand-ordered setup calls.
            function.body=function.body[:end+1]
            namespace=dict(parent.__dict__);namespace['G']=A.G
            original_load=namespace['module']
            def load_with_only_lock_stub(name,path):
                value=original_load(name,path)
                if path==parent.LOCK_SOURCE:
                    value.lock_attested=lambda:observed.append('CPU_LOCK_ATTESTATION') or {'CPU_only':True}
                return value
            namespace['module']=load_with_only_lock_stub
            exec(compile(ast.fix_missing_locations(ast.Module(body=[function],type_ignores=[])),
              '<actual-assembled-execute-setup-prefix>','exec'),namespace)
            namespace['execute'](args)
        with tempfile.TemporaryDirectory(prefix='glm53-MoE-actual-prefix-CPU-') as d:
            for lane in ('original','corrected'):
                root=Path(d)/lane;root.mkdir();(root/'runs').mkdir()
                with patch.multiple(A,G=root,RUNTIME=build['runtime'],SERVE=build['launcher'],
                  SERVE_BIN_SHA=build['launcher_script']['sha256'],BUILD_SHA=A.sha(A.BUILD),STAGE_SHA=A.sha(A.STAGE),
                  CAPTURE_ROOT=str(root/'runs/codex-moe-operands-raw-v1-cpu'),ASSETS=A.ROOT_BENCH/'experiments/glm53-moe-decode-operands-v2'):
                    # Actual completed build/stage source checks, no mocked stage.
                    parent=A.arm('codex-moe-operand-capture-v1-cpu')
                    args=NS(label='codex-moe-operand-capture-v1-cpu',adaptive='0')
                    if lane=='original':
                        with self.assertRaises(FileNotFoundError):prefix(parent,parent.reused_execute_original,args)
                    else:
                        prefix(parent,parent.reused_execute_source,args)
                        out=root/'runs'/args.label
                        helper=A.load('actual_prefix_loaded_helper',out/'src/numeric-check.py')
                        self.assertEqual(helper.FIXTURE,out/'src/requests.json')
                        self.assertEqual(helper.VALIDATOR,out/'src/prepare.py')
                        self.assertEqual(helper.plan()['warmups'],10)
                        self.assertTrue((out/'operand-plan.json').is_file())
        self.assertEqual(observed,['CPU_LOCK_ATTESTATION']*2)

    def test_rank_identity_and_saved_reader_failure(self):
        boot='11111111-1111-4111-8111-111111111111'
        rows={h:dict(schema='GLM53_MOE_CANDIDATE_IDENTITY_V1',rank=n,boot=boot,main_pid=10+n,main_birth=20+n,
          scheduler=dict(pid=30+n,birth=40+n),dropins=[],cgroup='/system.slice/glm53-serve.service') for h,n in A.RANKS.items()}
        expected=A.identities(rows);self.assertEqual(expected['ranks']['0']['pid'],30)
        bad=copy.deepcopy(rows);bad['strix-3']['rank']=1;refuse(lambda:A.identities(bad))
        bad=copy.deepcopy(rows);bad['strix-4']['scheduler']['birth']=None;refuse(lambda:A.identities(bad))
        reader=A.load('actual_saved_reader',A.ASSETS/'read-operands.py')
        plan=A.source_contract();plan['capture_root']='/CPU-only/original-producer-root'
        with tempfile.TemporaryDirectory(prefix='glm53-MoE-reader-CPU-') as d:
            root=Path(d)
            for i in range(4):
                p=root/('rank-'+str(i));p.mkdir();(p/'operands.bin').write_bytes(b'CPU missing payload')
                (p/'records.jsonl').write_text('{}\n')
            # Actual reader rejects incomplete records; no mocked PASS receipt.
            refuse(lambda:A.read_saved(reader,root,plan,expected))
            bad=copy.deepcopy(expected);bad['ranks'].pop('3');refuse(lambda:A.read_saved(reader,root,plan,bad))
        # Summaries with missing full coverage cannot satisfy the parent gate.
        report=dict(schema='GLM53_MOE_SAVED_OPERANDS_STRUCTURE_V2',status='PASS_SAVED_OPERAND_STRUCTURE',
          ranks=[],numerical_graph_model_performance_equivalence='UNASSESSED')
        refuse(lambda:A.structure(report,expected))

    def test_env_owned_body_and_copied_request_cli(self):
        outer=S.supervisor();h=outer.helper();S0,O,lease=h.support()
        for cert in ({'status':'PASS','remaining_owned_descendants':[{'pid':1}]},
                     {'status':'FAIL','remaining_owned_descendants':[]},{}):refuse(lambda:h.zero(cert))
        # Exact existing cleanup functions, not a replacement framework.
        self.assertIn('S.aggregate_cleanup(O)',outer.reused_run_source)
        self.assertIn('closing.close()',outer.reused_run_source)
        self.assertIn('owners == certs',outer.reused_run_source)
        self.assertEqual(outer.SECONDS,6600)
        before=A.RUNTIME,A.SERVE,A.CAPTURE_ROOT
        with tempfile.TemporaryDirectory(prefix='glm53-MoE-bind-CPU-') as d:
            root=Path(d);(root/'runs').mkdir()
            with patch.multiple(A,RUNTIME='/nix/store/CPU-runtime',SERVE='/nix/store/CPU-launcher',CAPTURE_ROOT=str(root/'runs/raw'),
                G=root,BUILD=R.FIXTURE,STAGE=R.FIXTURE),patch.object(A,'stage_binding',return_value=None):
                parent=A.arm('codex-moe-operand-capture-v1-cpu')
                env=parent.candidate_env('0')
                self.assertEqual([env[k] for k in ('GLM_CUDA_GRAPH','SGLANG_GLM53_FORCE_DECODE_REFERENCE','SGLANG_GLM53_ADAPTIVE_PREFILL')],['0']*3)
                self.assertEqual(env['GLM_MAX_TOTAL_TOKENS'],'196608');self.assertEqual(env['GLM_EXTRA_ARGS'],'--prefill-decode-interval 4')
                refuse(lambda:parent.candidate_env('1'))
                source=parent.reused_execute_source
                for text in ("support.idle(out / 'idle-before.json')","before_capture(run)","finally:","'--remove'",'finish_reason',
                  "snapshot('after-idle')",'owners == cleanups','remaining_owned_descendants'):
                    self.assertIn(text,source)
                out=root/'runs/codex-moe-operand-capture-v1-cpu';out.mkdir();(out/'src').mkdir()
                parent.prepare_capture(out,NS(adaptive='0'))
                # Reproduce actual copy of request helper, then exercise plan;
                # its adjacent data/validator resolve without root-tree paths.
                import shutil
                shutil.copy2(A.REQUEST,out/'src/numeric-check.py')
                m=A.load('copied_native_request_helper',out/'src/numeric-check.py')
                self.assertEqual(m.FIXTURE,out/'src/requests.json');self.assertEqual(m.plan()['warmups'],10)
                argv=parent.measurement_argv(out/'src',out)
                self.assertEqual(argv[-3:],['--run','--out',str(out)])
                self.assertNotIn('--adaptive',argv)
        self.assertEqual(before,(A.RUNTIME,A.SERVE,A.CAPTURE_ROOT))

if __name__=='__main__':unittest.main()
