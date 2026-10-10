"""Focused actual-helper/ledger/vector/budget CPU controls, no live operations."""
import copy
import importlib.util
import json
import math
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

HERE=Path(__file__).resolve().parent
def load(name,path):
    spec=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m
a=load('quality_adapter_CPU',HERE/'quality_adapter.py');p=load('proposal_CPU',HERE/'proposal.py')


def probabilities():return [.5,.22]+[.28*k/105 for k in range(14,0,-1)]


def fixtures(q):
    def row(label,index):return dict(label=label,input_ids=[index+1,index+2],temperature=0 if label=='c1-greedy-code' else 1,max_new_tokens=4,top_p=.95)
    values=[row(label,0 if i<3 else i-2) for i,label in enumerate(a.LABELS)]
    return dict(groups=[[values[0]],[values[1]],values[2:]])


def trace_pair(q,tilt=0):
    vectors=probabilities();vectors[0]+=tilt;vectors[1]-=tilt
    values=[math.log(n) for n in vectors];base=[math.log(n) for n in probabilities()]
    groups=[]
    for group in fixtures(q)['groups']:
        groups.append([dict(label=row['label'],input_ids=row['input_ids'],output_ids=[0]*4,
            output_logprobs=[values[0]]*4,output_vocab_logprobs=[values[: ] for _ in range(4)],
            sampling_params=q.sampling(row)) for row in group])
    trace=dict(kind='exact-id-generated-trace-v1',status='CAPTURED',vocab_size=16,groups=groups,
               server=dict(speculative_algorithm=None))
    raw=a.canonical(trace)
    replay=dict(kind='exact-id-prefix-replay-v1',status='SCORED',geometry='serial',trace_sha256=a.digest(raw),
        server=dict(speculative_algorithm=None),points=[dict(label=label,position=pos,logprobs=base[:]) for pos in (1,3) for label in a.LABELS])
    return raw,replay


class Tests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory(prefix='whole-quality-v3-CPU-');self.addCleanup(self.temp.cleanup)
        self.root=Path(self.temp.name);self.q=a.quality_module();self.bodies=[]
    def ledger(self,name):return self.root/name
    def transport(self,url,body,timeout):
        if body is None:
            return {'loads':[{key:0 for key in ('num_running_reqs','num_waiting_reqs')}]} if '/loads' in url else {}
        # Submission intent must already be fsynced and readable to the transport.
        intents=[json.loads(f.read_bytes()) for f in self.root.rglob('*.json')]
        need=[row for row in intents if row.get('kind')=='intent' and row['rid_sha256']==a.digest(body['rid'].encode())]
        self.assertEqual(len(need),1);original={k:v for k,v in body.items() if k not in ('rid','cache_salt')}
        self.assertEqual(need[0]['original_body_sha256'],a.digest(a.canonical(original)))
        self.bodies.append(copy.deepcopy(body));count=body['sampling_params']['max_new_tokens']
        vector=[math.log(n) for n in probabilities()];top=[[vector[i],i] for i in range(3)]
        meta=dict(id=body['rid'],prompt_tokens=len(body['input_ids']),completion_tokens=count,cached_tokens=0,
            finish_reason=dict(type='length'),output_token_logprobs=[[vector[0],0] for _ in range(count)],
            output_top_logprobs=[top for _ in range(count)])
        if 'token_ids_logprob' in body:meta['output_token_ids_logprobs']=[[[lp,t] for t,lp in enumerate(vector)] for _ in range(count)]
        return dict(output_ids=[0]*count,meta_info=meta)

    def test_actual_collect_deduplicated_warms_added_fields_only_and_restores(self):
        q=self.q;source_functions={n:getattr(q,n) for n in ('generation_body','replay_body','point_body','http_json')}
        path=self.root/'fixture.json';path.write_text(json.dumps(fixtures(q)))
        adapter=a.Adapter(q,'a'*32,0,'full',self.ledger('full'),self.transport)
        with adapter.installed(),patch.object(q,'snapshot',return_value=dict(speculative_algorithm=None)):
            result=q.collect(NS(fixtures=path,vocab_size=16,url='http://CPU_ONLY',timeout=2,expect_spec=False,warm_prefixes=True))
        self.assertEqual(result['status'],'CAPTURED');self.assertEqual(len(result['warmups']),4)
        self.assertEqual(len(self.bodies),10);self.assertEqual(len({b['rid'] for b in self.bodies}),10)
        same=[b for b in self.bodies if b['input_ids']==[1,2]]
        self.assertEqual(len({b['cache_salt'] for b in same}),1)
        self.assertTrue(all(b['sampling_params']['ignore_eos'] for b in self.bodies))  # diagnostic helper unchanged
        self.assertEqual(len(list(adapter.ledger.glob('*.json'))),20)
        for name,fn in source_functions.items():self.assertIs(getattr(q,name),fn)

    def test_actual_replay_point_draw_bodies_cache_domains_no_reuse_or_retry(self):
        q=self.q;raw,_=trace_pair(q);row=json.loads(raw)['groups'][0][0]
        for phase,stage in ((0,'full'),(0,'full-replay'),(1,'full')):
            adapter=a.Adapter(q,'b'*32,phase,stage,self.ledger(stage+str(phase)),self.transport)
            with adapter.installed():
                body=q.generation_body(dict(label=row['label'],input_ids=row['input_ids'],max_new_tokens=4,temperature=0)) if stage=='full' else q.replay_body(row)
                q.http_json('http://CPU_ONLY/generate',body)
                with self.assertRaisesRegex(ValueError,'BODY_REUSED_OR_CHANGED'):q.http_json('http://CPU_ONLY/generate',body)
                if stage=='full-replay':
                    q.http_json('http://CPU_ONLY/generate',q.point_body(row,1,16))
                    q.http_json('http://CPU_ONLY/generate',q.point_body(row,3,16))
                    with self.assertRaisesRegex(ValueError,'FIXED_FULL_POINT_POSITION'):q.point_body(row,2,16)
        self.assertEqual(self.bodies[0]['cache_salt'],self.bodies[1]['cache_salt'])
        self.assertNotEqual(self.bodies[0]['cache_salt'],self.bodies[-1]['cache_salt'])
        adapter=a.Adapter(q,'b'*32,1,'draw-c1',self.ledger('draw'),self.transport)
        case=dict(label='c1-anchor-00',input_ids=[1,2],max_new_tokens=2)
        with adapter.installed():
            for _ in range(2):q.http_json('http://CPU_ONLY/generate',q.generation_body(case))
            adapter.counters[(case['label'],'generate')]=1024
            with self.assertRaisesRegex(ValueError,'FIXED_REQUEST_COUNT'):q.http_json('http://CPU_ONLY/generate',q.generation_body(case))
        with self.assertRaisesRegex(ValueError,'FIXED_DRAW_ARMS'):a.Adapter(q,'b'*32,2,'draw-c1',self.ledger('never'),self.transport)
        bad=a.Adapter(q,'c'*32,0,'scores',self.ledger('failed'),lambda *args:dict(meta_info=dict(id='wrong')))
        with bad.installed():
            body=q.generation_body(case)
            with self.assertRaisesRegex(ValueError,'QUALITY_REQUEST_FAILED'):q.http_json('http://CPU_ONLY/generate',body)
        rows=[json.loads(f.read_bytes()) for f in sorted(bad.ledger.glob('*.json'))]
        self.assertEqual([r['kind'] for r in rows],['intent','request_failure'])

    def test_full_policy_uses_actual_vector_math_fixed_points_and_both_OFF_controls(self):
        raw,replay=trace_pair(self.q);controls=[(0,raw,replay),(3,raw,replay)]
        r=a._evaluate_full(self.q,1,raw,replay,controls,16,'PASS_RAW_LOGPROBS')
        self.assertEqual(r['status'],'PASS_SCOPED_FULL_VECTOR_POLICY')
        self.assertEqual((len(r['candidate_points']),len(r['OFF_self_control_points'])),(12,24))
        self.assertEqual(r['thresholds']['max_abs_logprob'],.002)
        self.assertAlmostEqual(r['thresholds']['raw_and_equal_support_top_p_TV'],math.tanh(.002))
        small,ref=trace_pair(self.q,.00001)
        self.assertEqual(a._evaluate_full(self.q,2,small,ref,controls,16,'PASS_RAW_LOGPROBS')['status'],'PASS_SCOPED_FULL_VECTOR_POLICY')
        changed,ref=trace_pair(self.q,.002)
        self.assertEqual(a._evaluate_full(self.q,1,changed,ref,controls,16,'PASS_RAW_LOGPROBS')['status'],'FAIL_FULL_VECTOR_POLICY')
        noisy,ref=trace_pair(self.q,.02)
        self.assertEqual(a._evaluate_full(self.q,1,raw,replay,[(0,noisy,ref),(3,raw,replay)],16,'PASS_RAW_LOGPROBS')['status'],'INCONCLUSIVE_CONTROL')
        self.assertEqual(a._evaluate_full(self.q,1,raw,replay,controls,16,'FAIL_RAW_LOGPROBS')['status'],'FAIL_FULL_VECTOR_POLICY')

    def test_full_policy_structural_corruptions_and_production_vocab_refusal(self):
        raw,replay=trace_pair(self.q);controls=[(0,raw,replay),(3,raw,replay)]
        for edit in ('missing','duplicate','reordered','binding','normalization','bool'):
            bad=copy.deepcopy(replay)
            if edit=='missing':bad['points'].pop()
            if edit=='duplicate':bad['points'][-1]=bad['points'][0]
            if edit=='reordered':bad['points'].reverse()
            if edit=='binding':bad['trace_sha256']='0'*64
            if edit=='normalization':bad['points'][0]['logprobs']=[0.]*16
            if edit=='bool':bad['points'][0]['logprobs'][0]=False
            with self.assertRaises(ValueError):a._evaluate_full(self.q,1,raw,bad,controls,16,'PASS_RAW_LOGPROBS')
        with self.assertRaisesRegex(ValueError,'FULL_TRACE_SCHEMA'):a.evaluate_full(1,raw,replay,controls,'PASS_RAW_LOGPROBS')
        with self.assertRaisesRegex(ValueError,'BOTH_OFF_SELF_CONTROLS'):a._evaluate_full(self.q,1,raw,replay,[(0,raw,replay)],16,'PASS_RAW_LOGPROBS')

    def test_distinct_absolute_deadlines_do_not_pause_borrow_or_extend(self):
        b=p.TimingDeadlines(10**9);now=100*10**9
        for phase in range(4):
            deadline=b.begin(phase,now);self.assertEqual(deadline,now+900*10**9)
            end=now+650*10**9;self.assertTrue(b.end(phase,end)['within_predeclared_deadline'])
            now=end+2200*10**9  # interleaved startup/restoration still advances outer wall
        self.assertEqual(b.outer_deadline,(1+17660)*10**9)
        self.assertEqual(len(b.records),4)
        with self.assertRaisesRegex(ValueError,'FIXED_PHASE_ORDER'):b.begin(4,now)
        late=p.TimingDeadlines(10**9);deadline=late.begin(0,10**9)
        receipt=late.end(0,deadline+1);self.assertFalse(receipt['within_predeclared_deadline'])
        self.assertEqual(receipt['absolute_deadline_monotonic_ns'],deadline)
        with self.assertRaisesRegex(ValueError,'COLLECTION_END'):late.end(0,deadline+100)

    def test_default_unbound_before_IO_and_complete_prospective_budget(self):
        with patch.object(sys,'argv',['proposal','--execute']),patch.object(p,'module',side_effect=AssertionError('IO')):
            with self.assertRaisesRegex(ValueError,'UNBOUND_EXECUTION'):p.main()
        v=p.plan();self.assertEqual(v['outer_wall_seconds'],sum(v['deadline_components_seconds'].values())+120)
        self.assertEqual(v['timing']['total_active_collection_cap_seconds'],3600)
        self.assertFalse(v['timing']['original_shared_absolute_2400_is_feasible'])
        self.assertTrue(all(x is None for x in v['bindings'].values()))
        self.assertEqual(v['timing']['perturbation']['same_mode_drift_limit'],.05)
        self.assertTrue(v['timing']['ordinary_EOS'])


if __name__=='__main__':unittest.main()
