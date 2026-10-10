"""Submission-only RID/salt adapter over unchanged pinned quality helpers.

No default execution, provider, lifecycle or quality result is bound. Transport
and exclusive durable ledger are explicit inputs for the future owned parent.
"""
from contextlib import contextmanager
import copy
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import re
import threading
import time

HERE=Path(__file__).resolve().parent
V2=HERE.parent/'glm53-phase-clock-whole-arm-v2'
PINS={'handoff.py':'56e40bb7511338961caeb0fbbd08c2ae3cf649f353b8633617aa3a0fadfdbc4d',
      'timing_driver.py':'466d78e08dba40627a61ce169c79fcf7d1eb64e102820bb644dabbddf483fc23'}
STAGES={'scores':'scores','full':'full','screen':'anchors','confirm':'anchors',
        'scores-replay':'scores','full-replay':'full','draw-c1':'anchors','draw-c4':'anchors'}
VOCAB=154880
LABELS=('c1-greedy-code','c1-sampled-code',*(f'c4-sampled-{i}' for i in range(4)))


def need(value,code):
    if not value:raise ValueError(code)


def canonical(value):return json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False).encode()
def digest(value):return hashlib.sha256(value).hexdigest()


def dependencies():
    modules={}
    for name,pin in PINS.items():
        path=V2/name;need(digest(path.read_bytes())==pin,'V2_DEPENDENCY_PIN')
        spec=importlib.util.spec_from_file_location('whole_v3_'+name.replace('.','_'),path)
        module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);modules[name]=module
    return modules['handoff.py'],modules['timing_driver.py']


def quality_module():
    h,_=dependencies();ref=h.source_contract()['quality_collect_replay_compare_draws']
    return h.load('original_quality_helper_v3_adapter',ref['path'])


class TaggedBody(dict):
    """JSON contents stay exactly original until actual submission."""
    pass


class Adapter:
    def __init__(self,module,namespace,phase,stage,ledger,transport,clock=time.monotonic_ns):
        need(type(namespace)is str and re.fullmatch('[0-9a-f]{32}',namespace),'FRESH_NAMESPACE')
        need(type(phase)is int and 0<=phase<4 and stage in STAGES,'QUALITY_STAGE')
        need(not stage.startswith('draw-') or phase in (0,1),'FIXED_DRAW_ARMS')
        need(callable(transport),'TRANSPORT_REQUIRED')
        _,driver=dependencies()
        self.module,self.namespace,self.phase,self.stage=module,namespace,phase,stage
        self.ledger,self.writer=driver.fresh_output(ledger),driver.write
        self.transport,self.clock=transport,clock
        self.lock=threading.Lock();self.counters={};self.seen=set();self.sequence=0

    def record(self,value):
        with self.lock:
            sequence=self.sequence;self.sequence+=1
            self.writer(self.ledger/f'{sequence:05d}.json',dict(schema='GLM53_PHASE_QUALITY_LEDGER_V3',
                phase=self.phase,stage=self.stage,sequence=sequence,monotonic_ns=self.clock(),**value))

    def tag(self,body,label,role,prefix):
        need(type(label)is str and re.fullmatch('[A-Za-z0-9-]{1,96}',label),'QUALITY_LABEL')
        need('rid' not in body and 'cache_salt' not in body,'HELPER_BODY_ALREADY_BOUND')
        result=TaggedBody(body);result.label=label;result.role=role
        result.prefix=digest(canonical(prefix));result.source_sha=digest(canonical(body));result.submitted=False
        return result

    def http(self,url,body=None,timeout=120):
        if body is None:
            # The unchanged helper handles safe server snapshots/monitoring. The
            # future owned adapter supplies strict seven-key idle and its budget.
            try:return self.transport(url,body,timeout)
            except Exception as exc:
                self.record(dict(kind='query_failure',detail_sha256=digest(str(exc).encode())))
                raise ValueError('QUALITY_METADATA_QUERY_FAILED') from None
        need(url.endswith('/generate') and isinstance(body,TaggedBody),'TAGGED_GENERATE_REQUIRED')
        need(not body.submitted and digest(canonical(body))==body.source_sha,'BODY_REUSED_OR_CHANGED')
        key=(body.label,body.role);cap=1024 if self.stage.startswith('draw-') else 1
        with self.lock:
            ordinal=self.counters.get(key,0);need(ordinal<cap,'FIXED_REQUEST_COUNT')
            self.counters[key]=ordinal+1;body.submitted=True
            stem=digest(canonical([self.stage,body.label,body.role]))[:24]
            rid=f'glm53-phase-quality-v3-{self.namespace}-p{self.phase}-{stem}-{ordinal:04d}'
            need(rid not in self.seen,'QUALITY_RID_COLLISION');self.seen.add(rid)
        # Original prompt identity is the cache domain. Deduplicated warmups
        # therefore warm every matching label, while RIDs remain distinct.
        salt=f'q3-{self.namespace}-p{self.phase}-'+digest(canonical([STAGES[self.stage],body.prefix]))
        payload=dict(body,rid=rid,cache_salt=salt)
        self.record(dict(kind='intent',role=body.role,label_sha256=digest(body.label.encode()),ordinal=ordinal,
            rid_sha256=digest(rid.encode()),cache_salt_sha256=digest(salt.encode()),
            original_body_sha256=body.source_sha,payload_sha256=digest(canonical(payload)),no_retry=True))
        try:
            response=self.transport(url,payload,timeout)
            need(type(response)is dict and type(response.get('meta_info'))is dict
                 and response['meta_info'].get('id')==rid,'QUALITY_RESPONSE_RID')
            self.record(dict(kind='response',rid_sha256=digest(rid.encode()),response_sha256=digest(canonical(response))))
            return response
        except Exception as exc:
            self.record(dict(kind='request_failure',rid_sha256=digest(rid.encode()),detail_sha256=digest(str(exc).encode())))
            raise ValueError('QUALITY_REQUEST_FAILED') from None

    @contextmanager
    def installed(self):
        module=self.module
        original={name:getattr(module,name) for name in ('generation_body','replay_body','point_body','http_json')}
        def generation(case,vocab_size=0):
            body=original['generation_body'](case,vocab_size)
            return self.tag(body,case['label'],'warm' if body['sampling_params']['max_new_tokens']==1 else 'generate',case['input_ids'])
        def replay(row):return self.tag(original['replay_body'](row),row['label'],'suffix',row['input_ids'])
        def point(row,position,vocab_size):
            need(position in (1,3),'FIXED_FULL_POINT_POSITION')
            return self.tag(original['point_body'](row,position,vocab_size),row['label'],f'point-{position}',row['input_ids'])
        module.generation_body,module.replay_body,module.point_body,module.http_json=generation,replay,point,self.http
        try:yield self
        finally:
            for name,value in original.items():setattr(module,name,value)


def _point_metrics(q,raw,replayed,vocab):
    """Same existing vector_metrics, with complete frozen 12-point inventory."""
    trace=json.loads(raw)
    need(trace['kind']=='exact-id-generated-trace-v1' and trace['status']=='CAPTURED'
         and trace['vocab_size']==vocab and [len(g) for g in trace['groups']]==[1,1,4]
         and trace['server']['speculative_algorithm'] is None,'FULL_TRACE_SCHEMA')
    rows=q.load_rows(trace);need(tuple(r['label'] for r in rows)==LABELS,'FULL_LABEL_INVENTORY')
    need(replayed['kind']=='exact-id-prefix-replay-v1' and replayed['status']=='SCORED'
         and replayed['geometry']=='serial' and replayed['trace_sha256']==digest(raw)
         and replayed['server']['speculative_algorithm'] is None,'FULL_PREFIX_BINDING')
    expected=[(label,pos) for pos in (1,3) for label in LABELS]
    need([(p['label'],p['position']) for p in replayed['points']]==expected,'FULL_POINT_INVENTORY')
    def checked(vector):
        need(type(vector)is list and len(vector)==vocab and all(type(x)in(int,float)
             and math.isfinite(x) and x<=.001 for x in vector),'FULL_VECTOR_SHAPE_FINITE')
        need(abs(math.fsum(math.exp(x) for x in vector)-1)<.001,'FULL_VECTOR_NORMALIZATION')
    for row in rows:
        q.checked_ids(row['input_ids']);q.checked_ids(row['output_ids'])
        need(max(row['input_ids']+row['output_ids'])<vocab,'FULL_TOKEN_DOMAIN')
        need(type(row['sampling_params']['temperature'])in(int,float)
             and row['sampling_params']==q.sampling(dict(max_new_tokens=4,temperature=row['sampling_params']['temperature'])),
             'FULL_FIXED_DIAGNOSTIC_SAMPLING')
        need(len(row['output_ids'])==len(row['output_logprobs'])==len(row['output_vocab_logprobs'])==4,'FULL_RAW_24_ROWS')
        for vector in row['output_vocab_logprobs']:checked(vector)
        need(all(type(value)in(int,float) and math.isfinite(value)
            and abs(vector[token]-value)<2e-5 for token,value,vector in
            zip(row['output_ids'],row['output_logprobs'],row['output_vocab_logprobs'],strict=True)), 'FULL_COMMITTED_LOGPROB_ALIGNMENT')
    by_label={r['label']:r for r in rows};points=[]
    for point in replayed['points']:
        row=by_label[point['label']];a=row['output_vocab_logprobs'][point['position']];b=point['logprobs'];checked(b)
        value=q.vector_metrics(a,b)
        value.update(label=point['label'],position=point['position'],
            mean_nll_delta=-math.fsum(x-y for x,y in zip(a,b,strict=True))/vocab,
            greedy_matches_plain=(row['output_ids'][point['position']]==value['plain_top1'])
                if row['sampling_params']['temperature']==0 else None)
        points.append(value)
    return trace,points


def _evaluate_full(q,phase,candidate_raw,reference,controls,vocab,raw_scores_status):
    need(type(phase)is int and phase in(1,2),'ON_PHASE_REQUIRED')
    need(type(controls)is list and len(controls)==2 and [p[0] for p in controls]==[0,3],
         'BOTH_OFF_SELF_CONTROLS_REQUIRED')
    candidate,points=_point_metrics(q,candidate_raw,reference,vocab)
    control_results=[_point_metrics(q,raw,replay,vocab) for _,raw,replay in controls]
    for trace,_ in control_results:
        for a,b in zip(q.load_rows(candidate),q.load_rows(trace),strict=True):
            need(a['input_ids']==b['input_ids'] and a['sampling_params']==b['sampling_params'],'FULL_CONTROL_PROMPT_SAMPLING')
    control_points=[p for _,ps in control_results for p in ps]
    maximum=max(.002,2*max(p['max_abs_logprob_delta'] for p in control_points)+1e-5)
    mean=max(.0005,2*max(abs(p['mean_nll_delta']) for p in control_points)+1e-5)
    # Normalizing two log-weight vectors whose differences lie in [-d,d]
    # bounds raw TV by tanh(d). The same bound applies on equal top-p support.
    # This is a conservative derived metric limit, not a new empirical fit.
    tv=math.tanh(maximum)
    def stable(p):return (p['top_p_support_equal'] and not p['trace_boundary']['cutoff_tie']
        and not p['plain_boundary']['cutoff_tie'] and p['trace_boundary']['cutoff_margin']>0
        and p['plain_boundary']['cutoff_margin']>0 and p['greedy_matches_plain'] is not False)
    inconclusive=(maximum>.02 or mean>.005 or not all(stable(p) for p in control_points)
                  or raw_scores_status=='INCONCLUSIVE_CONTROL')
    passed=(raw_scores_status=='PASS_RAW_LOGPROBS' and all(stable(p)
        and p['max_abs_logprob_delta']<=maximum and abs(p['mean_nll_delta'])<=mean
        and p['raw_tv']<=tv and p['top_p_tv']<=tv for p in points))
    return dict(schema='GLM53_CADENCE4_FULL_VECTOR_POLICY_V3',
        status='INCONCLUSIVE_CONTROL' if inconclusive else 'PASS_SCOPED_FULL_VECTOR_POLICY' if passed else 'FAIL_FULL_VECTOR_POLICY',
        phase=phase,OFF_control_phase_labels=[0,3],vocab_size=vocab,raw_generated_vectors=24,checked_exact_generated_prefix_points=12,
        thresholds=dict(max_abs_logprob=maximum,absolute_cap=.02,abs_mean_nll=mean,mean_cap=.005,
                        raw_and_equal_support_top_p_TV=tv,TV_derivation='tanh(max_abs_log_weight_threshold)'),
        candidate_points=points,OFF_self_control_points=control_points,raw_scores_status=raw_scores_status,
        reconstructed_top_p_scope='Float64 strict .95 support; actual GPU FP32 membership unassessed',
        sampled_law_or_global_model_quality_qualified=False)


def evaluate_full(phase,candidate_raw,reference,controls,raw_scores_status):
    # Public production policy always requires the complete actual vocabulary.
    return _evaluate_full(quality_module(),phase,candidate_raw,reference,controls,VOCAB,raw_scores_status)
