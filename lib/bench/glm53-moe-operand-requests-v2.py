#!/usr/bin/env python3
"""Two owned request phases with sealed OMP order and one shared deadline."""
import argparse,hashlib,importlib.util,json,os,sys,time,urllib.request
from pathlib import Path
sys.dont_write_bytecode=True
BENCH=Path(__file__).resolve().parent
ROOT_BENCH=Path('/mnt/Home/src/nix-strix-halo-glm53-roofline/lib/bench')
FIXTURE=(BENCH/'requests.json') if (BENCH/'requests.json').is_file() else ROOT_BENCH/'experiments/glm53-moe-decode-requests-v1/data/requests.json'
FIXTURE_SHA='bee754a4e36d232c985f7f406515e2d3ead465029da3f5a931daa93f0e0bc8b9'
VALIDATOR=(BENCH/'prepare.py') if (BENCH/'prepare.py').is_file() else ROOT_BENCH/'experiments/glm53-moe-decode-requests-v1/prepare.py'
VALIDATOR_SHA='3a6f0e10c372f4c687a0206723691d1546b3c943954579902801a74cd21afad8'
SOURCE_ASSETS=(FIXTURE,VALIDATOR)
KEYS=('num_running_reqs','num_waiting_reqs','num_waiting_uncached_tokens','num_used_tokens','num_total_tokens','num_active_tokens','num_prealloc_ready_tokens')
BASE_URL='http://strix-3:31041'

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def write(p,v):
    with Path(p).open('x') as f:json.dump(v,f,sort_keys=True,allow_nan=False);f.write('\n');f.flush();os.fsync(f.fileno())
def fixture():
    assert sha(FIXTURE)==FIXTURE_SHA and sha(VALIDATOR)==VALIDATOR_SHA
    spec=importlib.util.spec_from_file_location('request_schema',VALIDATOR);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
    return m.validate_fixture(json.loads(FIXTURE.read_bytes()))
def plan():
    v=fixture()
    return dict(status='LOCAL_PLAN_ONLY',fixture_sha256=FIXTURE_SHA,
      warmup_prompt_tokens=sum(p['origin_tokens'] for c in v['cohorts'] for p in c['peers']),
      cohorts=[dict(label=c['label'],actual_M=c['actual_M'],steps=4,active_tokens_64_page_bound=c['active_tokens_64_page_bound']) for c in v['cohorts']],
      warmups=10,native_batches=4,measurement_seconds=2400,ordinary_temperature=1.0,top_p=.95,
      first_owned_phase_seconds=600,continuation='Same durable intents and monotonic deadline; no retry',
      GPU_HTTP_lease_or_child_opened=False,numerical_graph_performance='UNASSESSED')
def idle(v):
    assert type(v)is dict and type(v.get('loads'))is list and v['loads']
    assert all(type(r.get(k))is int and r[k]==0 for r in v['loads'] for k in KEYS),'STRICT_IDLE_REQUIRED'
def validate_response(v,rid,prompt,batch_index=None):
    assert type(v)is dict and type(v.get('meta_info'))is dict
    meta=v['meta_info'];assert meta['id']==rid and type(meta['prompt_tokens'])is int and meta['prompt_tokens']==prompt
    assert type(meta['completion_tokens'])is int and 0<=meta['completion_tokens']<=64
    assert type(meta['cached_tokens'])is int and 0<=meta['cached_tokens']<=prompt
    if batch_index is not None:assert type(v['index'])is int and v['index']==batch_index
    reason=meta['finish_reason']
    if reason is not None:
        assert type(reason)is dict and reason['type'] in ('length','stop'), 'ABORTED_OR_ERROR_RESPONSE'
    return dict(rid_sha256=hashlib.sha256(rid.encode()).hexdigest(),prompt_tokens=prompt,
       completion_tokens=meta['completion_tokens'],cached_tokens=meta['cached_tokens'],finish_reason=reason,
       response_sha256=hashlib.sha256(json.dumps(v,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest())
def collect(out,post,get,clock=time.monotonic,phase='first',first_sha256=None):
    assert phase in ('first','remaining')
    v=fixture();out=Path(out);assert not (out/'session-long.json').exists()
    evidence=out/'request-evidence'
    if phase=='first':
        assert first_sha256 is None
        assert not (out/'session-first.json').exists()
        evidence.mkdir(mode=0o700)
        started=time.time();deadline=clock()+2400
        sent=set();rows=[];errors=[];idle_n=0;cases=v['cohorts'][:1]
    else:
        first_raw=(out/'session-first.json').read_bytes()
        assert type(first_sha256)is str and len(first_sha256)==64 and hashlib.sha256(first_raw).hexdigest()==first_sha256,'FIRST_PHASE_RECEIPT_CHANGED'
        first=json.loads(first_raw)
        assert first['schema']=='GLM53_MOE_ORDINARY_REQUEST_COLLECTION_V2' and first['phase']=='first'
        assert first['status']=='COMPLETE_REQUESTS' and first['errors']==[] and first['fixture_sha256']==FIXTURE_SHA
        assert type(first['collection_deadline_monotonic'])in (int,float) and clock()<first['collection_deadline_monotonic']
        expected=[*v['cohorts'][0]['warmups'],v['cohorts'][0]['native_batch']]
        assert len(first['rows'])==len(expected) and all(r['cohort']==v['cohorts'][0]['label'] for r in first['rows'])
        rows=first['rows'];sent={r for p in expected for r in (p['rid'] if type(p['rid'])is list else [p['rid']])}
        assert first['submission_rids']==len(sent) and len({r['rid_sha256'] for r in rows if r['kind']=='warm'})==len(v['cohorts'][0]['warmups'])
        assert first['durable_intents']==[{"name":p.name,"sha256":sha(p)} for p in sorted(evidence.glob('intent-*.json'))],'FIRST_INTENT_LEDGER_CHANGED'
        assert len(first['durable_intents'])==len(expected)
        for p,intent in zip(expected,first['durable_intents'],strict=True):
            record=json.loads((evidence/intent['name']).read_bytes())
            assert record==dict(rid_sha256=[hashlib.sha256(r.encode()).hexdigest() for r in (p['rid'] if type(p['rid'])is list else [p['rid']])],
              payload_sha256=hashlib.sha256(json.dumps(p,sort_keys=True,separators=(',',':')).encode()).hexdigest(),stream=p['stream'],no_retry=True)
        started=first['started_epoch'];deadline=first['collection_deadline_monotonic']
        errors=[];idle_n=first['idle_samples'];cases=v['cohorts'][1:]
        assert type(idle_n)is int and idle_n==len(list(evidence.glob('idle-*.json')))
    def remaining():
        left=deadline-clock();assert left>0,'REQUEST_COLLECTION_BOUND';return left
    def check_idle():
        nonlocal idle_n
        limit=min(deadline,clock()+15)
        for _ in range(64):
            left=limit-clock();assert left>0,'STRICT_IDLE_WAIT_BOUND'
            value=get('/v1/loads?include=core,spec',min(5,left))
            write(evidence/f'idle-{idle_n:04d}.json',value);idle_n+=1
            assert type(value)is dict and type(value.get('loads'))is list and value['loads']
            assert all(type(r.get(k))is int and r[k]>=0 for r in value['loads'] for k in KEYS)
            if all(r[k]==0 for r in value['loads'] for k in KEYS):idle(value);return
            time.sleep(min(.25,max(0,limit-clock())))
        raise AssertionError('STRICT_IDLE_SAMPLE_BOUND')
    def submit(payload,timeout):
        rids=payload['rid'] if isinstance(payload['rid'],list) else [payload['rid']]
        assert not sent.intersection(rids),'RID_ALREADY_SUBMITTED_IN_THIS_ARM'
        sent.update(rids)
        # Durable intent before any HTTP; never retry a failed submission.
        write(evidence/f'intent-{len(rows):02d}.json',dict(rid_sha256=[hashlib.sha256(r.encode()).hexdigest() for r in rids],
            payload_sha256=hashlib.sha256(json.dumps(payload,sort_keys=True,separators=(',',':')).encode()).hexdigest(),
            stream=payload['stream'],no_retry=True))
        return post(payload,timeout)
    try:
        for case in cases:
            check_idle()
            for warm in case['warmups']:
                result=submit(warm,min(1000,remaining()))
                row=validate_response(result,warm['rid'],len(warm['input_ids']))
                assert row['finish_reason'] is not None and row['completion_tokens']==1
                rows.append(dict(cohort=case['label'],kind='warm',**row))
                check_idle()
            batch=case['native_batch'];seen={};events=0
            for result in submit(batch,min(600,remaining())):
                assert clock()<deadline and events<4096;events+=1
                index=result.get('index');assert type(index)is int and 0<=index<case['actual_M']
                row=validate_response(result,batch['rid'][index],len(batch['input_ids'][index]),index)
                assert index not in seen or seen[index]['finish_reason'] is None,'RESPONSE_AFTER_FINISH'
                if index in seen:assert row['completion_tokens']>=seen[index]['completion_tokens']
                seen[index]=row
            assert set(seen)==set(range(case['actual_M'])) and all(r['finish_reason'] is not None for r in seen.values())
            rows.append(dict(cohort=case['label'],kind='measured',batch_size=case['actual_M'],events=events,peers=[seen[i] for i in range(case['actual_M'])]))
            check_idle()
    except BaseException as e:errors.append(dict(type=type(e).__name__,error_sha256=hashlib.sha256(str(e).encode()).hexdigest()))
    report=dict(schema='GLM53_MOE_ORDINARY_REQUEST_COLLECTION_V2',phase=phase,status='COMPLETE_REQUESTS' if not errors else 'FAILED_REQUESTS',
      started_epoch=started,finished_epoch=time.time(),fixture_sha256=FIXTURE_SHA,errors=errors,rows=rows,
      collection_deadline_monotonic=deadline,
      durable_intents=[dict(name=p.name,sha256=sha(p)) for p in sorted(evidence.glob('intent-*.json'))],
      first_phase_sha256=sha(out/'session-first.json') if phase=='remaining' else None,
      summary=dict(failed=len(errors),protocol_errors=len(errors)),submission_rids=len(sent),idle_samples=idle_n,
      rid_freshness='Empty arm ledger, disjoint sealed RIDs, strict zero active/waiting before native batches; no direct tokenizer registry inspection',
      four_step_capture_coverage='REQUIRES_INDEPENDENT_SAVED_OPERAND_READER',numerical_graph_performance='UNASSESSED')
    write(out/('session-first.json' if phase=='first' else 'session-long.json'),report);return int(bool(errors))
def http_post(payload,timeout):
    req=urllib.request.Request(BASE_URL+'/generate',data=json.dumps(payload).encode(),headers={'Content-Type':'application/json'})
    if not payload['stream']:
        with urllib.request.urlopen(req,timeout=timeout) as response:
            raw=response.read(4*1024**2+1);assert len(raw)<=4*1024**2;return json.loads(raw)
    def events():
        size=0;done=False
        with urllib.request.urlopen(req,timeout=timeout) as response:
            while line:=response.readline(256*1024+1):
                size+=len(line);assert len(line)<=256*1024 and size<=8*1024**2
                if line.startswith(b'data: '):
                    data=line[6:].strip()
                    if data==b'[DONE]':done=True;break
                    yield json.loads(data)
            assert done,'MISSING_NATIVE_STREAM_DONE'
    return events()
def http_get(path,timeout):
    with urllib.request.urlopen(BASE_URL+path,timeout=timeout) as response:
        raw=response.read(1024**2+1);assert len(raw)<=1024**2;return json.loads(raw)
def main():
    p=argparse.ArgumentParser();p.add_argument('--run',action='store_true');p.add_argument('--out',type=Path)
    p.add_argument('--phase',choices=('first','remaining'),default='first');p.add_argument('--first-sha256');args=p.parse_args()
    if not args.run:print(json.dumps(plan(),sort_keys=True,indent=2));return 0
    assert args.out is not None and args.out.is_dir() and not any(p.is_symlink() for p in (args.out,*args.out.parents))
    assert not (args.out/'session-long.json').exists()
    return collect(args.out,http_post,http_get,phase=args.phase,first_sha256=args.first_sha256)
if __name__=='__main__':raise SystemExit(main())
