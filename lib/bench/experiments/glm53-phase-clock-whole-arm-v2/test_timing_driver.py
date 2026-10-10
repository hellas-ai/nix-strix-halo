"""Actual collector/HTTP code with CPU transports; no fleet requests or lease."""
import copy
import io
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch
import importlib.util

HERE=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('whole_driver_CPU',HERE/'timing_driver.py')
d=importlib.util.module_from_spec(spec);spec.loader.exec_module(d)


class Clock:
    def __init__(self): self.now=100*10**9
    def __call__(self): return self.now
    def advance(self,seconds): self.now+=int(seconds*10**9)


def response(payload,index,count,finish=None):
    batched=type(payload['rid']) is list
    row=dict(text='PRIVATE_MODEL_PROSE_SENTINEL',meta_info=dict(
        id=payload['rid'][index] if batched else payload['rid'],
        prompt_tokens=len(payload['input_ids'][index] if batched else payload['input_ids']),
        completion_tokens=count,cached_tokens=0,
        finish_reason=None if finish is None else dict(type=finish,matched='PRIVATE_FINISH_SENTINEL')))
    if batched:row['index']=index
    return row


class Transport:
    def __init__(self,clock,out):
        self.clock,self.out=clock,out;self.posts=[];self.resets=0;self.streams_closed=0
        self.mode='normal';self.max_count=13;self.get_mode=None

    def get(self,path,budget):
        budget.remaining();self.clock.advance(.01)
        row={k:0 for k in d.KEYS}
        if self.get_mode=='bool':row[d.KEYS[0]]=False
        if self.get_mode=='busy':row[d.KEYS[0]]=1
        return dict(loads=[row],raw_credentials='PRIVATE_SECRET_SENTINEL')

    def reset(self,budget):
        self.resets+=1;self.clock.advance(.01)
        if self.mode=='reset_ack':return 200,b'No flush'
        if self.mode=='reset_status':return 400,b'Cache flushed.\n'
        return 200,b'Cache flushed.\nPlease check backend logs for more details.\n'

    def post(self,payload,budget):
        # Read the actual exclusively persisted intent BEFORE this fake request.
        intents=list((self.out/'request-evidence').glob('intent-*.json'))
        assert len(intents)==len(self.posts)+1
        receipt=json.loads(sorted(intents)[-1].read_bytes())
        assert receipt['payload_sha256']==d.sha(d.canonical(payload))
        self.posts.append(payload);self.clock.advance(.05)
        if self.mode=='post_error':raise ConnectionError('PRIVATE_TRANSPORT_SECRET_SENTINEL')
        if not payload['stream']:return response(payload,0,1,'length')
        def events():
            try:
                counts=[1,5,self.max_count]
                if self.mode=='one_event':counts=[self.max_count]
                if self.mode=='empty':return
                if self.mode=='zeros':counts=[0,0,1,5,self.max_count]
                if self.mode=='duplicate':counts=[1,1,5,5,self.max_count]
                if self.mode=='decrease':counts=[5,1,self.max_count]
                peers=len(payload['rid'])
                for turn,count in enumerate(counts):
                    for index in range(peers):
                        self.clock.advance(1)
                        if self.mode=='delay':self.clock.advance(2400)
                        value=response(payload,index,count,'stop' if turn==len(counts)-1 else None)
                        if self.mode=='abort':value['meta_info']['finish_reason']=dict(type='abort',message='PRIVATE_ABORT_SENTINEL')
                        if self.mode=='bool_count':value['meta_info']['completion_tokens']=True
                        if self.mode=='missing_peer' and peers>1 and index==peers-1:continue
                        yield value
                        # An accepted event must be durable before next generator step.
                        measured=[json.loads(p.read_bytes()) for p in (self.out/'request-evidence').glob('event-*.json')]
                        assert any(r.get('response_sha256')==d.sha(d.canonical(value)) for r in measured)
                if self.mode=='after_finish':yield response(payload,0,self.max_count,'stop')
            finally:self.streams_closed+=1
        return events()


class Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):cls.fixture=d.h.derive_requests('a'*32,0)

    def run_case(self,mode='normal',get_mode=None,deadline_s=2400):
        temp=tempfile.TemporaryDirectory(prefix='whole-v2-driver-CPU-');self.addCleanup(temp.cleanup)
        out=Path(temp.name)/'new-output';clock=Clock();transport=Transport(clock,out)
        transport.mode=mode;transport.get_mode=get_mode
        report=d.collect(self.fixture,out,clock()+deadline_s*10**9,
            transport.post,transport.get,transport.reset,clock=clock,sleep=clock.advance)
        return report,transport,out,clock

    def test_actual_token_blocks_not_chunks_and_ordinary_EOS13_complete(self):
        report,t,out,_=self.run_case()
        self.assertEqual(report['status'],'COMPLETE_REQUESTS_WITH_TOKEN_PROGRESS')
        self.assertEqual((len(t.posts),t.resets,report['submission_rids']),(14,4,20))
        self.assertEqual(t.streams_closed,4)
        measured=[r for r in report['rows'] if r['kind']=='measured']
        self.assertEqual([r['batch_size'] for r in measured],[1,4,1,4])
        c1=measured[0]
        self.assertEqual([p['completion_tokens'] for p in c1['peers'][0]['token_progress']],[1,5,13])
        self.assertEqual(c1['decode']['tokens'],12)
        self.assertAlmostEqual(c1['decode']['aggregate_decode_tok_s'],6.)
        self.assertEqual(measured[1]['decode']['tokens'],24)
        self.assertAlmostEqual(measured[1]['decode']['aggregate_decode_tok_s'],4.8)
        for row in measured:
            self.assertTrue(all(p['usage']['completion_tokens']==13 for p in row['peers']))
        text=''.join(p.read_text() for p in out.rglob('*.json'))
        for value in ('PRIVATE_MODEL_PROSE','PRIVATE_FINISH','PRIVATE_SECRET'):self.assertNotIn(value,text)
        self.assertFalse(report['phase_samples_quality_HIP_identity_PM4_or_performance_qualified'])
        self.assertEqual({p.name:d.sha(p.read_bytes()) for p in (out/'request-evidence').iterdir()},
                         report['evidence_inventory'])

    def test_duplicate_counts_zero_increments_delay_and_empty_prefix_TTFT(self):
        duplicate,_,out,_=self.run_case('duplicate')
        self.assertEqual(duplicate['status'],'COMPLETE_REQUESTS_WITH_TOKEN_PROGRESS')
        measured=next(r for r in duplicate['rows'] if r['kind']=='measured')
        self.assertEqual(len(measured['peers'][0]['token_progress']),3)
        events=[json.loads(p.read_bytes()) for p in (out/'request-evidence').glob('event-*.json')]
        self.assertTrue(any(r.get('token_increment')==0 for r in events))
        zeros,_,_,_=self.run_case('zeros')
        peer=next(r for r in zeros['rows'] if r['kind']=='measured')['peers'][0]
        self.assertAlmostEqual(peer['ttft_s'],3.05)
        self.assertEqual([p['completion_tokens'] for p in peer['token_progress']],[1,5,13])
        self.assertEqual(self.run_case('delay')[0]['errors'][0]['code'],'SHARED_COLLECTION_DEADLINE')

    def test_partial_error_events_retained_no_retry_and_finished_peer_rules(self):
        for mode,code in (('empty','MISSING_FINISHED_PEER'),('missing_peer','MISSING_FINISHED_PEER'),
            ('after_finish','RESPONSE_AFTER_FINISH'),('abort','NATIVE_ABORT_OR_ERROR'),
            ('bool_count','NATIVE_COMPLETION_COUNT'),('decrease','DECREASING_USAGE'),
            ('one_event','INSUFFICIENT_COMMON_TOKEN_PROGRESS')):
            report,t,out,_=self.run_case(mode)
            self.assertEqual(report['status'],'FAILED_OR_INCOMPLETE_REQUESTS',mode)
            self.assertEqual(report['errors'][0]['code'],code,mode)
            self.assertEqual(t.streams_closed,2 if mode=='missing_peer' else 1,mode)
            self.assertEqual(len(t.posts),2 if mode!='missing_peer' else 7,mode)
            self.assertTrue((out/'session-timing.json').is_file())
        report,t,out,_=self.run_case('post_error')
        self.assertEqual(len(t.posts),1);self.assertEqual(report['durable_records']['intent'],1)
        self.assertEqual(report['errors'][0]['code'],'TRANSPORT_OR_INTERNAL_ERROR')
        self.assertNotIn('PRIVATE_TRANSPORT_SECRET',(out/'session-timing.json').read_text())

    def test_actual_reset_ACK_suffix_strict_idle_and_shared_cumulative_budget(self):
        for mode in ('reset_ack','reset_status'):
            report,t,_,_=self.run_case(mode)
            self.assertEqual(report['errors'][0]['code'],'RESET_ACKNOWLEDGEMENT');self.assertEqual(t.posts,[])
        report,t,_,_=self.run_case(get_mode='bool')
        self.assertEqual(report['errors'][0]['code'],'LOAD_COUNTER_TYPE');self.assertEqual(t.resets,0)
        report,t,_,_=self.run_case(get_mode='busy')
        self.assertEqual(report['errors'][0]['code'],'STRICT_IDLE_WAIT_BOUND');self.assertEqual(t.resets,0)
        # The same absolute budget spans earlier warm and stream calls/cohorts.
        report,t,_,clock=self.run_case(deadline_s=4)
        self.assertEqual(report['errors'][0]['code'],'SHARED_COLLECTION_DEADLINE')
        self.assertLess(len(t.posts),14);self.assertGreaterEqual(clock(),report['shared_deadline_monotonic_ns'])
        with self.assertRaisesRegex(d.ProtocolError,'SHARED_ABSOLUTE_DEADLINE'):
            d.Budget(clock()+2401*10**9,clock)

    def test_actual_HTTP_SSE_DONE_bounds_duplicates_and_socket_deadline(self):
        class Reply(io.BytesIO):
            status=200
            def __init__(self,raw):
                super().__init__(raw);self.timeouts=[]
                self.fp=NS(raw=NS(_sock=NS(settimeout=self.timeouts.append)))
        clock=Clock();budget=d.Budget(clock()+10**9,clock);http=d.NativeHTTP('http://CPU_ONLY')
        raw=b': keepalive\n\ndata: '+d.canonical(dict(meta_info=dict(completion_tokens=0)))+b'\n\ndata: [DONE]\n'
        reply=Reply(raw)
        with patch.object(d.urllib.request,'urlopen',return_value=reply) as opener:
            self.assertEqual(list(http.post(dict(stream=True),budget)),[dict(meta_info=dict(completion_tokens=0))])
        self.assertTrue(reply.closed);self.assertTrue(reply.timeouts)
        self.assertEqual(opener.call_args.kwargs['timeout'],1)
        for raw,code in ((b'data: {}\n','MISSING_NATIVE_STREAM_DONE'),
            (b'data: \n','EMPTY_SSE_DATA'),(b'event: unknown\n','UNKNOWN_SSE_LINE'),
            (b'data: '+b'x'*(d.MAX_LINE+1),'SSE_BOUND'),
            (b'data: {"x":1,"x":2}\n','DUPLICATE_JSON_KEY')):
            with patch.object(d.urllib.request,'urlopen',return_value=Reply(raw)):
                with self.assertRaisesRegex(d.ProtocolError,code):list(http.post(dict(stream=True),budget))
        with patch.object(d.urllib.request,'urlopen',return_value=Reply(b'data: [DONE]\n')):
            self.assertEqual(list(http.post(dict(stream=True),budget)),[])
        with self.assertRaisesRegex(d.ProtocolError,'NONFINITE_JSON'):d.decode(b'{"x":NaN}')

    def test_fresh_path_exact_derivative_and_default_unbound_refusal(self):
        temp=tempfile.TemporaryDirectory();self.addCleanup(temp.cleanup);base=Path(temp.name)
        (base/'exists').mkdir()
        with self.assertRaisesRegex(d.ProtocolError,'FRESH_OUTPUT_REQUIRED'):d.fresh_output(base/'exists')
        (base/'link').symlink_to(base,target_is_directory=True)
        with self.assertRaisesRegex(d.ProtocolError,'OUTPUT_SYMLINK'):d.fresh_output(base/'link'/'new')
        for p in (HERE/'never',Path('/nix/store/never'),
                  Path('/mnt/Home/src/nixos-config/artifacts/glm53-campaign/codex/never')):
            with self.assertRaisesRegex(d.ProtocolError,'PROTECTED_OUTPUT'):d.fresh_output(p)
        bad=copy.deepcopy(self.fixture);bad['cohorts'][0]['measured_batch']['sampling_params']['ignore_eos']=True
        clock=Clock()
        with self.assertRaisesRegex(d.ProtocolError,'EXACT_DERIVED_REQUEST_FIXTURE'):
            d.collect(bad,base/'not-created',clock()+10**9,None,None,None,clock=clock)
        self.assertFalse((base/'not-created').exists())
        with patch.object(sys,'argv',['CPU','--run']),patch.object(d.h,'source_contract',side_effect=AssertionError('IO')),\
             patch.object(d.os,'open',side_effect=AssertionError('IO')):
            with self.assertRaisesRegex(ValueError,'^UNBOUND:'):d.main()


if __name__=='__main__':unittest.main()
