"""Focused CPU controls; no Torch import, library load, network or GPU."""
import ast
import contextlib
import ctypes
import importlib.util
import os
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import patch

HERE=Path(__file__).resolve().parent


def load(path,name):
    s=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m


component=load(HERE/'component.py','phase_calibration_cpu')
phase=load(component.ARCHIVED/'glm53_phase_clock.py','archived_phase_cpu')


class Event:
    def __init__(self,log,elapsed_ms=.001):self.log=log;self.done=True;self.elapsed_ms=elapsed_ms
    def record(self,stream=None):self.log.append('event_record');self.done=True
    def query(self):self.log.append('event_query');return self.done
    def elapsed_time(self,end):return self.elapsed_ms


class Device:
    def __init__(self):self.log=[];self.stream=SimpleNamespace(cuda_stream=7)
    def is_current_stream_capturing(self):return False
    def current_stream(self):return self.stream
    def Event(self,**kwargs):return Event(self.log)


class Native:
    khz_value=1000
    def __init__(self,device):self.device=device;self.control=None;self.ticks=100;self.frames=[[0]*4096 for _ in range(4)]
    def checked(self,op,stream,index):
        self.device.log.append(op)
        if op=='select':self.control=index;self.frames[index]=[0]*4096
        if op=='stamp' and self.control is not None:
            self.ticks+=1;self.frames[self.control][index]=self.ticks
        if op=='snapshot':self.control=None
    def read(self,index):self.device.log.append('read');return self.frames[index].copy()


def fixture(count=2):
    d=Device();n=Native(d);rows=[]
    c=phase.PhaseClock(d,n,target=SimpleNamespace(model=SimpleNamespace(layers=[])),rank=0,
        config=SimpleNamespace(hidden_size=4096,num_hidden_layers=45),every=1,emit=rows.append)
    key=(count,True);tags=[('calibration',-1,i,7) for i in range(count//2)]
    c.pairs.update({tag:i*2 for i,tag in enumerate(tags)});c.captures[key]=tuple((tag,{}) for tag in tags)
    def replay():
        for i in range(count):n.checked('stamp',d.stream,i)
    t=component.Timer.__new__(component.Timer);t.clock=c;t.count=count;t.payload=True;t.key=key;t.stream=d.stream
    elapsed_ms=(count-1)/1000
    t.start=Event(d.log,elapsed_ms);t.end=Event(d.log,elapsed_ms)
    t.outer_start=Event(d.log,elapsed_ms);t.outer_end=Event(d.log,elapsed_ms)
    t.graph=SimpleNamespace(replay=replay);t.first_replay=False
    return d,n,c,t,rows


class Tests(unittest.TestCase):
    def test_actual_submit_rejects_clock_1000x_high_and_low_with_raw_ratios(self):
        for khz in (1,1000000):
            with self.subTest(khz=khz):
                d,n,c,t,rows=fixture(512);n.khz_value=khz
                with self.assertRaises(component.ClockAgreementError) as caught:
                    t.submit('flag_enabled',{'wrong_clock_khz':khz})
                raw=caught.exception.raw_record;assessment=raw['clock_agreement']
                self.assertFalse(assessment['accepted']);self.assertTrue(assessment['two_sided_ratio_required'])
                self.assertEqual(raw['ticks']['count'],512);self.assertEqual(raw['graph_elapsed_us'],511)
                self.assertEqual(assessment['chain_to_graph_ratio'],1000 if khz==1 else .001)
                self.assertEqual(c.slots[0]['state'],'pending')
        d,n,c,t,rows=fixture(512)
        self.assertEqual(t.submit('flag_enabled',{})['clock_agreement']['status'],'PASS_EMPIRICAL_RATIO_AND_CONTAINMENT')

    def test_predeclared_containment_and_two_sided_ratio_boundaries(self):
        # Inputs are independent hypothetical clock/event observations; this
        # checks policy boundaries, not a claim that either clock is precise.
        good=component.clock_agreement(100,180,100,1000,512)
        self.assertTrue(good['accepted']);self.assertEqual(good['chain_to_graph_ratio'],.8)
        self.assertFalse(component.clock_agreement(100,179,100,1000,512)['accepted'])
        self.assertFalse(component.clock_agreement(100,206,100,1000,512)['accepted'])
        self.assertTrue(component.clock_agreement(100,202,100,1000,2)['accepted'])
        self.assertFalse(component.clock_agreement(100,203,100,1000,2)['accepted'])
        self.assertEqual(component.clock_agreement(100,102,1,2000,2)['containment_allowance_us'],1)

    def test_actual_capture_payload_inside_even_marker_pair(self):
        for count in component.COUNTS:
            with self.subTest(count=count):
                d,n,c,t,rows=fixture();c.pairs={};c.captures={};capturing=[False];calls=[]
                d.is_current_stream_capturing=lambda:capturing[0]
                @contextlib.contextmanager
                def graph_context(graph):
                    capturing[0]=True
                    try:yield
                    finally:capturing[0]=False
                old_checked=n.checked
                def checked(op,stream,index):
                    if capturing[0] and op=='stamp':calls.append(('stamp',index))
                    old_checked(op,stream,index)
                n.checked=checked
                class Graph:
                    def __init__(self,**kw):self.instantiated=False
                    def instantiate(self):self.instantiated=True
                d.graph=graph_context;d.CUDAGraph=Graph
                def job():
                    if capturing[0]:calls.append(('payload',None))
                with patch.object(component,'inspect',return_value={'cpu_mock':True}):
                    timer=component.Timer(SimpleNamespace(cuda=d),None,None,c,count,True,job)
                payload=calls.index(('payload',None))
                if count:
                    marker=(count//2)&~1
                    self.assertEqual(calls[payload-1],('stamp',marker))
                    self.assertEqual(calls[payload+1],('stamp',marker+1))
                    self.assertEqual(timer.payload_marker%2,0)
                else:self.assertEqual(calls,[('payload',None)])

    def test_incremental_topology_and_fixed_capture_failure_stage(self):
        import json
        with tempfile.TemporaryDirectory() as directory:
            out=Path(directory)/'gpu.json';report={'topologies':[]};timers=[];component.fresh_json(out,report)
            class PartialTimer:
                def __init__(self,torch,graph,api,clock,count,payload,job,on_topology):
                    self.count=count;self.payload=payload;self.payload_marker=(count//2)&~1
                    self.topology={'count':count};self.capture_stream_handle=7
                    self.stream=SimpleNamespace(cuda_stream=7);self.prior_elapsed_us=4
                    on_topology(self)
                    if count==2:raise RuntimeError('CPU mocked instantiate failure')
            with patch.object(component,'Timer',PartialTimer):
                with self.assertRaises(RuntimeError):component.capture_group(None,None,None,None,True,None,report,out,timers)
            saved=json.loads(out.read_text())
            self.assertEqual([t['marker_nodes'] for t in saved['topologies']],[0,2])
            self.assertEqual([t['instantiated'] for t in saved['topologies']],[True,False])
            self.assertEqual(saved['stage'],{'name':'CAPTURE','payload_kernel':True,'marker_nodes':2})
            self.assertEqual(len(timers),2)
            with self.assertRaises(RuntimeError):component.set_stage(report,'ARBITRARY_MESSAGE')

    def test_actual_HIP_identity_schema_and_wrong_ELF_refusal(self):
        callback=ctypes.CFUNCTYPE(ctypes.c_int)(lambda:0)
        class Library:
            def __getattr__(self,name):return callback
        class Address:
            filename=b''
            def __call__(self,address,info):
                info._obj.filename=self.filename;info._obj.base=4096;return 1
        address=Address();loader=SimpleNamespace(dladdr=address)
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/'hip.so';path.write_bytes(b'pinned-HIP')
            address.filename=os.fsencode(path)
            with patch('ctypes.CDLL',side_effect=lambda name=None,**kw:loader if name is None else Library()):
                row=component.HIP_identity(SimpleNamespace(_C=SimpleNamespace(__file__='torch-C')),SimpleNamespace(lib=Library()),SimpleNamespace(lib=Library()),path)
                self.assertEqual(row['status'],'ONE_RESOLVED_HIP_ELF');self.assertEqual(len(row['symbols']),29)
                self.assertEqual({r['ELF_base'] for r in row['symbols']},{4096})
                address.filename=os.fsencode(Path(d)/'other-hip.so')
                with self.assertRaises(RuntimeError):component.HIP_identity(SimpleNamespace(_C=SimpleNamespace(__file__='torch-C')),SimpleNamespace(lib=Library()),SimpleNamespace(lib=Library()),path)

    def test_actual_tick_guards_and_fresh_paths(self):
        self.assertTrue(component.ticks_gate([1,2,0],2)['strictly_increasing'])
        for values in ([0,2,0],[2,1,0],[1,1,0],[1,2,3]):
            with self.assertRaises(RuntimeError):component.ticks_gate(values,2)
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);target=root/'new';self.assertEqual(component.fresh(target),target)
            target.write_text('old')
            for p in (target,root/'..'/'new',component.HERE/'new'):
                with self.assertRaises(RuntimeError):component.fresh(p)

    def test_actual_submission_control_and_read_order(self):
        d,n,c,t,rows=fixture();d.log.clear()
        enabled=t.submit('flag_enabled',{'test':1})
        self.assertTrue(enabled['transport_enabled']);self.assertEqual(enabled['ticks']['count'],2)
        self.assertLess(d.log.index('select'),d.log.index('snapshot'))
        self.assertLess(d.log.index('snapshot'),d.log.index('read'))
        self.assertIn('event_query',d.log[d.log.index('snapshot'):d.log.index('read')])
        self.assertEqual(c.slots[0]['state'],'free')
        d.log.clear();disabled=t.submit('flag_disabled',{})
        self.assertFalse(disabled['transport_enabled'])
        self.assertNotIn('select',d.log);self.assertNotIn('snapshot',d.log);self.assertNotIn('read',d.log)
        t.outer_end.done=False
        with self.assertRaises(TimeoutError):component.wait(t.outer_end,0)

    def test_actual_backpressure_then_completed_drain(self):
        d,n,c,t,rows=fixture();d.log.clear()
        torch=SimpleNamespace(cuda=d,equal=lambda a,b:a==b)
        value=component.backpressure(torch,c,t,None,5,5,rows)
        self.assertEqual(value['selected_slots'],[0,1,2,3]);self.assertEqual(value['dropped'],1)
        self.assertTrue(value['fifth_refused']);self.assertEqual(value['drained_slots'],4)
        self.assertEqual({s['state'] for s in c.slots},{'free'})
        self.assertTrue(any(r.get('status')=='INVALID_BUSY_SLOTS' for r in rows))

    def test_reused_ownership_and_source_only_default(self):
        def functions(path):
            return {n.name:ast.dump(n,include_attributes=False) for n in ast.parse(path.read_text()).body
                    if isinstance(n,(ast.FunctionDef,ast.ClassDef))}
        old=functions(component.ORIGIN/'parent-arm.py');new=functions(HERE/'parent-arm.py')
        for name in ('run_owned','local_ownership','lock_attested','snapshot','idle','wait_idle','BoundedLog','BoundedWriter'):
            self.assertEqual(old[name],new[name],name)
        self.assertEqual(functions(component.ORIGIN/'remote-guardian.py'),functions(HERE/'remote-guardian.py'))
        source=(HERE/'parent-arm.py').read_text()
        self.assertIn("HELPER_SHA='__HELPER_SHA__'",source);self.assertIn("PLAN_SHA='__PLAN_SHA__'",source)
        self.assertIn(".get('finish_reason')=='stop'",source)
        with patch('ctypes.CDLL',side_effect=AssertionError('native load forbidden')):
            self.assertFalse(component.source_cpu()['GPU_initialized'])
        body=ast.parse((HERE/'component.py').read_text())
        imports=[n for n in body.body if isinstance(n,(ast.Import,ast.ImportFrom))]
        self.assertFalse(any('torch' in ast.unparse(n) for n in imports))
        timer=next(n for n in body.body if isinstance(n,ast.ClassDef) and n.name=='Timer')
        self.assertIn('external=True',ast.unparse(timer));self.assertIn('keep_graph=True',ast.unparse(timer))
        self.assertIn("clock.native.checked('stamp', capture_stream, index + marker % 2)",ast.unparse(timer))
        self.assertIn('self.end.record(capture_stream)',ast.unparse(timer))


if __name__=='__main__':unittest.main()
