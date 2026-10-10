"""Focused CPU controls; no Torch import, library load, network or GPU."""
import ast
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
    def __init__(self,log):self.log=log;self.done=True
    def record(self,stream=None):self.log.append('event_record');self.done=True
    def query(self):self.log.append('event_query');return self.done
    def elapsed_time(self,end):return .001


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


def fixture():
    d=Device();n=Native(d);rows=[]
    c=phase.PhaseClock(d,n,target=SimpleNamespace(model=SimpleNamespace(layers=[])),rank=0,
        config=SimpleNamespace(hidden_size=4096,num_hidden_layers=45),every=1,emit=rows.append)
    key=(2,True);tag=('calibration',-1,0,7);c.pairs[tag]=0;c.captures[key]=((tag,{}),)
    def replay():n.checked('stamp',d.stream,0);n.checked('stamp',d.stream,1)
    t=component.Timer.__new__(component.Timer);t.clock=c;t.count=2;t.payload=True;t.key=key;t.stream=d.stream
    t.start=Event(d.log);t.end=Event(d.log);t.outer_start=Event(d.log);t.outer_end=Event(d.log)
    t.graph=SimpleNamespace(replay=replay);t.first_replay=False
    return d,n,c,t,rows


class Tests(unittest.TestCase):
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
