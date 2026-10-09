"""Actual wrapper/ordering code with fake graph backend; no GPU/API/SSH calls."""
import builtins
import contextlib
import ctypes
import importlib.util
import json
import math
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch
sys.dont_write_bytecode=True
HELPER=Path(__file__).with_name('glm53-fp8-scale-graph.py')
if not HELPER.exists():HELPER=Path(__file__).with_name('remote-helper.py')
spec=importlib.util.spec_from_file_location('captured_fp8_test',HELPER);f=importlib.util.module_from_spec(spec);spec.loader.exec_module(f)

class FakeGPU:
    def __init__(self,elapsed=0.1,complete=True):
        self.trace=[];self.active=None;self.next_handle=10;self.elapsed=elapsed;self.complete=complete
        self.cuda=NS(Event=self.event,CUDAGraph=self.graph,graph=self.capture)
    def event(self,**kwargs):
        assert kwargs==dict(enable_timing=True,external=True)
        owner=self;handle=self.next_handle;self.next_handle+=1
        class Event:
            cuda_event=handle
            def record(self):
                owner.trace.append(('record',handle,owner.active is not None))
                if owner.active is not None:owner.active.nodes.append((7,handle))
            def synchronize(self):owner.trace.append(('sync',handle))
            def query(self):owner.trace.append(('query',handle));return owner.complete
            def elapsed_time(self,end):
                owner.trace.append(('elapsed',handle,end.cuda_event));return 0.3 if not any(t[0]=='replay' for t in owner.trace) else owner.elapsed
        return Event()
    def graph(self,**kwargs):
        assert kwargs==dict(keep_graph=True);owner=self
        class Graph:
            def __init__(self):self.nodes=[]
            def instantiate(self):owner.trace.append(('instantiate',))
            def replay(self):owner.trace.append(('replay',))
            def reset(self):owner.trace.append(('reset',))
        return Graph()
    @contextlib.contextmanager
    def capture(self,graph):
        self.active=graph;self.trace.append(('capture-begin',))
        try:yield
        finally:self.active=None;self.trace.append(('capture-end',))
    def job(self):
        self.trace.append(('job',))
        if self.active is not None:self.active.nodes.append((0,None))
    def pressure(self):self.trace.append(('pressure',))
    def inspect(self,graph,start,end,kernels):
        self.trace.append(('inspect',))
        nodes={i:row for i,row in enumerate(graph.nodes)}
        return f.validate_chain(nodes,[(i,i+1) for i in range(len(nodes)-1)],start.cuda_event,end.cuda_event,kernels)

class Offline(unittest.TestCase):
    def test_source_prepare_no_torch_and_byte_identical_numerics(self):
        original=builtins.__import__
        def guarded(name,*args,**kwargs):
            if name in ('torch','triton'):raise AssertionError('GPU module import during prepare')
            return original(name,*args,**kwargs)
        with tempfile.TemporaryDirectory() as tmp,patch('builtins.__import__',side_effect=guarded):
            bundle=Path(tmp)/'fixture';plan=f.prepare(bundle)
            self.assertEqual(plan['timing']['rows'],[1,2,4,8]);self.assertTrue(plan['events']['external'])
            self.assertEqual(f.sha(bundle/'native-v5-helper.py'),f.sha(f.ORIGIN/'remote-helper.py'))
            self.assertEqual(f.cpu(plan,bundle)['runtime_graph_support'],'UNMEASURED')
            self.assertFalse((bundle/'__pycache__').exists())
            with self.assertRaises(AssertionError):f.prepare(bundle)
            (bundle/'native-v5-helper.py').write_text('CPU source corruption')
            with self.assertRaisesRegex(RuntimeError,'numerical source'):f.verify(plan,bundle)

    def test_plan_events_geometry_and_memory_tampering_fail_closed(self):
        with tempfile.TemporaryDirectory() as tmp:
            b=Path(tmp)/'fixture';plan=f.prepare(b)
            for category,key,value in [('events','external',False),('timing','rows',[16,23]),('bounds','max_reserved_bytes_exclusive',2<<30)]:
                bad=json.loads(json.dumps(plan));bad[category][key]=value
                with self.assertRaises(RuntimeError):f.verify(bad,b)

    def test_real_topology_validation_accepts_zero_one_four_and_rejects_fallback(self):
        for kernels in (0,1,4):
            nodes={0:(7,10),**{i+1:(0,None) for i in range(kernels)},kernels+1:(7,11)}
            edges=[(i,i+1) for i in range(kernels+1)]
            self.assertEqual(f.validate_chain(nodes,edges,10,11,kernels)['kernel_nodes'],kernels)
        for nodes,edges,start,end,kernels in [({0:(0,None)},[],10,11,1),
                ({0:(7,10),1:(0,None),2:(7,11)},[(0,2),(2,1)],10,11,1),
                ({0:(7,10),1:(0,None),2:(7,11)},[(0,1),(1,2)],10,12,1),
                ({0:(7,10),1:(2,None),2:(7,11)},[(0,1),(1,2)],10,11,1),
                ({0:(7,10),1:(0,None),2:(7,11),3:(0,None)},[(0,1),(1,2),(2,3)],10,11,1),
                ({0:(7,10),1:(7,11)},[(0,1)],10,11,1),
                ({0:(7,10),1:(0,None),2:(7,11)},[(0,1),(1,0)],10,11,1),
                ({0:(7,10),1:(0,None),2:(7,11)},[(0,1),(2,2)],10,11,1),
                ({0:(7,10),1:(0,None),2:(7,11)},[(0,1),(9,2)],10,11,1)]:
            with self.assertRaises(f.Unsupported):f.validate_chain(nodes,edges,start,end,kernels)

    def test_capture_records_actual_pair_around_job_and_reads_before_reuse(self):
        gpu=FakeGPU();timer=f.CapturedTimer(gpu,NS(inspect=gpu.inspect),gpu.job,gpu.pressure,1)
        begin=gpu.trace.index(('capture-begin',));end=gpu.trace.index(('capture-end',))
        self.assertEqual(gpu.trace[begin+1:end],[('record',10,True),('job',),('record',11,True)])
        self.assertLess(gpu.trace.index(('inspect',)),gpu.trace.index(('instantiate',)))
        self.assertEqual(timer.sample(),100.)
        replay=[i for i,t in enumerate(gpu.trace) if t[0]=='replay'];self.assertEqual(len(replay),2)
        for i in replay:self.assertEqual(gpu.trace[i+1:i+5],[('sync',11),('query',10),('query',11),('elapsed',10,11)])
        self.assertEqual(timer.topology['event_record_nodes'],2);timer.reset()

    def test_stale_incomplete_nonfinite_and_nonpositive_work_intervals_rejected(self):
        for value,complete in [(0.3,True),(math.nan,True),(math.inf,True),(-1,True),(0,True),(0.1,False)]:
            gpu=FakeGPU(elapsed=value,complete=complete)
            with self.assertRaises(f.Unsupported):f.CapturedTimer(gpu,NS(inspect=gpu.inspect),gpu.job,gpu.pressure,1)

    def test_zero_time_empty_event_interval_is_allowed_but_not_subtracted(self):
        gpu=FakeGPU(elapsed=0);timer=f.CapturedTimer(gpu,NS(inspect=gpu.inspect),gpu.job,gpu.pressure,0)
        self.assertEqual(timer.sample(),0);self.assertEqual(timer.topology['kernel_nodes'],0)
        self.assertNotIn(('job',),gpu.trace)

    def test_HIP_error_status_is_not_treated_as_support(self):
        api=f.HIPGraphAPI.__new__(f.HIPGraphAPI);api.lib=NS(hipGraphGetNodes=lambda *args:801)
        with self.assertRaisesRegex(f.Unsupported,'status hipGraphGetNodes=801'):api.call('hipGraphGetNodes',None)

    def test_actual_C_API_inspection_checks_signatures_nodes_edges_and_event_handles(self):
        class Function:
            def __init__(self,job):self.job=job
            def __call__(self,*args):self.job(*args);return 0
        def backend(nodes,edges):
            def get_nodes(graph,array,count):
                count._obj.value=len(nodes)
                if array is not None:
                    for i,node in enumerate(nodes):array[i]=node
            def get_edges(graph,a,b,count):
                count._obj.value=len(edges)
                if a is not None:
                    for i,(x,y) in enumerate(edges):a[i]=x;b[i]=y
            def node_type(node,out):out._obj.value=nodes[node][0]
            def event_handle(node,out):out._obj.value=nodes[node][1]
            return NS(hipGraphGetNodes=Function(get_nodes),hipGraphGetEdges=Function(get_edges),hipGraphNodeGetType=Function(node_type),hipGraphEventRecordNodeGetEvent=Function(event_handle))
        good={40:(7,10),41:(0,None),42:(7,11)};edges=[(40,41),(41,42)]
        for nodes,links,success in [(good,edges,True),(dict(good,**{}),[(40,41),(41,40)],False),
                ({40:(7,10),41:(0,None),42:(7,12)},edges,False),({40:(7,10),42:(7,11)},[(40,42)],False),
                ({**good,43:(0,None)},edges+[(42,43)],False)]:
            lib=backend(nodes,links)
            with patch.object(f.ctypes,'CDLL',return_value=lib):api=f.HIPGraphAPI()
            self.assertEqual(lib.hipGraphGetNodes.argtypes,[ctypes.c_void_p,ctypes.POINTER(ctypes.c_void_p),ctypes.POINTER(ctypes.c_size_t)])
            self.assertEqual(lib.hipGraphNodeGetType.restype,ctypes.c_int)
            if success:self.assertTrue(api.inspect(NS(raw_cuda_graph=lambda:900),NS(cuda_event=10),NS(cuda_event=11),1)['retained_event_handles_match'])
            else:
                with self.assertRaises(f.Unsupported):api.inspect(NS(raw_cuda_graph=lambda:900),NS(cuda_event=10),NS(cuda_event=11),1)
        with patch.object(f.ctypes,'CDLL',side_effect=OSError('CPU unavailable')):
            with self.assertRaises(f.Unsupported):f.HIPGraphAPI()
        with patch.object(f.ctypes,'CDLL',return_value=NS()):
            with self.assertRaises(f.Unsupported):f.HIPGraphAPI()

    def test_replay_must_overwrite_new_output_sentinel(self):
        class Output:
            value=7.
            def fill_(self,value):self.value=value
        output=Output();reference=NS(value=7.)
        native=NS(compare=lambda torch,a,b:dict(accepted=a.value==b.value))
        with self.assertRaisesRegex(f.Unsupported,'fresh exact output'):
            f.check_output_freshness(None,native,NS(sample=lambda:100.),output,reference)
        def replay():output.value=7.;return 100.
        result=f.check_output_freshness(None,native,NS(sample=replay),output,reference)
        self.assertTrue(result['output_sentinel_overwritten']);self.assertEqual(output.value,7.)

    def test_bounded_local_support_reason_retained_but_generic_contents_omitted(self):
        receipt=f.error_receipt(f.Unsupported('Captured event handles do not match retained pair'))
        self.assertEqual(receipt['status'],'CAPTURED_EVENTS_UNSUPPORTED')
        self.assertIn('handles',receipt['support_rejection'])
        self.assertEqual(len(f.error_receipt(f.Unsupported('x'*300))['support_rejection']),256)
        receipt=f.error_receipt(RuntimeError('CPU_TEST_SECRET_NOT_PERSISTED'))
        self.assertEqual(receipt['status'],'ERROR');self.assertNotIn('support_rejection',receipt)
        self.assertNotIn('CPU_TEST_SECRET',json.dumps(receipt))

    def test_run_requires_lock_marker_and_has_no_extra_geometry_switch(self):
        for args in [('run','--plan','none','--out','none'),('run','--campaign-lock-held','--plan','none','--out','none','--rows','23')]:
            p=subprocess.run([sys.executable,'-B',str(HELPER),*args],capture_output=True,text=True)
            self.assertEqual(p.returncode,2)

if __name__=='__main__':unittest.main(verbosity=2)
