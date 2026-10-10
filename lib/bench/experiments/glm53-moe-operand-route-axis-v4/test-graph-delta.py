#!/usr/bin/env python3
"""Focused CPU graph bookkeeping/source delta tests; no native imports or execution."""
import argparse
import ast
import builtins
import copy
import ctypes
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
from unittest.mock import patch
sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
OLD = HERE.with_name('glm53-moe-operand-route-axis-v3')

def sha(raw): return hashlib.sha256(raw).hexdigest()
def load(name):
    spec = importlib.util.spec_from_file_location('cpu_' + name, HERE / (name + '.py'))
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m); return m

def refuse(job):
    try: job()
    except (AssertionError, ValueError, RuntimeError, KeyError): return
    raise AssertionError('MISSING_REFUSAL')

def tree(path): return ast.parse(path.read_text())
def functions(path):
    return {n.name: ast.dump(n, include_attributes=False) for n in ast.walk(tree(path)) if isinstance(n, ast.FunctionDef)}

class FakeEvent:
    def __init__(self, cuda, **kwargs):
        assert kwargs == {'enable_timing': True, 'external': True}
        self.cuda = cuda; self.cuda_event = len(cuda.events) + 100; cuda.events.append(self)
    def record(self):
        self.cuda.log.append('record')
        if self.cuda.current is not None: self.cuda.current.commands.append(('event', self))
    def synchronize(self): self.cuda.log.append('synchronize')
    def query(self): return self.cuda.complete
    def elapsed_time(self, end):
        assert self.cuda.log[-1] == 'synchronize', 'READ_BEFORE_COMPLETION'
        self.cuda.log.append('read')
        return self.cuda.duration if self.cuda.replayed else 1.0

class FakeGraph:
    def __init__(self, cuda, **kwargs):
        assert kwargs == {'keep_graph': True}
        self.cuda = cuda; self.commands = []; self.dead = False; cuda.graphs.append(self)
    def instantiate(self): self.cuda.log.append('instantiate'); self.instantiated = True
    def replay(self):
        assert self.instantiated and not self.dead
        assert self.cuda.log[-1] in ('instantiate', 'read'), 'REPLAY_BEFORE_PRIOR_EVENT_CONSUMED'
        self.cuda.log.append('replay'); self.cuda.replayed = True
        for kind, value in self.commands:
            if kind == 'kernel': value()
    def reset(self): self.cuda.log.append('reset'); self.dead = True

class FakeCapture:
    def __init__(self, cuda, graph): self.cuda = cuda; self.graph = graph
    def __enter__(self): self.cuda.current = self.graph
    def __exit__(self, *exc): self.cuda.current = None

class FakeCUDA:
    def __init__(self):
        self.log = []; self.current = None; self.events = []; self.graphs = []
        self.replayed = False; self.duration = .016; self.complete = True; self.calls = 0
    def Event(self, **kwargs): return FakeEvent(self, **kwargs)
    def CUDAGraph(self, **kwargs): return FakeGraph(self, **kwargs)
    def graph(self, graph): self.replayed = False; return FakeCapture(self, graph)
    def job(self):
        self.calls += 1
        if self.current is not None: self.current.commands.append(('kernel', self.job))

class FakeAPI:
    def __init__(self, module): self.m = module
    def inspect(self, graph, start, end, kernels):
        nodes = {i: (7, obj.cuda_event) if kind == 'event' else (0, None)
                 for i, (kind, obj) in enumerate(graph.commands)}
        return self.m.validate_chain(nodes, [(i, i+1) for i in range(len(nodes)-1)], start.cuda_event, end.cuda_event, kernels)


def main():
    parser = argparse.ArgumentParser(description=__doc__); parser.add_argument('--out', type=Path, required=True); args = parser.parse_args()
    assert args.out.is_absolute() and not args.out.exists()
    original_import = builtins.__import__
    def guarded(name, *rest, **kwargs):
        assert name.split('.')[0] not in ('torch', 'triton'), 'FORBIDDEN_NATIVE_IMPORT'
        return original_import(name, *rest, **kwargs)
    results = {}
    with patch('builtins.__import__', guarded), patch.object(ctypes, 'CDLL', side_effect=AssertionError('FORBIDDEN_LIBRARY_LOAD')):
        c = load('component'); g = load('graph-timer'); n = load('native')
        oldplan = json.loads((OLD/'plan-unbound.json').read_text()); plan = json.loads((HERE/'plan-unbound.json').read_text())
        for key in ('dependencies','installed_sources','kernel_modules','kernel_ast_sha256','call','runtime','full_expert_slots','selected_layers','packets_per_rank','device_working_bytes_limit','bindings'):
            assert plan[key] == oldplan[key], key
        for name in ('baseline-kernel.py','candidate-kernel.py'):
            assert (HERE/name).read_bytes() == (OLD/name).read_bytes()
        old = functions(OLD/'component.py'); new = functions(HERE/'component.py')
        assert old.keys() == new.keys()
        assert all(old[k] == new[k] for k in old if k not in ('sources','baseline_gate'))
        old = functions(OLD/'native.py'); new = functions(HERE/'native.py')
        assert all(old[k] == new[k] for k in ('sha','bits','cpu','operands','launch','output','math_finite_nonnegative','bound','module','publish'))
        c.sources(plan)
        results['unchanged_arithmetic_reconstruction_and_source_closure'] = 'PASS'
        for candidate in (False, True): refuse(lambda: c.preflight(plan, candidate=candidate))
        changed = copy.deepcopy(plan); changed['timing']['graph_repeat_count'] = 8
        refuse(lambda: c.sources(changed))
        results['unbound_and_changed_policy_refuse_before_native'] = 'PASS'
        nodes = {0:(7,100),17:(7,101),**{i:(0,None) for i in range(1,17)}}
        edges = [(i,i+1) for i in range(17)]
        topology = g.validate_chain(nodes,edges,100,101,16)
        assert topology['node_count'] == 18
        assert g.validate_chain({0:(7,100),1:(7,101)},[(0,1)],100,101,0)['kernel_nodes'] == 0
        refuse(lambda: g.validate_chain(nodes,edges[:-1]+[(16,0)],100,101,16))
        refuse(lambda: g.validate_chain(nodes,edges,101,100,16))
        refuse(lambda: g.validate_chain(nodes,edges,100,101,15))
        results['exact_sequential_16_and_empty_topology'] = 'PASS'
        cuda = FakeCUDA(); timer = g.RepetitionGraph(SimpleNamespace(cuda=cuda),FakeAPI(g),cuda.job,lambda:None,16)
        assert cuda.calls == 32 and timer.topology == topology
        sample = timer.sample(); assert sample == {'graph_microseconds':16.,'repeat_count':16,'kernel_average_microseconds':1.}
        assert cuda.calls == 48 and cuda.log[-1] == 'read'
        timer.reset(); refuse(timer.sample)
        results['actual_timer_capture_replay_consume_reset'] = 'PASS'
        for count in (True,1,8,17): refuse(lambda: g.RepetitionGraph(SimpleNamespace(cuda=FakeCUDA()),FakeAPI(g),lambda:None,lambda:None,count))
        for duration in (float('nan'),float('inf'),-1.,0.):
            cuda = FakeCUDA(); timer = g.RepetitionGraph(SimpleNamespace(cuda=cuda),FakeAPI(g),cuda.job,lambda:None,16)
            cuda.duration = duration; refuse(timer.sample); timer.reset()
        cuda = FakeCUDA(); timer = g.RepetitionGraph(SimpleNamespace(cuda=cuda),FakeAPI(g),cuda.job,lambda:None,0)
        cuda.duration = 0.; assert timer.sample()['kernel_average_microseconds'] is None
        cuda.complete = False; refuse(timer.sample); timer.reset()
        results['repeat_duration_and_completion_refusals'] = 'PASS'
        cuda = FakeCUDA(); cuda.duration = 1.
        refuse(lambda: g.RepetitionGraph(SimpleNamespace(cuda=cuda),FakeAPI(g),cuda.job,lambda:None,16))
        assert cuda.graphs[0].dead
        cuda = FakeCUDA()
        class BrokenAPI:
            def inspect(self,*args): raise RuntimeError('BAD_TOPOLOGY')
        refuse(lambda: g.RepetitionGraph(SimpleNamespace(cuda=cuda),BrokenAPI(),cuda.job,lambda:None,16))
        assert cuda.graphs[0].dead
        results['stale_events_and_partial_capture_reset'] = 'PASS'
        node = next(x for x in ast.walk(tree(HERE/'native.py')) if isinstance(x,ast.FunctionDef) and x.name == 'graph_check')
        ns = {'bits':n.bits,'output':lambda tensors:tensors[-1].raw}
        exec(compile(ast.Module(body=[node],type_ignores=[]),'<actual graph_check>','exec'),ns)
        class Output:
            raw = b'\x80\x3f'
            def fill_(self,value): assert value != value; self.raw = b'\xc0\x7f'
        out = Output(); p = {'key':['c',0,3],'route_geometry':{},'fields':{'baseline_gate_up':{'raw':b'\x80\x3f'}}}
        class Timer:
            def sample(self): out.raw = b'\x80\x3f'; return sample
        Timer.topology = topology
        assert ns['graph_check'](Timer(),p,[out])['output_sentinel_overwritten'] is True
        class Stale(Timer):
            def sample(self): return sample
        assert ns['graph_check'](Stale(),p,[out])['output_sentinel_overwritten'] is False
        results['actual_graph_check_overwrites_sentinel'] = 'PASS'
        with tempfile.TemporaryDirectory(prefix='moe-graph-delta-') as temp:
            root = Path(temp); packets = []; refs = {}
            for rank in range(4):
                local = [{'key':['c',i,3],'route_geometry':{},'fields':{'baseline_gate_up':{'raw':b'\x80\x3f'}}} for i in range(48)]
                packets.append(local)
                rows = [dict(key=p['key'],route_geometry={},**n.bits(b'\x80\x3f',b'\x80\x3f')) for p in local]
                graphs = [dict(**r,graph_microseconds=16.,repeat_count=16,kernel_average_microseconds=1.,topology=topology,output_sentinel_overwritten=True) for r in rows]
                report = {'schema':'GLM53_MOE_CAPTURED_BASELINE_REPLAY_V2','status':'PASS_CAPTURED_GATE_UP_BITWISE','rank':rank,'input_id':'fixed','packets':rows,'graph_baseline_packets':graphs}
                path = root/f'{rank}.json'; raw=json.dumps(report).encode(); path.write_bytes(raw); refs[str(rank)]={'path':str(path),'sha256':sha(raw)}
            def gate():
                path=root/'gate.json'; raw=json.dumps({'schema':'GLM53_MOE_BASELINE_ALL_RANKS_V2','status':'PASS_ALL_CAPTURED_BASELINES','reports':refs}).encode(); path.write_bytes(raw)
                return {'path':str(path),'sha256':sha(raw)}
            c.baseline_gate(gate(),'fixed',packets)
            original = json.loads((root/'0.json').read_text())
            for mutate in (lambda v:v.pop('graph_baseline_packets'), lambda v:v['graph_baseline_packets'].pop(),
                 lambda v:v['graph_baseline_packets'][0].update(repeat_count=True), lambda v:v['graph_baseline_packets'][0].update(graph_microseconds=float('nan')),
                 lambda v:v['graph_baseline_packets'][0].update(output_sentinel_overwritten=False), lambda v:v['graph_baseline_packets'][0].update(topology={**topology,'kernel_nodes':15}),
                 lambda v:v['graph_baseline_packets'][0].update(kernel_average_microseconds=2.), lambda v:v.update(schema='GLM53_MOE_CAPTURED_BASELINE_REPLAY_V1')):
                report=copy.deepcopy(original); mutate(report); raw=json.dumps(report).encode(); (root/'0.json').write_bytes(raw); refs['0']['sha256']=sha(raw)
                refuse(lambda:c.baseline_gate(gate(),'fixed',packets))
        results['all_rank_gate_requires_complete_new_graph_cohort'] = 'PASS'
    receipt={'schema':'GLM53_MOE_GRAPH_REPEAT_DELTA_CPU_V1','status':'PASS_CPU_SOURCE_AND_BOOKKEEPING_ONLY','groups':results,
       'sources':{p.name:sha(p.read_bytes()) for p in sorted(HERE.glob('*.py'))},'plan_sha256':sha((HERE/'plan-unbound.json').read_bytes()),
       'GPU_initialized':False,'native_libraries_loaded':False,'numerical_gpu_equivalence':'UNASSESSED','native_hard_parent_budget_seconds':450,
       'limits':['Fake CUDA bookkeeping and source/AST checks; no graph executed.','Every graph replay compares final output only; intermediate 16 outputs unobserved.','Historical full writer/reconstruction suites were not repeated.']}
    args.out.parent.mkdir(parents=True,exist_ok=True)
    with args.out.open('x') as f: f.write(json.dumps(receipt,sort_keys=True,indent=2,allow_nan=False)+'\n')
    print(json.dumps({'status':receipt['status'],'groups':len(results),'receipt_sha256':sha(args.out.read_bytes())},sort_keys=True))

if __name__ == '__main__': main()
