#!/usr/bin/env python3
"""Actual adapter/graph bodies with fake handles; never numerical qualification."""
import argparse
import ast
import builtins
import copy
import ctypes
import hashlib
import importlib.util
import json
from pathlib import Path
import struct
import sys
import tempfile
from types import SimpleNamespace
from unittest.mock import patch
sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
OLD = HERE.with_name('glm53-moe-operand-route-axis-v4')
PAIR = HERE.with_name('glm53-moe-expert-pair-v1')
PARENT = HERE.with_name('glm53-moe-expert-pair-parent-v1')
OLD_PARENT = Path('/mnt/Home/src/nix-strix-halo-glm53-roofline/lib/bench/experiments/glm53-moe-replay-parent-v4')


def sha(raw): return hashlib.sha256(raw).hexdigest()
def load(path, name):
    s = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(s); s.loader.exec_module(m); return m
def refuse(job):
    try: job()
    except (AssertionError, ValueError, RuntimeError, KeyError, TypeError): return
    raise AssertionError('MISSING_REFUSAL')
def functions(path):
    return {n.name: ast.dump(n, include_attributes=False) for n in ast.walk(ast.parse(path.read_text())) if isinstance(n, ast.FunctionDef)}


def run():
    results = {}
    original_import = builtins.__import__
    def guard(name, *a, **kw):
        assert name.split('.')[0] not in ('torch', 'triton'), 'FORBIDDEN_NATIVE_IMPORT'
        return original_import(name, *a, **kw)
    with patch('builtins.__import__', guard), patch.object(ctypes, 'CDLL', side_effect=AssertionError('FORBIDDEN_LIBRARY_LOAD')):
        c = load(HERE/'component.py', 'pair_component')
        n = load(HERE/'native.py', 'pair_native')
        g = load(HERE/'graph-timer.py', 'pair_graph')
        a = load(HERE/'call-adapter.py', 'pair_adapter')
        launch = load(HERE/'launch.py', 'pair_launch')
        prep = load(HERE/'prepare.py', 'pair_prepare')
        parent = load(PARENT/'parent.py', 'pair_parent')
        plan = c.parse((HERE/'plan-unbound.json').read_bytes())
        assert plan == prep.make(); c.sources(plan)
        original = json.loads((OLD/'plan-unbound.json').read_text())
        for key in ('runtime','installed_sources','call','full_expert_slots','selected_layers','packets_per_rank','timing','bindings','device_working_bytes_limit'):
            assert plan[key] == original[key], key
        assert plan['graph_api_sources'][:4]+plan['graph_api_sources'][-1:] == original['graph_api_sources']
        assert all(value is None for value in plan['bindings'].values())
        for candidate in (False, True): refuse(lambda: c.preflight(plan, candidate=candidate))
        refuse(lambda:parent.bound(SimpleNamespace(plan=None,plan_sha256=None,label=None)))
        changed = copy.deepcopy(plan); changed['graph_events']['kernel_nodes_per_repeat16']['B_C4'] = 16
        refuse(lambda: c.sources(changed))
        for name in ('baseline-kernel.py', 'pair-kernel.py', 'launch.py'):
            assert (HERE/name).read_bytes() == (PAIR/name).read_bytes()
        old, new = functions(OLD/'component.py'), functions(HERE/'component.py')
        assert set(old) == set(new) and all(old[k] == new[k] for k in old if k != 'preflight')
        old, new = functions(OLD_PARENT/'parent.py'), functions(PARENT/'parent.py')
        assert all(old[k] == new[k] for k in old if k not in ('validate_report','validate_progress','key','equality','graph_sample','graph_packet','sample','take','lane'))
        old_lane=next(n for n in ast.parse((OLD_PARENT/'parent.py').read_text()).body if isinstance(n,ast.FunctionDef) and n.name=='lane')
        new_lane=next(n for n in ast.parse((PARENT/'parent.py').read_text()).body if isinstance(n,ast.FunctionDef) and n.name=='lane')
        added=new_lane.body.pop(-2)
        assert isinstance(added,ast.Expr) and isinstance(added.value,ast.Call) and added.value.func.id=='validate_compiler'
        assert ast.dump(added.value.args[1],include_attributes=False)==ast.dump(ast.parse("result.parent/'native-output'",mode='eval').body,include_attributes=False)
        assert ast.dump(old_lane,include_attributes=False)==ast.dump(new_lane,include_attributes=False)
        for name in ('remote-helper.py', 'remote-guardian.py'):
            assert (PARENT/name).read_bytes() == (OLD_PARENT/name).read_bytes()
        assert parent.sha(parent.COMPONENT) == parent.COMPONENT_SHA
        results['exact_kernels_baseline_packets_lifecycle_and_unbound_policy'] = 'PASS'

        # Use the historical integer-vector emulator to execute the actual
        # reviewed metadata AST. It performs no projection floating math.
        proto = load(PAIR/'test-pairing.py', 'pair_metadata_integer_cpu')
        fn = copy.deepcopy(next(x for x in ast.parse((HERE/'pair-kernel.py').read_text()).body
            if isinstance(x, ast.FunctionDef) and x.name == 'pair_original_routes32'))
        fn.decorator_list = []
        ns = {'tl': proto.TL}
        exec(compile(ast.fix_missing_locations(ast.Module(body=[fn], type_ignores=[])), '<actual metadata AST>', 'exec'), ns)
        def metadata(ids, weights):
            raw = [-2]*64
            ns['pair_original_routes32'](proto.Pointer(ids), proto.Pointer(weights), proto.Pointer(raw))
            return struct.pack('<64i', *raw)
        origin = Path('/mnt/Home/src/nixos-config/artifacts/glm53-campaign/runs/codex-moe-operand-capture-v2/operand-plan.json')
        identity = origin.with_name('producer-identities.json')
        assert sha(origin.read_bytes()) == 'cef8da227a31fb42375743a9e29f43410240e547176c0e60e4a21587cdbcbd01'
        assert sha(identity.read_bytes()) == '3cb50333892f218795f51fb0588c7e7f7dfbffc9d2556ab1370d08fc691659e7'
        cp = c.parse(origin.read_bytes()); ids = c.parse(identity.read_bytes())
        reader = c.load(HERE.parent/plan['dependencies']['reader']['path'], 'pair_actual_reader')
        structure = reader.capture(Path(cp['capture_root']), cp, ids)
        packets = [c.packet_table(Path(cp['capture_root']), cp, rank, reader, structure['ranks'][rank]['file_sha256']) for rank in range(4)]
        counts = []
        for rank in range(4):
            counts.append({'rank':rank, 'C1':0, 'C4':0})
            for packet in packets[rank]:
                expected = a.expected_evidence(packet)
                if packet['M'] == 4:
                    weights = [v[0] for v in struct.iter_unpack('<f', packet['fields']['topk_weights']['raw'])]
                    assert a.validate_metadata(metadata(packet['ids'], weights), packet) == expected
                    counts[-1]['C4'] += 1
                else:
                    assert expected['mode'] == 'C1_BASELINE_NO_METADATA'; counts[-1]['C1'] += 1
        assert counts == [dict(rank=r,C1=24,C4=24) for r in range(4)]
        results['actual_192_route_packets_integer_metadata_and_expected_evidence'] = counts
        def packet(ids, weights):
            return dict(M=4, fields={'topk_ids':{'raw':struct.pack('<32i',*ids)},'topk_weights':{'raw':struct.pack('<32f',*weights)}})
        cases = [([-1]*32,[1.]*32), (list(range(32)),[1.]*32), ([7]*32,[1.]*32),
            ([7]*5+list(range(27)),[1.]*32), ([7]*32,[0.,-0.]+[1.]*30),
            ([-1,7,7,7]+list(range(28)),[1.,1.,0.,1.]+[1.]*28)]
        for ids_, weights in cases:
            p = packet(ids_, weights); raw = metadata(ids_, weights)
            a.validate_metadata(raw, p)
            for corrupt in (raw[:-4], b'\xfe\xff\xff\xff'*64, struct.pack('<64i',*([0,0]*32))):
                refuse(lambda: a.validate_metadata(corrupt,p))
        for ids_, weights in (([288]*32,[1.]*32), ([0]*32,[float('nan')]*32), ([0]*32,[float('inf')]*32), ([0]*32,[-1.]*32)):
            refuse(lambda: a.expected_evidence(packet(ids_,weights)))
        results['signed_zero_padding_odd_ownership_stale_and_domain_refusals'] = 'PASS'

        oldtest = load(OLD/'test-graph-delta.py', 'pair_fake_graph_support')
        cuda = oldtest.FakeCUDA()
        torch = SimpleNamespace(cuda=cuda, uint8='u8')
        class Device: type='cuda'
        device = Device(); calls = []
        class Tensor:
            def __init__(self, shape, dtype, strides=None, raw=b''):
                self.shape=shape; self.dtype=dtype; self.device=device; self.strides=strides; self.raw=raw
            def is_contiguous(self): return True
            def stride(self,i): return self.strides[i]
            def detach(self): return self
            def cpu(self):
                assert cuda.current is None, 'D2H_DURING_CAPTURE'
                assert cuda.log[-1]=='read', 'D2H_BEFORE_EVENT_CONSUMPTION'
                calls.append(('D2H',)); return self
            def view(self,t): assert t=='u8'; return self
            def numpy(self): return self
            def tobytes(self): return self.raw
            def fill_(self,value):
                self.raw = struct.pack('<64i',*([-2]*64)) if self.shape==(32,2) else b'\xc0\x7f'
        class Handle:
            def __init__(self,name):self.name=name
            def __getitem__(self,grid):
                def launch_handle(*args,**kw):
                    calls.append((self.name,grid))
                    assert kw==dict(num_warps=4,num_stages=1)
                    def job():
                        if self.name=='metadata':
                            ids_, weights, pairs=args
                            pairs.raw=metadata([v[0] for v in struct.iter_unpack('<i',ids_.raw)],
                                [v[0] for v in struct.iter_unpack('<f',weights.raw)])
                        else:
                            # A marker for bookkeeping only: no computation,
                            # baseline value or floating-point oracle is modeled.
                            args[2].raw=b'\x80\x3f'
                    if cuda.current is not None:cuda.current.commands.append(('kernel',job))
                    else:job()
                return launch_handle
        baseline, meta, paired=(Handle(s) for s in ('baseline','metadata','paired'))
        candidate=a.CandidateCall(launch.launch,baseline,meta,paired)
        B=Tensor((288,1024,4096),'torch.float8_e4m3fn');Bs=Tensor((288,8,32),'torch.float32')
        p=copy.deepcopy(packets[0][12]);assert p['M']==4
        p['fields']['baseline_gate_up']['raw']=b'\x80\x3f' # schema/control marker only
        def tensors(m,p):
            return (Tensor((m,4096),'torch.float8_e4m3fn'), Tensor((m,32),'torch.float32',(1,m)),
                Tensor((m,8),'torch.int32',raw=p['fields']['topk_ids']['raw']),
                Tensor((m,8),'torch.float32',raw=p['fields']['topk_weights']['raw']),
                Tensor((32,2),'torch.int32',raw=struct.pack('<64i',*([-2]*64))) if m==4 else None,
                Tensor((m*8,1024),'torch.bfloat16'))
        operands=tensors(4,p)
        source=ast.parse((HERE/'native.py').read_text())
        body=[copy.deepcopy(x) for x in ast.walk(source) if isinstance(x,ast.FunctionDef) and x.name in ('launch','graph','graph_check','measure','checked_metadata')]
        namespace=dict(timers=g,torch=torch,api=oldtest.FakeAPI(g),plan=plan,
            bound=lambda:None,flush=SimpleNamespace(zero_=lambda:setattr(cuda,'replayed',False)),calls=a,candidate=candidate,
            B=B,Bs=Bs,bits=n.bits,output=lambda t:t[-1].raw,publish=lambda row:None,sha=sha)
        exec(compile(ast.fix_missing_locations(ast.Module(body=body,type_ignores=[])),'<actual adapter native bodies>','exec'),namespace)
        timer=namespace['graph'](candidate,p,operands,True)
        assert timer.topology==dict(node_count=34,event_record_nodes=2,kernel_nodes=32,edges=33,
            retained_event_handles_match=True,linear_event_kernel_event_chain=True)
        row=namespace['graph_check'](timer,p,operands,True)
        assert row['metadata_evidence']==a.expected_evidence(p) and row['metadata_sentinel_overwritten'] is True
        assert row['logical_call_average_microseconds']==row['graph_microseconds']/16 and 'kernel_average_microseconds' not in row
        row=namespace['measure']('B',p,operands,'warm',{'B':timer})
        assert row['metadata_evidence']==a.expected_evidence(p) and calls[-1]==('D2H',)
        assert sum(kind=='metadata' for kind,*_ in calls)==16 and sum(kind=='paired' for kind,*_ in calls)==16
        timer.reset()
        p1=copy.deepcopy(packets[0][0]);assert p1['M']==1
        p1['fields']['baseline_gate_up']['raw']=b'\x80\x3f';t1=tensors(1,p1)
        calls.clear();cuda.log.clear()
        timer=namespace['graph'](candidate,p1,t1,True)
        assert timer.topology['kernel_nodes']==16 and all(x[0]=='baseline' for x in calls)
        assert namespace['graph_check'](timer,p1,t1,True)['metadata_sentinel_overwritten'] is None
        assert a.CandidateCall.readback(p1,t1,torch)==a.expected_evidence(p1)
        timer.reset()
        calls.clear();cuda.log.clear()
        timer=namespace['graph'](baseline,p,operands,empty=True)
        assert timer.topology['kernel_nodes']==0 and not calls;timer.reset()
        results['actual_launch_graph_check_measure_bodies_32_16_0_nodes_and_post_span_D2H'] = 'PASS'
        cuda.log=['read'];operands[-2].raw=b'\xfe\xff\xff\xff'*64
        refuse(lambda:candidate.readback(p,operands,torch))
        failures=[];namespace['publish']=failures.append
        comparison=n.bits(b'\0\0',b'\x80\x3f')
        refuse(lambda:namespace['checked_metadata'](p,operands,comparison))
        assert len(failures)==1 and failures[0]['phase']=='pair_metadata_failure'
        assert failures[0]['mismatched_elements']==1 and failures[0]['actual_sha256']==comparison['actual_sha256']
        refuse(lambda:a.candidate_sample(dict(graph_microseconds=0.,repeat_count=16,kernel_average_microseconds=0.)))
        refuse(lambda:g.RepetitionGraph(torch,oldtest.FakeAPI(g),lambda:None,lambda:None,16,True))
        nodes={0:(7,100),33:(7,101),**{i:(0,None) for i in range(1,33)}};edges=[(i,i+1) for i in range(33)]
        g.validate_chain(nodes,edges,100,101,32)
        refuse(lambda:g.validate_chain(nodes,edges,100,101,16))
        refuse(lambda:g.validate_chain(nodes,edges[:-1],100,101,32))
        results['candidate_average_stale_metadata_old_topology_and_completion_refusals'] = 'PASS'

        compiler=load(HERE/'compiler-evidence.py','pair_compiler_evidence')
        collector=compiler.CompiledEvidence()
        fake=SimpleNamespace(n_regs=120,n_spills=0,metadata=SimpleNamespace(shared=8,num_warps=4),asm={'amdgcn':'test ISA only','hsaco':b'test binary only'})
        class Returning:
            def __getitem__(self,grid):
                return lambda *args,**kw:fake
        assert collector.wrap('baseline',Returning())[(1,)]() is fake
        collector.record('metadata',fake);collector.record('paired',fake)
        with tempfile.TemporaryDirectory(prefix='pair-compiled-host-cpu-') as temp:
            evidence=collector.publish(Path(temp));parent.validate_compiler(dict(compiled_kernels=evidence),Path(temp),True)
            artifact=evidence['kernels'][0]['artifacts']['hsaco']['ref']
            (Path(temp)/artifact['path']).write_bytes(b'corrupt')
            refuse(lambda:parent.validate_compiler(dict(compiled_kernels=evidence),Path(temp),True))
            refuse(lambda:collector.publish(Path(temp)))
        collector=compiler.CompiledEvidence();collector.record('baseline',None)
        with tempfile.TemporaryDirectory(prefix='pair-compiled-unavailable-cpu-') as temp:
            unavailable=collector.publish(Path(temp));parent.validate_compiler(dict(compiled_kernels=unavailable),candidate=False)
        assert unavailable['unavailable_launch_result_roles']==['baseline']
        broken=SimpleNamespace(n_regs=True,asm={})
        collector=compiler.CompiledEvidence();collector.record('baseline',broken)
        with tempfile.TemporaryDirectory(prefix='pair-compiled-bad-cpu-') as temp:refuse(lambda:collector.publish(Path(temp)))
        results['actual_returned_compile_proxy_attributes_bounded_artifacts_and_unknowns'] = 'PASS'
        controls=load(HERE/'route-controls.py','pair_cloned_route_controls')
        control_packets=controls.make(packets[0][12])
        assert tuple(q['control_case'] for q in control_packets)==controls.CASES
        for q in control_packets:
            assert set(e for e in q['ids'] if e>=0)<=set(packets[0][12]['expert_ids'])
            weights=[v[0] for v in struct.iter_unpack('<f',q['fields']['topk_weights']['raw'])]
            assert a.validate_metadata(metadata(q['ids'],weights),q)==a.expected_evidence(q)
            zero_bytes=bytes(65536); controls.zero_slots(zero_bytes,q)
            if q['control_case']=='invalid_zero_signed_zero':
                assert q['fields']['topk_weights']['raw'][8:12]==struct.pack('<f',-0.)
                corrupt=bytearray(zero_bytes);corrupt[:2]=b'\x80\x3f'
                refuse(lambda:controls.zero_slots(bytes(corrupt),q))
            if q['control_case']=='odd3_even4':
                active=[e for e in q['ids'] if e>=0]
                assert sorted(active.count(e) for e in set(active))==[3,4]
        assert packets[0][12]['ids']!=control_packets[1]['ids']
        results['cloned_resident_route_controls_exact_domains_no_CPU_projection_oracle'] = 'PASS'

        # Feed actual report/progress validators with explicitly artificial
        # schema markers. This does not establish any GPU bitwise result.
        baseline_rows=[dict(key=q['key'],route_geometry=q['route_geometry'],**n.bits(b'\x80\x3f',b'\x80\x3f')) for q in packets[0]]
        prepared={'input_id':'schema-test-only','packets':copy.deepcopy(packets)}
        for rank_packets in prepared['packets']:
            for q in rank_packets:q['fields']['baseline_gate_up']['raw']=b'\x80\x3f'
        topo=lambda count:dict(node_count=count+2,event_record_nodes=2,kernel_nodes=count,edges=count+1,
            retained_event_handles_match=True,linear_event_kernel_event_chain=True)
        baseline_graphs=[dict(**r,graph_microseconds=16.,repeat_count=16,kernel_average_microseconds=1.,topology=topo(16),output_sentinel_overwritten=True) for r in baseline_rows]
        report=dict(schema='GLM53_MOE_CAPTURED_EXPERT_PAIR_REPLAY_V1',status='PASS_REPEAT16_CAPTURED_EXPERT_PAIR_COMPONENT',rank=0,
            input_id='schema-test-only',graph_events=plan['graph_events'],timing_contract=plan['timing'],graph_api_sources=plan['graph_api_sources'],
            device_working_bytes_limit=plan['device_working_bytes_limit'],torch_peak_allocated_bytes=0,
            packets=baseline_rows,graph_baseline_packets=baseline_graphs,candidate_packets=[],graph_candidate_packets=[],route_controls=[],timings=[])
        report['compiled_kernels']=dict(schema='GLM53_MOE_COMPILED_HOST_EVIDENCE_V1',kernels=[],
            unavailable_launch_result_roles=['baseline','metadata','paired'],occupancy='UNASSESSED',native_counters_used=False,
            extra_native_queries=False,bytes_bound=67108864,specialization_bound=12)
        progress=[dict(phase='baseline',**r) for r in baseline_rows]+[dict(phase='graph_baseline',**r) for r in baseline_graphs]
        for q,r in zip(prepared['packets'][0],baseline_rows,strict=True):
            report['candidate_packets'].append(dict(key=q['key'],**n.bits(b'\x80\x3f',b'\x80\x3f'),metadata_evidence=a.expected_evidence(q)))
            cg={k:v for k,v in r.items()};cg.update(graph_microseconds=16.,repeat_count=16,logical_call_average_microseconds=1.,
                topology=topo(16*a.CandidateCall.kernel_nodes_per_call(q)),output_sentinel_overwritten=True,
                metadata_evidence=a.expected_evidence(q),metadata_sentinel_overwritten=True if q['M']==4 else None)
            report['graph_candidate_packets'].append(cg)
        progress += [dict(phase='candidate_correctness',**r) for r in report['candidate_packets']]
        progress += [dict(phase='graph_candidate_correctness',**r) for r in report['graph_candidate_packets']]
        for q in controls.make(prepared['packets'][0][12]):
            zeros=controls.zero_slots(bytes(65536),q)
            row=dict(schema='GLM53_MOE_PAIR_SYNTHETIC_CONTROL_V1',case=q['control_case'],key=q['key'],
                reference_scope='ORIGINAL_BASELINE_ON_CLONED_ROUTES',input_sha256=controls.input_hash(q),
                output_sentinel_overwritten=True,inactive_positive_zero_elements=zeros,reference_inactive_positive_zero_elements=zeros,
                metadata_evidence=a.expected_evidence(q),bitwise_equal=True,mismatched_elements=0,nonfinite_elements=0,
                first_differences=[],baseline_reference_sha256='1'*64,actual_sha256='1'*64)
            report['route_controls'].append(row);progress.append(dict(phase='synthetic_route_control',**row))
        def sample(label,q):
            if label=='empty':return dict(label=label,graph_microseconds=0.,repeat_count=0,kernel_average_microseconds=None)
            row=dict(label=label,graph_microseconds=16.,repeat_count=16,**n.bits(b'\x80\x3f',b'\x80\x3f'))
            if label=='B':row.update(logical_call_average_microseconds=1.,metadata_evidence=a.expected_evidence(q))
            else:row['kernel_average_microseconds']=1.
            return row
        for i,q in enumerate(prepared['packets'][0]):
            for label,row in [('A',baseline_graphs[i]),('B',report['graph_candidate_packets'][i])]:
                progress.append(dict(phase='timing_graph_freshness',label=label,**row))
            for order in range(16):progress.append(dict(phase='graph_warmup',key=q['key'],order=order,**sample('B' if order%2 else 'A',q)))
            for condition in plan['timing']['conditions']:
                group=dict(key=q['key'],condition=condition,samples=[],controls=[])
                for order in range(32):
                    row=dict(quartet=order//4,order=order%4,**sample('ABBA'[order%4],q));group['samples'].append(row)
                    progress.append(dict(phase='timing',key=q['key'],condition=condition,**row))
                for pair in range(4):
                    rows=[sample('A',q) for _ in range(2)];group['controls'].append(dict(kind='AA',pair=pair,samples=rows))
                    progress.extend(dict(phase='control',key=q['key'],condition=condition,kind='AA',pair=pair,order=j,**r) for j,r in enumerate(rows))
                for pair in range(4):
                    row=sample('empty',q);group['controls'].append(dict(kind='empty',pair=pair,samples=[row]))
                    progress.append(dict(phase='control',key=q['key'],condition=condition,kind='empty',pair=pair,**row))
                report['timings'].append(group)
        raw=b''.join(json.dumps(r,sort_keys=True).encode()+b'\n' for r in progress)
        parent.validate_progress(report,raw,0,prepared,plan,True);assert len(progress)==5284
        for mutate in (lambda r:r['graph_candidate_packets'][12].update(topology=topo(16)),
            lambda r:r['candidate_packets'][12]['metadata_evidence'].update(original_slot_bijection=False),
            lambda r:r['timings'][0]['samples'][1].update(logical_call_average_microseconds=2.),
            lambda r:r['graph_candidate_packets'][12].update(metadata_sentinel_overwritten=False),
            lambda r:r['candidate_packets'].pop(),lambda r:r['graph_candidate_packets'][0].update(kernel_average_microseconds=1.),
            lambda r:r['route_controls'][0].update(inactive_positive_zero_elements=0),lambda r:r['route_controls'].pop(),
            lambda r:r['route_controls'][1].update(reference_scope='CAPTURED_C')):
            changed=copy.deepcopy(report);mutate(changed);refuse(lambda:parent.validate_report(changed,0,prepared,plan,True))
        refuse(lambda:parent.validate_progress(report,raw.rsplit(b'\n',2)[0]+b'\n',0,prepared,plan,True))
        refuse(lambda:parent.validate_progress(report,raw+json.dumps(progress[-1]).encode()+b'\n',0,prepared,plan,True))
        results['actual_parent_5284_progress_96_groups_metadata_controls_topology_and_loss_refusals'] = 'PASS'

    dependencies = {str(p):sha(p.read_bytes()) for p in
        (OLD/'test-graph-delta.py',PAIR/'test-pairing.py',OLD_PARENT/'parent.py',OLD/'plan-unbound.json')}
    return dict(schema='GLM53_MOE_EXPERT_PAIR_ADAPTER_CPU_V1', status='PASS_CPU_SOURCE_AND_BOOKKEEPING_ONLY',groups=results,
        component_sources={p.name:sha(p.read_bytes()) for p in sorted(HERE.glob('*.py'))},
        parent_sources={p.name:sha(p.read_bytes()) for p in sorted(PARENT.glob('*.py'))},
        plan_sha256=sha((HERE/'plan-unbound.json').read_bytes()),test_dependencies=dependencies,
        capture_inputs={str(p):sha(p.read_bytes()) for p in (origin,identity)},
        capture_file_pins={str(rank):structure['ranks'][rank]['file_sha256'] for rank in range(4)},
        GPU_initialized=False,native_libraries_loaded=False,numerical_gpu_equivalence='UNASSESSED',
        limits=['Fake handles/graph bookkeeping and integer route metadata only; projection math not executed.',
            'Artificial report markers exercise strict schemas only; they are not captured-C GPU matches.',
            'Global192 captured baseline, eager candidate, graph-final candidate comparisons remain live prerequisites.',
            'Per-span final pair map only; intermediate maps and outputs unobserved.'])


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',type=Path,required=True);args=p.parse_args()
    assert args.out.is_absolute() and not args.out.exists()
    receipt=run();args.out.parent.mkdir(parents=True,exist_ok=True)
    with args.out.open('x') as file:file.write(json.dumps(receipt,sort_keys=True,indent=2,allow_nan=False)+'\n')
    print(json.dumps(dict(status=receipt['status'],groups=len(receipt['groups']),receipt_sha256=sha(args.out.read_bytes())),sort_keys=True))


if __name__=='__main__':main()
