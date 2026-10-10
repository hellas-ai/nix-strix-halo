#!/usr/bin/env python3
"""Focused graph-parent contracts, synthetic CPU controls; no actual native receipt."""
import ast
import copy
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

sys.dont_write_bytecode=True
HERE=Path(__file__).resolve().parent
OLD=HERE.with_name('glm53-moe-replay-parent-v3')

def load(path,name):
    spec=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m

P=load(HERE/'parent.py','parent_graph_cpu')
S=load(HERE/'supervisor.py','outer_graph_cpu')
PLAN=json.loads(P.COMPONENT.with_name('plan-unbound.json').read_text())
RAW=b'\x80\x3f';HASH=hashlib.sha256(RAW).hexdigest()
TOPO=dict(node_count=18,event_record_nodes=2,kernel_nodes=16,edges=17,retained_event_handles_match=True,linear_event_kernel_event_chain=True)

def bits():return dict(bitwise_equal=True,mismatched_elements=0,nonfinite_elements=0,first_differences=[],captured_sha256=HASH,actual_sha256=HASH)

def stamp(empty=False):return dict(graph_microseconds=0. if empty else 16.,repeat_count=0 if empty else 16,kernel_average_microseconds=None if empty else 1.)

def fixture(candidate):
    packets=[dict(key=[c,s,l],route_geometry=dict(active_slots=8,unique_experts=8,expert_multiplicity=[[i,1] for i in range(8)]),fields={'baseline_gate_up':{'raw':RAW}}) for c in ('a','b','c','d') for s in range(4) for l in (3,24,44)]
    prepared=dict(input_id='CPU_SYNTHETIC_ONLY',packets=[packets for _ in range(4)])
    report=dict(schema='GLM53_MOE_CAPTURED_ROUTE_AXIS_REPLAY_V2' if candidate else 'GLM53_MOE_CAPTURED_BASELINE_REPLAY_V2',status='PASS_REPEAT16_CAPTURED_ROUTE_AXIS_COMPONENT' if candidate else 'PASS_CAPTURED_GATE_UP_BITWISE',rank=0,input_id=prepared['input_id'],graph_events=copy.deepcopy(PLAN['graph_events']),timing_contract=copy.deepcopy(PLAN['timing']),graph_api_sources=copy.deepcopy(PLAN['graph_api_sources']),device_working_bytes_limit=PLAN['device_working_bytes_limit'],torch_peak_allocated_bytes=100,packets=[],graph_baseline_packets=[])
    for p in packets:
        row=dict(key=p['key'],route_geometry=p['route_geometry'],**bits());report['packets'].append(row)
        report['graph_baseline_packets'].append(dict(**row,**stamp(),topology=copy.deepcopy(TOPO),output_sentinel_overwritten=True))
    if candidate:
        report['candidate_packets']=[dict(key=p['key'],**bits()) for p in packets]
        report['graph_candidate_packets']=copy.deepcopy(report['graph_baseline_packets'])
        report['timings']=[]
        for p in packets:
            for condition in PLAN['timing']['conditions']:
                rows=[dict(quartet=i//4,order=i%4,label='ABBA'[i%4],**stamp(),**bits()) for i in range(32)]
                controls=[dict(kind='AA',pair=i,samples=[dict(label='A',**stamp(),**bits()) for _ in range(2)]) for i in range(4)]
                controls.extend(dict(kind='empty',pair=i,samples=[dict(label='empty',**stamp(True))]) for i in range(4))
                report['timings'].append(dict(key=p['key'],condition=condition,samples=rows,controls=controls))
    progress=[]
    for name,phase in [('packets','baseline'),('graph_baseline_packets','graph_baseline')]+([('candidate_packets','candidate_correctness'),('graph_candidate_packets','graph_candidate_correctness')] if candidate else []):
        progress.extend(dict(phase=phase,**r) for r in report[name])
    if candidate:
        table={(tuple(g['key']),g['condition']):g for g in report['timings']}
        for p,g in zip(packets,report['graph_baseline_packets'],strict=True):
            progress.extend(dict(phase='timing_graph_freshness',label=label,**copy.deepcopy(g)) for label in ('A','B'))
            progress.extend(dict(phase='graph_warmup',key=p['key'],order=i,label='B' if i%2 else 'A',**stamp(),**bits()) for i in range(16))
            for condition in PLAN['timing']['conditions']:
                row=table[(tuple(p['key']),condition)]
                progress.extend(dict(phase='timing',key=p['key'],condition=condition,**s) for s in row['samples'])
                for c in row['controls']:
                    for i,s in enumerate(c['samples']):
                        value=dict(phase='control',key=p['key'],condition=condition,kind=c['kind'],pair=c['pair'],**s)
                        if c['kind']=='AA':value['order']=i
                        progress.append(value)
    return report,prepared,progress

def encoded(rows):return ''.join(json.dumps(r)+'\n' for r in rows).encode()


class Tests(unittest.TestCase):
    def test_default_unbound_before_lease_or_native_and_actual_argv(self):
        args=NS(plan=None,plan_sha256=None,label=None);outer=S.supervisor(args);h=outer.helper()
        with patch.object(outer.os,'open',side_effect=AssertionError('NO_CPU_LEASE')):
            self.assertEqual(outer.plan(h)['status'],'LOCAL_UNBOUND_PLAN_ONLY')
            with self.assertRaisesRegex(AssertionError,'UNBOUND_PARENT_INPUT_OUTPUT'):outer.run(h)
        args=NS(plan=P.COMPONENT.with_name('plan-unbound.json'),plan_sha256=P.sha(P.COMPONENT.with_name('plan-unbound.json')),label='codex-cpu-graph-unbound')
        outer=S.supervisor(args)
        with patch.object(outer.os,'open',side_effect=AssertionError('NO_CPU_LEASE')):
            with self.assertRaisesRegex(AssertionError,'UNBOUND_capture_plan'):outer.run(h)
        self.assertEqual(outer.argv('component',args.label),[outer.PYTHON,'-B',str(S.PARENT),'--run','--campaign-lock-held','--plan',str(args.plan),'--plan-sha256',args.plan_sha256,'--label',args.label])
        self.assertFalse(any(n in sys.modules for n in ('torch','triton')))

    def test_exact_reused_cleanup_guardian_outer_and_graph_bindings(self):
        def functions(path):return {n.name:ast.dump(n,include_attributes=False) for n in ast.parse(path.read_text()).body if isinstance(n,ast.FunctionDef)}
        before,after=functions(OLD/'parent.py'),functions(HERE/'parent.py')
        self.assertEqual(before['aggregate'],after['aggregate'])
        for n in ('bound','load','write','fresh','ref','sha'):self.assertEqual(before[n],after[n])
        for n in ('remote-helper.py','remote-guardian.py'):self.assertEqual((OLD/n).read_bytes(),(HERE/n).read_bytes())
        self.assertEqual((HERE/'supervisor.py').read_text().replace(P.sha(HERE/'parent.py'),P.sha(OLD/'parent.py')),(OLD/'supervisor.py').read_text())
        src=(HERE/'parent.py').read_text();self.assertIn('GLM53_MOE_BASELINE_ALL_RANKS_V2',src)
        self.assertIn("binding['graph_api_sources']",src);self.assertIn("('component_sources','kernel_modules')",src)
        self.assertIn('validate_progress(component.parse(result.read_bytes())',src)
        self.assertEqual((S.SECONDS,S.CHILD_SECONDS),(10200,10165));self.assertEqual(S.envelope()['declared_finite_subtotal_seconds'],8920)

    def test_all_eager_graph_gates_and_complete_progress_contract(self):
        for candidate,count in ((False,96),(True,5280)):
            report,prepared,progress=fixture(candidate)
            self.assertEqual(len(progress),count)
            P.validate_progress(report,encoded(progress),0,prepared,PLAN,candidate)
        self.assertEqual(sum(r['phase']=='timing_graph_freshness' for r in progress),96)
        self.assertEqual(sum(r['phase']=='graph_warmup' for r in progress),768)
        self.assertEqual(sum(r['phase'] in ('timing','control') for r in progress),4224)

    def test_graph_report_numeric_topology_repeat_metadata_and_legacy_refuse(self):
        report,prepared,progress=fixture(True)
        changes=[lambda r:r.update(schema='GLM53_MOE_CAPTURED_ROUTE_AXIS_REPLAY_V1'),lambda r:r['graph_baseline_packets'].pop(),lambda r:r['graph_candidate_packets'].pop(),
            lambda r:r['graph_candidate_packets'][0].update(output_sentinel_overwritten=False),lambda r:r['graph_candidate_packets'][0]['topology'].update(kernel_nodes=15),
            lambda r:r['graph_candidate_packets'][0]['topology'].update(retained_event_handles_match=1),lambda r:r['graph_candidate_packets'][0].update(graph_microseconds=0),
            lambda r:r['graph_candidate_packets'][0].update(repeat_count=True),lambda r:r['graph_candidate_packets'][0].update(kernel_average_microseconds=2),
            lambda r:r['candidate_packets'][0].update(mismatched_elements=1),lambda r:r['timings'][0]['samples'][0].update(nonfinite_elements=1),
            lambda r:r['timings'][0]['controls'][4]['samples'][0].update(kernel_average_microseconds=0),lambda r:r['timing_contract'].update(graph_repeat_count=8),
            lambda r:r['graph_api_sources'][0].update(sha256='0'*64),lambda r:r['timings'][0]['samples'][0].update(order=True)]
        for change in changes:
            bad=copy.deepcopy(report);change(bad)
            with self.assertRaises(AssertionError):P.validate_report(bad,0,prepared,PLAN,True)

    def test_progress_timing_freshness_warmups_and_loss_order_refuse(self):
        report,prepared,progress=fixture(True)
        changes=[lambda r:r.pop(),lambda r:r.append(copy.deepcopy(r[-1])),lambda r:r.__setitem__(0,copy.deepcopy(r[1])),
            lambda r:r[192].update(output_sentinel_overwritten=False),lambda r:r[192]['topology'].update(edges=16),
            lambda r:r[194].update(order=1),lambda r:r[194].update(label='B'),lambda r:r[194].update(repeat_count=0),
            lambda r:r[210].update(actual_sha256='0'*64)]
        for change in changes:
            bad=copy.deepcopy(progress);change(bad)
            with self.assertRaises(AssertionError):P.validate_progress(report,encoded(bad),0,prepared,PLAN,True)


if __name__=='__main__':unittest.main()
