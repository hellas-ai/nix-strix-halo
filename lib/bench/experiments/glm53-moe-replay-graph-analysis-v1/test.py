#!/usr/bin/env python3
"""Focused synthetic CPU tests only; no live namespace or passing actual receipt."""
import copy
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.dont_write_bytecode=True
HERE=Path(__file__).resolve().parent

def load(path,name):
    spec=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m

A=load(HERE/'analyze.py','graph_saved_analyzer')
# Reuse the reviewed parent fixture constructor's explicit CPU-only arrays.
F=load(HERE.parent/'glm53-moe-replay-parent-v4/test.py','graph_parent_cpu_fixtures')
HASH=F.HASH


def group():
    r=copy.deepcopy(F.fixture(True)[0]['timings'][0])
    for q in range(8):
        spans=[100,500,550,100] if q==0 else [20,10,10,20]
        for i,value in enumerate(spans):r['samples'][4*q+i].update(graph_microseconds=value,kernel_average_microseconds=value/16)
    for c,values in zip(r['controls'][:4],[[2,3],[1,1],[5,1],[1,100]],strict=True):
        for s,value in zip(c['samples'],values,strict=True):s.update(graph_microseconds=value,kernel_average_microseconds=value/16)
    for c,value in zip(r['controls'][4:],[0,.1,2.5,9],strict=True):c['samples'][0]['graph_microseconds']=value
    return r


class Tests(unittest.TestCase):
    def test_raw_whole_spans_divided_diagnostics_and_all_losses_retained(self):
        r=A.group(group(),HASH)
        self.assertEqual(r['quartets'][0]['raw_graph_microseconds'],[100,500,550,100])
        self.assertEqual(r['quartets'][0]['raw_kernel_average_microseconds'],[6.25,31.25,34.375,6.25])
        self.assertEqual((r['faster_quartets'],r['slower_quartets'],r['tied_quartets']),(7,1,0))
        self.assertEqual(r['A_span_mean_us'],30);self.assertEqual(r['B_span_mean_us'],74.375)
        self.assertEqual(r['B_minus_A_span_mean_us'],44.375);self.assertEqual(r['B_minus_A_diagnostic_average_mean_us'],44.375/16)
        self.assertEqual(r['AA_span_drift_mean_us'],24);self.assertEqual(r['AA_diagnostic_average_drift_mean_us'],1.5)
        self.assertEqual([v['raw_graph_microseconds'] for v in r['empty_controls']],[0,.1,2.5,9])
        self.assertTrue(all(v['kernel_average_microseconds'] is None for v in r['empty_controls']))
        self.assertAlmostEqual(r['empty_span_mean_us'],2.9)
        self.assertFalse(any(n in sys.modules for n in ('torch','triton')))

    def test_repeat_topology_freshness_average_and_corruption_refuse(self):
        r,_,_=F.fixture(True);g=r['graph_baseline_packets'][0];A.graph_packet(g,HASH,g['route_geometry'])
        for mutate in (lambda r:r.update(output_sentinel_overwritten=False),lambda r:r['topology'].update(edges=16),
            lambda r:r['topology'].update(retained_event_handles_match=1),lambda r:r.update(repeat_count=True),
            lambda r:r.update(graph_microseconds=0),lambda r:r.update(kernel_average_microseconds=2),
            lambda r:r.update(nonfinite_elements=1),lambda r:r.update(actual_sha256='0'*64)):
            bad=copy.deepcopy(g);mutate(bad)
            with self.assertRaises(ValueError):A.graph_packet(bad,HASH,g['route_geometry'])
        for mutate in (lambda r:r['samples'].pop(),lambda r:r['controls'].pop(),lambda r:r['samples'][0].update(label='B'),
            lambda r:r['samples'][0].update(graph_microseconds=float('nan')),lambda r:r['samples'][0].update(repeat_count=8),
            lambda r:r['controls'][4]['samples'][0].update(kernel_average_microseconds=0)):
            bad=group();mutate(bad)
            with self.assertRaises(ValueError):A.group(bad,HASH)

    def test_complete_progress96_5280_and_real_phase_contract_refusal(self):
        for candidate,count in ((False,96),(True,5280)):
            report,_,progress=F.fixture(candidate)
            self.assertEqual(len(progress),count)
            A.validate_progress(report,F.encoded(progress),'candidate' if candidate else 'baseline')
        for mutate in (lambda r:r.pop(),lambda r:r.append(copy.deepcopy(r[-1])),lambda r:r[192].update(output_sentinel_overwritten=False),
            lambda r:r[192]['topology'].update(kernel_nodes=15),lambda r:r[194].update(order=1),
            lambda r:r[194].update(actual_sha256='0'*64),lambda r:r[210].update(label='B')):
            bad=copy.deepcopy(progress);mutate(bad)
            with self.assertRaises(ValueError):A.validate_progress(report,F.encoded(bad),'candidate')

    def test_only_authoritative_success_raw_outer_can_qualify(self):
        outer=dict(status='COMPLETE_CAPTURED_MOE_COMPONENT',failures=[],explicit_unlock_performed=False,fd_closed_after_cleanup_attempts=True)
        parent=dict(schema='GLM53_MOE_REPLAY_PARENT_RESULT_V1',status='PASS_CAPTURED_COMPONENT_AND_HEALTH',failures=[],checks={k:True for k in A.CHECKS})
        terminal=dict(schema='GLM53_MOE_REPLAY_ROOT_TERMINAL_V1',status='ROOT_OBSERVED_COMPLETED',actual_tool_session=71683,actual_tool_exit=0,actual_tool_result=dict(exit_code=0,output=json.dumps(outer),chunk_id='CPU_ONLY'))
        self.assertEqual(A.terminal(terminal,outer),0);self.assertFalse(A.completion(parent,outer,0))
        for mutate in (lambda r:r.update(actual_tool_session='71683'),lambda r:r.update(actual_tool_session=1459),
            lambda r:r.update(actual_tool_exit=1,status='ROOT_OBSERVED_FAILED_COMPLETED'),lambda r:r['actual_tool_result'].update(output='{}')):
            bad=copy.deepcopy(terminal);mutate(bad)
            with self.assertRaises(ValueError):A.terminal(bad,outer)
        for k in A.CHECKS:
            bad=copy.deepcopy(parent);bad['checks'][k]=False
            with self.assertRaises(ValueError):A.completion(bad,outer,0)
        with self.assertRaises(ValueError):A.completion(parent,outer,1)

    def test_source_pins_and_fresh_output_refuse_before_any_saved_run_read(self):
        for path,pin in A.PINS.items():self.assertEqual(A.sha(Path(path).read_bytes()),pin)
        template=json.loads((A.ROOT/'glm53-moe-operand-route-axis-v4/plan-unbound.json').read_text())
        for ref in template['graph_api_sources']:self.assertEqual(A.sha(Path(ref['path']).read_bytes()),ref['sha256'])
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)/'exists.json';path.write_text('CPU_ONLY')
            argv=['analyze','--terminal-receipt','/unbound/terminal','--terminal-sha256','0'*64,'--plan','/unbound/plan','--plan-sha256','1'*64,'--out',str(path)]
            with patch.object(sys,'argv',argv),patch.object(A,'analyze',side_effect=AssertionError('NO_SAVED_RUN_READ')) as mocked:
                with self.assertRaisesRegex(ValueError,'FRESH_OUTPUT_REQUIRED'):A.main()
                mocked.assert_not_called()
            self.assertEqual(path.read_text(),'CPU_ONLY')


if __name__=='__main__':unittest.main()
