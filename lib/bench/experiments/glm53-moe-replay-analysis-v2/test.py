#!/usr/bin/env python3
"""Synthetic in-memory controls only; no actual native/run qualification is emitted."""
import ast
import copy
import importlib.util
import json
import math
from pathlib import Path
import sys
import unittest

sys.dont_write_bytecode=True
HERE=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('saved_analysis',HERE/'analyze.py')
A=importlib.util.module_from_spec(spec);spec.loader.exec_module(A)
HASH='a'*64


def exact():return dict(bitwise_equal=True,mismatched_elements=0,nonfinite_elements=0,first_differences=[],captured_sha256=HASH,actual_sha256=HASH)


def group():
    rows=[]
    for q in range(8):
        values=[100,500,550,100] if q==0 else [20,10,10,20]
        rows.extend(dict(quartet=q,order=i,label='ABBA'[i],microseconds=v,**exact()) for i,v in enumerate(values))
    aa=[[2,3],[0,0],[5,1],[1,100]]
    controls=[dict(kind='AA',pair=i,samples=[dict(label='A',microseconds=v,**exact()) for v in values]) for i,values in enumerate(aa)]
    controls.extend(dict(kind='empty',pair=i,samples=[dict(label='empty',microseconds=v)]) for i,v in enumerate([0,.1,2.5,9]))
    return dict(samples=rows,controls=controls)


def results(failed):
    parent=dict(schema='GLM53_MOE_REPLAY_PARENT_RESULT_V1',status='FAIL_CAPTURED_COMPONENT_PARENT' if failed else 'PASS_CAPTURED_COMPONENT_AND_HEALTH',failures=[],checks={k:True for k in A.CHECKS})
    outer=dict(status='FAILED_CAPTURED_MOE_COMPONENT' if failed else 'COMPLETE_CAPTURED_MOE_COMPONENT',explicit_unlock_performed=False,fd_closed_after_cleanup_attempts=True,completed_lanes=[],failures=[])
    if failed:
        parent['checks']['owned_zero']=False
        outer['failures']=[dict(phase='lanes',type='ValueError',error_sha256=A.sha(b'LANE_COMPLETION_AND_RESTORATION_REQUIRED'))]
    row=dict(schema='GLM53_MOE_REPLAY_ROOT_TERMINAL_V1',status='ROOT_OBSERVED_FAILED_COMPLETED' if failed else 'ROOT_OBSERVED_COMPLETED',actual_tool_session=1459,actual_tool_exit=int(failed),actual_tool_result=dict(exit_code=int(failed),output=json.dumps(outer),chunk_id='CPU_TEST_ONLY'))
    return row,parent,outer


class Tests(unittest.TestCase):
    def test_actual_pinned_support_need_raises_recorded_valueerror(self):
        path=A.G/'codex/serial-prefix-control-v4-supervisor-root-v2.py'
        raw=path.read_bytes();self.assertEqual(A.sha(raw),A.PINS[str(path)])
        node=next(n for n in ast.parse(raw).body if isinstance(n,ast.FunctionDef) and n.name=='need')
        namespace={};exec(compile(ast.Module(body=[node],type_ignores=[]),'actual-pinned-need','exec'),namespace)
        with self.assertRaises(ValueError) as raised:namespace['need'](False,'LANE_COMPLETION_AND_RESTORATION_REQUIRED')
        self.assertEqual(A.sha(str(raised.exception).encode()),'f3fc6a44fdd906aeae971897c071aecfd82a2089e0100502bea10e864f840887')

    def test_every_loss_outlier_raw_control_and_zero_preserved(self):
        r=A.group(group(),HASH)
        self.assertEqual(len(r['quartets']),8);self.assertEqual(r['quartets'][0]['raw_microseconds'],[100,500,550,100])
        self.assertEqual(r['quartets'][0]['B_minus_A_us'],425)
        self.assertEqual((r['faster_quartets'],r['slower_quartets'],r['tied_quartets']),(7,1,0))
        self.assertEqual(r['A_mean_us'],30);self.assertEqual(r['B_mean_us'],74.375)
        self.assertEqual(r['B_minus_A_mean_us'],44.375);self.assertEqual(r['quartet_difference_mean_us'],44.375)
        self.assertEqual([q['raw_microseconds'] for q in r['AA_controls']],[[2,3],[0,0],[5,1],[1,100]])
        self.assertIsNone(r['AA_controls'][1]['second_over_first'])
        self.assertEqual([q['raw_microseconds'] for q in r['empty_controls']],[0,.1,2.5,9])
        self.assertEqual(r['AA_drift_mean_us'],24);self.assertAlmostEqual(r['empty_mean_us'],2.9)
        self.assertFalse(any(n in sys.modules for n in ('torch','triton')))

    def test_partial_corrupted_and_reordered_native_groups_refused(self):
        mutations=[lambda r:r['samples'].pop(),lambda r:r['controls'].pop(),lambda r:r['samples'][0].update(label='B'),
            lambda r:r['samples'][0].update(order=True),lambda r:r['samples'][0].update(microseconds=float('nan')),
            lambda r:r['samples'][0].update(microseconds=-1),lambda r:r['samples'][0].update(microseconds=True),
            lambda r:r['samples'][0].update(mismatched_elements=1),lambda r:r['samples'][0].update(nonfinite_elements=1),
            lambda r:r['controls'][0]['samples'][0].update(actual_sha256='b'*64),lambda r:r['controls'][4].update(kind='AA')]
        for mutate in mutations:
            r=group();mutate(r)
            with self.assertRaises(ValueError):A.group(r,HASH)

    def test_actual_terminal_result_required_for_success_and_failure(self):
        for failed in (False,True):
            t,p,o=results(failed);self.assertEqual(A.terminal(t,o),int(failed));self.assertEqual(A.completion(p,o,int(failed)),failed)
            for change in (lambda r:r.update(actual_tool_session='1459'),lambda r:r.update(actual_tool_exit=True),
                lambda r:r['actual_tool_result'].update(exit_code=7),lambda r:r['actual_tool_result'].update(output='{}'),
                lambda r:r.update(status='PENDING')):
                bad=copy.deepcopy(t);change(bad)
                with self.assertRaises(ValueError):A.terminal(bad,o)
            bad=copy.deepcopy(o);bad['fd_closed_after_cleanup_attempts']=False
            t['actual_tool_result']['output']=json.dumps(bad)
            with self.assertRaises(ValueError):A.terminal(t,bad)

    def test_failed_cleanup_cannot_hide_numeric_health_or_other_failure(self):
        t,p,o=results(True)
        for key in A.CHECKS-{'owned_zero'}:
            bad=copy.deepcopy(p);bad['checks'][key]=False
            with self.assertRaises(ValueError):A.completion(bad,o,1)
        bad=copy.deepcopy(p);bad['failures']=[{'phase':'component'}]
        with self.assertRaises(ValueError):A.completion(bad,o,1)
        bad=copy.deepcopy(o);bad['failures'][0]['error_sha256']='0'*64
        with self.assertRaises(ValueError):A.completion(p,bad,1)
        with self.assertRaises(ValueError):A.completion(p,o,0)

    def test_packet_inventory_no_bool_alias_duplicate_or_missing(self):
        expected={(c,s,l) for c in ('a','b','c','d') for s in range(4) for l in (3,24,44)}
        rows=[dict(key=list(k)) for k in sorted(expected)];A.complete_rows(rows,expected)
        for mutate in (lambda r:r.pop(),lambda r:r.__setitem__(0,copy.deepcopy(r[1])),lambda r:r[0]['key'].__setitem__(1,False)):
            bad=copy.deepcopy(rows);mutate(bad)
            with self.assertRaises(ValueError):A.complete_rows(bad,expected)
        for raw in (b'{"key":1,"key":2}',b'{"n":NaN}'):
            with self.assertRaises(ValueError):A.parse(raw)


if __name__=='__main__':unittest.main()
