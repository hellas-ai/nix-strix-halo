"""Saved-output interpretation controls; stdlib only, no Torch/GPU import."""
import importlib.util
import json
import unittest
from pathlib import Path

spec=importlib.util.spec_from_file_location('interpret',Path(__file__).with_name('glm53-safe-gate-interpret.py'))
check=importlib.util.module_from_spec(spec);spec.loader.exec_module(check)


def bits(count,negative=False):
    return dict(elements=count,finite=True,max_abs=1. if negative else 0.,rms=1. if negative else 0.,
                different_bits=1 if negative else 0,exact_bits=not negative)


def errors(count):
    return dict(elements=count,finite=True,max_abs=.25,rms=.01,reference_max_abs=4.,relative_l2=.1)


def report():
    checkpoints=[]
    for layer in check.LAYERS:
        cases=[]
        for prefix in (4096,576):
            length,ref,chunk,depth,tail=(3484,3072,48,7168,413) if prefix==4096 else (1024,448,7,1024,253)
            for strided,row in ([(False,0),(True,0),(True,1)] if layer==0 else [(True,1)]):
                case={'prefix':prefix,'strided':strided,'row':row,'length':length,'reference_length':ref,'canaries':'PASS',
                      'metadata':{k:[0]*row+[v] for k,v in [('prefixes',prefix),('lengths',length),('depths',depth),('markers',depth+1),('track_chunk_idx',chunk)]},
                      'arithmetic_modes':{'full':{'intra_fused':True,'NT_BUCKET':0},'reference':{'intra_fused':True,'NT_BUCKET':0}}}
                for key in check.CHECKPOINT_COMPARE:
                    count=3*6144 if key=='history_vs_terminated_prefix' else ref*6144 if key=='conv_common_prefix' else tail*16*128 if key=='suffix_output' else 16*128*128
                    case[key]=bits(count)
                if prefix==576:case['static_existing_branch_vs_adaptive']={'state':bits(16*128*128),'history':bits(3*6144)}
                if layer==0 and row==0:case['negative_controls']=[{'shift':s,'rejected':True,'state':bits(16*128*128,True),'history':bits(3*6144,True)} for s in (-1,1)]
                cases.append(case)
        checkpoints.append({'trained_layer':layer,'status':'EXACT_CHECKPOINT_COMPARISON','lower_bound':-5.,'cases':cases,
                            'packed_first_seed':{'state':bits(16*128*128),'history':bits(3*6144)}})
    recurrence=[]
    for layer,dtype in sorted(check.RECURRENCES):
        rows=[dict(prefix=p,history_vs_exact_raw_window=bits(3*6144),
                   **{k:errors(16*128*128) for k in check.STATE_ERRORS},
                   **{k:errors(16*128) for k in check.OUTPUT_ERRORS}) for p in range(1,193)]
        ext=[dict(prefix=p,conv_extend_vs_update=bits(p*6144),conv_history_extend_vs_update=bits(3*6144),
                  **{k:errors(16*128*128 if k.startswith('state_') else p*16*128) for k in check.EXTEND_ERRORS}) for p in (1,64,65,192)]
        recurrence.append(dict(layer=layer,raw_gate_dtype=dtype,lower_bound=-5.,steps=192,canaries='PASS',raw_beta_controls=[-10,0,10],
                               QKV_input_scales=[.125,.5,1.,4.],initial_state_scale=32.,per_prefix=rows,extend_prefixes=ext,
                               gate_controls=[dict(intended_sigmoid_argument=x,achieved_min=x-.1,achieved_max=x+.1) for x in (-10,-2,0,2,10)],
                               conv_all_outputs_extend_vs_update=bits(192*6144),
                               output_generic_common_QKV_vs_FP64=errors(192*16*128),output_generic_own_conv_vs_common_QKV_FP64=errors(192*16*128)))
    return dict(status='SAME_ARITHMETIC_CHECKPOINT_EXACT_REFERENCE_ERRORS_REPORTED',runtime=check.RUNTIME,lower_bound=-5.,GPU_arch='gfx1151',
                memory={'final':{'max_allocated_bytes':755168256}},same_arithmetic_checkpoints=checkpoints,generic_reference_reports=recurrence)


class SavedOutputInterpretation(unittest.TestCase):
    def test_finite_nonzero_errors_are_preserved_without_equivalence_pass(self):
        result=check.inspect(report())
        self.assertEqual(result['coverage'],'COMPLETE',result['missing_or_invalid'])
        self.assertEqual(result['reported_positive_and_negative_comparison_finiteness'],'ALL_REPORTED_FINITE')
        self.assertEqual(result['same_arithmetic_checkpoint_bits'],'EXACT')
        self.assertEqual(result['numerical_equivalence'],'UNASSESSED')
        self.assertTrue(any(a['max_abs']==.25 for a in result['numerical_axes']))

    def test_exact_aggregate_cannot_hide_nonfinite_extend_error(self):
        data=report();value=data['generic_reference_reports'][0]['extend_prefixes'][2]['state_extend_vs_FP64']
        value.update(finite=False,max_abs=float('nan'),rms=float('nan'),relative_l2=float('nan'))
        result=check.inspect(data)
        self.assertEqual(result['coverage'],'COMPLETE')
        self.assertEqual(result['reported_positive_and_negative_comparison_finiteness'],'NONFINITE_OR_INVALID_REPORTED')
        self.assertEqual(result['same_arithmetic_checkpoint_bits'],'EXACT')
        self.assertTrue(result['overall_interpretation_requires_review'])
        self.assertTrue(any('.extend65.state_extend_vs_FP64' in s for s in result['nonfinite']))
        serialized=json.dumps(check.sanitize(result),allow_nan=False)
        self.assertIn('nan',serialized)
        self.assertEqual(json.loads(serialized)['numerical_equivalence'],'UNASSESSED')

    def test_identical_nonfinite_positive_checkpoint_is_not_an_expected_sentinel(self):
        data=report();value=data['same_arithmetic_checkpoints'][0]['cases'][0]['suffix_state']
        value.update(finite=False,different_bits=0,exact_bits=False,max_abs=float('nan'),rms=float('nan'))
        result=check.inspect(data)
        self.assertEqual(result['same_arithmetic_checkpoint_bits'],'UNQUALIFIED')
        self.assertTrue(any('suffix_state' in s for s in result['nonfinite']))

    def test_missing_generic_and_gate_dtype_coverage_fails_closed(self):
        data=report();data['generic_reference_reports'].pop()
        del data['generic_reference_reports'][0]['per_prefix'][0]['common_QKV_generic_state_vs_FP64']['finite']
        result=check.inspect(data)
        self.assertEqual(result['coverage'],'INCOMPLETE_OR_INVALID')
        self.assertTrue(any('gate-dtype coverage' in s for s in result['missing_or_invalid']))
        self.assertTrue(any('missing finite flag' in s for s in result['missing_or_invalid']))


if __name__=='__main__':unittest.main(verbosity=2)
