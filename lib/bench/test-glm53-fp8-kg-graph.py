"""CPU-only actual adapters, output guards, and timing prerequisite tests."""
import builtins
import importlib.util
import json
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

sys.dont_write_bytecode=True
HELPER=Path(__file__).with_name('glm53-fp8-kg-graph.py')
if not HELPER.exists(): HELPER=Path(__file__).with_name('remote-helper.py')
spec=importlib.util.spec_from_file_location('kg_graph_test',HELPER)
f=importlib.util.module_from_spec(spec);spec.loader.exec_module(f)


class RecordingKernel:
    def __init__(self):self.calls=[]
    def __getitem__(self,grid):
        def launch(*args,**kwargs):self.calls.append((grid,args,kwargs))
        return launch


class Offline(unittest.TestCase):
    def test_prepare_import_reference_checks_remain_torch_and_triton_free(self):
        original=builtins.__import__
        def guard(name,*args,**kwargs):
            if name.split('.')[0] in ('torch','triton'): raise AssertionError('Device import during source prepare')
            return original(name,*args,**kwargs)
        with tempfile.TemporaryDirectory() as tmp,patch('builtins.__import__',side_effect=guard):
            out=Path(tmp)/'fixture';plan=f.prepare(out)
            self.assertEqual(plan['numerics']['KG'],[16,8]);self.assertFalse(plan['numerics']['gather'])
            self.assertEqual(f.sha(out/'baseline.py'),f.BASELINE_SHA)
            self.assertEqual(f.cpu(plan,out)['paired_interpreter_cases'],44)
            self.assertFalse((out/'__pycache__').exists())
            with self.assertRaisesRegex(RuntimeError,'Fresh'): f.prepare(out)

    def test_same_original_kernel_adapter_changes_only_KG_argument(self):
        for k in (128,512,4096):
            source=RecordingKernel()
            args=[object() for _ in range(16)];args[8]=k;args[13]=2;args[14]=min(16,k//128)
            kwargs=dict(num_warps=4,num_stages=1)
            for kg in (16,8): f.KernelLane(source,kg)[(512,32)](*args,**kwargs)
            for lane,(grid,actual,opts) in zip((16,8),source.calls):
                self.assertEqual(grid,(512,32));self.assertEqual(opts,kwargs)
                self.assertEqual(actual[14],min(lane,k//128))
                self.assertEqual([x for i,x in enumerate(actual) if i!=14],[x for i,x in enumerate(args) if i!=14])

    def test_adapter_rejects_partial_groups_retile_and_launch_policy_changes(self):
        source=RecordingKernel();kernel=f.KernelLane(source,8)
        args=[None]*16;args[8]=4096;args[13]=2;args[14]=16
        for index,value in ((8,384),(8,4097),(13,4),(14,8)):
            bad=args.copy();bad[index]=value
            with self.assertRaises(RuntimeError):kernel[(512,8)](*bad,num_warps=4,num_stages=1)
        with self.assertRaises(RuntimeError):kernel[(512,8)](*args,num_warps=8,num_stages=1)
        self.assertEqual(source.calls,[])

    def test_scale_adapters_use_two_eight_groups_and_never_positive_gather(self):
        s=list(range(16));c=list(range(16));source=RecordingKernel()
        f.ScaleLane(source,8)[(1,)](s,c,16,True)
        self.assertEqual([r[1] for r in source.calls],[(s[:8],c[:8],8,False),(s[8:],c[8:],8,False)])
        source.calls.clear();f.ScaleLane(source,16)[(1,)](s,c,16,False)
        self.assertEqual(source.calls[0][1],(s,c,16,False))
        with self.assertRaises(RuntimeError):f.ScaleLane(source,8)[(2,)]

    def test_wrong_index_is_an_explicit_diagnostic_separate_from_positive_lanes(self):
        source=RecordingKernel();f.ScaleLane(source,8)[(1,)]([1],[0],16,True,True)
        self.assertEqual(source.calls[0][1][2:],(16,True,True))
        with self.assertRaises(RuntimeError):f.Lane(NS(),4)

    def evidence(self):
        rows=[]
        for kind,count in [('scale_edges',37),('projection',8),('graph_replay',2),('direct_full32_scale_edges',32),('direct_k4096_projection',12)]:
            rows += [dict(kind=kind,accepted=True,nan_payload_differing_elements=0,negative_group_order_rejected=kind=='direct_k4096_projection' and i<3) for i in range(count)]
        return dict(correctness=rows,wrong_index_rejected=True)

    def test_timing_requires_all91_cases_payload_bits_and_negative_controls(self):
        good=self.evidence();f.require_exactness(good)
        for change in ('missing','nan_payload','rejected','wrongindex','negative','kind'):
            bad=json.loads(json.dumps(good))
            if change=='missing':bad['correctness'].pop()
            elif change=='nan_payload':bad['correctness'][0]['nan_payload_differing_elements']=1
            elif change=='rejected':bad['correctness'][0]['accepted']=False
            elif change=='wrongindex':bad['wrong_index_rejected']=False
            elif change=='negative':bad['correctness'][-12]['negative_group_order_rejected']=False
            else:bad['correctness'][0]['kind']='unknown'
            with self.assertRaises(RuntimeError):f.require_exactness(bad)

    def test_scope_and_geometry_tampering_fail_closed(self):
        with tempfile.TemporaryDirectory() as tmp:
            out=Path(tmp)/'fixture';plan=f.prepare(out)
            for category,key,value in [('numerics','gather',True),('numerics','KG',[16,4]),('timing','rows',[16]),('bounds','max_reserved_bytes_exclusive',2<<30)]:
                bad=json.loads(json.dumps(plan));bad[category][key]=value
                with self.assertRaises(RuntimeError):f.verify(bad,out)
            (out/'baseline.py').write_text('CPU corrupt source')
            with self.assertRaises(RuntimeError):f.verify(plan,out)

    def test_output_existing_symlink_ancestor_and_protected_trees_are_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);exists=root/'exists';exists.write_text('keep');link=root/'link';link.symlink_to(exists)
            dangling=root/'dangling';dangling.symlink_to(root/'absent');directory=root/'dir';directory.mkdir()
            alias=root/'alias';alias.symlink_to(directory,target_is_directory=True)
            sealed=root/'sealed';sealed.mkdir();(sealed/'manifest.json').write_text('{}')
            own=root/'own';own.mkdir()
            for path in (exists,link,dangling,alias/'new',sealed/'new',f.ORIGIN/'new',f.OFFLINE/'new',Path('/nix/store/new')):
                with self.assertRaises(RuntimeError):f.fresh_output(path)
            with self.assertRaises(RuntimeError):f.fresh_output(own/'new',own)
            self.assertEqual(exists.read_text(),'keep')
            self.assertEqual(f.fresh_output(root/'fresh'),root/'fresh')

    def test_exclusive_fresh_writes_and_atom_reject_symlink_without_overwriting_target(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);target=root/'receipt.json';f.fresh_json(target,{'a':1})
            with self.assertRaises(FileExistsError):f.fresh_json(target,{'a':2})
            link=root/'symlink.json';link.symlink_to(target)
            with self.assertRaises(RuntimeError):f.atom(link,{'a':3})
            self.assertEqual(json.loads(target.read_text()),{'a':1})
            f.atom(target,{'a':4});self.assertEqual(json.loads(target.read_text()),{'a':4})
            self.assertEqual(set(root.iterdir()),{target,link})

    def test_run_refuses_existing_or_symlink_sidecars_before_source_import_or_GPU(self):
        for name in ('progress.json','progress.jsonl','failure.json','gpu.json.tmp','progress.json.tmp','failure.json.tmp'):
            for symlink in (False,True):
                with tempfile.TemporaryDirectory() as tmp:
                    root=Path(tmp);sidecar=root/name
                    if symlink:sidecar.symlink_to(root/'absent')
                    else:sidecar.write_text('CPU preserved diagnostic')
                    with patch.object(f,'verify',side_effect=AssertionError('Source verify should not run')) as verify:
                        with self.assertRaises(RuntimeError):f.run({},root/'bundle',root/'gpu.json')
                        verify.assert_not_called()
                    self.assertFalse((root/'gpu.json').exists())
                    if not symlink:self.assertEqual(sidecar.read_text(),'CPU preserved diagnostic')
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(RuntimeError):f.run_outputs(Path(tmp)/'progress.json',Path(tmp)/'bundle')

    def test_IR_audit_rejects_reversed_gather_and_broken_accumulator_chain(self):
        path=Path(__file__).with_name('experiments')/'glm53-fp8-kg-audit.py'
        if not path.exists():path=Path(__file__).with_name('kg-ir-audit.py')
        audit=f.load(path,'kg_ir_test')
        ir=(f.OFFLINE/'kg8.ttgir').read_text();audit.ir_contract(ir,8)
        wrong=ir.replace('dense<0> : tensor<2x1xi32, #blocked>','dense<1> : tensor<2x1xi32, #blocked>',1)
        with self.assertRaisesRegex(AssertionError,'gather order'):audit.ir_contract(wrong,8)
        import re
        add=re.search(r'(%acc_\d+) = arith.addf (%acc_\d+), %acc_\d+ : tensor<2xf32, #linear>',ir)
        wrong=ir.replace(add[0],add[0].replace(add[2],add[1]),1)
        with self.assertRaises(AssertionError):audit.ir_contract(wrong,8)

if __name__=='__main__':unittest.main(verbosity=2)
