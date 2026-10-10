"""CPU-only source/adapters, actual reused launch, gates, and fresh outputs."""
import ast
import builtins
import contextlib
import copy
import importlib.util
import io
import json
from pathlib import Path
import subprocess
import struct
import sys
import tempfile
from types import SimpleNamespace as NS
import unittest
from unittest.mock import Mock,patch
sys.dont_write_bytecode=True
HELPER=Path(__file__).with_name('glm53-fp8-route-transpose-graph.py')
if not HELPER.exists():HELPER=Path(__file__).with_name('remote-helper.py')
spec=importlib.util.spec_from_file_location('transpose_graph_test',HELPER)
f=importlib.util.module_from_spec(spec);spec.loader.exec_module(f)


class RecordingKernel:
    def __init__(self):self.calls=[]
    def __getitem__(self,grid):
        def launch(*args,**kwargs):
            self.calls.append((grid,args,kwargs))
            return NS(metadata=NS(shared=128)) if len(args)==16 else None
        return launch


class Tensor:
    def __init__(self,shape=(),strides=()):self.shape=shape;self.strides=strides
    def numel(self):
        value=1
        for size in self.shape:value*=size
        return value
    def stride(self,axis):return self.strides[axis]


def original_launch():
    # Execute the pinned native.correctness's actual nested caller rather than
    # copying its BN/grid formulas into a new test implementation.
    path=f.ORIGIN/'native-v5-helper.py'
    if f.sha(path)!='5c4219338680d4880fa64fa7a73b48d2743ee6582e61745afa3d190dd6a30821':
        raise AssertionError('Pinned actual numerical launch source changed')
    tree=ast.parse(path.read_text())
    correctness=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='correctness')
    launch=next(n for n in correctness.body if isinstance(n,ast.FunctionDef) and n.name=='launch')
    namespace={};exec(compile(ast.Module(body=[launch],type_ignores=[]),str(path),'exec'),namespace)
    return namespace['launch']


def evidence():
    # Saved BN component fields supply identities for CPU gate-contract tests.
    # Only report labels change; this is NOT native transpose numerical evidence.
    saved=json.loads((f.G/'runs/codex-fp8-blockn-graph-v1/gpu.json').read_text())
    report={k:saved[k] for k in ('correctness','wrong_index_rejected')}
    for row in report['correctness']:
        if row['kind'] in ('direct_k4096_projection','full_gate_up_geometry'):row['BLOCK_N']=[2,2]
    report['CPU_FAKE_ONLY']=True
    return report


class Offline(unittest.TestCase):
    def test_prepare_cpu_and_import_never_import_torch_or_triton(self):
        original=builtins.__import__
        def guard(name,*args,**kwargs):
            if name.split('.')[0] in ('torch','triton'):raise AssertionError('Device import during CPU/source check')
            return original(name,*args,**kwargs)
        with tempfile.TemporaryDirectory() as tmp,patch('builtins.__import__',side_effect=guard):
            bundle=Path(tmp)/'unsealed-temporary-source';plan=f.prepare(bundle)
            self.assertEqual(plan['numerics']['KG'],[16,16]);self.assertEqual(plan['numerics']['BLOCK_N'],[2,2]);self.assertEqual(plan['program_ID_axes'],dict(route=[1,0],N=[0,1]))
            self.assertFalse(plan['numerics']['gather']);self.assertFalse((bundle/'manifest.json').exists())
            self.assertEqual(f.cpu(plan,bundle)['native_direct_cases_required'],95)
            self.assertEqual(f.sha(bundle/'baseline.py'),f.BASELINE_SHA)
            for before,after in f.COPIES.items():self.assertEqual(f.sha(bundle/after),f.sha(f.ORIGIN/before))
            self.assertFalse((bundle/'__pycache__').exists())
            with self.assertRaisesRegex(RuntimeError,'Fresh'):f.prepare(bundle)

    def test_actual_legacy_numerical_launch_transposes_candidate_and_changes_only_grid(self):
        launch=original_launch();source=RecordingKernel();original=NS(_gfx1151_fp8_moe_gemv=source,scale_probe=RecordingKernel())
        # Include all native K extents plus actual captured gate/up N1024,
        # M1/2/4/8 and both MUL_ROUTE input-row conventions.
        for n,k,m,topk,mul,skip in [(n,k,2,2,mul,skip) for n in (128,256) for k in (128,512,4096)
                                   for mul,skip in ((False,False),(True,False),(False,True))]+[(1024,4096,m,8,False,False) for m in (1,2,4,8)]:
            ids=Tensor((m,topk));a=object();w=Tensor((64,n,k));c=object();scales=Tensor((m,k//128),(k//64,2));ws=object();routes=object()
            modules=[f.Lane(original,axis) for axis in (1,0)]
            for module in modules:launch(module,a,w,c,scales,ws,ids,routes,1 if mul else topk,mul,skip)
            left,right=source.calls[-2:]
            self.assertEqual([call[0] for call in (left,right)],[(n//2,m*topk),(m*topk,n//2)])
            self.assertEqual(left[1][13],2);self.assertEqual(right[1][13],2)
            self.assertEqual(left[1][14],min(16,k//128));self.assertEqual(right[1][14],left[1][14])
            self.assertEqual(left[2],dict(num_warps=4,num_stages=1));self.assertEqual(right[2],left[2])
            self.assertEqual(left[1],right[1])
            for call in (left,right):
                self.assertIs(call[1][0],a);self.assertIs(call[1][1],w);self.assertIs(call[1][2],c)
                self.assertIs(call[1][3],scales);self.assertIs(call[1][4],ws);self.assertIs(call[1][5],ids);self.assertIs(call[1][6],routes)

    def test_actual_program_ID_expressions_match_adapter_route_column_and_output_addresses(self):
        # Execute the actual source's route/expert/rows/a_row expressions and
        # output address AST. No numerical recurrence or reduction is mirrored.
        class Vec(tuple):
            def __radd__(self,value):return Vec(value+x for x in self)
        class Ids:
            def __add__(self,index):return index
        def source_addresses(text,coordinates,n,topk):
            kernel=next(node for node in ast.parse(text).body if isinstance(node,ast.FunctionDef) and node.name=='_gfx1151_fp8_moe_gemv')
            prefix=kernel.body[:3]
            arow=next(node for node in kernel.body if isinstance(node,ast.Assign) and isinstance(node.targets[0],ast.Name) and node.targets[0].id=='a_row')
            stores=[node for node in ast.walk(kernel) if isinstance(node,ast.Call) and isinstance(node.func,ast.Attribute) and node.func.attr=='store']
            tl=NS(program_id=lambda axis:coordinates[axis],arange=lambda lo,hi:Vec(range(lo,hi)),load=lambda index:index%64)
            ns=dict(tl=tl,Ids=Ids(),C=0,N=n,TOP_K=topk,BLOCK_N=2)
            exec(compile(ast.Module(body=[*prefix,arow],type_ignores=[]),'actual-route-source','exec'),ns)
            outputs=[tuple(eval(compile(ast.Expression(node.args[0]),'actual-output-address','eval'),ns)) for node in stores]
            return ns['route'],ns['expert'],ns['a_row'],tuple(ns['rows']),outputs
        baseline=(f.ORIGIN/'baseline.py').read_text();candidate=f.TRANSPOSED.read_text()
        f.load(f.CONTRACT,'transpose_AST_address_contract').source_contract(baseline,candidate)
        launch=original_launch();source=RecordingKernel();module=NS(_gfx1151_fp8_moe_gemv=source,scale_probe=RecordingKernel())
        for n,m in ((128,1),(1024,4),(1024,8),(4096,8)):
            routes=m*8
            for axis in (1,0):
                launch(f.Lane(module,axis),object(),Tensor((64,n,4096)),object(),Tensor((m,32),(64,2)),object(),Tensor((m,8)),object(),8)
            self.assertEqual([call[0] for call in source.calls[-2:]],[(n//2,routes),(routes,n//2)])
            tiles={0,n//2-1}|({63,64} if n>128 else set())
            for route in (0,2,routes-1):
                for tile in tiles:
                    left=source_addresses(baseline,(tile,route),n,8)
                    right=source_addresses(candidate,(route,tile),n,8)
                    self.assertEqual(left,right)
                    self.assertEqual(left[:3],(route,route%64,route//8))
                    self.assertEqual(left[3],(2*tile,2*tile+1))
                    self.assertEqual(left[4],[(route*n+2*tile,route*n+2*tile+1)]*2)
            # Changing the grid alone is wrong: the unchanged source reads the
            # physical N coordinate as its route and writes a different row.
            self.assertNotEqual(source_addresses(baseline,(2,3),n,8),source_addresses(candidate,(2,3),n,8))

    def test_adapter_rejects_bad_dimensions_legacy_BN_KG_grid_or_launch(self):
        source=RecordingKernel();kernel=f.KernelLane(source,0)
        args=[object() for _ in range(16)];args[5]=Tensor((2,8));args[7:16]=[1024,4096,64,2,8,False,2,16,False]
        for index,value in ((7,130),(7,0),(7,1024.),(8,4096.),(8,384),(13,4),(13,2.),(14,8),(14,16.),(11,0),(12,1),(15,1)):
            bad=args.copy();bad[index]=value
            with self.assertRaises(RuntimeError):kernel[(512,16)](*bad,num_warps=4,num_stages=1)
        for grid in ((256,16),(512,8),(512,16,1)):
            with self.assertRaises(RuntimeError):kernel[grid](*args,num_warps=4,num_stages=1)
        with self.assertRaises(RuntimeError):kernel[(512,16)](*args,num_warps=8,num_stages=1)
        with self.assertRaises(RuntimeError):kernel[(512,16)](*args[:-1],num_warps=4,num_stages=1)
        with self.assertRaises(RuntimeError):f.KernelLane(source,8)
        self.assertEqual(source.calls,[])

    def test_gate_up_compiled_metadata_is_checked_and_actual_pinned_backend_packs_it(self):
        source=RecordingKernel();original=NS(_gfx1151_fp8_moe_gemv=source,scale_probe=RecordingKernel())
        module=f.Lane(original,0);launch=original_launch()
        launch(module,object(),Tensor((64,1024,4096)),object(),Tensor((4,32),(64,2)),object(),Tensor((4,8)),object(),8)
        self.assertEqual(module._gfx1151_fp8_moe_gemv.receipt()[0]['compiled_shared_bytes'],128)
        class WrongShared:
            def __getitem__(self,grid):return lambda *a,**k:NS(metadata=NS(shared=256))
        wrong=f.Lane(NS(_gfx1151_fp8_moe_gemv=WrongShared(),scale_probe=RecordingKernel()),0)
        with self.assertRaisesRegex(RuntimeError,'compiled shared-memory'):
            launch(wrong,object(),Tensor((64,1024,4096)),object(),Tensor((4,32),(64,2)),object(),Tensor((4,8)),object(),8)
        root=Path('/nix/store/78y0gd6mgfzi329mpqjm85j6qdawdal7-python3.13-therock-python-wheels-gfx1151-10.0.0/lib/python3.13/site-packages/triton')
        path=root/'backends/amd/compiler.py';tree=ast.parse(path.read_text())
        backend=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=='HIPBackend')
        pack=next(n for n in backend.body if isinstance(n,ast.FunctionDef) and n.name=='pack_metadata')
        namespace={};exec(compile(ast.Module(body=[pack],type_ignores=[]),str(path),'exec'),namespace)
        for shared in (128,256):self.assertEqual(namespace['pack_metadata'](None,NS(num_warps=4,num_ctas=1,shared=shared)),(4,1,shared))
        calls=[n for n in ast.walk(ast.parse((root/'runtime/jit.py').read_text())) if isinstance(n,ast.Call) and isinstance(n.func,ast.Attribute) and ast.unparse(n.func)=='kernel.run']
        self.assertEqual(len(calls),1);self.assertEqual(ast.unparse(calls[0].args[5]),'kernel.packed_metadata')

    def test_full_geometry_power_of_two_reference_distinguishes_row_and_order_negatives(self):
        f32=lambda x:struct.unpack('f',struct.pack('f',x))[0]
        for e in range(64):
            factors=[(1<<(e%4))*(1<<row) for row in range(8)]
            for factor in factors:
                large=f32(128*f32(factor*(2**17)));small=f32(128*f32(factor/128))
                self.assertEqual(f32(f32(large-large)+small),factor)
                self.assertEqual(f32(f32(large+small)-large),0)
            self.assertTrue(all(a!=b for a,b in zip(factors,factors[-1:]+factors[:-1])))

    def modules_with_dispatch(self):
        source=RecordingKernel();original=NS(_gfx1151_fp8_moe_gemv=source,scale_probe=RecordingKernel())
        modules=[f.Lane(original,axis) for axis in (1,0)];launch=original_launch()
        for module in modules:
            for k in (128,512,4096):launch(module,object(),Tensor((2,128,k)),object(),Tensor((2,k//128),(k//64,2)),object(),Tensor((2,2)),object(),2)
            for m in (4,8):launch(module,object(),Tensor((64,1024,4096)),object(),Tensor((m,32),(64,2)),object(),Tensor((m,8)),object(),8)
        return modules

    def test_dispatch_receipts_require_actual_transposed_candidate_and_full_K_coverage(self):
        modules=self.modules_with_dispatch();receipt=f.dispatch_receipts(modules)
        self.assertEqual({row['BLOCK_N'] for row in receipt[1]},{2});self.assertEqual({row['route_axis'] for row in receipt[1]},{0})
        self.assertEqual({row['KG'] for row in receipt[1]},{1,4,16})
        for mutate in ('BN','grid','KG','shared','missingK','empty','order'):
            changed=copy.deepcopy(receipt)
            if mutate=='BN':changed[1][0]['BLOCK_N']=4
            elif mutate=='grid':changed[1][0]['dispatched_grid'][0]*=2
            elif mutate=='KG':changed[1][-1]['KG']=8
            elif mutate=='shared':changed[1][-1]['compiled_shared_bytes']=256
            elif mutate=='missingK':changed[1].pop()
            elif mutate=='empty':changed[1]=[]
            fake=[NS(block_n=2,route_axis=axis,_gfx1151_fp8_moe_gemv=NS(receipt=lambda rows=rows:rows)) for axis,rows in zip((1,0),changed)]
            if mutate=='order':fake.reverse()
            with self.assertRaises(RuntimeError):f.dispatch_receipts(fake)

    def test_scales_same_masked_sum_and_KG_in_both_lanes_wrong_index_is_separate(self):
        source=RecordingKernel();scale=f.ScaleLane(source)
        for kg in (1,2,4,8,16):
            s=list(range(kg));dst=list(range(kg))
            for legacy_gather in (False,True):scale[(1,)](s,dst,kg,legacy_gather)
            self.assertEqual(source.calls[-2][1],(s,dst,kg,False));self.assertEqual(source.calls[-1][1],(s,dst,kg,False))
        scale[(1,)]([1],[0],16,True,True);self.assertEqual(source.calls[-1][1][2:],(16,True,True))
        with self.assertRaises(RuntimeError):scale[(2,)]
        with self.assertRaises(RuntimeError):scale[(1,)]([],[],32,False)

    def test_exactness_gate_checks_actual_identities_bits_payloads_canaries_replay_and_negatives(self):
        good=evidence();f.require_exactness(good)
        for mutate in ('missing','duplicatedID','payload','position','bits','bitcount','accepted','missingAccepted','wrongIndex','canary','invalidRow','replayInput','replayScale','groupNegative','KG','BN','scaleStride','referenceFinite','gateupIndex','gateupGroup','gateupRepeat'):
            bad=copy.deepcopy(good);rows=bad['correctness']
            projection=next(r for r in rows if r['kind']=='projection')
            replay=next(r for r in rows if r['kind']=='graph_replay')
            direct=next(r for r in rows if r['kind']=='direct_k4096_projection' and r['name']=='cancel_group_order')
            if mutate=='missing':rows.pop()
            elif mutate=='duplicatedID':rows[1]=copy.deepcopy(rows[0])
            elif mutate=='payload':rows[0]['nan_payload_differing_elements']=1
            elif mutate=='position':rows[0]['nan_positions_exact']=False
            elif mutate=='bits':rows[0]['non_nan_bits_exact']=False
            elif mutate=='bitcount':rows[0]['non_nan_differing_elements']=1
            elif mutate=='accepted':rows[0]['accepted']=False
            elif mutate=='missingAccepted':rows[0].pop('accepted')
            elif mutate=='wrongIndex':bad['wrong_index_rejected']=False
            elif mutate=='canary':projection['canaries_exact']=False
            elif mutate=='invalidRow':projection['invalid_rows_zero']=False
            elif mutate=='replayInput':replay['changed_inputs']=False
            elif mutate=='replayScale':replay['changed_scales']=False
            elif mutate=='groupNegative':direct['negative_group_order_rejected']=False
            elif mutate=='KG':direct['KG']=[16,8]
            elif mutate=='BN':direct['BLOCK_N']=[2,4]
            elif mutate=='scaleStride':direct['activation_scale_strides']=[32,1]
            elif mutate=='referenceFinite':next(r for r in rows if 'fp64_reference' in r)['fp64_reference']['finite']=False
            elif mutate=='gateupIndex':rows[-1]['negative_weight_scale_row_index_rejected']=False
            elif mutate=='gateupGroup':rows[-1]['negative_group_order_rejected']=False
            else:rows[-1]['repeated_scalar_wrong_index_rejected']-=1
            with self.assertRaises(RuntimeError,msg=mutate):f.require_exactness(bad)

    def test_actual_run_never_reaches_timer_without_numerical_and_dispatch_gates(self):
        # Actual runner, fake CPU modules/initialization, real Progress. A timer
        # sentinel ends the positive route before any graph/tensor work.
        class TimerReached(Exception):pass
        original_native=f.load(f.ORIGIN/'native-v5-helper.py','transpose_progress_cpu')
        original=NS(_gfx1151_fp8_moe_gemv=RecordingKernel(),scale_probe=RecordingKernel())
        launch=original_launch()
        for mutate in ('none','bits','BN','missingDispatch'):
            good=evidence()
            if mutate=='bits':good['correctness'][0]['non_nan_bits_exact']=False
            if mutate=='BN':next(r for r in good['correctness'] if r['kind']=='direct_k4096_projection')['BLOCK_N']=[2,4]
            def correctness(torch,modules,report,progress,out):
                report.update(copy.deepcopy(good))
                if mutate!='missingDispatch':
                    for module in modules:
                        for k in (128,512,4096):launch(module,object(),Tensor((2,128,k)),object(),Tensor((2,k//128),(k//64,2)),object(),Tensor((2,2)),object(),2)
                        for m in (4,8):launch(module,object(),Tensor((64,1024,4096)),object(),Tensor((m,32),(64,2)),object(),Tensor((m,8)),object(),8)
                return launch
            timer=Mock(side_effect=TimerReached('CPU-only timer boundary'))
            graph=NS(atom=None,graph_timings=timer,error_receipt=lambda error:dict(status='ERROR'),Unsupported=type('Unsupported',(Exception,),{}))
            native=NS(atom=None,Progress=original_native.Progress,initialize=lambda torch:'gfx1151',check_memory=lambda torch:{},load=lambda *args:original,correctness=correctness)
            torch=NS(manual_seed=lambda seed:None,cuda=NS(is_initialized=lambda:False))
            with tempfile.TemporaryDirectory() as tmp,patch.object(f,'verify'),patch.object(f,'load',side_effect=[graph,native]),patch.object(f,'direct_checks'),patch.object(f,'gate_up_checks'),\
                 patch.dict(sys.modules,torch=torch),patch.object(f.faulthandler,'dump_traceback_later'),patch.object(f.faulthandler,'cancel_dump_traceback_later'),contextlib.redirect_stdout(io.StringIO()):
                out=Path(tmp)/'gpu.json'
                with self.assertRaises(TimerReached if mutate=='none' else RuntimeError):f.run({'scope':'CPU-fake-only'},Path(tmp)/'bundle',out)
                self.assertEqual(timer.call_count,int(mutate=='none'))

    def test_reused_fullK_numerical_code_changes_only_the_lane_labels(self):
        def segment(path,name):
            text=path.read_text();node=next(n for n in ast.parse(text).body if isinstance(n,ast.FunctionDef) and n.name==name)
            return ast.get_source_segment(text,node)
        old=segment(f.ORIGIN/'remote-helper.py','direct_checks')
        new=segment(HELPER,'direct_checks')
        self.assertEqual(new,old.replace('BLOCK_N=[2,4]','BLOCK_N=[2,2]'))
        text=HELPER.read_text();self.assertNotIn("native.load(bundle/'candidate.py'",text)
        self.assertLess(text.index('require_exactness(report);'),text.index('graph.graph_timings('))

    def test_plan_geometry_scope_source_and_feasibility_tampering_fail_closed(self):
        with tempfile.TemporaryDirectory() as tmp:
            bundle=Path(tmp)/'unsealed-temporary-source';plan=f.prepare(bundle)
            for category,key,value in [('numerics','gather',True),('numerics','KG',[16,8]),('numerics','BLOCK_N',[2,4]),('timing','rows',[16]),('events','external',False),('bounds','max_reserved_bytes_exclusive',2<<30)]:
                bad=copy.deepcopy(plan);bad[category][key]=value
                with self.assertRaises(RuntimeError):f.verify(bad,bundle)
            bad=copy.deepcopy(plan);bad['feasibility_sha256']='0'*64
            with self.assertRaises(RuntimeError):f.verify(bad,bundle)
            for axes in (dict(route=[0,1],N=[1,0]),dict(route=[True,0],N=[0,1])):
                bad=copy.deepcopy(plan);bad['program_ID_axes']=axes
                with self.assertRaises(RuntimeError):f.verify(bad,bundle)
            text=(bundle/'transposed.py').read_text()
            (bundle/'transposed.py').write_text(text.replace('acc += dot * (scale_a * scale_b)','acc += (dot * scale_a) * scale_b'))
            with self.assertRaises(RuntimeError):f.verify(plan,bundle)
            (bundle/'baseline.py').write_text('CPU source corruption')
            with self.assertRaises(RuntimeError):f.verify(plan,bundle)

    def test_output_guards_reject_symlinks_existing_ancestors_protected_sealed_and_own_paths(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);exists=root/'exists';exists.write_text('keep');dangling=root/'dangling';dangling.symlink_to(root/'absent')
            directory=root/'dir';directory.mkdir();alias=root/'alias';alias.symlink_to(directory,target_is_directory=True)
            sealed=root/'sealed';sealed.mkdir();(sealed/'manifest.json').write_text('{}')
            own=root/'own';own.mkdir()
            for path in (exists,dangling,alias/'new',sealed/'new',f.ORIGIN/'new',f.OFFLINE/'new',Path('/nix/store/new'),root/'dir/../new'):
                with self.assertRaises(RuntimeError):f.fresh_output(path)
            with self.assertRaises(RuntimeError):f.fresh_output(own/'new',own)
            self.assertEqual(exists.read_text(),'keep');self.assertEqual(f.fresh_output(root/'fresh'),root/'fresh')

    def test_run_sidecars_all_fresh_before_source_or_device_import(self):
        for name in ('progress.json','progress.jsonl','failure.json','gpu.json.tmp','progress.json.tmp','failure.json.tmp'):
            for symlink in (False,True):
                with tempfile.TemporaryDirectory() as tmp:
                    root=Path(tmp);path=root/name
                    if symlink:path.symlink_to(root/'absent')
                    else:path.write_text('CPU preserved sidecar')
                    with patch.object(f,'verify',side_effect=AssertionError('Gate order')) as verify:
                        with self.assertRaises(RuntimeError):f.run({},root/'bundle',root/'gpu.json')
                        verify.assert_not_called()
                    self.assertFalse((root/'gpu.json').exists())
                    if not symlink:self.assertEqual(path.read_text(),'CPU preserved sidecar')
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(RuntimeError):f.run_outputs(Path(tmp)/'progress.json',Path(tmp)/'bundle')

    def test_exclusive_writes_and_unique_atom_temp_do_not_follow_symlinks(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);target=root/'receipt';f.fresh_json(target,dict(a=1))
            with self.assertRaises(FileExistsError):f.fresh_json(target,dict(a=2))
            link=root/'alias';link.symlink_to(target)
            with self.assertRaises(RuntimeError):f.atom(link,dict(a=3))
            self.assertEqual(json.loads(target.read_text()),dict(a=1))
            f.atom(target,dict(a=4));self.assertEqual(json.loads(target.read_text()),dict(a=4))
            self.assertEqual(set(root.iterdir()),{target,link})

    def test_run_cli_requires_marker_and_has_no_tolerance_or_retile_override(self):
        for args in [('run','--plan','none','--out','none'),('run','--campaign-lock-held','--plan','none','--out','none','--atol','1'),('run','--campaign-lock-held','--plan','none','--out','none','--block-n','2')]:
            result=subprocess.run([sys.executable,str(HELPER),*args],capture_output=True,text=True,timeout=5)
            self.assertEqual(result.returncode,2)


if __name__=='__main__':unittest.main(verbosity=2)
