"""Actual-source/saved-IR mutations; no compiler, Torch, Triton or device calls."""
import importlib.util,json,pathlib,sys,types,unittest
sys.dont_write_bytecode=True
HERE=pathlib.Path(__file__).parent
def load(path,name):
    spec=importlib.util.spec_from_file_location(name,path);module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);return module
a=load(HERE/'audit-fp8-route-transpose-offline.py','transpose_audit')
c=load(HERE/'glm53-fp8-route-transpose-contract.py','transpose_contract')
compiler=load(HERE/'glm53-fp8-route-transpose-offline.py','transpose_compile_contract')
P=pathlib.Path('/mnt/Home/src/nixos-config/artifacts/glm53-campaign/prefill/codex/fp8-route-transpose-offline-v1')
ORIGINAL=(P/'baseline.py').read_text();CANDIDATE=(P/'transposed.py').read_text()

class OfflineOnly(unittest.TestCase):
    def test_actual_complete_saved_audit_reproduces(self):
        report=a.audit(P)
        expected=(HERE.parent/'results/glm53-fp8-route-transpose-offline-feasibility.json').read_text()
        self.assertEqual(json.dumps(report,indent=2,allow_nan=False)+'\n',expected)
        self.assertFalse(report['GPU_initialized']);self.assertFalse(report['Triton_driver_selected'])
        self.assertEqual([r['compiler']['NumVgprs'] for r in report['records']],[102,102])
        self.assertEqual([r['compiler']['TotalNumSgprs'] for r in report['records']],[54,52])
        self.assertEqual([r['dynamic_shared_bytes'] for r in report['records']],[128,128])
        self.assertNotIn('torch',sys.modules);self.assertNotIn('triton',sys.modules)

    def test_actual_source_is_only_two_axis_integer_changes(self):
        self.assertEqual(c.source_contract(ORIGINAL,CANDIDATE)['status'],'EXACT_TWO_AXIS_SOURCE_CHANGE_ONLY')
        for mutation in ('route_axis','row_axis','decoder','scale_order','group_width','pointer','skip','extra_source'):
            text=CANDIDATE
            if mutation=='route_axis':text=text.replace('route = tl.program_id(0)','route = tl.program_id(1)')
            elif mutation=='row_axis':text=text.replace('rows = tl.program_id(1)','rows = tl.program_id(0)')
            elif mutation=='decoder':text=text.replace('0x7FC00000','0x7F800000')
            elif mutation=='scale_order':text=text.replace('dot * (scale_a * scale_b)','(dot * scale_a) * scale_b')
            elif mutation=='group_width':text=text.replace('tl.static_range(KG)','tl.static_range(KG - 1)')
            elif mutation=='pointer':text=text.replace('C + route * N + rows','C + (route + 1) * N + rows')
            elif mutation=='skip':text=text.replace('expert < 0','expert <= 0')
            else:text+='\n'
            with self.subTest(mutation=mutation),self.assertRaises(ValueError):c.source_contract(ORIGINAL,text)

    def test_route_address_workgroup_bijection_all_declared_geometries(self):
        for n in (128,256,1024,4096):
            for m in (1,2,4,8):
                row=c.mapping_contract(n,m*8)
                self.assertEqual(row['baseline_grid'],[n//2,m*8]);self.assertEqual(row['candidate_grid'],[m*8,n//2])
                self.assertEqual(row['output_elements'],n*m*8);self.assertTrue(row['disjoint_output_addresses'])
        for n,routes in ((0,8),(129,8),(128,0),(128,True),(128.0,8)):
            with self.subTest(n=n,routes=routes),self.assertRaises(ValueError):c.mapping_contract(n,routes)

    def test_complete_MLIR_normalization_does_not_allow_arithmetic_or_pointer_changes(self):
        for stage in ('ttir','ttgir'):
            original=(P/('baseline.'+stage)).read_text();candidate=(P/('transposed.'+stage)).read_text()
            a.matching_IR(original,candidate,P,stage)
            for mutation in ('axis','arith','pointer'):
                if mutation=='axis':changed=candidate.replace('tt.get_program_id x','tt.get_program_id y',1)
                elif mutation=='arith':changed=candidate.replace('arith.addf','arith.subf',1)
                else:changed=candidate.replace('%route =','%route_WRONG =',1)
                with self.subTest(stage=stage,mutation=mutation),self.assertRaises(ValueError):a.matching_IR(original,changed,P,stage)

    def test_complete_LLVM_normalization_does_not_mask_arithmetic_or_lane_changes(self):
        original=(P/'baseline.llir').read_text();candidate=(P/'transposed.llir').read_text()
        a.matching_IR(original,candidate,P,'llir')
        for changed in (candidate.replace('fmul float','fadd float',1),candidate.replace('workitem.id.x','workitem.id.y'),candidate.replace('workgroup.id.x','workgroup.id.z',1)):
            with self.assertRaises(ValueError):a.matching_IR(original,changed,P,'llir')

    def test_dot128_group_and_spill_contracts_still_apply(self):
        prior=a.load(HERE/'audit-fp8-blockn-offline.py','transpose_saved_prior')
        ir=(P/'transposed.ttgir').read_text();ll=(P/'transposed.llir').read_text();isa=(P/'transposed.s').read_text()
        self.assertEqual(prior.ir_contract(ir,2)['group_order'],list(range(32)))
        self.assertEqual(prior.llvm_contract(ll,2)['adds_per_dot'],7)
        self.assertEqual(prior.isa_contract(isa,2)['main_body']['scratch_instructions'],0)
        with self.assertRaises(ValueError):prior.ir_contract(ir.replace('step %c16_i32','step %c8_i32'),2)
        with self.assertRaises(ValueError):prior.llvm_contract(ll.replace('fmul float','fmul fast float',1),2)

    def test_GPU_initialization_and_lazy_driver_access_are_forbidden(self):
        class Config:
            _active=None;_default=None
            @property
            def active(self):raise AssertionError('Native driver selection must never be reached')
            @property
            def default(self):raise AssertionError('Native driver selection must never be reached')
        obj=Config();compiler.forbid_driver(obj)
        with self.assertRaises(RuntimeError):obj.active
        with self.assertRaises(RuntimeError):obj.default
        self.assertIsNone(obj._active);self.assertIsNone(obj._default)
        obj._active='previously selected'
        with self.assertRaises(RuntimeError):compiler.forbid_driver(obj)
        prior=a.load(HERE/'glm53-fp8-blockn-offline.py','transpose_GPU_forbidden_probe')
        torch=types.SimpleNamespace(cuda=types.SimpleNamespace(is_initialized=lambda:False))
        prior.forbid_gpu(torch)
        for name in ('init','_lazy_init','set_device','is_available'):
            with self.subTest(name=name),self.assertRaises(RuntimeError):getattr(torch.cuda,name)()

if __name__=='__main__':unittest.main(verbosity=2)
