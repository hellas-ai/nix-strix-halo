"""Mutate actual saved compiler IR in memory; no Torch/Triton/GPU imports."""
import importlib.util,json,pathlib,re,shutil,sys,tempfile,unittest
sys.dont_write_bytecode=True
HERE=pathlib.Path(__file__).parent
spec=importlib.util.spec_from_file_location('blockn_offline_audit',HERE/'audit-fp8-blockn-offline.py')
a=importlib.util.module_from_spec(spec);spec.loader.exec_module(a)
P=pathlib.Path('/mnt/Home/src/nixos-config/artifacts/glm53-campaign/prefill/codex/fp8-blockn-offline-v2')

class Offline(unittest.TestCase):
    def test_actual_saved_contracts_and_resource_receipt_reproducible(self):
        report=a.audit(P);self.assertEqual(report,a.audit(P))
        self.assertFalse(report['GPU_initialized'])
        self.assertEqual([r['compiler']['NumVgprs'] for r in report['records']],[88,102,127,220])
        self.assertEqual([r['dynamic_shared_bytes'] for r in report['records']],[128,128,256,512])
        self.assertEqual(report['recommendation']['first_candidate_BLOCK_N'],4)

    def test_reduction_extent_layout_loop_and_group_order_changes_rejected(self):
        source=(P/'blockn4.ttgir').read_text()
        mutations=[source.replace('axis = 2 : i32','axis = 1 : i32',1),
                   source.replace('warpsPerCTA = [1, 1, 4], order = [2, 1, 0]','warpsPerCTA = [1, 4, 1], order = [2, 1, 0]',1),
                   source.replace('step %c16_i32 iter_args','step %c8_i32 iter_args',1)]
        gathers=list(re.finditer(r'%dot_\d+ = tt.gather %dot\[(%\w+)\]',source))
        lo,hi=gathers[0].span(1);changed=source[:lo]+gathers[1][1]+source[hi:];mutations.append(changed)
        for text in mutations:
            with self.subTest(text=text[:20]),self.assertRaises(ValueError):a.ir_contract(text,4)

    def test_LLVM_shuffles_flags_and_serial_accumulator_mutations_rejected(self):
        source=(P/'blockn4.llir').read_text()
        mutations=[source.replace('i32 280, i32 15, i32 15, i1 true','i32 281, i32 15, i32 15, i1 true',1),
                   source.replace(' = fmul float ',' = fmul reassoc float ',1)]
        # Actual accumulator source location is line74 column13; the second
        # update must use the first update, not its initial-loop input.
        tag=re.search(r'(!\d+) = !DILocation\(line: 74, column: 13,',source)[1]
        acc=list(re.finditer(r'(%[-.\w]+) = fadd float (%[-.\w]+), (%[-.\w]+), !dbg '+tag,source))
        lo,hi=acc[1].span(2);mutations.append(source[:lo]+acc[0][2]+source[hi:])
        for text in mutations:
            with self.assertRaises(ValueError):a.llvm_contract(text,4)

    def test_actual_ISA_order_and_scratch_changes_rejected(self):
        source=(P/'blockn4.s').read_text();a.isa_contract(source,4)
        mutated=source.replace('Inner Loop Header','Inner Loop Header\n\tscratch_load_b32 v0, off, s[0:1], 0',1)
        with self.assertRaises(ValueError):a.isa_contract(mutated,4)

    def test_changed_artifact_pin_and_spill_metadata_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=pathlib.Path(tmp)/'saved';shutil.copytree(P,p)
            source=p/'blockn4.ttgir';source.write_text(source.read_text()+'\nUNSEALED CHANGE\n')
            with self.assertRaises(ValueError):a.audit(p)
            shutil.copyfile(P/'blockn4.ttgir',source)
            path=p/'compile.json';data=json.loads(path.read_text());data['records'][2]['metadata']['vgpr_spill_count']=1;path.write_text(json.dumps(data))
            with self.assertRaises(ValueError):a.audit(p)

if __name__=='__main__':unittest.main(verbosity=2)
