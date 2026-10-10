"""Source/local CPU guards only; no prepare, sealing, frozen-suite or fleet execution."""
import ast, builtins, hashlib, importlib.util, json, sys, tempfile, unittest
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch
sys.dont_write_bytecode=True
HERE=Path(__file__).parent
def load(name,path):
    spec=importlib.util.spec_from_file_location(name,path);obj=importlib.util.module_from_spec(spec);spec.loader.exec_module(obj);return obj
seal=load('source_only_sealer',HERE/'root-seal-fixture.py')
qualify=load('source_only_qualifier',HERE/'root-qualify-freeze.py')
audit=load('source_only_freeze_auditor',HERE/'root-audit-freeze.py')

class SourceOnly(unittest.TestCase):
    def test_actual_root_source_pins_partition23_and_no_prepare(self):
        original=builtins.__import__
        def guarded(name,*args,**kwargs):
            if name.split('.')[0] in ('torch','triton'):raise AssertionError('Device import')
            return original(name,*args,**kwargs)
        with patch('builtins.__import__',side_effect=guarded):
            helper=seal.load(seal.W/seal.HELPER)
            with patch.object(helper,'prepare',side_effect=AssertionError('Preparation forbidden')) as prepare:
                wanted,prepared=seal.partition(helper,(seal.W/seal.PARENT).read_text())
                self.assertEqual(len(wanted),23);self.assertEqual(len(prepared),12);prepare.assert_not_called()
            for name,pin in seal.SOURCE_PINS.items():self.assertEqual(seal.sha(seal.W/name),pin)
            for name,pin in seal.REVIEWS.items():self.assertEqual(seal.sha(seal.G/'codex'/name),pin)
            self.assertEqual(seal.REVIEWS,audit.REVIEWS)
            self.assertEqual(helper.MODULES|{'remote-helper.py','plan.json','cpu.json'},prepared)
            self.assertEqual(seal.inventory(seal.OLD),dict(json.loads((seal.OLD/'manifest.json').read_text())['files'],**{'manifest.json':seal.OLD_SHA}))
        self.assertNotIn('torch',sys.modules);self.assertNotIn('triton',sys.modules)

    def test_exact_two_parent_pin_substitutions_and_negatives(self):
        source=(seal.W/seal.PARENT).read_text();left='a'*64;right='b'*64
        for function in (seal.seal_parent,audit.sealed_parent):
            changed=function(source,left,right)
            expected=source.replace("HELPER_SHA='"+seal.UNSEALED+"'","HELPER_SHA='"+left+"'").replace("PLAN_SHA='"+seal.UNSEALED+"'","PLAN_SHA='"+right+"'")
            self.assertEqual(changed,expected)
            self.assertEqual(seal.assigned(changed,'FROZEN_FILES'),seal.assigned(source,'FROZEN_FILES'))
            for bad in (source.replace(seal.UNSEALED,'fixed'),source+"\nHELPER_SHA='"+seal.UNSEALED+"'\n"):
                with self.assertRaises(ValueError):function(bad,left,right)
            with self.assertRaises(ValueError):function(source,'UNREVIEWED',right)
        self.assertEqual(seal.assigned(source,'HELPER_SHA'),seal.UNSEALED)

    def test52_counts_do_not_claim_unsealed_bridge(self):
        self.assertEqual(qualify.SUITES,{'test-transpose.py':16,'test-parent-guardian.py':18,'test-graph.py':11,'test-native.py':7})
        self.assertEqual(qualify.SUITES,audit.SUITES);self.assertEqual(sum(qualify.SUITES.values()),52)
        self.assertNotIn('test-parent-helper.py',qualify.SUITES)
        self.assertEqual(len(seal.SOURCE_PAIRS),6);self.assertIn('test-parent-helper.py',seal.SOURCE_PAIRS.values())
        self.assertEqual(qualify.RELOCATION,{'FEASIBILITY':'transpose-feasibility.json','TRANSPOSED':'transposed.py','CONTRACT':'transpose-contract.py'})

    def test_actual_cpu_runner_relocates_only_three_verified_asset_paths(self):
        tree=ast.parse(qualify.RUNNER)
        relocation=next(n for n in tree.body if isinstance(n,ast.If) and isinstance(n.test,ast.Name) and n.test.id=='relocate')
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);fake=NS(unchanged_sentinel=object())
            for key,name in qualify.RELOCATION.items():
                (root/name).write_text('CPU guard data '+key)
                setattr(fake,key,root/'missing-repository-layout'/key)
                setattr(fake,key+'_SHA',hashlib.sha256((root/name).read_bytes()).hexdigest())
            before=vars(fake).copy()
            ns=dict(namespace={'f':fake},path=root/'test-transpose.py',hashlib=hashlib)
            exec(compile(ast.Module(body=relocation.body,type_ignores=[]),'<actual CPU relocation>','exec'),ns)
            for key,name in qualify.RELOCATION.items():self.assertEqual(getattr(fake,key),root/name)
            self.assertEqual({k:v for k,v in vars(fake).items() if k not in qualify.RELOCATION},{k:v for k,v in before.items() if k not in qualify.RELOCATION})
            (root/'transposed.py').write_text('CPU corruption')
            with self.assertRaises(AssertionError):exec(compile(ast.Module(body=relocation.body,type_ignores=[]),'<actual CPU relocation>','exec'),ns)
        self.assertEqual(sum(isinstance(n,ast.Call) and isinstance(n.func,ast.Attribute) and n.func.attr=='prepare' for n in ast.walk(tree)),0)

    def test_actual_runner_real_torch_triton_import_block(self):
        tree=ast.parse(qualify.RUNNER)
        finder=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=='NoDeviceImports')
        import importlib.abc
        namespace={'importlib':importlib}
        exec(compile(ast.Module(body=[finder],type_ignores=[]),'<actual CPU import barrier>','exec'),namespace)
        blocker=namespace['NoDeviceImports']()
        for name in ('torch','torch.cuda','triton','triton.runtime.driver'):
            with self.assertRaises(RuntimeError):blocker.find_spec(name)
        self.assertIsNone(blocker.find_spec('json'))

    def test_fresh_and_symlink_receipt_refusals_all_scripts(self):
        for module in (seal,qualify,audit):
            with tempfile.TemporaryDirectory() as tmp:
                root=Path(tmp);existing=root/'existing';existing.write_text('keep');link=root/'link';link.symlink_to(root/'missing')
                directory=root/'directory';directory.mkdir();alias=root/'alias';alias.symlink_to(directory,target_is_directory=True)
                for target in (existing,link,alias/'out',directory/'../out',module.OLD/'new' if hasattr(module,'OLD') else seal.OLD/'new'):
                    with self.assertRaises(ValueError):module.fresh(target)
                self.assertEqual(module.fresh(root/'fresh'),root/'fresh')
                self.assertEqual(existing.read_text(),'keep')

    def test_inventory_rejects_nested_and_symlink_files(self):
        for module in (seal,audit):
            with tempfile.TemporaryDirectory() as tmp:
                root=Path(tmp);(root/'source.py').write_text('CPU source')
                self.assertEqual(module.inventory(root),{'source.py':module.sha(root/'source.py')})
                (root/'nested').mkdir()
                with self.assertRaises(ValueError):module.inventory(root)
                (root/'nested').rmdir();(root/'alias.py').symlink_to(root/'source.py')
                with self.assertRaises(ValueError):module.inventory(root)

    def test_exclusive_output_never_overwrites_or_follows_alias(self):
        for module in (seal,qualify,audit):
            with tempfile.TemporaryDirectory() as tmp:
                root=Path(tmp);path=root/'receipt';value='CPU receipt' if module is seal else dict(CPU_ONLY=True)
                module.exclusive(path,value);before=path.read_bytes()
                with self.assertRaises(FileExistsError):module.exclusive(path,value)
                alias=root/'alias';alias.symlink_to(path)
                with self.assertRaises(ValueError):module.exclusive(alias,value)
                self.assertEqual(path.read_bytes(),before)

    def test_scripts_compile_and_actions_only_under_main_guard(self):
        for name in ('root-seal-fixture.py','root-qualify-freeze.py','root-audit-freeze.py'):
            text=(HERE/name).read_text();tree=ast.parse(text);compile(tree,name,'exec')
            last=tree.body[-1];self.assertIsInstance(last,ast.If)
            self.assertEqual(ast.unparse(last.test),"__name__ == '__main__'")
            top_calls=[n for n in tree.body[:-1] if isinstance(n,ast.Expr) and isinstance(n.value,ast.Call)]
            self.assertEqual(top_calls,[])
        self.assertEqual(seal.F,qualify.F);self.assertEqual(seal.F,audit.F)
        self.assertFalse(seal.F.exists(),'No target freeze may be created by this qualification')

if __name__=='__main__':unittest.main(verbosity=2)
