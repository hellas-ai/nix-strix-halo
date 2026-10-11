#!/usr/bin/env python3
"""Pure actual-source binding checks; never calls binder main or prepare."""
import ast
import hashlib
import importlib.util
from pathlib import Path
import unittest

HERE=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('focused_binding_cpu',HERE/'bind.py')
B=importlib.util.module_from_spec(spec);spec.loader.exec_module(B)


class Binding(unittest.TestCase):
    def test_actual_parent_outer_AST_and_relocated_paths(self):
        parent,outer=B.source_bytes()
        allowed={'BENCH','LABEL','RUNTIME','SERVE','SERVE_BIN_SHA','BUILD','BUILD_SHA','STAGE','STAGE_SHA','CAPTURE_ROOT'}
        values={n:repr('/CPU-only-binding/'+n) for n in allowed}
        values['BENCH']='Path('+repr(str(B.ROOT))+')'
        changed=B.replace_bindings(parent,values,allowed)
        # Compiled actual sources only: no invocation, imports or frozen copies.
        self.assertEqual(B.stripped(parent,allowed),B.stripped(changed,allowed))
        before=[ast.dump(n) for n in ast.parse(parent).body if isinstance(n,(ast.FunctionDef,ast.ClassDef))]
        after=[ast.dump(n) for n in ast.parse(changed).body if isinstance(n,(ast.FunctionDef,ast.ClassDef))]
        self.assertEqual(before,after)
        self.assertIn('BENCH = Path('+repr(str(B.ROOT))+')',changed)
        transformed=B.replace_bindings(outer,{'PARENT_SHA':repr(hashlib.sha256(changed.encode()).hexdigest())},{'PARENT_SHA'})
        self.assertEqual(B.stripped(outer,{'PARENT_SHA'}),B.stripped(transformed,{'PARENT_SHA'}))

    def test_incomplete_chain_and_nonbinding_injection_rejected(self):
        parent,_=B.source_bytes()
        with self.assertRaisesRegex(AssertionError,'CHAINED_BINDING_MUST_BE_COMPLETE'):
            B.replace_bindings(parent,{'RUNTIME':repr('/incomplete')},{'RUNTIME'})
        with self.assertRaisesRegex(AssertionError,'NONBINDING_AST_CHANGE'):
            B.replace_bindings(parent,{'BENCH':'None\ndef unauthorized(): pass'},{'BENCH'})


if __name__=='__main__':unittest.main()
