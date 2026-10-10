#!/usr/bin/env python3
"""Focused source/CPU dispatch controls, never native numerical qualification."""
import ast
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

sys.dont_write_bytecode = True
HERE=Path(__file__).parent
spec=importlib.util.spec_from_file_location('kda_recompute',HERE/'glm53-kda-recompute-check.py')
M=importlib.util.module_from_spec(spec);spec.loader.exec_module(M)


def kwargs(length):
    chunks=(length+63)//64;small=chunks*16<=256
    return dict(q=NS(shape=(1,length,16,128)),k=object(),v=object(),gk=object(),beta=object(),
                scale=.088,cu_seqlens=object(),chunk_indices=NS(shape=(chunks,2)),
                chunk_size=64,safe_gate=True,fuse_recompute=small,fuse_diagonal=small)


class Check(unittest.TestCase):
    def test_actual_source_and_original_bytes_no_GPU_import(self):
        before='torch' in sys.modules
        p=M.plan();c=M.source_contract(p)
        self.assertEqual(p['layers'],[0,22,44]);self.assertEqual(p['lengths'],[1024,1277,539])
        self.assertEqual(c['native_call_count'],1)
        self.assertTrue(all(M.sha(M.ORIGINAL/r['file'])==r['selected_sha256'] for r in p['parameters']))
        self.assertEqual('torch' in sys.modules,before)

    def test_only_recompute_keyword_changes_and_diagonal_stays_native(self):
        for length in M.LENGTHS:
            for enabled in (False,True):
                received=[];native=lambda **kw:received.append(kw)
                module=NS(chunk_kda_fwd_intra=native);calls=[];original=kwargs(length)
                with M.forced_recompute(module,enabled,calls):module.chunk_kda_fwd_intra(**original)
                self.assertIs(module.chunk_kda_fwd_intra,native)
                self.assertEqual(set(original),set(received[0]))
                for key in original:
                    if key=='fuse_recompute':self.assertIs(received[0][key],enabled)
                    else:self.assertIs(received[0][key],original[key])
                self.assertEqual(calls[0]['effective_diagonal'],original['fuse_diagonal'])

    def test_checkpoint_reference_diagonal_control_and_exception_restore(self):
        received=[]
        def native(**kw):received.append(kw);raise ValueError('Injected native error')
        module=NS(chunk_kda_fwd_intra=native);calls=[]
        with self.assertRaises(ValueError):
            with M.forced_recompute(module,False,calls,diagonal=False):module.chunk_kda_fwd_intra(**kwargs(1024))
        self.assertIs(module.chunk_kda_fwd_intra,native)
        self.assertIs(received[0]['fuse_diagonal'],False)
        self.assertIs(received[0]['fuse_recompute'],False)
        for key,bad in [('safe_gate',False),('chunk_size',32),('fuse_diagonal',False)]:
            kw=kwargs(1024);kw[key]=bad
            with self.assertRaises(RuntimeError):
                with M.forced_recompute(module,False,[]):module.chunk_kda_fwd_intra(**kw)

    def test_strict_both_allocator_peak_bounds(self):
        good=dict(memory_allocated=12,memory_reserved=13,max_memory_allocated=M.LIMIT-1,max_memory_reserved=M.LIMIT-1)
        self.assertEqual(M.check_memory(good),good)
        for key in ['max_memory_allocated','max_memory_reserved']:
            for value in [M.LIMIT,M.LIMIT+1,float(M.LIMIT),-1]:
                bad=dict(good);bad[key]=value
                with self.assertRaises(RuntimeError):M.check_memory(bad)

    def test_fresh_output_and_reused_parent_ownership_contract(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d);(p/'old').write_text('x');(p/'link').symlink_to(p/'old')
            for path in [p/'old',p/'link',M.ORIGINAL/'new-file',Path('/nix/store/new-file')]:
                with self.assertRaises(RuntimeError):M.fresh(path)
        new=(HERE/'kda-recompute-wrapper/parent-arm.py').read_text()
        old=(M.ORIGINAL/'parent-arm.py').read_text()
        def methods(text):
            return {v.name:ast.get_source_segment(text,v) for v in ast.parse(text).body if isinstance(v,ast.FunctionDef)}
        a,b=methods(new),methods(old)
        unchanged=set(a)-{'main','lock_attested','chat42'}
        self.assertTrue(unchanged)
        for name in unchanged:self.assertEqual(a[name],b[name],name)
        native=(M.G/'prefill/codex/fp8-scale-native-fixture-v5/parent-arm.py').read_text()
        self.assertEqual(a['lock_attested'],methods(native)['lock_attested'])
        self.assertIn("if not args.run:",a['main'])
        self.assertIn("get('content')=='42'",a['chat42'])
        self.assertIn("['finish_reason']=='stop'",a['chat42'])
        for pin in ('UNSEALED_BUNDLE','UNSEALED_HELPER','UNSEALED_PLAN'):self.assertEqual(new.count(pin),1)
        self.assertIn("remote='/tmp/glm53-safe-gate-'",a['main'])

    def test_frozen_outer_argv_manifest_refusal_before_lease(self):
        path=HERE/'kda-recompute-wrapper/supervisor.py'
        spec=importlib.util.spec_from_file_location('kda_outer',path)
        outer=importlib.util.module_from_spec(spec);spec.loader.exec_module(outer)
        h=outer.helper();p=outer.plan(h)
        self.assertEqual(p['seconds_per_parent'],1200)
        self.assertFalse(p['lease_or_child_opened'])
        text=path.read_text();tree=ast.parse(text)
        run=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='run')
        argv_node=next(n for n in ast.walk(run) if isinstance(n,ast.Assign)
                       and any(isinstance(t,ast.Name) and t.id=='argv' for t in n.targets))
        env=dict(PYTHON=outer.PYTHON,fixture=outer.FIXTURE,manifest=outer.MANIFEST_SHA,label=outer.LABEL)
        argv=eval(compile(ast.Expression(argv_node.value),'<actual-outer-argv>','eval'),env)
        parent=h.load('kda_frozen_parent',outer.FIXTURE/'parent-arm.py')
        class BeforeLease(Exception):pass
        with patch.object(parent,'lock_attested',side_effect=BeforeLease):
            bad=list(argv);bad[bad.index('--manifest-sha')+1]='0'*64
            with patch.object(sys,'argv',[bad[2],*bad[3:]]):
                with self.assertRaisesRegex(AssertionError,'Explicit caller manifest pin required'):parent.main()
            with patch.object(sys,'argv',[argv[2],*argv[3:]]):
                with self.assertRaises(BeforeLease):parent.main()
        self.assertNotIn('torch',sys.modules)


if __name__=='__main__':unittest.main()
