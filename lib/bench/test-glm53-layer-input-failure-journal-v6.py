"""Two local checks of exact frozen v5 reuse and v6 refusal; no journal queries."""
import contextlib
import importlib.util
import io
import json
from pathlib import Path
import sys
import types
import unittest
from unittest.mock import patch

sys.dont_write_bytecode=True
FILE=Path(__file__).with_name('glm53-layer-input-failure-journal-v6.py')
spec=importlib.util.spec_from_file_location('failure_v6_local',FILE)
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)


class Collector(unittest.TestCase):
    def test_unbound_refuses_before_controller_and_query(self):
        with patch.object(m,'SINCE',None),patch.object(m,'UNTIL',None),\
             patch.object(sys,'argv',[str(FILE),'--run']),patch.object(m,'controller',side_effect=RuntimeError('must not open')):
            with self.assertRaisesRegex(AssertionError,'NOT_BOUND'):m.main()
        with patch.object(m,'SINCE',None),patch.object(m,'UNTIL',None):
            value=m.controller().plan()
        self.assertTrue(value['window_binding_pending']);self.assertFalse(value['lease_or_child_opened'])
        self.assertIsNone(value['copy_store_path']);self.assertEqual(value['label'],'codex-layer-input-failure-journal-v6')
        self.assertEqual(value['schema'],'GLM53_LAYER_INPUT_FAILURE_JOURNAL_PLAN_V6')
        self.assertEqual(value['predecessor_collector_sha256'],m.PREVIOUS_SHA)
        with patch.object(m,'SINCE',123),patch.object(m,'UNTIL',124):m.bound_window()
        with patch.object(m,'SINCE',123),patch.object(m,'UNTIL',3724):
            with self.assertRaisesRegex(AssertionError,'INVALID_CAPTURE_WINDOW'):m.bound_window()

    def test_actual_reused_parser_binary_null_generic_failure_and_redaction(self):
        self.assertEqual(m.REMOTE.replace('GLM53_LAYER_INPUT_FAILURE_JOURNAL_V6',
            'GLM53_LAYER_INPUT_FAILURE_JOURNAL_V5'),m.pinned().REMOTE)
        rows=[{'MESSAGE':None},
            {'MESSAGE':list(b'ImportError: PRIVATE_DESCRIPTION'),'_PID':'42','_BOOT_ID':'a'*32,
             '_SYSTEMD_INVOCATION_ID':'b'*32,'__REALTIME_TIMESTAMP':'123000001'},
            {'MESSAGE':'  File "/nix/store/'+'c'*32+'-runtime/lib/sglang/runner.py", line 77, in forward\nCustomCaptureException: PRIVATE_DESCRIPTION'},
            {'MESSAGE':'  File "/private/PRIVATE_SECRET.py", line 2, in fn\nFATAL terminate called'},
            {'MESSAGE':'Main process exited, code=killed, status=11/SEGV'}]
        raw=b'\n'.join(json.dumps(r).encode() for r in rows);commands=[]
        def query(argv,timeout):commands.append((argv,timeout));return raw
        class FakePath:
            def __init__(self,p):self.p=p
            def read_text(self):return 'd'*32
        with patch.dict(sys.modules,{'subprocess':types.SimpleNamespace(check_output=query),
             'pathlib':types.SimpleNamespace(Path=FakePath)}),contextlib.redirect_stdout(io.StringIO()) as output:
            exec(compile(m.REMOTE,'<actual-v6-parser>','exec'),{'plan':{'since':123,'until':124}})
        value=json.loads(output.getvalue())
        self.assertEqual(value['schema'],'GLM53_LAYER_INPUT_FAILURE_JOURNAL_V6')
        self.assertEqual((value['binary_messages'],value['null_messages']),(1,1))
        self.assertEqual(len(value['filtered']),4)
        self.assertIn('CustomCaptureException',value['filtered'][1]['error_classes'])
        self.assertEqual(value['filtered'][0]['pid'],42)
        self.assertEqual(value['filtered'][1]['frames'][0]['line'],77)
        self.assertIn('path_sha256',value['filtered'][2]['frames'][0])
        self.assertNotIn('PRIVATE_',output.getvalue())
        self.assertIn('--all',commands[0][0]);self.assertEqual(commands[0][1],15)
        self.assertEqual(commands[0][0][-4:],['--since','@123','--until','@124'])


if __name__=='__main__':unittest.main()
