"""Only the new source/stage/CLI bindings; CPU fixtures are not staging proof."""
import contextlib
import copy
import hashlib
import importlib.util
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.dont_write_bytecode=True
HERE=Path(__file__).resolve().parent


def load(name,path):
    spec=importlib.util.spec_from_file_location(name,path)
    value=importlib.util.module_from_spec(spec);spec.loader.exec_module(value);return value


class Bindings(unittest.TestCase):
    def test_pending_stage_local_plan_and_no_run_before_stage(self):
        m=load('capture_v2_pending',HERE/'glm53-layer-input-capture-arm-v2.py')
        with patch.object(m,'STAGE_SHA',None),patch.object(sys,'argv',[str(m.__file__)]),contextlib.redirect_stdout(io.StringIO()) as output:
            self.assertEqual(m.main(),0)
        value=json.loads(output.getvalue())
        self.assertEqual(value['producer_context_files'],15);self.assertEqual(value['topology_source_files'],2)
        self.assertEqual(value['stage_files_per_rank'],21);self.assertTrue(value['stage_binding_pending'])
        self.assertFalse(value['lease_network_model_service_actions'])
        with patch.object(m,'STAGE_SHA',None):
            with self.assertRaisesRegex(AssertionError,'stage SHA is not bound'):m.arm('codex-layer-input-capture-v2')
        outer=load('capture_v2_pending_outer',HERE/'glm53-layer-input-capture-supervisor-v2.py').supervisor()
        with patch.object(outer.stage_parent,'STAGE_SHA',None):
            plan=outer.plan(outer.helper())
            with self.assertRaisesRegex(AssertionError,'stage SHA is not bound'):outer.run(None)
        self.assertTrue(plan['stage_binding_pending']);self.assertFalse(plan['lease_or_child_opened'])
        self.assertEqual(outer.SECONDS,3600)
        self.assertEqual(outer.LANES,(('0','codex-layer-input-capture-v2'),))
        self.assertEqual(outer.argv('0','codex-layer-input-capture-v2')[2:],
            [str(HERE/'glm53-layer-input-capture-arm-v2.py'),'--campaign-lock-held','--adaptive','0',
             '--label','codex-layer-input-capture-v2','--run'])
        self.assertEqual(hashlib.sha256(Path(m.__file__).read_bytes()).hexdigest(),outer.PARENT_SHA)
        self.assertNotIn('torch',sys.modules);self.assertNotIn('triton',sys.modules)

    def test_stage_shape_fixture_new_paths_uniform_env_and_unchanged_execute(self):
        m=load('capture_v2_binding',HERE/'glm53-layer-input-capture-arm-v2.py')
        value=m.local_contract();package=Path(m.RUNTIME)/'lib/python3.13/site-packages/sglang'
        paths={str(package/n) for n in value['applied_source_sha256']|value['context_source_sha256']|value['topology_guard_sources_sha256']}
        paths|={m.SERVE+'/bin/glm53-serve',str(package/'srt/distributed/device_communicators/libdsv41_msar.so'),
            '/nix/store/b61p3g78rkw9xyzgmcf53zbildc44gcc-mscclpp-gfx1151-0.9.0/lib/libmscclpp.so.0',
            '/nix/store/d64q19q1xjdwfhqx6czvrjgrhq0n3lcc-python3-3.14.7/bin/python3'}
        self.assertEqual(len(paths),21)
        staged=dict(status='PINNED_LAYER_CAPTURE_RUNTIME_STAGED',failures=[],same_four_production_identities=True,
            copy_store_path=m.SERVE,owned_closure=dict(cleanup=dict(status='PASS',remaining_owned_descendants=[])),
            verified_hosts={h:dict(files={p:True for p in paths}) for h in ('strix-1','strix-2','strix-3','strix-4')},
            CPU_CONSTRUCTED_TEST_ONLY=True)
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'stage.json';path.write_text(json.dumps(staged))
            with patch.object(m,'STAGE',path),patch.object(m,'STAGE_SHA',m.sha(path)):
                parent=m.arm('codex-layer-input-capture-v2-cpu')
                env=parent.candidate_env('0')
                self.assertEqual(env['GLM_RUNTIME'],m.RUNTIME);self.assertEqual(env['GLM_SERVE_BIN'],m.SERVE+'/bin/glm53-serve')
                self.assertEqual(env['SGLANG_GLM53_LAYER_INPUT_CAPTURE_PLAN'],str(m.G/'runs/codex-layer-input-capture-v2-cpu/capture-plan.json'))
                self.assertEqual(env['SGLANG_GLM53_FORCE_DECODE_REFERENCE'],'1')
                self.assertEqual(env['SGLANG_GLM53_CACHE_DEPTH_DIAGNOSTIC'],'1')
                self.assertEqual(parent.capture_execute_source.replace('    prepare_capture(out,args)\n',''),parent.capture_execute_original)
                argv=parent.launch_argv(Path('/cpu-fixture/src'),env)
                self.assertIn(m.RUNTIME,argv);self.assertIn('GLM_COPY_PATHS='+m.SERVE,argv)
                bad=copy.deepcopy(staged);bad['copy_store_path']='/nix/store/old-launcher'
                path.write_text(json.dumps(bad))
                with patch.object(m,'STAGE_SHA',m.sha(path)):
                    with self.assertRaisesRegex(AssertionError,'new launcher'):m.stage_binding()
                bad=copy.deepcopy(staged);bad['verified_hosts']['strix-1']['files'].pop(str(package/'srt/distributed/parallel_state_wrapper.py'))
                path.write_text(json.dumps(bad))
                with patch.object(m,'STAGE_SHA',m.sha(path)):
                    with self.assertRaises(AssertionError):m.stage_binding()


if __name__=='__main__':unittest.main()
