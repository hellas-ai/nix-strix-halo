"""Actual completed diagnostics and safe projection/source controls only."""
import ast, copy, hashlib, importlib.util, json, re, sys, tempfile, types, unittest
from pathlib import Path
from unittest.mock import patch
sys.dont_write_bytecode=True
s=importlib.util.spec_from_file_location('startup_cpu_stack_saved_test',Path(__file__).with_name('audit-startup-observation-v17-v18.py'))
f=importlib.util.module_from_spec(s);s.loader.exec_module(f)

class SavedCPUStacks(unittest.TestCase):
    def scheduler_row(self,host='strix-3'):
        rows=f.F.read(f.R17/'result.json')['nodes'][host][0]['process_observation']['processes']
        pid={'strix-1':740442,'strix-2':2515650,'strix-3':1151855,'strix-4':691300}[host]
        return next(r for r in rows if r['identity']['pid']==pid)

    def test_actual_completed_cpu_and_source_pinned_stack_boundaries(self):
        result=f.audit(85126,57703)
        self.assertEqual(sorted(result['inventory_counts'].values()),[22,22])
        self.assertFalse(result['empty_environment_proves_disabled_flags'])
        self.assertFalse(result['process_cpu_ticks_are_main_thread_attribution'])
        for host,row in result['observations'].items():
            child=row['stack_snapshots']['DISTRIBUTED_BEGIN_CHILD']['main_thread']['frames']
            launcher=row['stack_snapshots']['PYTHON_LAUNCHER']['main_thread']['frames']
            self.assertTrue(any(a.get('relative_file')=='srt/entrypoints/engine.py' and a['function']=='_wait_for_scheduler_ready' for a in launcher))
            if host=='strix-3':
                self.assertEqual((child[0]['scope'],child[0]['relative_file'],child[0]['line']),('NSR_SOURCE','srt/distributed/parallel_state.py',386))
                self.assertIn('active_ranks = torch.ones(', (f.FRAME_BASES['NSR_SOURCE']/'srt/distributed/parallel_state.py').read_text().splitlines()[385])
            else:
                self.assertEqual((child[0]['scope'],child[0]['relative_file'],child[0]['line']),('TORCH_SOURCE','distributed/distributed_c10d.py',2169))
                self.assertIn('backend_class = ProcessGroupGloo(', (f.FRAME_BASES['TORCH_SOURCE']/'distributed/distributed_c10d.py').read_text().splitlines()[2168])
            self.assertEqual(row['runtime_metadata'][str(row['scheduler_PID'])]['selected_environment'],{})
            self.assertAlmostEqual(row['CPU'][str(row['scheduler_PID'])]['average_user_cpu_cores'],1.0,delta=.02)

    def test_CPU_tick_duration_HZ_types_and_negative_delta(self):
        positive=self.scheduler_row();f.cpu_measurement(positive)
        for key,value in [('CPU_clock_ticks_per_second',0),('CPU_clock_ticks_per_second',True),('CPU_sample_duration_seconds',0),('CPU_sample_duration_seconds',float('nan'))]:
            bad=copy.deepcopy(positive);bad[key]=value
            with self.assertRaises(ValueError):f.cpu_measurement(bad)
        bad=copy.deepcopy(positive);bad['CPU_ticks_after']['user']=bad['CPU_ticks_before']['user']-1
        with self.assertRaises(ValueError):f.cpu_measurement(bad)
        bad=copy.deepcopy(positive);bad['CPU_ticks_before']['user']=False
        with self.assertRaises(ValueError):f.cpu_measurement(bad)

    def test_actual_runtime_projection_omits_unlisted_environment_and_hashes_only(self):
        node,_=f.F.definition(f.S17,'runtime_metadata')
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            root.joinpath('environ').write_bytes(b'API_KEY=synthetic-secret\0GLM_PM4=1\0HIP_VISIBLE_DEVICES=0\0')
            root.joinpath('maps').write_text('')
            namespace={'Path':Path,'re':re,'hashlib':hashlib,'D':types.SimpleNamespace(sha=lambda p:'unused')}
            exec(compile(ast.Module(body=[node],type_ignores=[]),'<pinned-runtime-projection>','exec'),namespace)
            result=namespace['runtime_metadata'](root)
            self.assertEqual(set(result['selected_environment']),{'GLM_PM4','HIP_VISIBLE_DEVICES'})
            self.assertNotIn('synthetic-secret',json.dumps(result))
            self.assertEqual(result['selected_environment']['GLM_PM4']['enum'],'1')
            root.joinpath('environ').write_bytes(b'')
            self.assertEqual(namespace['runtime_metadata'](root)['selected_environment'],{})

    def test_mapped_file_pin_unknown_environment_or_complete_runtime_claim_refuses(self):
        positive=self.scheduler_row();f.runtime_measurement(positive)
        for mutation in ('pin','environment','complete','raw'):
            bad=copy.deepcopy(positive);data=bad['runtime_metadata']
            if mutation=='pin':next(iter(data['mapped_selected_libraries'].values()))['node_read_file_sha256']='0'*64
            elif mutation=='environment':data['selected_environment']['UNLISTED_KEY']={'value_sha256':'0'*64}
            elif mutation=='complete':data['loaded_source_or_complete_runtime_attested']=True
            else:data['raw_environment_or_maps_persisted']=True
            with self.assertRaises(ValueError):f.runtime_measurement(bad)

    def test_frame_node_source_or_filename_pin_refuses_corruption(self):
        data=f.F.read(f.R18/'result.json')['nodes']['strix-3'][0]['stack_observation']
        frame=data['snapshots'][1]['threads'][0]['frames'][0];f.frame_proof(frame)
        for key,value in [('node_read_source_sha256','0'*64),('file_sha256','0'*64),('relative_file','../private.py')]:
            bad=copy.deepcopy(frame);bad[key]=value
            with self.assertRaises(ValueError):f.frame_proof(bad)

    def test_snapshot_identity_duration_main_thread_and_clock_claim_refuses(self):
        data=f.F.read(f.R18/'result.json')['nodes']['strix-3'][0]['stack_observation']
        positive=data['snapshots'][1];expected=positive['target_identity'];f.stack_snapshot(positive,expected)
        for mutation in ('birth','duration','clock','thread'):
            bad=copy.deepcopy(positive)
            if mutation=='birth':bad['target_identity']['birth']+=1
            elif mutation=='duration':bad['capture_duration_seconds']=float('nan')
            elif mutation=='clock':bad['clocks_synchronized_attested']=True
            else:next(r for r in bad['threads'] if r['main_thread'])['os_thread_id']+=1
            with self.assertRaises(ValueError):f.stack_snapshot(bad,expected)

    def test_missing_or_wrong_completion_refuses_before_reads(self):
        with patch.object(f.F,'source_review',side_effect=AssertionError('No premature read')) as checked:
            for sessions in [(None,None),(85126,None),(False,57703),(85126,True),(85126,40412)]:
                with self.assertRaises(ValueError):f.audit(*sessions)
            checked.assert_not_called()

if __name__=='__main__':unittest.main(verbosity=2)
