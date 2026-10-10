"""Saved-byte positive/negative controls only; no GPU/API/SSH/process calls."""
import copy,importlib.util,json,pathlib,shutil,subprocess,sys,tempfile,unittest
sys.dont_write_bytecode=True
HERE=pathlib.Path(__file__).parent
spec=importlib.util.spec_from_file_location('fp8_saved_archive',HERE/'archive-saved-run.py');a=importlib.util.module_from_spec(spec);spec.loader.exec_module(a)
RUN=a.G/'runs/codex-fp8-scale-graph-v1'
GPU=a.read(RUN/'gpu.json')

class SavedOnly(unittest.TestCase):
    def test_completed_source_and_data_audit_is_reproducible(self):
        report=a.audit(RUN);again=a.audit(RUN)
        self.assertEqual(report,again);self.assertEqual(report['completed_run_inventory_files'],131)
        self.assertEqual(report['numerical']['NaN_output_count'],789)
        self.assertEqual(report['ownership']['local_owner_cleanup_pairs'],19)
        self.assertEqual(report['graph']['graphs'],32)

    def test_partial_repeated_and_inexact_numerical_coverage_rejected(self):
        for mutation in ('missing','repeat','inexact','nan_positions','unchanged_graph'):
            gpu=copy.deepcopy(GPU)
            if mutation=='missing':gpu['correctness'].pop()
            elif mutation=='repeat':gpu['correctness'][1]=copy.deepcopy(gpu['correctness'][0])
            elif mutation=='inexact':gpu['correctness'][0]['accepted']=False
            elif mutation=='nan_positions':gpu['correctness'][0]['nan_positions_exact']=False
            else:next(r for r in gpu['correctness'] if r['kind']=='graph_replay')['changed_inputs']=False
            with self.assertRaises(ValueError):a.numerical(gpu)

    def test_wrong_topology_handles_stale_output_and_timestamps_rejected(self):
        for mutation in ('extra_node','wrong_handle','disconnected','same_timestamp','nonfinite','stale_output','no_response'):
            gpu=copy.deepcopy(GPU);row=gpu['graph_controls'][0]
            if mutation=='extra_node':row['node_receipts'][0]['node_count']+=1
            elif mutation=='wrong_handle':row['node_receipts'][0]['retained_event_handles_match']=False
            elif mutation=='disconnected':row['node_receipts'][0]['linear_event_kernel_event_chain']=False
            elif mutation=='same_timestamp':row['first_replay_us'][0]=row['pre_capture_us'][0]
            elif mutation=='nonfinite':row['first_replay_us'][0]=float('nan')
            elif mutation=='stale_output':row['output_freshness'][0]['output_sentinel_overwritten']=False
            else:row['zero_one_four_control_us']['four']=row['zero_one_four_control_us']['empty']
            with self.assertRaises(ValueError):a.graphs(gpu)

    def test_wrong_medians_missing_groups_invalid_intervals_and_subtraction_rejected(self):
        for mutation in ('median','group','interval','AA','subtract','reuse'):
            gpu=copy.deepcopy(GPU);row=gpu['timings'][0]
            if mutation=='median':row['median_paired_delta_us']+=1
            elif mutation=='group':gpu['timings'][-1]=copy.deepcopy(row)
            elif mutation=='interval':row['baseline_candidate_pairs_us'][0][0]=float('inf')
            elif mutation=='AA':row['baseline_duplicate_pairs_us'].pop()
            elif mutation=='subtract':row['empty_control_subtracted']=True
            else:row['per_replay_read_before_reuse']=False
            with self.assertRaises(ValueError):a.timings(gpu,GPU['scope'])

    def test_unsealed_extra_file_and_symlink_in_source_namespace_rejected(self):
        manifest=a.read(a.F/'manifest.json')
        with tempfile.TemporaryDirectory() as tmp:
            bundle=pathlib.Path(tmp)/'copy';shutil.copytree(a.F,bundle);a.source_copy(bundle,manifest)
            extra=bundle/'unexpected.pyc';extra.write_bytes(b'CPU fake unsealed')
            with self.assertRaises(ValueError):a.source_copy(bundle,manifest)
            extra.unlink();extra.symlink_to(bundle/'candidate.py')
            with self.assertRaises(ValueError):a.source_copy(bundle,manifest)

    def test_nonzero_owned_cleanup_or_changed_identity_is_not_health_pass(self):
        parent=a.read(RUN/'parent-result.json');remote=a.read(RUN/'remote-result.json')
        with tempfile.TemporaryDirectory() as tmp:
            run=pathlib.Path(tmp)/'saved';shutil.copytree(RUN,run)
            a.health_and_ownership(run,parent,remote)
            path=next(run.glob('*.cleanup.json'));old=path.read_text();data=json.loads(old);data['remaining_owned_descendants']=[{'pid':1}];path.write_text(json.dumps(data))
            with self.assertRaises(ValueError):a.health_and_ownership(run,parent,remote)
            path.write_text(old);path=run/'after-chat.json';data=a.read(path);data['strix-4']['birth']+=1;path.write_text(json.dumps(data))
            with self.assertRaises(ValueError):a.health_and_ownership(run,parent,remote)

    def test_cli_requires_completion_attestation_and_never_overwrites_archive(self):
        process=subprocess.run([sys.executable,'-B',str(HERE/'archive-saved-run.py'),'--run',str(RUN),'--out','unused'],capture_output=True,text=True)
        self.assertEqual(process.returncode,2)
        with tempfile.TemporaryDirectory() as tmp:
            path=pathlib.Path(tmp)/'archive.json';path.write_text('CPU EXISTING RECEIPT')
            process=subprocess.run([sys.executable,'-B',str(HERE/'archive-saved-run.py'),'--parent-completion-confirmed','--run',str(RUN),'--out',str(path)],capture_output=True,text=True)
            self.assertNotEqual(process.returncode,0);self.assertEqual(path.read_text(),'CPU EXISTING RECEIPT')

if __name__=='__main__':unittest.main(verbosity=2)
