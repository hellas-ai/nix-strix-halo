"""Actual saved-byte mutation controls only; no GPU/API/SSH/process calls."""
import copy,importlib.util,json,pathlib,shutil,subprocess,sys,tempfile,unittest
sys.dont_write_bytecode=True
HERE=pathlib.Path(__file__).parent
spec=importlib.util.spec_from_file_location('kg_saved_archive',HERE/'archive-saved-run.py')
a=importlib.util.module_from_spec(spec);spec.loader.exec_module(a)
RUN=a.G/'runs/codex-fp8-kg-graph-v2'
GPU=a.read(RUN/'gpu.json')

class SavedOnly(unittest.TestCase):
    def test_complete_pinned_local_audit_is_reproducible(self):
        root=a.G/'codex/fp8-kg-root-final-v2.json'
        args=(RUN,root,'97e230f0308c6680c42fac686c433bd185c4da5c8bef9b47c379ee8ee017796d',
              '1034797a46793b7a8620e0361ae66a4e49d4d19162a401c4c6e5441cfd2ff507',
              '27997ce5343cc757dad2d5780e2a8e0f75172b67ef48fd530d5ce97e669b57c9')
        report=a.audit(*args)
        self.assertEqual(report,a.audit(*args))
        self.assertEqual(report['completed_run_inventory_files'],177)
        self.assertEqual(report['numerical']['NaN_output_count'],2043)
        self.assertEqual(report['progress']['events'],114)
        self.assertEqual(report['ownership']['local_owner_cleanup_pairs'],19)

    def test_actual91_case_inventory_and_zero_nan_payload_differences(self):
        report=a.numerical(GPU)
        self.assertEqual(report['cases'],91)
        self.assertEqual(report['cancellation_order_rejections'],3)
        self.assertEqual(report['NaN_payload_differences'],0)

    def test_missing_repeated_direct_scale_ids_and_projection_ids_rejected(self):
        for mutation in ('missing','repeat_scale','wrong_scale_bits','repeat_projection','shape','stride','typed_route'):
            gpu=copy.deepcopy(GPU)
            scale=next(r for r in gpu['correctness'] if r['kind']=='direct_full32_scale_edges')
            direct=next(r for r in gpu['correctness'] if r['kind']=='direct_k4096_projection')
            if mutation=='missing':gpu['correctness'].pop()
            elif mutation=='repeat_scale':scale['shift']+=1
            elif mutation=='wrong_scale_bits':scale['input_bits'][0]^=1
            elif mutation=='repeat_projection':direct['name']='all_finite_fn_codes'
            elif mutation=='shape':direct['k']=2048
            elif mutation=='stride':direct['activation_scale_strides']=[32,1]
            else:direct['mul_route']=0
            with self.subTest(mutation=mutation),self.assertRaises(ValueError):a.numerical(gpu)

    def test_accepted_flag_cannot_hide_nonfinite_inexact_or_failed_negatives(self):
        for mutation in ('nan_payload','finite_bits','canary','invalid_row','reference','negative','gate'):
            gpu=copy.deepcopy(GPU)
            direct=next(r for r in gpu['correctness'] if r['kind']=='direct_k4096_projection')
            if mutation=='nan_payload':direct['nan_payload_differing_elements']=1
            elif mutation=='finite_bits':direct['non_nan_bits_exact']=False
            elif mutation=='canary':direct['canaries_exact']=False
            elif mutation=='invalid_row':direct['invalid_rows_zero']=False
            elif mutation=='reference':direct['fp64_reference']['max_absolute_error']=float('nan')
            elif mutation=='negative':next(r for r in gpu['correctness'] if r.get('negative_group_order_rejected'))['negative_group_order_rejected']=False
            else:gpu['native_exactness_status']='PASS'
            with self.subTest(mutation=mutation),self.assertRaises(ValueError):a.numerical(gpu)

    def test_graph_controls_use_actual_receipts_and_reject_stale_handles_or_outputs(self):
        self.assertEqual(a.legacy.graphs(GPU)['graphs'],32)
        for mutation in ('handle','sentinel','timestamp','response'):
            gpu=copy.deepcopy(GPU);row=gpu['graph_controls'][0]
            if mutation=='handle':row['node_receipts'][0]['retained_event_handles_match']=False
            elif mutation=='sentinel':row['output_freshness'][0]['output_sentinel_overwritten']=False
            elif mutation=='timestamp':row['first_replay_us'][0]=row['pre_capture_us'][0]
            else:row['zero_one_four_control_us']['four']=row['zero_one_four_control_us']['empty']
            with self.subTest(mutation=mutation),self.assertRaises(ValueError):a.legacy.graphs(gpu)

    def test_all_raw_pairs_outlier_and_duplicate_controls_are_retained(self):
        rows=a.legacy.timings(GPU,GPU['scope'])
        self.assertEqual(len(rows),16)
        for raw,report in zip(GPU['timings'],rows):
            self.assertEqual(raw['baseline_candidate_pairs_us'],report['raw_AB_BA_pairs_us'])
            self.assertEqual(raw['baseline_duplicate_pairs_us'],report['raw_AA_pairs_us'])
            self.assertEqual(len(report['raw_AB_BA_pairs_us']),16)
            self.assertFalse(report['empty_control_subtracted'])
        gpu=copy.deepcopy(GPU);gpu['timings'][0]['baseline_candidate_pairs_us'].pop(0)
        with self.assertRaises(ValueError):a.legacy.timings(gpu,GPU['scope'])

    def test_finished_direct_stages_are_required_before_any_timing(self):
        parent=a.read(RUN/'parent-result.json')
        self.assertTrue(a.progress_check(RUN,parent)['all13_added_direct_stages_completed_before_timing'])
        with tempfile.TemporaryDirectory() as tmp:
            run=pathlib.Path(tmp)
            for name in ('progress.json','progress.jsonl'):shutil.copyfile(RUN/name,run/name)
            rows=[json.loads(s) for s in (run/'progress.jsonl').read_text().splitlines()]
            row=next(r for r in rows if r['event']=='END' and r['stage']=='direct-full32-scale-edges')
            row['stage']='wrong-completed-stage'
            (run/'progress.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows))
            with self.assertRaises(ValueError):a.progress_check(run,parent)

    def test_copied40_file_inventory_refuses_unsealed_bytecode_or_symlinks(self):
        manifest=a.read(a.F/'manifest.json')
        with tempfile.TemporaryDirectory() as tmp:
            bundle=pathlib.Path(tmp)/'copy';shutil.copytree(a.F,bundle);a.source_copy(bundle,manifest)
            extra=bundle/'unexpected.pyc';extra.write_bytes(b'UNSEALED CPU GENERATED')
            with self.assertRaises(ValueError):a.source_copy(bundle,manifest)
            extra.unlink();extra.symlink_to(bundle/'baseline.py')
            with self.assertRaises(ValueError):a.source_copy(bundle,manifest)

    def test_failed_v1_can_never_pass_completed_v2_gate(self):
        with self.assertRaises(ValueError):
            a.completed_gate(a.G/'runs/codex-fp8-kg-graph-v1',a.ROOT_REVIEW,'0'*64,'0'*64,'0'*64)
        parent=a.read(RUN/'parent-result.json');parent['checks']['owned_cleanup_zero']=False
        with self.assertRaises(ValueError):a.legacy.health_and_ownership(RUN,parent,a.read(RUN/'remote-result.json'))

    def test_cli_requires_completion_and_never_overwrites_archive(self):
        script=str(HERE/'archive-saved-run.py')
        process=subprocess.run([sys.executable,'-B',script,'--run',str(RUN),'--out','unused'],capture_output=True,text=True)
        self.assertEqual(process.returncode,2)
        with tempfile.TemporaryDirectory() as tmp:
            out=pathlib.Path(tmp)/'existing.json';out.write_text('CPU EXISTING RECEIPT')
            command=[sys.executable,'-B',script,'--parent-completion-confirmed','--run',str(RUN),'--out',str(out),'--root-final-receipt',str(a.ROOT_REVIEW),'--root-final-sha','0'*64,'--gpu-sha','0'*64,'--parent-sha','0'*64]
            self.assertNotEqual(subprocess.run(command,capture_output=True,text=True).returncode,0)
            self.assertEqual(out.read_text(),'CPU EXISTING RECEIPT')

if __name__=='__main__':unittest.main(verbosity=2)
