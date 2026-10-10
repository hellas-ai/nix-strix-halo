"""Mutation checks of completed saved native records; no live/device operations."""
import copy,importlib.util,json,pathlib,shutil,subprocess,sys,tempfile,unittest
sys.dont_write_bytecode=True
HERE=pathlib.Path(__file__).parent
spec=importlib.util.spec_from_file_location('bn_saved_archive',HERE/'archive-saved-run.py')
a=importlib.util.module_from_spec(spec);spec.loader.exec_module(a)
RUN=a.G/'runs/codex-fp8-blockn-graph-v1'
GPU=a.read(RUN/'gpu.json')
ROOT=a.G/'codex/fp8-blockn-root-final-v1.json'
ROOT_SHA='4457b28960f055eb9edc3c7badd1b483676e6de736b6a44a51b7e19b80cccfee'
GPU_SHA='dc3a139eecbce4bee2831a093b08026b0f95da3124f641c3431b9a5989019b1f'
PARENT_SHA='7be9bf3e218cb3bb5750ea6b63415e65bcf59dd6f9eaf07eefe6fbb9dac0ba62'
ARGS=(RUN,ROOT,ROOT_SHA,GPU_SHA,PARENT_SHA)

class SavedOnly(unittest.TestCase):
    def test_completed_source_owner_health_audit_is_reproducible(self):
        report=a.audit(*ARGS)
        self.assertEqual(report,a.audit(*ARGS))
        self.assertEqual(report['completed_run_inventory_files'],139)
        self.assertEqual(report['source_files'],21)
        self.assertEqual(report['launch_inventory_files'],25)
        self.assertEqual(report['numerical']['NaN_output_count'],2043)
        self.assertEqual(report['progress']['events'],124)
        self.assertEqual(report['ownership']['local_owner_cleanup_pairs'],19)
        self.assertIn('NATIVE_COMPARISONS',report['numerical']['status'])

    def test_row_contracts_cannot_attest_native_origin(self):
        rows=a.numerical_rows(GPU['correctness'],True,GPU['native_exactness_status'])
        self.assertEqual(rows['status'],'ROW_CONTRACTS_PASS_ORIGIN_NOT_ATTESTED')
        for marker in ('CPU_FAKE_ONLY','GPU_initialized','GPU_run','numerical_evidence'):
            gpu=copy.deepcopy(GPU);gpu[marker]=False
            with self.subTest(marker=marker),self.assertRaises(ValueError):a.numerical(gpu)
        gpu=copy.deepcopy(GPU);gpu['status']='CPU_FAKE_COMPATIBILITY_PASS'
        with self.assertRaises(ValueError):a.numerical(gpu)

    def test_all95_unique_case_identities_and_fullN_controls_required(self):
        for mutation in ('missing','repeat_scale','scale_bits','repeat_fullN','fullN_width','fullN_stride','typed_rows','typed_topk'):
            gpu=copy.deepcopy(GPU)
            full=next(r for r in gpu['correctness'] if r['kind']=='full_gate_up_geometry')
            scale=next(r for r in gpu['correctness'] if r['kind']=='direct_full32_scale_edges')
            if mutation=='missing':gpu['correctness'].pop()
            elif mutation=='repeat_scale':scale['shift']+=1
            elif mutation=='scale_bits':scale['input_bits'][0]^=1
            elif mutation=='repeat_fullN':full['routing']='shared8'
            elif mutation=='fullN_width':full['n']=128
            elif mutation=='fullN_stride':full['activation_scale_strides']=[32,1]
            elif mutation=='typed_rows':full['rows']=4.0
            else:full['topk']=8.0
            with self.subTest(mutation=mutation),self.assertRaises(ValueError):a.numerical(gpu)

    def test_accepted_flags_do_not_hide_bits_nans_reference_or_negatives(self):
        for mutation in ('payload','bits','canary','invalid','reference','known_output','weight_index','group_order','repeated_index','finite_fullN','gate'):
            gpu=copy.deepcopy(GPU)
            full=next(r for r in gpu['correctness'] if r['kind']=='full_gate_up_geometry')
            if mutation=='payload':full['nan_payload_differing_elements']=1
            elif mutation=='bits':full['non_nan_bits_exact']=False
            elif mutation=='canary':full['canaries_exact']=False
            elif mutation=='invalid':full['invalid_rows_zero']=False
            elif mutation=='reference':next(r for r in gpu['correctness'] if 'fp64_reference' in r)['fp64_reference']['max_absolute_error']=float('nan')
            elif mutation=='known_output':full['known_cancellation_output_exact']=False
            elif mutation=='weight_index':full['negative_weight_scale_row_index_rejected']=False
            elif mutation=='group_order':full['negative_group_order_rejected']=False
            elif mutation=='repeated_index':full['repeated_scalar_wrong_index_rejected']=0
            elif mutation=='finite_fullN':full['nan_count']=1
            else:gpu['native_exactness_status']='PASS'
            with self.subTest(mutation=mutation),self.assertRaises(ValueError):a.numerical(gpu)

    def test_candidate_actual_grid_BN_and_compiled_shared_metadata_required(self):
        self.assertEqual(a.dispatches(GPU)['fullN_compiled_shared_bytes'],[128,256])
        for mutation in ('bn','grid','shared','float_shared','route_flag','missing','repeat','count_scope'):
            gpu=copy.deepcopy(GPU);lane=gpu['actual_dispatches'][1]
            full=next(r for r in lane if r['n']==1024 and r['activation_scale_strides']==[64,2])
            if mutation=='bn':full['BLOCK_N']=2
            elif mutation=='grid':full['dispatched_grid'][0]=512
            elif mutation=='shared':full['compiled_shared_bytes']=128
            elif mutation=='float_shared':full['compiled_shared_bytes']=256.0
            elif mutation=='route_flag':full['skip_zero']=1
            elif mutation=='missing':lane.pop()
            elif mutation=='repeat':lane.append(copy.deepcopy(full))
            else:full['count_scope']='GPU replay executions'
            with self.subTest(mutation=mutation),self.assertRaises(ValueError):a.dispatches(gpu)

    def test_actual_graph_topology_timestamp_sentinel_controls(self):
        a.typed_capture(GPU);self.assertEqual(a.legacy.graphs(GPU)['graphs'],32)
        for mutation in ('handle','float_nodes','sentinel','stale','response'):
            gpu=copy.deepcopy(GPU);row=gpu['graph_controls'][0]
            if mutation=='handle':row['node_receipts'][0]['retained_event_handles_match']=False
            elif mutation=='float_nodes':row['node_receipts'][0]['node_count']=3.0
            elif mutation=='sentinel':row['output_freshness'][0]['output_sentinel_overwritten']=False
            elif mutation=='stale':row['first_replay_us'][0]=row['pre_capture_us'][0]
            else:row['zero_one_four_control_us']['four']=row['zero_one_four_control_us']['empty']
            with self.subTest(mutation=mutation),self.assertRaises(ValueError):
                a.typed_capture(gpu);a.legacy.graphs(gpu)

    def test_all_raw_pairs_first_samples_AA_empty_noise_retained(self):
        rows=a.legacy.timings(GPU,GPU['scope'])
        self.assertEqual(len(rows),16)
        for raw,report in zip(GPU['timings'],rows):
            self.assertEqual(raw['baseline_candidate_pairs_us'],report['raw_AB_BA_pairs_us'])
            self.assertEqual(raw['baseline_duplicate_pairs_us'],report['raw_AA_pairs_us'])
            self.assertEqual(raw['empty_event_control_us'],report['raw_empty_event_control_us'])
            self.assertFalse(report['empty_control_subtracted'])
        for mutation in ('drop_first','nan','subtract','median','float_rows'):
            gpu=copy.deepcopy(GPU);row=gpu['timings'][0]
            if mutation=='drop_first':row['baseline_candidate_pairs_us'].pop(0)
            elif mutation=='nan':row['baseline_candidate_pairs_us'][0][0]=float('nan')
            elif mutation=='subtract':row['empty_control_subtracted']=True
            elif mutation=='median':row['median_paired_delta_us']+=1
            else:row['rows']=1.0
            with self.subTest(mutation=mutation),self.assertRaises(ValueError):
                a.typed_capture(gpu);a.legacy.timings(gpu,GPU['scope'])

    def test_all18_direct_stages_must_finish_before_any_timing(self):
        parent=a.read(RUN/'parent-result.json')
        self.assertTrue(a.progress_check(RUN,parent)['all18_added_direct_stages_completed_before_timing'])
        with tempfile.TemporaryDirectory() as tmp:
            run=pathlib.Path(tmp)
            for name in ('progress.json','progress.jsonl'):shutil.copyfile(RUN/name,run/name)
            rows=[json.loads(s) for s in (run/'progress.jsonl').read_text().splitlines()]
            for row in rows:
                if row['stage']=='full-gate-up-control-M4-uniform64':row['stage']='unqualified-early-stage'
            (run/'progress.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows))
            with self.assertRaises(ValueError):a.progress_check(run,parent)

    def test_copied21_source_namespace_refuses_extra_bytecode_and_symlinks(self):
        manifest=a.read(a.F/'manifest.json')
        with tempfile.TemporaryDirectory() as tmp:
            bundle=pathlib.Path(tmp)/'copy';shutil.copytree(a.F,bundle);a.source_copy(bundle,manifest)
            extra=bundle/'unexpected.pyc';extra.write_bytes(b'UNSEALED CPU GENERATED')
            with self.assertRaises(ValueError):a.source_copy(bundle,manifest)
            extra.unlink();extra.symlink_to(bundle/'baseline.py')
            with self.assertRaises(ValueError):a.source_copy(bundle,manifest)

    def test_native_owner_command_runtime_namespace_and_identity_binding(self):
        parent=a.read(RUN/'parent-result.json');remote=a.read(RUN/'remote-result.json');plan=a.read(a.F/'plan.json')
        a.typed_ownership(RUN,parent,remote,plan)
        with tempfile.TemporaryDirectory() as tmp:
            run=pathlib.Path(tmp)
            # Same saved basename is part of the remote namespace attestation.
            run=run/RUN.name;run.mkdir()
            for path in RUN.glob('*.owner.json'):shutil.copyfile(path,run/path.name)
            for name in ('fixture-owner.json','guardian-owner.json','subreaper.json','remote-directory.txt','lock-attestation.json'):shutil.copyfile(RUN/name,run/name)
            original=a.read(run/'fixture-owner.json')
            for mutation in ('wrong_runtime','wrong_helper','wrong_out','float_birth'):
                owner=copy.deepcopy(original)
                if mutation=='wrong_runtime':owner['argv'][0]='/usr/bin/python3'
                elif mutation=='wrong_helper':owner['argv'][1]='/tmp/unpinned.py'
                elif mutation=='wrong_out':owner['argv'][-1]='/tmp/prior.json'
                else:owner['birth']=float(owner['birth'])
                (run/'fixture-owner.json').write_text(json.dumps(owner))
                with self.subTest(mutation=mutation),self.assertRaises(ValueError):a.typed_ownership(run,parent,remote,plan)

    def test_health_cleanup_and_strict_idle_cannot_be_hidden_by_exit_zero(self):
        parent=a.read(RUN/'parent-result.json');parent['checks']['owned_cleanup_zero']=False
        with self.assertRaises(ValueError):a.legacy.health_and_ownership(RUN,parent,a.read(RUN/'remote-result.json'))
        for value in (1,False,0.0):
            loads=a.read(RUN/'idle-before.json')['loads'];loads[0]['num_running_reqs']=value
            with self.subTest(value=value),self.assertRaises(ValueError):a.legacy.strict_idle(loads)

    def test_cpu_receipt_cannot_promote_native_and_completed_pins_are_required(self):
        with self.assertRaises(ValueError):a.completed_gate(RUN,a.ROOT_REVIEW,a.ROOT_REVIEW_SHA,GPU_SHA,PARENT_SHA)
        with self.assertRaises(ValueError):a.completed_gate(RUN,ROOT,ROOT_SHA,'0'*64,PARENT_SHA)

    def test_cli_requires_completion_and_never_overwrites_saved_archive(self):
        script=str(HERE/'archive-saved-run.py')
        process=subprocess.run([sys.executable,'-B',script,'--run',str(RUN),'--out','unused'],capture_output=True,text=True)
        self.assertEqual(process.returncode,2)
        with tempfile.TemporaryDirectory() as tmp:
            out=pathlib.Path(tmp)/'existing.json';out.write_text('PRESERVED CPU RECEIPT')
            command=[sys.executable,'-B',script,'--parent-completion-confirmed','--run',str(RUN),'--out',str(out),'--root-final-receipt',str(ROOT),'--root-final-sha',ROOT_SHA,'--gpu-sha',GPU_SHA,'--parent-sha',PARENT_SHA]
            self.assertNotEqual(subprocess.run(command,capture_output=True,text=True).returncode,0)
            self.assertEqual(out.read_text(),'PRESERVED CPU RECEIPT')
            link=pathlib.Path(tmp)/'symlink.json';link.symlink_to(out)
            command[command.index('--out')+1]=str(link)
            self.assertNotEqual(subprocess.run(command,capture_output=True,text=True).returncode,0)
            self.assertEqual(out.read_text(),'PRESERVED CPU RECEIPT')
            target=pathlib.Path(tmp)/'real';target.mkdir()
            alias=pathlib.Path(tmp)/'alias';alias.symlink_to(target,target_is_directory=True)
            command[command.index('--out')+1]=str(alias/'fresh.json')
            self.assertNotEqual(subprocess.run(command,capture_output=True,text=True).returncode,0)
            self.assertFalse((target/'fresh.json').exists())

if __name__=='__main__':unittest.main(verbosity=2)
