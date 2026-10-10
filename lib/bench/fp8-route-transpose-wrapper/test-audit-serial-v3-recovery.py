"""Source and completed saved-failure checks; no live actions or health PASS."""
import copy, importlib.util, json, sys, tempfile, unittest
from pathlib import Path
from unittest.mock import patch
sys.dont_write_bytecode=True
s=importlib.util.spec_from_file_location('recovery_saved_negative_tests',Path(__file__).with_name('audit-serial-v3-recovery.py'))
f=importlib.util.module_from_spec(s);s.loader.exec_module(f)

class SavedSource(unittest.TestCase):
    def test_source_only_prior441_and_B3_support_pins(self):
        result=f.source_review();self.assertTrue(result['prior441_pins_verified'])
        self.assertFalse(result['production_runtime_attested']);self.assertNotIn('run_inventory',result)
        self.assertEqual(result['status'],'SOURCE_REVIEW_ONLY_RECOVERY_FINAL_UNASSESSED')
        self.assertNotIn('torch',sys.modules);self.assertNotIn('triton',sys.modules)

    def test_missing_completion_signal_refuses_before_source_or_result_read(self):
        with patch.object(f,'source_review',side_effect=AssertionError('No final read without completion')) as review:
            for session,code in ((None,None),(False,0),(0,0),(63466,None),(63466,False),(63466,2)):
                with self.assertRaises(ValueError):f.final_audit(session,code)
            review.assert_not_called()

    def test_completed_failure_is_accepted_for_audit_without_assuming_success(self):
        with patch.object(f,'source_review',side_effect=RuntimeError('Saved source audit reached')) as review:
            for code in (0,1):
                with self.assertRaisesRegex(RuntimeError,'Saved source audit reached'):f.final_audit(63466,code)
            self.assertEqual(review.call_count,2)

    def test_actual_completed_failure_and_independent_root_inventory_agree(self):
        result=f.final_audit(63466,1)
        archived=f.read(f.G/'codex/production-after-serial-v3-prefill-final-v1.json')
        root=f.read(f.G/'codex/production-after-serial-v3-recovery-root-final-v1.json')
        self.assertEqual(result,archived)
        self.assertEqual(result['run_inventory'],root['run_inventory'])
        self.assertEqual(result['before'],root['before']);self.assertEqual(result['after'],root['after'])
        self.assertEqual(result['checks'],root['checks']);self.assertEqual(result['failures'],root['failures'])
        self.assertEqual(result['status'],'AUDITED_COMPLETED_RECOVERY_FAILED_HEALTH_OR_CHECKS')
        self.assertFalse(result['production_restored']);self.assertFalse(result['strict_idle_zero'])
        self.assertFalse(result['exact_ready_and_independent_untrimmed42_finishstop'])
        self.assertEqual((result['inventory_files'],len(result['local_owner_cleanup_pairs']),len(result['remote_launch_cleanup_pairs'])),(279,23,8))
        self.assertTrue(result['all_owner_cleanup_certificates_zero'])
        self.assertEqual({row['phase'] for row in result['failures']},{'exact_ready42_stop','independent_chat42_stop','strict_idle'})

    def test_reported_success_cannot_qualify_actual_failed_recovery(self):
        with self.assertRaisesRegex(ValueError,'Observed completed status agrees with saved result'):
            f.final_audit(63466,0)

    def test_exact_untrimmed_chat_and_finish_reason(self):
        positive={'status':'PASS','answer':'42','finish_reason':'stop','raw_response_persisted':False}
        self.assertEqual(f.exact_chat(positive),positive)
        for key,value in [('answer','42 '),('answer','142'),('finish_reason','length'),('raw_response_persisted',True)]:
            bad=dict(positive);bad[key]=value
            with self.assertRaises(ValueError):f.exact_chat(bad)
        with self.assertRaises(ValueError):f.exact_chat({'status':'PASS','answer':'42'})

    def test_seven_key_strict_idle_types_missing_and_busy(self):
        positive={'loads':[{key:0 for key in f.IDLE_KEYS}]};self.assertEqual(f.strict_idle(positive),positive)
        for key in f.IDLE_KEYS:
            for value in (False,1,-1,None):
                bad=copy.deepcopy(positive);bad['loads'][0][key]=value
                with self.assertRaises(ValueError):f.strict_idle(bad)
            bad=copy.deepcopy(positive);bad['loads'][0].pop(key)
            with self.assertRaises(ValueError):f.strict_idle(bad)
        for bad in ({'loads':[]},{'loads':[{}]},dict(positive,unapproved=True)):
            with self.assertRaises(ValueError):f.strict_idle(bad)

    def test_actual_saved_snapshot_schema_offers_no_current_health_claim(self):
        path=next(f.R.glob('snapshot-stage-*.json'));rows=f.read(path);self.assertEqual(f.snapshot(rows),rows)
        for field,value in [('pid',False),('birth',0),('active',False),('boot','not-a-boot'),('dropins',[])]:
            bad=copy.deepcopy(rows);bad['strix-1'][field]=value
            with self.assertRaises(ValueError):f.snapshot(bad)

    def test_child_ledger_actual_completed_remove_and_corruption(self):
        name='production-remove';original=f.R/'owned'
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            for suffix in ('-owner.json','-cleanup.json','-descendants.json','-stderr-summary.json'):
                (root/(name+suffix)).write_bytes((original/(name+suffix)).read_bytes())
            self.assertEqual(set(f.local_closure(root)),{name})
            cleanup=root/(name+'-cleanup.json');good=cleanup.read_bytes()
            bad=f.read(cleanup);bad['remaining_owned_descendants']=[123];cleanup.write_text(json.dumps(bad))
            with self.assertRaises(ValueError):f.local_closure(root)
            cleanup.write_bytes(good);owner=root/(name+'-owner.json');bad=f.read(owner);bad['exec_gate']='Already executing'
            owner.write_text(json.dumps(bad))
            with self.assertRaises(ValueError):f.local_closure(root)
            owner.unlink()
            with self.assertRaises(ValueError):f.local_closure(root)

    def test_aggregate_reservation_claim_is_distinct_from_child_reservation(self):
        positive={'status':'PASS','remaining_owned_descendants':[],'anchor_reservation_claim':'NOT_ASSERTED'};f.aggregate(positive)
        for key,value in [('leader_reserved_until_cleanup',True),('remaining_owned_descendants',[1]),('anchor_reservation_claim','ASSERTED')]:
            bad=dict(positive);bad[key]=value
            with self.assertRaises(ValueError):f.aggregate(bad)

if __name__=='__main__':unittest.main(verbosity=2)
