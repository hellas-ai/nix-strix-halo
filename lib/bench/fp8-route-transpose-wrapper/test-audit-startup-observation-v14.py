"""Completed journal milestone/PID association controls; no live calls."""
import copy, importlib.util, sys, unittest
from pathlib import Path
from unittest.mock import patch
sys.dont_write_bytecode = True
s=importlib.util.spec_from_file_location('v14_saved_milestones',Path(__file__).with_name('audit-startup-observation-v14.py'))
f=importlib.util.module_from_spec(s);s.loader.exec_module(f)

class MilestoneProof(unittest.TestCase):
    def test_actual_four_milestones_match_stable_process_ancestry(self):
        result=f.audit(21603,0)
        self.assertEqual(result['inventory_files'],24)
        self.assertEqual(len(result['local_owner_cleanup_pairs']),4)
        self.assertEqual(result['remote_aggregate_zero_exports'],4)
        self.assertFalse(result['production_health_PASS']);self.assertIsNone(result['cause_assigned'])
        for row in result['observations'].values():
            self.assertTrue(row['INFO_journal_routing_observed_for_milestones'])
            self.assertFalse(row['later_completion_milestones_selected'])

    def test_wrong_pid_later_milestone_or_source_pin_refuses(self):
        result=f.audit(21603,0);actual=f.F.read(f.R/'result.json')['nodes']['strix-3']
        observed=f.F.read(f.PRIOR)['observations']['strix-3'];stage=result['NSR_stage_source_pins']
        for mutation in ('PID','later','source'):
            rows=copy.deepcopy(actual);row=rows[0]['node_diagnostic']
            if mutation=='PID':
                next(e for e in row['journal']['selected_events'] if 'distributed_begin' in e['tags'])['pid']=999999
            elif mutation=='later':row['journal']['selected_event_counts']['distributed_end']=1
            else:row['production_stage_source_pins']['loaded_runtime_attested']=True
            with self.assertRaises(ValueError):f.milestone_binding('strix-3',rows,observed,stage)

    def test_missing_or_wrong_completion_refuses_before_reads(self):
        with patch.object(f.F,'sha',side_effect=AssertionError('No premature read')) as checked:
            for session,code in [(None,None),(21603,None),(21603,False),(21603,1),(40412,0)]:
                with self.assertRaises(ValueError):f.audit(session,code)
            checked.assert_not_called()

if __name__=='__main__':unittest.main(verbosity=2)
