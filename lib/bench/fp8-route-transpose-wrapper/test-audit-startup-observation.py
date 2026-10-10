"""Actual source functions on controlled rows plus completed saved-data negatives."""
import ast, copy, importlib.util, json, sys, tempfile, types, unittest
from pathlib import Path
from unittest.mock import patch
sys.dont_write_bytecode = True
s = importlib.util.spec_from_file_location('startup_saved_audit', Path(__file__).with_name('audit-startup-observation.py'))
f = importlib.util.module_from_spec(s); s.loader.exec_module(f)

def actual_function(name, namespace):
    node, _ = f.definition(f.B/'src/ownership.py', name)
    exec(compile(ast.Module(body=[node], type_ignores=[]), '<pinned-ownership-function>', 'exec'), namespace)
    return namespace[name]

class StartupEvidence(unittest.TestCase):
    def test_actual_sources_pinned_and_no_imported_collector(self):
        result = f.source_review()
        self.assertFalse(result['service_rows_feed_cleanup_known'])
        self.assertEqual(result['B3_source_files'], 42)
        self.assertNotIn('startup_readonly_owned_support', sys.modules)
        self.assertNotIn('torch', sys.modules); self.assertNotIn('triton', sys.modules)

    def test_actual_process_reader_does_not_update_ownership_known(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary); (root/'100').mkdir()
            (root/'sys/kernel/random').mkdir(parents=True)
            fields = ['S', '1', '100', '100'] + ['0']*15 + ['12345']
            (root/'100/stat').write_text('100 (model service) '+ ' '.join(fields))
            (root/'sys/kernel/random/boot_id').write_text('84394516-a48d-42ce-8f2b-4465f0cbc3c7\n')
            known = {300: 222}
            namespace = {'Path': lambda p: root/str(p).removeprefix('/proc/'), 'diagnostic_known': known}
            row = actual_function('process', namespace)(100)
            self.assertEqual((row['pid'], row['birth'], row['ppid']), (100, 12345, 1))
            self.assertEqual(known, {300: 222})

    def test_actual_scan_separates_service_tree_from_new_session_child(self):
        rows = {}
        def row(pid, ppid, session, birth):
            return dict(pid=pid, ppid=ppid, pgid=session, session=session, birth=birth, state='S', boot='fixed')
        rows.update({100: row(100, 1, 100, 10), 101: row(101, 100, 100, 11),
                     300: row(300, 200, 300, 30), 301: row(301, 300, 300, 31)})
        namespace = {'Path': lambda p: types.SimpleNamespace(iterdir=lambda: [types.SimpleNamespace(name=str(pid)) for pid in rows]),
                     'process': lambda pid: rows.get(pid), 'os': types.SimpleNamespace(getpid=lambda: 200)}
        scan = actual_function('scan', namespace); known = {300: 30}
        self.assertEqual(set(scan(300, known)), {300, 301})
        self.assertEqual(known, {300: 30, 301: 31})
        known = {300: 30, 101: 99}  # A stale unrelated PID birth does not select the service.
        self.assertEqual(set(scan(300, known)), {300, 301})
        rows[101]['ppid'] = 300  # Real descent, not a service name, determines ownership.
        self.assertEqual(set(scan(300, {300: 30})), {300, 301, 101})

    def test_missing_completion_is_rejected_before_source_or_saved_reads(self):
        with patch.object(f, 'source_review', side_effect=AssertionError('No premature read')) as review:
            for session, code in [(None, None), (38531, None), (True, 0), (38531, False), (38531, 1)]:
                with self.assertRaises(ValueError): f.audit(session, code)
            review.assert_not_called()

    def test_v10_exact_projection_and_memory_units(self):
        data = f.read(f.V10/'result.json'); rows = f.v10_summary(data)
        self.assertEqual(set(rows), f.HOSTS)
        self.assertAlmostEqual(rows['strix-3']['MemAvailable_GiB'], 114.24948501586914)
        bad = copy.deepcopy(data); bad['nodes']['strix-3'][0]['node_diagnostic']['journal']['selected_event_counts']['api_listening'] = 1
        with self.assertRaises(ValueError): f.v10_summary(bad)
        bad = copy.deepcopy(data); bad['nodes']['strix-3'][0]['node_diagnostic']['kernel_events'].append({'tags': ['gpu_reset']})
        with self.assertRaises(ValueError): f.v10_summary(bad)

    def test_v11_incomplete_collection_is_not_absence_or_health_pass(self):
        data = f.read(f.V11/'result.json'); result = f.v11_summary(data)
        self.assertEqual(result['observed_service_nodes'], 0)
        self.assertFalse(result['missing_process_or_socket_records_are_absence_evidence'])
        self.assertFalse(result['remote_zero_cleanup_proven_by_saved_records'])
        for key, value in [('nodes', {'strix-1': []}), ('production_health_qualified', True), ('causal_assignment', 'GPU')]:
            bad = copy.deepcopy(data); bad[key] = value
            with self.assertRaises(ValueError): f.v11_summary(bad)

    def test_aggregate_cannot_claim_historical_leader_reservation(self):
        positive = {'status': 'PASS', 'remaining_owned_descendants': [], 'anchor_reservation_claim': 'NOT_ASSERTED'}
        f.aggregate(positive)
        for key, value in [('leader_reserved_until_cleanup', True), ('remaining_owned_descendants', [100]), ('anchor_reservation_claim', 'ASSERTED')]:
            with self.assertRaises(ValueError): f.aggregate(dict(positive, **{key: value}))

    def test_actual_completed_saved_audit_keeps_incomplete_observation(self):
        result = f.audit(38531, 0)
        self.assertEqual(result['status'], 'AUDITED_V10_COLLECTION_V11_INCOMPLETE_NO_CAUSE')
        self.assertEqual(sorted(result['inventory_counts'].values()), [22, 24])
        self.assertFalse(result['production_health_PASS'])
        self.assertEqual(len(result['local_owner_cleanup_pairs'][str(f.V11)]), 4)
        self.assertEqual(result['v10_remote_aggregate_zero_exports'], 4)

if __name__ == '__main__':
    unittest.main(verbosity=2)
