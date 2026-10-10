"""Completed v13 metadata identities/scope controls; no collector import."""
import copy, importlib.util, sys, unittest
from pathlib import Path
from unittest.mock import patch
sys.dont_write_bytecode = True
s = importlib.util.spec_from_file_location('v13_saved_metadata', Path(__file__).with_name('audit-startup-observation-v13.py'))
f = importlib.util.module_from_spec(s); s.loader.exec_module(f)

class MetadataProof(unittest.TestCase):
    def rows(self):
        data = f.F.read(f.R/'result.json')
        prior = f.F.read(f.G/'codex/production-after-serial-v3-recovery-root-final-v1.json')['after']
        return data['nodes']['strix-3'], prior['strix-3']

    def test_actual_completed_collection_is_metadata_only(self):
        result = f.audit(40412, 0)
        self.assertEqual(result['inventory_files'], 22)
        self.assertEqual(len(result['local_owner_cleanup_pairs']), 4)
        self.assertEqual(result['remote_aggregate_zero_exports'], 4)
        self.assertEqual({h:r['process_count'] for h,r in result['observations'].items()}, {'strix-1':4,'strix-2':4,'strix-3':5,'strix-4':4})
        self.assertFalse(result['production_health_PASS'])
        self.assertFalse(result['production_runtime_loaded_attestation'])
        self.assertIsNone(result['cause_assigned'])

    def test_disconnected_process_wrong_birth_or_runtime_rejects(self):
        original, prior = self.rows()
        for mutation in ('tree', 'birth', 'runtime'):
            rows = copy.deepcopy(original); node = rows[0]['process_observation']
            if mutation == 'tree': node['processes'][-1]['identity']['ppid'] = 1
            elif mutation == 'birth': node['unit_main']['birth'] += 1
            else: next(r for r in node['processes'] if r['runtime_paths'])['runtime_paths'] = []
            with self.assertRaises(ValueError): f.node_observation('strix-3', rows, prior)

    def test_histogram_hash_scope_or_counter_change_rejects(self):
        original, prior = self.rows()
        for mutation in ('threads', 'hash', 'raw', 'GPU'):
            rows = copy.deepcopy(original); node = rows[0]['process_observation']; launcher = next(r for r in node['processes'] if r['runtime_paths'])
            if mutation == 'threads': launcher['threads'] += 1
            elif mutation == 'hash': launcher['unrecognized_wait_channel_sha256_counts'] = {'not-a-hash':1}
            elif mutation == 'raw': node['raw_args_env_persisted'] = True
            else: node['GPU_calls'] = True
            with self.assertRaises(ValueError): f.node_observation('strix-3', rows, prior)

    def test_unknown_socket_holder_missing_dist_or_api_listener_rejects(self):
        original, prior = self.rows()
        for mutation in ('holder', 'dist', 'API'):
            rows = copy.deepcopy(original); node = rows[0]['process_observation']
            if mutation == 'holder': node['owned_IP_sockets'][0]['pids'] = [999999]
            elif mutation == 'dist':
                for row in node['owned_IP_sockets']:
                    if row['state'] == 'ESTABLISHED': row['remote']['port'] = 1
            else: node['owned_IP_sockets'][0]['local']['port'] = 31041
            with self.assertRaises(ValueError): f.node_observation('strix-3', rows, prior)

    def test_premature_completion_refuses_before_reads(self):
        with patch.object(f.F,'sha',side_effect=AssertionError('No premature source read')) as checked:
            for session,code in [(None,None),(40412,None),(40412,False),(40412,1),(42456,0)]:
                with self.assertRaises(ValueError): f.audit(session,code)
            checked.assert_not_called()

if __name__ == '__main__': unittest.main(verbosity=2)
