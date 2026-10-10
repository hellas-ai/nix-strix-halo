"""Actual saved-row replay and targeted per-host collector guards; no live actions."""
import ast, copy, importlib.util, json, sys, tempfile, unittest
from pathlib import Path
from unittest.mock import patch
sys.dont_write_bytecode=True
P=Path(__file__).with_name('glm53-rank0-continuation-v4.py')
s=importlib.util.spec_from_file_location('continuation_v4_tests',P)
m=importlib.util.module_from_spec(s);s.loader.exec_module(m)
SAVED=m.G/'runs/codex-rank0-preflight-continuation-v3-20261010T1248Z'
SAVED_PINS={
 'preflight-sample-1.json':'0634141cc5a0988396c450a651a13a5e3f8514ba715f46a01e18761fc8dfcdfa',
 'preflight-sample-2.json':'8e8a6fc53fb54e5d34a9d7f851defc103f120e44246a6543cedae3573b5a1767',
 'preflight-sample-3.json':'931feefc7696369220699afd9d2d244abc31e24a19a878f12fb04c90de20df03',
 'preflight-sample-4.json':'cf70ded169eee8fc3ca75a4fb8535ff25fdfd2a5023563f3ef7394dd65d9291b',
 'preflight-sample-5.json':'b748bb48fba344b69b7b19d4c99174e2b6d70f690fdaa51419b694aa687c57fa',
 'preflight-sample-6.json':'9f376bb6608dedc758248a2041dfb9b212fe3ae98b47de475a6a959ed33e4675',
 'preflight-sample-7.json':'c770ddf4a9ebd6c4830d7233a2fbf878db0c4d284e017f0ca4a69b6f0246f896',
 'preflight-sample-8.json':'e8baf15ebe5342b4e61b49008cb859fe2084bd36175e9fd65133d12c1a08185e'}
def saved():
    for name,pin in SAVED_PINS.items():assert m.sha(SAVED/name)==pin
    return [m.read(SAVED/f'preflight-sample-{i}.json')['rows'] for i in range(1,9)]
class ReadOnlyController:
    def __init__(self,out,rounds):self.out=out;self.rounds=rounds;self.calls=[];self.observation_deadline=None
    def budget(self,value):return value
    def remote(self,host,action,expected,same_main):
        assert action=='snapshot';index=len(self.calls)//4
        self.calls.append((host,action,same_main));return copy.deepcopy(self.rounds[index][host])

class PerHostCaptureGuards(unittest.TestCase):
    def setUp(self):self.rounds=saved();self.original=m.failed_attempt()['before']
    def test_actual_saved_eight_rounds_replay_accepts_seventh_with_exact_native_provenance(self):
        # Confirm all eight archived rounds share fixed anchors; actual collector stops at seven.
        for rows in self.rounds:m.stable_cohorts(self.rounds[0],rows,self.original,allow_fd_disappeared=True)
        with tempfile.TemporaryDirectory() as tmp:
            c=ReadOnlyController(Path(tmp),self.rounds)
            before,repeat=m.observed_pair(c,self.original,label='replay')
            chosen={'strix-1':[6,7],'strix-2':[6,7],'strix-3':[6,7],'strix-4':[4,5]}
            self.assertEqual(len(c.calls),28);self.assertIsNone(c.observation_deadline)
            self.assertEqual({a for _,a,_ in c.calls},{'snapshot'})
            proof=m.read(c.out/'replay-pair-proof.json')
            self.assertEqual(proof['completed_rounds'],7)
            self.assertEqual(proof['pair_scope'],'ASYNCHRONOUS_PER_HOST_NATIVE_CAPTURE_PAIRS')
            self.assertFalse(proof['atomic_or_global_two_zero_cohorts_claim'])
            self.assertFalse(proof['capture_clocks_synchronized_claim'])
            for host,indices in chosen.items():
                self.assertEqual(before[host],self.rounds[indices[0]-1][host])
                self.assertEqual(repeat[host],self.rounds[indices[1]-1][host])
                for metadata,index in zip(proof['host_pairs'][host],indices):
                    row=self.rounds[index-1][host];source=c.out/f'replay-sample-{index}.json'
                    self.assertEqual(metadata,{'sample_index':index,'sample_file':source.name,
                        'sample_sha256':m.sha(source),'capture_UTC_ns':row['capture_UTC_ns'],'row_sha256':m.digest(row)})
                    self.assertEqual(m.read(source)['rows'][host],row)
            for index in range(1,8):self.assertEqual(m.read(c.out/f'replay-sample-{index}.json')['rows'],self.rounds[index-1])
            decision=m.read(c.out/'replay-decision-7.json')
            self.assertEqual(decision['decision'],'ACCEPT_PER_HOST_PAIRS')
            self.assertFalse(decision['zero_scan_errors_by_host']['strix-4'])
            self.assertEqual(decision['consecutive_zero_error_samples_by_host']['strix-4'],0)
            self.assertEqual(decision['certified_pair_sample_indices']['strix-4'],[4,5])
            self.assertFalse((c.out/'replay-sample-8.json').exists())

    def test_actual_after_certification_main_boot_source_config_foreign_and_non_fd_errors_are_fatal(self):
        for kind in ('main','boot','source','config','foreign','other_error'):
            with self.subTest(kind=kind),tempfile.TemporaryDirectory() as tmp:
                rounds=copy.deepcopy(self.rounds[:3])
                # Native positive replay stays untouched. Negatives use the pinned earlier
                # active cohort so main/client changes remain structurally meaningful.
                for rows in rounds:rows['strix-1']=copy.deepcopy(self.original['strix-1'])
                rows=rounds[2];r=rows['strix-1']
                if kind=='main':
                    old=copy.deepcopy(r['main']);r['main']['birth']+=1
                    r['cgroup_processes']=[r['main'] if v==old else v for v in r['cgroup_processes']]
                    for client in r['GPU']['GPU_clients']:
                        if client['identity']==old:client['identity']=r['main']
                    r['GPU']['proc_read_errors']={'FD_DISAPPEARED':1}
                if kind=='boot':r['boot']='CHANGED_BOOT'
                if kind=='source':r['source_pins']={}
                if kind=='config':r['command']['normalized_sha256']='CHANGED_CONFIG'
                if kind=='foreign':r['GPU']['GPU_clients'][0]['role']='OTHER_GPU_CLIENT'
                if kind=='other_error':r['GPU']['proc_read_errors']={'FD_DISAPPEARED':1,'PermissionError':1}
                c=ReadOnlyController(Path(tmp),rounds)
                with self.assertRaises(ValueError):m.observed_pair(c,self.original,anchor=rounds[0])
                self.assertEqual(len(c.calls),12)
                self.assertEqual(m.read(c.out/'entry-decision-2.json')['certified_pair_sample_indices']['strix-1'],[1,2])
                self.assertIsNotNone(m.read(c.out/'entry-sample-3.json')['fatal_error'])
                self.assertFalse((c.out/'entry-pair-proof.json').exists());self.assertIsNone(c.observation_deadline)

    def test_actual_one_host_without_consecutive_clean_pair_exhausts_all_eight(self):
        rounds=[]
        for index in range(1,9):
            rows=copy.deepcopy(self.rounds[3])
            if index%2:rows['strix-3']['GPU']['proc_read_errors']={'FD_DISAPPEARED':1}
            rounds.append(rows)
        with tempfile.TemporaryDirectory() as tmp:
            c=ReadOnlyController(Path(tmp),rounds)
            with self.assertRaisesRegex(ValueError,'READONLY_OBSERVATION_COHORTS_EXHAUSTED'):m.observed_pair(c,self.original)
            self.assertEqual(len(c.calls),32);self.assertEqual(len(list(c.out.glob('entry-sample-*.json'))),8)
            self.assertEqual(set(m.read(c.out/'entry-decision-8.json')['certified_pair_sample_indices']),{'strix-1','strix-2','strix-4'})
            self.assertFalse((c.out/'entry-pair-proof.json').exists());self.assertIsNone(c.observation_deadline)

    def test_actual_deadline_refuses_partial_round_and_preserves_failed_sample(self):
        with tempfile.TemporaryDirectory() as tmp:
            c=ReadOnlyController(Path(tmp),self.rounds);ticks=iter([0,0,121,121])
            with patch.object(m.time,'monotonic',side_effect=lambda:next(ticks)),self.assertRaisesRegex(ValueError,'READONLY_OBSERVATION_DEADLINE'):
                m.observed_pair(c,self.original)
            self.assertEqual(len(c.calls),1);self.assertIsNone(c.observation_deadline)
            sample=m.read(c.out/'entry-sample-1.json')
            self.assertFalse(sample['complete_four_hosts']);self.assertIsNotNone(sample['fatal_error'])
            self.assertFalse((c.out/'entry-pair-proof.json').exists())

    def test_actual_preflight_binds_same_proof_and_unmodified_returned_rows(self):
        with tempfile.TemporaryDirectory() as tmp:
            c=ReadOnlyController(Path(tmp),self.rounds);c.source=P;c.lease={'scoped':'CPU_TEST_ONLY'}
            m.fresh(c.out/'local-plan.json',{'scoped':'CPU_TEST_ONLY'})
            rows=m.preflight(c);receipt=m.read(c.out/'preflight.json')
            self.assertEqual(receipt['before'],rows)
            self.assertEqual(receipt['readonly_pair_proof'],m.read(c.out/'preflight-pair-proof.json'))
            self.assertEqual(receipt['repeat']['strix-4'],self.rounds[4]['strix-4'])
            self.assertFalse(receipt['complete_GPU_exclusivity_claim'])

    def test_source_delta_preserves_actual_mutation_pair_and_all_mutation_boundaries(self):
        old=P.with_name('glm53-rank0-continuation-v3.py').read_text();new=P.read_text()
        def functions(text):
            tree=ast.parse(text);lines=text.splitlines(keepends=True)
            return {n.name:''.join(lines[n.lineno-1:n.end_lineno]) for n in tree.body if isinstance(n,(ast.FunctionDef,ast.ClassDef))}
        a,b=functions(old),functions(new)
        self.assertEqual(set(a),set(b))
        self.assertEqual({name for name in a if a[name]!=b[name]},{'local_plan','observed_pair','preflight'})
        for name in ('mutation_pair','worker','node','approved','run','Controller','stable_cohorts','clients'):
            self.assertEqual(a[name],b[name])
        self.assertEqual(str(m.REMOTE_ROOT),'/run/glm53-rank0-continuation-v4')

if __name__=='__main__':unittest.main(verbosity=2)
