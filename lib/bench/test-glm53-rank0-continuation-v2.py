"""Inherited six guards plus bounded read-only observation controls; no live actions."""
import copy, importlib.util, json, sys, tempfile, unittest
from pathlib import Path
from unittest.mock import patch
sys.dont_write_bytecode=True
P=Path(__file__).with_name('glm53-rank0-continuation-v2.py')
def load(name,path):
    s=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m
m=load('continuation_v2_tests',P)
prior=load('continuation_v1_inherited_guard_tests',P.with_name('test-glm53-rank0-continuation.py'))
prior.m=m;prior.P=P
class ContinuationGuards(prior.ContinuationGuards):
    def setUp(self):
        super().setUp()
        # Retained worker tests cover the original final guard/command path.
        # The new observer is tested through actual worker calls below.
        observer=patch.object(m,'mutation_pair',side_effect=lambda c:m.snapshot(c['host']))
        observer.start();self.addCleanup(observer.stop)

class FakeReadOnlyController:
    def __init__(self,out,cohorts):self.out=out;self.cohorts=cohorts;self.calls=[];self.observation_deadline=None
    def budget(self,value):return value
    def remote(self,host,action,expected,same_main):
        assert action=='snapshot';index=len(self.calls)//4
        self.calls.append((host,action,same_main));return copy.deepcopy(self.cohorts[index][host])

class ObservationalGuards(unittest.TestCase):
    def setUp(self):self.original=copy.deepcopy(m.failed_attempt()['before'])
    def bad_fd(self):
        rows=copy.deepcopy(self.original);rows['strix-3']['GPU']['proc_read_errors']={'FD_DISAPPEARED':1};return rows
    def test_actual_bad_first_observation_then_two_clean_accepts_and_keeps_every_error(self):
        with tempfile.TemporaryDirectory() as tmp:
            c=FakeReadOnlyController(Path(tmp),[self.bad_fd(),self.original,self.original])
            first,last=m.observed_pair(c,self.original,anchor=self.original)
            self.assertEqual(first,self.original);self.assertEqual(last,self.original);self.assertEqual(len(c.calls),12)
            self.assertIsNone(c.observation_deadline)
            sample=json.loads((c.out/'entry-sample-1.json').read_text())
            self.assertEqual(sample['rows']['strix-3']['GPU']['proc_read_errors'],{'FD_DISAPPEARED':1})
            self.assertEqual(json.loads((c.out/'entry-decision-3.json').read_text())['consecutive_zero_error_cohorts'],2)
            self.assertEqual(len(list(c.out.glob('entry-sample-*.json'))),3)

    def test_actual_exhaustion_and_nonretryable_errors_never_accept_or_add_samples(self):
        with tempfile.TemporaryDirectory() as tmp:
            c=FakeReadOnlyController(Path(tmp),[self.bad_fd() for _ in range(3)])
            with self.assertRaisesRegex(ValueError,'READONLY_OBSERVATION_COHORTS_EXHAUSTED'):m.observed_pair(c,self.original)
            self.assertEqual(len(c.calls),12);self.assertEqual(len(list(c.out.glob('entry-sample-*.json'))),3)
            self.assertIsNone(c.observation_deadline)
        for errors in ({'PermissionError':1},{'FD_DISAPPEARED':1,'LIVE_PROC_READ_FAILED':1},{'FD_DISAPPEARED':0}):
            with tempfile.TemporaryDirectory() as tmp:
                rows=copy.deepcopy(self.original);rows['strix-3']['GPU']['proc_read_errors']=errors
                c=FakeReadOnlyController(Path(tmp),[rows])
                with self.assertRaisesRegex(ValueError,'NONRETRYABLE_GPU_SCAN_ERROR'):m.observed_pair(c,self.original)
                self.assertEqual(len(c.calls),4);self.assertIsNotNone(json.loads((c.out/'entry-sample-1.json').read_text())['fatal_error'])

    def test_actual_main_config_boot_and_foreign_changes_are_fatal_before_any_mutation(self):
        for kind in ('main','source','boot','foreign'):
            with tempfile.TemporaryDirectory() as tmp:
                rows=copy.deepcopy(self.original);r=rows['strix-4']
                if kind=='main':
                    old=copy.deepcopy(r['main']);r['main']['birth']+=1
                    r['cgroup_processes']=[r['main'] if p==old else p for p in r['cgroup_processes']]
                    for client in r['GPU']['GPU_clients']:
                        if client['identity']==old:client['identity']=r['main']
                if kind=='source':r['source_pins']={}
                if kind=='boot':r['boot']='CHANGED_BOOT'
                if kind=='foreign':r['GPU']['GPU_clients'][0]['role']='OTHER_GPU_CLIENT'
                c=FakeReadOnlyController(Path(tmp),[self.bad_fd(),rows,self.original])
                with self.assertRaises(ValueError):m.observed_pair(c,self.original,anchor=self.original)
                self.assertEqual(len(c.calls),8);self.assertEqual({a for _,a,_ in c.calls},{'snapshot'})
                self.assertIsNotNone(json.loads((c.out/'entry-sample-2.json').read_text())['fatal_error'])

    def test_actual_deadline_refuses_partial_cohort_and_restores_sampling_scope(self):
        with tempfile.TemporaryDirectory() as tmp:
            c=FakeReadOnlyController(Path(tmp),[self.original]);ticks=iter([0,0,121,121])
            with patch.object(m.time,'monotonic',side_effect=lambda:next(ticks)),self.assertRaisesRegex(ValueError,'READONLY_OBSERVATION_DEADLINE'):
                m.observed_pair(c,self.original)
            self.assertEqual(len(c.calls),1);self.assertIsNone(c.observation_deadline)
            self.assertFalse(json.loads((c.out/'entry-sample-1.json').read_text())['complete_four_hosts'])

class NodeObservationalGuards(unittest.TestCase):
    def setUp(self):self.original=copy.deepcopy(m.failed_attempt()['before'])
    def context(self,path,action='stop',host='strix-4'):
        context={'host':host,'action':action,'expected':self.original[host],'same_main':False,
                 'remote_out':str(path),'source_sha256':m.sha(P),'expires_UTC_ns':m.time.time_ns()+30_000_000_000,
                 'approved_reboot_hosts':['strix-3'],'seconds':25}
        m.fresh(path/'node-budget.json',{'deadline_monotonic':m.time.monotonic()+25,'context_value_sha256':m.digest(context),'source_sha256':context['source_sha256']})
        return context
    def inactive(self,row):
        row=copy.deepcopy(row);row.update(main=None,active_state='inactive',cgroup_processes=[])
        row['GPU'].update(GPU_clients=[],proc_read_errors={});return row
    def test_actual_worker_bad_scan_then_two_clean_before_single_stop(self):
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp);context=self.context(path);row=copy.deepcopy(self.original['strix-4']);old=copy.deepcopy(row['main'])
            row['main']['birth']+=100;row['main']['pid']+=100
            row['cgroup_processes']=[row['main'] if p==old else p for p in row['cgroup_processes']]
            for client in row['GPU']['GPU_clients']:
                if client['identity']==old:client['identity']=row['main']
            bad=copy.deepcopy(row);bad['GPU']['proc_read_errors']={'FD_DISAPPEARED':1}
            with patch.object(m,'ticket'),patch.object(m,'snapshot',side_effect=[bad,row,row]) as observe,patch.object(m.subprocess,'run') as command:
                self.assertTrue(m.worker(context)['accepted']);self.assertEqual(observe.call_count,3)
                command.assert_called_once_with(['systemctl','stop','--no-block',m.UNIT],check=True,timeout=10)
            self.assertEqual(json.loads((path/'mutation-sample-1.json').read_text())['row']['GPU']['proc_read_errors'],{'FD_DISAPPEARED':1})
            self.assertEqual(json.loads((path/'mutation-decision-3.json').read_text())['decision'],'ACCEPT_PAIR')

    def test_actual_worker_exhaustion_errors_and_identity_changes_never_issue_command(self):
        for kind in ('exhausted','other_error','main','config','foreign'):
            with tempfile.TemporaryDirectory() as tmp:
                path=Path(tmp);context=self.context(path);good=copy.deepcopy(self.original['strix-4']);bad=copy.deepcopy(good)
                bad['GPU']['proc_read_errors']={'FD_DISAPPEARED':1};changed=copy.deepcopy(good)
                if kind=='main':
                    old=copy.deepcopy(changed['main']);changed['main']['birth']+=1
                    changed['cgroup_processes']=[changed['main'] if p==old else p for p in changed['cgroup_processes']]
                if kind=='config':changed['source_pins']={}
                if kind=='foreign':changed['GPU']['GPU_clients'][0]['role']='OTHER_GPU_CLIENT'
                if kind=='other_error':bad['GPU']['proc_read_errors']={'FD_DISAPPEARED':1,'PermissionError':1}
                samples=[bad,bad,bad] if kind=='exhausted' else ([bad] if kind=='other_error' else [bad,changed])
                with patch.object(m,'ticket'),patch.object(m,'snapshot',side_effect=samples) as observe,patch.object(m.subprocess,'run') as command:
                    with self.assertRaises(ValueError):m.worker(context)
                    command.assert_not_called();self.assertEqual(observe.call_count,len(samples))
                self.assertEqual(len(list(path.glob('mutation-sample-*.json'))),len(samples))

    def test_actual_reboot_start_and_repair_each_require_clean_pair_without_command_retry(self):
        for action in ('reboot','start','repair-path'):
            with tempfile.TemporaryDirectory() as tmp:
                path=Path(tmp);context=self.context(path,action,'strix-3');row=self.inactive(self.original['strix-3']);bad=copy.deepcopy(row)
                bad['GPU']['proc_read_errors']={'FD_DISAPPEARED':1};benign=path/'existing50';benign.write_bytes(m.PATH_BYTES)
                with patch.object(m,'PATH_FILE',str(benign)),patch.object(m,'ticket'),patch.object(m,'snapshot',side_effect=[bad,row,row]),patch.object(m.subprocess,'run') as command:
                    self.assertTrue(m.worker(context)['accepted'])
                    expected={'reboot':[['systemctl','reboot']], 'start':[['systemctl','reset-failed',m.UNIT],['systemctl','start','--no-block',m.UNIT]],'repair-path':[['systemctl','daemon-reload']]}[action]
                    self.assertEqual([call.args[0] for call in command.call_args_list],expected)
                self.assertEqual(json.loads((path/'mutation-decision-3.json').read_text())['consecutive_zero_error_samples'],2)

if __name__=='__main__':unittest.main(verbosity=2)
