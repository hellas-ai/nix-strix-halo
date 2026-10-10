"""Six local continuation guards; real mode calls and network are forbidden."""
import ast, contextlib, copy, importlib.util, io, json, sys, unittest
from pathlib import Path
from unittest.mock import patch
sys.dont_write_bytecode=True
P=Path(__file__).with_name('glm53-rank0-continuation.py')
s=importlib.util.spec_from_file_location('continuation_guards',P);m=importlib.util.module_from_spec(s);s.loader.exec_module(m)

class ContinuationGuards(unittest.TestCase):
    def setUp(self):self.original=copy.deepcopy(m.failed_attempt()['before'])
    def inactive(self,row):
        row=copy.deepcopy(row);row.update(main=None,active_state='inactive',cgroup_processes=[])
        row['GPU'].update(GPU_clients=[],proc_read_errors={});return row

    def test_actual_default_main_is_local_and_failed_attempt_proves_no_old_reboot(self):
        output=io.StringIO()
        with patch.object(sys,'argv',[str(P)]),patch.object(m,'run',side_effect=AssertionError('REMOTE_MODE_FORBIDDEN')),patch.object(m,'node',side_effect=AssertionError('NODE_MODE_FORBIDDEN')),contextlib.redirect_stdout(output):self.assertEqual(m.main(),0)
        plan=json.loads(output.getvalue());self.assertFalse(plan['live_action_performed'])
        self.assertEqual(plan['failed_attempt']['authorization_receipt_sha256'],m.AUTHORIZATION_SHA)
        tree=ast.parse(P.read_text());packet={'schema','approved','reboot_hosts','controller_source_sha256','preflight_path','preflight_sha256','authorization_receipt_sha256'}
        template=[n for n in ast.walk(tree) if isinstance(n,ast.Dict) and any(isinstance(k,ast.Constant) and k.value=='authorization_receipt_sha256' for k in n.keys)]
        self.assertEqual(len(template),1);self.assertEqual({k.value for k in template[0].keys},packet)
        self.assertFalse(m.failed_attempt()['reboot_submitted_by_failed_attempt'])
        original_iterdir=Path.iterdir
        def added_reboot(path):
            rows=list(original_iterdir(path))
            if path==m.FAILED:rows.append(path/'reboot-submission.json')
            return iter(rows)
        with patch.object(Path,'iterdir',added_reboot),self.assertRaisesRegex(ValueError,'OLD_REBOOT_SUBMISSION_EXISTS'):m.failed_attempt()

    def test_clean_inactive_accepts_but_dirty_inactive_and_foreign_active_refuse(self):
        active=self.original['strix-4'];inactive=self.inactive(active)
        self.assertEqual(m.entry_cohort(inactive),'CLEAN_INACTIVE');self.assertEqual(m.entry_cohort(active),'ACTIVE_PRODUCTION')
        for dirty in (dict(inactive,main=active['main']),dict(inactive,cgroup_processes=active['cgroup_processes'])):
            with self.assertRaises(ValueError):m.entry_cohort(dirty)
        foreign=copy.deepcopy(active);foreign['GPU']['GPU_clients'][0]['role']='OTHER_GPU_CLIENT'
        with self.assertRaisesRegex(ValueError,'CONTINUATION_GPU_CLIENT_PROOF'):m.entry_cohort(foreign)
        unread=copy.deepcopy(inactive);unread['GPU']['proc_read_errors']={'FD_DISAPPEARED':1}
        with self.assertRaises(ValueError):m.entry_cohort(unread)

    def test_actual_stable_two_cohorts_reject_source_boot_and_identity_changes(self):
        rows=copy.deepcopy(self.original)
        for host in ('strix-1','strix-2','strix-3'):rows[host]=self.inactive(rows[host])
        m.stable_cohorts(rows,copy.deepcopy(rows),self.original)
        for key in ('boot','source_pins'):
            changed=copy.deepcopy(rows);changed['strix-4'][key]='CHANGED'
            with self.assertRaisesRegex(ValueError,'BOOT_OR_ORIGINAL_CONFIG_CHANGED'):m.stable_cohorts(rows,changed,self.original)
        changed=copy.deepcopy(rows);changed['strix-4']['main']['birth']+=1
        with self.assertRaises(ValueError):m.stable_cohorts(rows,changed,self.original)
        changed=copy.deepcopy(rows);changed['strix-4']['GPU']['GPU_clients']=[]
        with self.assertRaisesRegex(ValueError,'CONTINUATION_IDENTITIES_OR_CLIENTS_CHANGED'):m.stable_cohorts(rows,changed,self.original)

    def test_actual_worker_stop_allows_restart_after_entry_but_retains_identity_gate(self):
        expected=self.original['strix-4'];changed=copy.deepcopy(expected);old=copy.deepcopy(changed['main'])
        changed['main']['pid']+=100;changed['main']['birth']+=100
        changed['cgroup_processes']=[changed['main'] if p==old else p for p in changed['cgroup_processes']]
        for client in changed['GPU']['GPU_clients']:
            if client['identity']==old:client['identity']=changed['main']
        context={'host':'strix-4','action':'stop','expected':expected,'same_main':False}
        with patch.object(m,'ticket'),patch.object(m,'snapshot',return_value=changed),patch.object(m.subprocess,'run') as request:
            self.assertTrue(m.worker(context)['accepted']);request.assert_called_once_with(['systemctl','stop','--no-block',m.UNIT],check=True,timeout=10)
            request.reset_mock();context['same_main']=True
            with self.assertRaisesRegex(ValueError,'PREFLIGHT_MAIN_BIRTH_CHANGED'):m.worker(context)
            request.assert_not_called()
        with self.assertRaises(ValueError):m.stable_cohorts(self.original,dict(self.original,**{'strix-4':changed}),self.original)
        tree=ast.parse(P.read_text());approved=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='approved')
        stops=[n for n in ast.walk(approved) if isinstance(n,ast.Call) and isinstance(n.func,ast.Attribute) and n.func.attr=='stopped' and len(n.args)==3]
        self.assertEqual(len(stops),1);self.assertIs(stops[0].args[2].value,False)

    def test_actual_stop_client_guard_refuses_foreign_peer_without_systemctl(self):
        dirty=copy.deepcopy(self.original['strix-4']);dirty['GPU']['GPU_clients'][0]['role']='OTHER_GPU_CLIENT'
        with patch.object(m,'ticket'),patch.object(m,'snapshot',return_value=dirty),patch.object(m.subprocess,'run') as request:
            with self.assertRaisesRegex(ValueError,'CONTINUATION_GPU_CLIENT_PROOF'):m.worker({'host':'strix-4','action':'stop','expected':self.original['strix-4'],'same_main':False})
            request.assert_not_called()

    def test_actual_new_boot_receipt_cannot_pass_after_abort_before_reboot(self):
        with self.assertRaisesRegex(ValueError,'ACTUAL_NEW_RANK0_AND_STABLE_PEERS_REQUIRED'):m.actual_new_boot(self.original,self.original,self.original)
        after=copy.deepcopy(self.original);after['strix-3']['boot']='NEW_RANK0_BOOT';m.actual_new_boot(after,after,self.original)
        peer=copy.deepcopy(after);peer['strix-4']['boot']='UNAPPROVED_PEER_BOOT'
        with self.assertRaises(ValueError):m.actual_new_boot(peer,peer,self.original)

if __name__=='__main__':unittest.main(verbosity=2)
