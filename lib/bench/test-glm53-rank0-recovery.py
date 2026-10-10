"""Seven bounded local guards; never invoke a remote controller mode."""
import ast, contextlib, importlib.util, io, json, os, sys, tempfile, time, unittest
from pathlib import Path
from unittest.mock import patch
from types import SimpleNamespace
sys.dont_write_bytecode=True
P=Path(__file__).with_name('glm53-rank0-recovery.py')
s=importlib.util.spec_from_file_location('rank0_local_guard',P);m=importlib.util.module_from_spec(s);s.loader.exec_module(m)

class LocalGuards(unittest.TestCase):
    def only_current_proc(self,path):
        if path==Path('/proc'):return iter([Path('/proc')/str(os.getpid())])
        return self.original_iterdir(path)
    def command(self):
        path='/nix/store/'+'a'*32+'-util-linux/bin/flock'
        return '{ path='+path+' ; argv[]='+path+' --exclusive --wait 600 /tmp/ds41-gpu.lock '+m.LAUNCHER+' 0 --host 192.168.23.25 ; ignore_errors=no ; start_time=[] ; pid=17 ; code=exited ; status=0 }'

    def test_default_executes_actual_local_plan_without_remote_modes(self):
        output=io.StringIO()
        with patch.object(sys,'argv',[str(P)]),patch.object(m,'run',side_effect=AssertionError('Remote mode forbidden')),patch.object(m,'node',side_effect=AssertionError('Node mode forbidden')),contextlib.redirect_stdout(output):
            self.assertEqual(m.main(),0)
        data=json.loads(output.getvalue());self.assertEqual(data['status'],'LOCAL_SOURCE_PLAN_ONLY')
        self.assertFalse(data['live_action_performed']);self.assertEqual(data['reboot_hosts'],['strix-3'])

    def test_actual_command_normalizer_ignores_dynamic_status_and_rejects_changed_binding(self):
        raw=self.command();self.assertEqual(m.command(raw,'strix-3'),m.command(raw.replace('pid=17','pid=999').replace('start_time=[]','start_time=[later]'),'strix-3'))
        for bad in (raw.replace(' 0 --host',' 1 --host'),raw.replace('/tmp/ds41-gpu.lock','/tmp/other.lock'),raw.replace(m.LAUNCHER,'/nix/store/'+'b'*32+'-glm53-serve/bin/glm53-serve')):
            with self.assertRaises(ValueError):m.command(bad,'strix-3')

    def test_shared_ticket_cancellation_and_expiry_refuse_before_mutation(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);c={'shared_cancel':str(root/'shared-cancel'),'remote_out':str(root/'remote'),'expires_UTC_ns':time.time_ns()+10**9,'action':'snapshot'}
            m.ticket(c);Path(c['shared_cancel']).touch()
            with self.assertRaises(ValueError):m.ticket(c)
            Path(c['shared_cancel']).unlink();c['expires_UTC_ns']=1
            with self.assertRaises(ValueError):m.ticket(c)

    def test_missing50_is_explicit_and_reboot_cancel_source_scopes_are_narrow(self):
        old={'host':'strix-3','boot':'old','command':{},'base_fragment':{},'source_pins':{},'environment_without_PATH_sha256':'x','environment_sha256':'y','dropins':[{'path':m.PATH_FILE,'sha256':m.PATH_SHA}]}
        new=dict(old,dropins=[],environment_sha256='missing');m.equivalent(new,old,True)
        with self.assertRaises(ValueError):m.equivalent(new,old)
        changed=dict(new,boot='unapproved-new-boot')
        with self.assertRaises(ValueError):m.equivalent(changed,old,True)
        text=P.read_text();tree=ast.parse(text)
        reboots=[n for n in ast.walk(tree) if isinstance(n,ast.List) and all(isinstance(v,ast.Constant) for v in n.elts) and [v.value for v in n.elts]==['systemctl','reboot']]
        self.assertEqual(len(reboots),1)
        node=next(n for n in ast.walk(tree) if isinstance(n,ast.FunctionDef) and n.name=='node')
        self.assertFalse(any(isinstance(n,ast.Attribute) and n.attr in ('cleanup','killpg') for n in ast.walk(node)))
        self.assertIn('O.signal_exact(row,sig)',ast.get_source_segment(text,node))
        self.assertIn("'anchor_reservation_claim':'NOT_ASSERTED'",ast.get_source_segment(text,node))

    def test_failed_tombstone_preserves_other_scoped_cleanup_and_always_local_cleanup(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);c=m.Controller.__new__(m.Controller);c.out=root;c.source=P
            c.plan={'remote_python':'/no/remote/execution'};c.remote_certificates=[];c.O=object();c.launches=[]
            for name in ('failed','independent'):
                p=root/(name+'.json');p.write_text('{}')
                c.launches.append((name,p,{'shared_cancel':str(root/(name+'.cancel.json')),'host':'strix-3'}))
            attempted=[];local=[];real_fresh=m.fresh
            def write(path,value):
                if Path(path).name=='failed.cancel.json':raise OSError('INJECTED_TOMBSTONE_WRITE_FAILURE')
                return real_fresh(path,value)
            def owned(argv,name,seconds,accept):
                self.assertTrue((root/'independent.cancel.json').exists());attempted.append(name)
                value={'remote_cleanup':{'status':'PASS','owned_remaining':[]}}
                self.assertTrue(accept(value));return [value]
            def aggregate(owner):
                self.assertIs(owner,c.O);local.append(True)
                return {'status':'PASS','remaining_owned_descendants':[]}
            c.owned=owned;c.S=SimpleNamespace(aggregate_cleanup=aggregate)
            with patch.object(m,'fresh',side_effect=write),self.assertRaisesRegex(ValueError,'FINAL_OWNED_CLEANUP'):
                c.final_cleanup()
            self.assertEqual(attempted,['independent-cancel']);self.assertEqual(local,[True])
            receipt=json.loads((root/'cleanup.json').read_text())
            self.assertEqual(receipt['durable_tombstones'],['independent'])
            self.assertEqual(receipt['remote_errors'][0]['phase'],'shared_tombstone')
            self.assertEqual(receipt['remote_errors'][0]['name'],'failed');self.assertEqual(receipt['local']['status'],'PASS')

    def test_actual_self_scan_v1_reproduces_disappearance_and_v2_keeps_enumerator_alive(self):
        previous=m.G/'codex/rank0-recovery-controller-v1.py'
        self.assertEqual(m.sha(previous),'ca4047ab32adfefa103babd95792108460ba9454d58df0871f05d751f9410533')
        old=m.load('rank0_v1_self_scan_control',previous);self.original_iterdir=Path.iterdir
        with patch.object(Path,'iterdir',lambda path:self.only_current_proc(path)):
            old_result=old.clients(set());result=m.clients(set())
        self.assertGreaterEqual(old_result['proc_read_errors'].get('FD_DISAPPEARED',0),1)
        self.assertEqual(result['process_directories'],1);self.assertEqual(result['FD_directories_read'],1)
        self.assertEqual(result['proc_read_errors'],{});self.assertEqual(result['GPU_clients'],[])

    def test_actual_disappearing_external_fd_remains_a_strict_scan_error(self):
        with tempfile.TemporaryDirectory() as tmp:
            fd=os.open(Path(tmp)/'external-owned-file',os.O_WRONLY|os.O_CREAT|os.O_EXCL,0o600)
            closed=[];real_readlink=os.readlink;self.original_iterdir=Path.iterdir
            def disappear(name,*,dir_fd=None):
                if name==str(fd) and not closed:os.close(fd);closed.append(True)
                return real_readlink(name,dir_fd=dir_fd)
            try:
                with patch.object(Path,'iterdir',lambda path:self.only_current_proc(path)),patch.object(m.os,'readlink',side_effect=disappear):result=m.clients(set())
            finally:
                if not closed:os.close(fd)
            self.assertEqual(closed,[True]);self.assertEqual(result['proc_read_errors'],{'FD_DISAPPEARED':1})
            stopped={'main':None,'active_state':'inactive','cgroup_processes':[],'GPU':result}
            with self.assertRaisesRegex(ValueError,'GPU_CLIENTS_NOT_ZERO'):m.clean_stopped(stopped)

if __name__=='__main__':unittest.main(verbosity=2)
