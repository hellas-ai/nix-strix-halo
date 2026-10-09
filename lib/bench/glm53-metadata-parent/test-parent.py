#!/usr/bin/env python3
"""Pure CPU fixtures. All subprocess, network and signal operations are mocked."""
import ast
import contextlib
import hashlib
import importlib.util
import io
import json
import os
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch
HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
import schema

def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    return mod
parent = load('metadata_cpu_parent', HERE / 'parent.py')
node = load('metadata_cpu_node', HERE / 'node-parent.py')
support = load('metadata_cpu_support', HERE / 'owned-query.py')
BOOT = '84394516-a48d-42ce-8f2b-4465f0cbc3c7'
OLD = '71e40c86-751b-4d1f-aadb-896a8488bbb2'
SHA = 'a' * 64

def digest(path): return hashlib.sha256(path.read_bytes()).hexdigest()
def row(pid=100, birth=200, state='S'):
    return dict(pid=pid, birth=birth, state=state, ppid=80, pgid=pid, session=pid)
def cleanup():
    return dict(kind='node_cleanup', hostname='strix-1', mode='service', status='PASS',
        current_boot=BOOT, remaining_owned_descendants=[], exact_boot_birth_only=True,
        model_signals=False, previous_boot_receipts_ignored=False)
def service():
    props = dict(ActiveState='inactive', SubState='dead', MainPID=0, NRestarts=2, DropInPaths=[])
    return dict(status='PASS', unit='glm53-serve.service', hostname='strix-1', boot_after=BOOT,
        snapshot=dict(kind='current_service_snapshot', unit='glm53-serve.service', hostname='strix-1',
        boot_before=BOOT, boot_after=BOOT, same_boot=True, before=props, after=props,
        service_properties_unchanged=True, main_identity=dict(status='NOT_RUNNING', pid=0, birth=None),
        dropins=dict(files=[], runtime_50_99=[]), production_API_health_proven=False))
def result():
    return dict(kind='node_result', hostname='strix-1', mode='service', status='PASS', data=service(),
        cleanup=dict(status='PASS', remaining_owned_descendants=[], scope='aggregate prior birth identities and this controllers adopted children', anchor_reservation_claim='NOT_ASSERTED'), child_exit=0, boot_after=BOOT)

class CPU(unittest.TestCase):
    def test_service_inactive_is_metadata_pass(self):
        self.assertEqual(schema.wire(json.dumps(result()).encode()), result())
    def test_watchdog_fixture(self):
        value = dict(status='PASS', mode='inspect-watchdog', inspection=dict(kind='current_manager_watchdog_settings',
            boot_before=BOOT, boot_after=BOOT, same_boot=True,
            values_usec=dict(RuntimeWatchdogUSec=60000000, RebootWatchdogUSec=(1 << 64)-1), errors=[],
            current_setting_only=True, hardware_programmed_timeout_or_old_reboot_value_proven=False),
            request_success_or_cause_proven=False, boot_after=BOOT)
        self.assertEqual(schema.validate(value), value)
    def test_raw_secret_hash_only(self):
        for raw in (b'SECRET_TOKEN=live', b'{"kind":"node_result","env":"SECRET_TOKEN"}',
                    b'{"kind":"node_result","hostname":"strix-1","mode":"service","status":"SECRET_TOKEN"}'):
            safe = schema.wire(raw)
            self.assertEqual(safe['kind'], 'redacted'); self.assertNotIn('SECRET_TOKEN', json.dumps(safe))
    def test_missing_success_evidence_is_redacted(self):
        value = result(); value.pop('cleanup')
        self.assertEqual(schema.wire(json.dumps(value).encode())['kind'], 'redacted')
    def test_uint_bool_refused(self):
        with self.assertRaises(AssertionError): schema.validate({'MainPID': True})
    def test_all_dropin_roots(self):
        roots = [Path('/' + x + '/glm53-serve.service.d') for x in
          ('run/systemd/system', 'etc/systemd/system', 'usr/lib/systemd/system', 'usr/local/lib/systemd/system',
           'etc/systemd/system.control', 'run/systemd/system.control', 'run/systemd/transient',
           'run/systemd/generator.early', 'run/systemd/generator', 'run/systemd/generator.late',
           'etc/systemd/system.attached', 'run/systemd/system.attached')]
        for path in roots: schema.validate({'path': str(path / '50-path.conf')})
        with self.assertRaises(AssertionError): schema.validate({'path': '/tmp/secret.conf'})
    def test_partial_ssh_failure_still_stops(self):
        for error in (TimeoutError('SECRET_TOKEN'), ValueError('SECRET_TOKEN'), RuntimeError('SECRET_TOKEN')):
            with tempfile.TemporaryDirectory() as td, patch.object(parent, 'run_ssh', side_effect=[error, [cleanup()]]) as run, patch.object(parent.signal, 'signal', return_value=0):
                r = parent.case({'node_out': '/tmp/task', 'python': '/p/python', 'helpers': {}}, Path('/bundle'), SHA,
                                'strix-1', 'service', Path(td), support, None)
                self.assertEqual(r['status'], 'FAIL'); self.assertEqual(r['cleanup']['status'], 'PASS')
                self.assertEqual(run.call_count, 2); self.assertNotIn('SECRET_TOKEN', json.dumps(r))
    def test_success_also_independently_stops(self):
        with tempfile.TemporaryDirectory() as td, patch.object(parent, 'run_ssh', side_effect=[[result()], [cleanup()]]) as run, patch.object(parent.signal, 'signal', return_value=0):
            r = parent.case({'node_out': '/tmp/task', 'python': '/p/python'}, Path('/bundle'), SHA,
                            'strix-1', 'service', Path(td), support, None)
            self.assertEqual(r['status'], 'PASS'); self.assertEqual(run.call_count, 2)
    def test_cleanup_failure_overrides_success(self):
        with tempfile.TemporaryDirectory() as td, patch.object(parent, 'run_ssh', side_effect=[[result()], TimeoutError('secret')]), patch.object(parent.signal, 'signal', return_value=0):
            r = parent.case({'node_out': '/tmp/task', 'python': '/p/python'}, Path('/bundle'), SHA,
                            'strix-1', 'service', Path(td), support, None)
            self.assertEqual(r['status'], 'FAIL'); self.assertEqual(r['cleanup_error_type'], 'TimeoutError')
    def test_wrong_host_success_refused(self):
        frame = result(); frame['hostname'] = 'strix-4'
        with tempfile.TemporaryDirectory() as td, patch.object(parent, 'run_ssh', side_effect=[[frame], [cleanup()]]), patch.object(parent.signal, 'signal', return_value=0):
            r = parent.case({'node_out': '/tmp/task', 'python': '/p/python'}, Path('/bundle'), SHA,
                            'strix-1', 'service', Path(td), support, None)
            self.assertEqual(r['status'], 'FAIL')
    def fake_bundle(self, root):
        bundle=root/'bundle'; helper=root/'helper'; (bundle/'src').mkdir(parents=True); (helper/'src').mkdir(parents=True)
        (bundle/'src/node-parent.py').write_text('# guardian'); (helper/'src/helper.py').write_text('# helper')
        (helper/'manifest.json').write_text(json.dumps({'files': {'src/helper.py': digest(helper/'src/helper.py')}}))
        tools={}
        for name in ('busctl','systemctl','setsid'):
            path=root/name; path.write_text(name); tools[name]=dict(path=str(path), sha256=digest(path))
        plan=dict(tools=tools, helpers={'service':dict(bundle=str(helper),manifest_sha256=digest(helper/'manifest.json'),entry='src/helper.py')}, python='/fake/python', node_out=str(root/'node'))
        (bundle/'plan.json').write_text(json.dumps(plan)); (bundle/'manifest.json').write_text(json.dumps({'files':{'src/node-parent.py':digest(bundle/'src/node-parent.py'), 'plan.json':digest(bundle/'plan.json')}}))
        return bundle, digest(bundle/'manifest.json'), plan
    def execute_bootstrap(self, plan, bundle, sha, out):
        code=parent.bootstrap(plan,bundle,sha,'strix-1','service',out)
        stdout=io.StringIO()
        with patch('socket.gethostname', return_value='strix-1'), patch('os.execv', side_effect=SystemExit(0)) as ex, contextlib.redirect_stdout(stdout):
            with self.assertRaises(SystemExit): exec(compile(code,'<reviewed-bootstrap>','exec'),{})
        return ex,stdout.getvalue()
    def test_binary_mismatch_before_exec_and_no_raw_output(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td); bundle,sha,plan=self.fake_bundle(root); plan['tools']['busctl']['sha256']=SHA
            ex,out=self.execute_bootstrap(plan,bundle,sha,root/'out')
            ex.assert_not_called(); self.assertNotIn(str(root),out); self.assertNotIn('differs',out)
            pin=json.loads((root/'out/pin-failure.json').read_text())
            self.assertEqual(set(pin), {'pin_class','expected_sha256','actual_sha256'})
    def test_all_pins_then_owner_before_exec(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td); bundle,sha,plan=self.fake_bundle(root)
            ex,out=self.execute_bootstrap(plan,bundle,sha,root/'out')
            self.assertEqual(ex.call_count,1); self.assertEqual(out,'')
            owner=json.loads((root/'out/bootstrap-owner.json').read_text()); self.assertGreater(owner['pid'],1)
            context=json.loads((root/'out/bootstrap-context.json').read_text())
            self.assertEqual(context['tools']['systemctl']['sha256'],plan['tools']['systemctl']['sha256'])
    def test_source_mismatch_never_execs(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td); bundle,sha,plan=self.fake_bundle(root); (bundle/'src/node-parent.py').write_text('SECRET')
            ex,out=self.execute_bootstrap(plan,bundle,sha,root/'out'); ex.assert_not_called(); self.assertNotIn('SECRET',out)
    def test_late_bootstrap_stopped_before_queries(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td); bundle,sha,plan=self.fake_bundle(root); (root/'out').mkdir(); (root/'out/recovery-stop').touch()
            ex,out=self.execute_bootstrap(plan,bundle,sha,root/'out'); ex.assert_not_called()
            self.assertEqual(json.loads(out)['status'],'STOP_REQUESTED')
    def stop_fixture(self, root, boot=BOOT, protected=None):
        root.mkdir(exist_ok=True); item=dict(row(),boot=boot,manifest_sha256=SHA)
        (root/'controller-owner.json').write_text(json.dumps(item))
        if protected is not None:
            (root/'helper').mkdir(); (root/'helper/show-1-properties.json').write_text(json.dumps({'MainPID':protected}))
        args=types.SimpleNamespace(out=root,hostname='strix-1',mode='service',manifest_sha256=SHA)
        sp=types.SimpleNamespace(boot_id=lambda:BOOT,durable=support.durable)
        ow=types.SimpleNamespace(process=lambda p:row(p),signal_exact=unittest.mock.Mock(),scan=unittest.mock.Mock())
        return args,sp,ow
    def test_new_boot_cleanup_ignores_old_identities(self):
        with tempfile.TemporaryDirectory() as td, patch.object(node,'emit') as emitted:
            args,sp,ow=self.stop_fixture(Path(td),OLD)
            self.assertEqual(node.stop(args,sp,ow),0); ow.signal_exact.assert_not_called(); ow.scan.assert_not_called()
            self.assertTrue(emitted.call_args.args[0]['previous_boot_receipts_ignored'])
    def test_controller_exact_birth_signal_and_empty_remainder(self):
        with tempfile.TemporaryDirectory() as td, patch.object(node,'emit'):
            args,sp,ow=self.stop_fixture(Path(td)); ow.scan.return_value={}
            self.assertEqual(node.stop(args,sp,ow),0); self.assertEqual(ow.signal_exact.call_count,1)
            self.assertEqual(ow.signal_exact.call_args.args[0]['birth'],200)
    def test_recorded_escaped_child_is_exactly_cleaned(self):
        with tempfile.TemporaryDirectory() as td, patch.object(node,'emit'), patch.object(node.time,'sleep'), patch.object(node.time,'monotonic',side_effect=[0,41,41,41,41,41]):
            args,sp,ow=self.stop_fixture(Path(td)); ow.process=lambda p:None
            escaped=row(101,300);escaped['pgid']=777;escaped['session']=888
            (Path(td)/'helper-owner.json').write_text(json.dumps(escaped))
            ow.scan.side_effect=[{101:escaped},{101:escaped},{},{},{},{}]
            self.assertEqual(node.stop(args,sp,ow),0)
            self.assertEqual(ow.signal_exact.call_args.args[0]['pid'],101)
            self.assertEqual(ow.signal_exact.call_args.args[0]['birth'],300)
    def test_reused_controller_pid_is_not_signalled(self):
        with tempfile.TemporaryDirectory() as td, patch.object(node,'emit'):
            args,sp,ow=self.stop_fixture(Path(td));ow.process=lambda p:row(p,999);ow.scan.return_value={}
            self.assertEqual(node.stop(args,sp,ow),0);ow.signal_exact.assert_not_called()
    def test_core_pidfd_rechecks_birth_before_signal(self):
        core=load('metadata_cpu_core',HERE/'owned-process.py')
        with patch.object(core.os,'pidfd_open',return_value=11),patch.object(core.os,'close'),patch.object(core,'process',return_value=row(100,999)),patch.object(core.signal,'pidfd_send_signal') as send:
            core.signal_exact(row(),15);send.assert_not_called()
    def test_protected_model_pid_refused_before_any_signal(self):
        with tempfile.TemporaryDirectory() as td, patch.object(node,'emit'):
            args,sp,ow=self.stop_fixture(Path(td),protected=100); ow.scan.return_value={100:row()}
            with self.assertRaises(ValueError): node.stop(args,sp,ow)
            ow.signal_exact.assert_not_called()
    def test_pid1_refused_before_signals(self):
        with tempfile.TemporaryDirectory() as td, patch.object(node,'emit'):
            args,sp,ow=self.stop_fixture(Path(td)); item=dict(row(1),boot=BOOT,manifest_sha256=SHA)
            (Path(td)/'controller-owner.json').write_text(json.dumps(item))
            with self.assertRaises(ValueError):node.stop(args,sp,ow)
            ow.signal_exact.assert_not_called()
    def test_aggregate_does_not_claim_reserved_historical_anchor(self):
        ow=types.SimpleNamespace(diagnostic_known={20:100}, cleanup=lambda *a,**kw:dict(status='PASS',remaining_owned_descendants=[],leader_reserved_until_cleanup=True))
        r=support.aggregate_cleanup(ow); self.assertNotIn('leader_reserved_until_cleanup',r); self.assertEqual(r['anchor_reservation_claim'],'NOT_ASSERTED')
    def test_actual_source_gate_before_exec_and_no_monitor_or_service_mutations(self):
        tree=ast.parse((HERE/'owned-query.py').read_text()); owned=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=='Owned')
        constructor=ast.unparse(next(n for n in owned.body if isinstance(n,ast.FunctionDef) and n.name=='__init__'))
        self.assertLess(constructor.index("'-owner.json'"),constructor.index("os.write(gate_write, b'G')"))
        source=(HERE/'node-parent.py').read_text(); self.assertIn("argv.insert(2, 'inspect-watchdog')",source)
        for bad in ("'monitor'", 'killpg(', 'systemctl reboot', 'restart', 'torch', 'urllib'):
            self.assertNotIn(bad, source)

if __name__=='__main__': unittest.main(verbosity=2)
