#!/usr/bin/env python3
"""CPU-only holder tests; real B3 ownership, fake local controller, no fleet work."""
import ast
from copy import deepcopy
import contextlib
import fcntl
import importlib.util
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import time
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location('lease_holder_cpu', HERE / 'glm53-rank0-lease-holder.py')
m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)

# This fixture only writes local typed CPU receipts and probes the inherited
# flock. It contains no remote/API/GPU/service/reboot operation.
CONTROLLER = '''import argparse,ast,fcntl,hashlib,json,os,sys
from pathlib import Path
sys.dont_write_bytecode=True
p=argparse.ArgumentParser();p.add_argument('--preflight',action='store_true');p.add_argument('--execute-approved',action='store_true');p.add_argument('--out',type=Path);p.add_argument('--lock-fd',type=int);p.add_argument('--approval');p.add_argument('--approval-sha256');a=p.parse_args()
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
def check(v,c):
 if not v:raise ValueError(c)
t=ast.parse(Path('/mnt/Home/src/nixos-config/artifacts/glm53-campaign/codex/serial-prefix-control-arm-v3/src/transport.py').read_text())
n=next(x for x in t.body if isinstance(x,ast.FunctionDef) and x.name=='lease')
ns={'os':os,'Path':Path,'fcntl':fcntl,'check':check};exec(compile(ast.Module(body=[n],type_ignores=[]),'B3.lease','exec'),ns)
proof=ns['lease'](a.lock_fd,a.out.parent.parent/'cluster.lock')
a.out.mkdir(mode=0o700)
def save(name,value):
 with (a.out/name).open('x') as f:json.dump(value,f);f.write('\\n');f.flush();os.fsync(f.fileno())
(a.out/'source.py').write_bytes(Path(__file__).read_bytes())
save('CPU_ONLY.json',{'no_live_actions':True,'actual_inherited_EX_probe':proof})
if a.preflight:
 save('preflight.json',{'status':'PASS_READONLY_PREFLIGHT','controller_source_sha256':sha(__file__),'lease':proof})
 save('cleanup.json',{'remote_errors':[],'local':{'status':'PASS','remaining_owned_descendants':[]},'CPU_fixture_not_remote_evidence':True})
 save('result.json',{'status':'PASS_PREFLIGHT_AND_OWNED_CLOSURE','controller_source_sha256':sha(__file__),'mode':'preflight','checks':{'fake_CPU_preflight':True},'failures':[]})
else:
 check(sha(a.approval)==a.approval_sha256,'APPROVAL_PIN')
 save('result.json',{'status':'PASS_SINGLE_RANK0_REBOOT_RECOVERY','controller_source_sha256':sha(__file__),'CPU_fixture_not_recovery':True})
print(json.dumps({'status':'CPU_FIXTURE_ONLY'}))
'''


class HolderCPU(unittest.TestCase):
    def fixture(self, temp, label='fixture'):
        g = Path(temp); (g / 'runs').mkdir(); (g / 'cluster.lock').touch()
        controller = g / 'fake-CPU-controller.py'; controller.write_text(CONTROLLER)
        return g, NS(controller=controller, controller_sha256=m.sha(controller), label=label,
            approval_wait_seconds=3, lock_fd=None, hold_lease=False)

    def blocked(self, lock):
        with lock.open('rb') as separate:
            with self.assertRaises(BlockingIOError): fcntl.flock(separate, fcntl.LOCK_SH | fcntl.LOCK_NB)

    def writer(self, g, label, choice, errors, observed):
        try:
            out = g / 'runs' / ('codex-rank0-lease-' + label)
            end = time.monotonic() + 10
            while not (out / 'pending-decision.json').exists():
                if time.monotonic() >= end: raise TimeoutError('CPU fixture announcement')
                time.sleep(.01)
            pending = m.read(out / 'pending-decision.json'); self.blocked(g / 'cluster.lock')
            observed.append({'same_EX_during_pending': True, 'pending': pending})
            keys = ('lease_id','wrapper_source_sha256','controller_source_sha256','preflight_sha256','preflight_result_sha256')
            value = {'schema': m.DECISION_SCHEMA, 'decision': choice, **{k: pending[k] for k in keys}}
            if choice == 'APPROVE':
                authorization = g / 'CPU-user-reply.json'; authorization.write_text('{"CPU_fixture_only":true,"one_host":"strix-3"}')
                packet = g / 'CPU-root-approval.json'; packet.write_text(json.dumps({
                    'schema':'GLM53_RANK0_REBOOT_APPROVAL_V1','approved':True,'reboot_hosts':['strix-3'],
                    'controller_source_sha256':pending['controller_source_sha256'],
                    'preflight_path':pending['preflight_path'],'preflight_sha256':pending['preflight_sha256'],
                    'authorization_receipt_sha256':m.sha(authorization)}))
                value.update(approval_path=str(packet),approval_sha256=m.sha(packet),
                    authorization_receipt_path=str(authorization),authorization_receipt_sha256=m.sha(authorization))
            temp = out / 'decision.tmp'; temp.write_text(json.dumps(value)); temp.replace(out / 'decision.json')
        except BaseException as error: errors.append(error)

    def run_fake(self, g, args, choice=None):
        errors, observed = [], []
        writer = None if choice is None else threading.Thread(target=self.writer,
            args=(g,args.label,choice,errors,observed))
        real_popen = subprocess.Popen
        def only_CPU_gate(argv, *a, **kw):
            self.assertEqual(argv[1], '-c'); self.assertIn('os.execvp', argv[2])
            self.assertIn('controller-source.py', ' '.join(argv))
            self.assertNotIn('ssh', argv); self.assertNotIn('systemctl', argv)
            return real_popen(argv, *a, **kw)
        if writer: writer.start()
        with patch.object(m,'G',g), patch.object(subprocess,'Popen',side_effect=only_CPU_gate), contextlib.redirect_stdout(io.StringIO()):
            code = m.hold(args)
        if writer: writer.join(timeout=10); self.assertFalse(writer.is_alive())
        if errors: raise errors[0]
        return code, m.read(g/'runs'/('codex-rank0-lease-'+args.label)/'result.json'), observed

    def test_default_checks_do_not_open_lock_or_execute_controller(self):
        with tempfile.TemporaryDirectory() as temp:
            g,args=self.fixture(temp)
            with (patch.object(m,'G',g), patch.object(subprocess,'Popen',side_effect=AssertionError('NO_CHILD')),
                    patch.object(fcntl,'flock',side_effect=AssertionError('NO_LOCK'))):
                self.assertEqual(m.source_plan(args)['status'],'LOCAL_SOURCE_CHECKS_ONLY')
                args.controller_sha256='0'*64
                with self.assertRaisesRegex(ValueError,'CONTROLLER_SOURCE_PIN'):m.source_plan(args)
                args.controller_sha256=m.sha(args.controller);args.label='../escape'
                with self.assertRaisesRegex(ValueError,'SAFE_FRESH_LABEL'):m.source_plan(args)
            self.assertEqual(list((g/'runs').iterdir()),[])

    def test_approved_CPU_children_same_EX_and_preserved_preflight(self):
        with tempfile.TemporaryDirectory() as temp:
            g,args=self.fixture(temp);code,result,observed=self.run_fake(g,args,'APPROVE')
            self.assertEqual(code,0);self.assertEqual(result['status'],'APPROVED_CONTROLLER_COMPLETED')
            self.assertEqual(result['cleanup']['individual_children'],['execute-approved','preflight'])
            self.assertTrue(observed[0]['same_EX_during_pending'])
            pending=observed[0]['pending'];preflight=g/'runs'/('codex-rank0-preflight-'+args.label)
            self.assertEqual(m.tree_pins(preflight),pending['preflight_files'])
            holder=g/'runs'/('codex-rank0-lease-'+args.label)
            for stage in ('preflight','execute-approved','waiting','decision'):
                proof=m.read(holder/('lease-'+stage+'.json'))
                self.assertEqual(proof['lease_id'],pending['lease_id'])
            self.assertEqual(m.read(preflight/'CPU_ONLY.json')['actual_inherited_EX_probe']['inherited_fd'],
                m.read(g/'runs'/('codex-rank0-approved-'+args.label)/'CPU_ONLY.json')['actual_inherited_EX_probe']['inherited_fd'])
            self.assertFalse(result['explicit_unlock_performed'])
            with (g/'cluster.lock').open('rb') as probe:fcntl.flock(probe,fcntl.LOCK_EX|fcntl.LOCK_NB)

    def test_decline_cancel_timeout_have_zero_and_no_approved_namespace(self):
        for choice in ('DECLINE','CANCEL',None):
            with self.subTest(choice=choice), tempfile.TemporaryDirectory() as temp:
                g,args=self.fixture(temp);args.approval_wait_seconds=1
                code,result,_=self.run_fake(g,args,choice)
                self.assertEqual(code,0)
                self.assertEqual(result['status'],'APPROVAL_TIMEOUT' if choice is None else 'USER_'+choice)
                self.assertEqual(result['cleanup']['individual_children'],['preflight'])
                self.assertFalse((g/'runs'/('codex-rank0-approved-'+args.label)).exists())
                self.assertFalse((g/'runs'/('codex-rank0-lease-'+args.label)/'root-approval-pinned.json').exists())

    def test_inherited_close_preserves_caller_EX_and_SH_or_unheld_refused(self):
        for mode in ('EX','SH','UNHELD'):
            with self.subTest(mode=mode),tempfile.TemporaryDirectory() as temp:
                g,args=self.fixture(temp);args.approval_wait_seconds=1
                with (g/'cluster.lock').open('rb') as caller:
                    if mode!='UNHELD':fcntl.flock(caller,fcntl.LOCK_EX if mode=='EX' else fcntl.LOCK_SH)
                    args.lock_fd=caller.fileno()
                    if mode=='EX':
                        code,result,_=self.run_fake(g,args,'DECLINE');self.assertEqual(code,0);self.blocked(g/'cluster.lock')
                    else:
                        with patch.object(m,'G',g),self.assertRaisesRegex(ValueError,'PREEXISTING_EX_LEASE_REQUIRED'):m.hold(args)
                        self.assertEqual(list((g/'runs').iterdir()),[])

    def test_decision_source_lease_packet_and_auth_mutations_refused(self):
        with tempfile.TemporaryDirectory() as temp:
            g,args=self.fixture(temp);_,_,observed=self.run_fake(g,args,'APPROVE')
            holder=g/'runs'/('codex-rank0-lease-'+args.label);path=holder/'decision.json';good=m.read(path)
            m.decision(path,observed[0]['pending'])
            for field in ('lease_id','controller_source_sha256','preflight_sha256','authorization_receipt_sha256','unknown'):
                bad=deepcopy(good)
                if field=='unknown':bad['silent_approval']=True
                else:bad[field]='0'*64
                path.write_text(json.dumps(bad))
                with self.subTest(field=field),self.assertRaises(ValueError):m.decision(path,observed[0]['pending'])
            path.write_text(json.dumps(good));packet=Path(good['approval_path']);p=m.read(packet);p['reboot_hosts']=['strix-1'];packet.write_text(json.dumps(p))
            bad=deepcopy(good);bad['approval_sha256']=m.sha(packet);path.write_text(json.dumps(bad))
            with self.assertRaisesRegex(ValueError,'EXACT_ROOT_ONE_HOST_APPROVAL'):m.decision(path,observed[0]['pending'])

    def test_namespace_collision_and_missing_cleanup_fail_closed(self):
        with tempfile.TemporaryDirectory() as temp:
            g,args=self.fixture(temp)
            for prefix in ('lease','preflight','approved'):
                path=g/'runs'/('codex-rank0-'+prefix+'-'+args.label);path.mkdir()
                with patch.object(m,'G',g),self.assertRaisesRegex(ValueError,'THREE_FRESH_NAMESPACES'):m.source_plan(args)
                path.rmdir()
            code,_,_=self.run_fake(g,args,'DECLINE');self.assertEqual(code,0)
            owned=g/'runs'/('codex-rank0-lease-'+args.label)/'owned';S,O,_=m.support()
            (owned/'preflight-cleanup.json').unlink()
            with self.assertRaisesRegex(ValueError,'OWNED_LEDGER_BIJECTION'):m.owned_zero(owned,S,O)


if __name__=='__main__':unittest.main()
