#!/usr/bin/env python3
"""Actual proc/harmless-child isolation and narrow v2→v3 source delta checks."""
import ast
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

sys.dont_write_bytecode=True
HERE=Path(__file__).resolve().parent


def load(path,name):
    spec=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m


P=load(HERE/'parent.py','parent_v3_cpu')
S=load(HERE/'supervisor.py','outer_v3_cpu')


class Tests(unittest.TestCase):
    def test_only_aggregate_and_outer_pin_changed(self):
        old=HERE.with_name('glm53-moe-replay-parent-v2')
        def bodies(path):return {n.name:ast.dump(n,include_attributes=False) for n in ast.parse(path.read_text()).body if isinstance(n,ast.FunctionDef)}
        before,after=bodies(old/'parent.py'),bodies(HERE/'parent.py')
        self.assertEqual(set(before),set(after));self.assertEqual([k for k in before if before[k]!=after[k]],['aggregate'])
        self.assertEqual((HERE/'supervisor.py').read_text().replace(P.sha(HERE/'parent.py'),P.sha(old/'parent.py')),(old/'supervisor.py').read_text())
        for name in ('remote-helper.py','remote-guardian.py'):self.assertEqual((HERE/name).read_bytes(),(old/name).read_bytes())
        self.assertFalse(any(n in sys.modules for n in ('torch','triton')))

    def test_actual_proc_closed_command_and_owned_escape_only(self):
        # A sibling session is deliberately unrelated to the dedicated test
        # controller. No actual fleet/service or kernel PID is ever signalled.
        unrelated=subprocess.Popen([sys.executable,'-B','-c','import time;time.sleep(30)'],start_new_session=True)
        before=Path(f'/proc/{unrelated.pid}/stat').read_text().rsplit(')',1)[1].split()[19]
        worker=r'''
import importlib.util,json,os,subprocess,sys
from pathlib import Path
parent=Path(sys.argv[1]);out=Path(sys.argv[2])
spec=importlib.util.spec_from_file_location('parent',parent);P=importlib.util.module_from_spec(spec);spec.loader.exec_module(P)
O=P.load(P.OPS,'ops');owner=O.local_ownership();scans=[];signals=[]
original_scan=owner.scan;original_signal=owner.signal_exact;original_killpg=owner.os.killpg
allowed=set()
def scan(leader,known):
    assert leader>1;scans.append(leader);return original_scan(leader,known)
def signal_exact(row,sig):
    assert row['pid'] in allowed and row['pid']!=os.getpid();signals.append(row['pid']);return original_signal(row,sig)
def killpg(leader,sig):
    assert leader in allowed and leader!=os.getpid();signals.append(leader);return original_killpg(leader,sig)
owner.scan=scan;owner.signal_exact=signal_exact;owner.os.killpg=killpg
closed=out/'closed';closed.mkdir()
# Exercise the actual gated run_owned/cleanup ledger, not fabricated PASS rows.
# Add the actual owned exec PID to the allowed set at first process read.
original_process=owner.process
def process(pid):
    row=original_process(pid)
    if row and row['ppid']==os.getpid():allowed.add(pid)
    return row
owner.process=process
O.run_owned([sys.executable,'-B','-c','pass'],O.BoundedLog(closed/'command.log'),5,owner)
assert P.aggregate(O,closed)
closed_receipt=json.loads((closed/'aggregate-cleanup.json').read_text())
leaked=out/'leaked';leaked.mkdir()
child=subprocess.Popen([sys.executable,'-B','-c','import time;time.sleep(30)'],start_new_session=True)
row=owner.process(child.pid);assert row and row['pid']==row['pgid']==row['session']
P.write(leaked/'escape.log.owner.json',row)
# A missing command-cleanup receipt still FAILs even after actual owned cleanup.
assert P.aggregate(O,leaked) is False
leaked_receipt=json.loads((leaked/'aggregate-cleanup.json').read_text())
child.wait(timeout=3)
assert closed_receipt['status']=='PASS' and closed_receipt['remaining_owned_descendants']==[]
assert leaked_receipt['status']=='FAIL' and leaked_receipt['remaining_owned_descendants']==[] and not leaked_receipt['ledger_bijection']
assert leaked_receipt['attempts'][0]['receipt']['status']=='PASS'
assert leaked_receipt['controller_selected_for_cleanup'] is False
assert all(x>1 and x!=os.getpid() for x in signals)
print(json.dumps(dict(scope='CPU_TEST_ONLY',controller_pid=os.getpid(),scans=scans,signals=signals,closed_ledger=closed_receipt['owner_count'],missing_receipt_preserved_failure=True)))
'''
        try:
            with tempfile.TemporaryDirectory() as folder:
                proc=subprocess.run([sys.executable,'-B','-c',worker,str(HERE/'parent.py'),folder],start_new_session=True,check=True,capture_output=True,text=True,timeout=25)
                result=json.loads(proc.stdout)
                self.assertTrue(result['missing_receipt_preserved_failure']);self.assertEqual(result['closed_ledger'],1)
                self.assertGreater(len(result['signals']),0);self.assertNotIn(0,result['scans'])
                self.assertNotIn(unrelated.pid,result['signals']);self.assertNotIn(result['controller_pid'],result['signals'])
                self.assertIsNone(unrelated.poll())
                self.assertEqual(Path(f'/proc/{unrelated.pid}/stat').read_text().rsplit(')',1)[1].split()[19],before)
        finally:
            unrelated.terminate();unrelated.wait(timeout=3)


if __name__=='__main__':unittest.main()
