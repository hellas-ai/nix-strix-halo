#!/usr/bin/env python3
"""CPU/source controls only; never load a generated native product."""
import copy
import hashlib
import importlib.util
import json
import subprocess
from pathlib import Path
import unittest

HERE = Path(__file__).resolve().parent / 'glm53-msar-native-b61p-v1'
OLD = Path('/mnt/Home/src/nixos-config/artifacts/glm53-campaign/codex/msar-tcp-bootstrap-arm-v3')
PYTHON = '/nix/store/d64q19q1xjdwfhqx6czvrjgrhq0n3lcc-python3-3.14.7/bin/python3'

def load(name):
    spec = importlib.util.spec_from_file_location('native_b61p_' + name, HERE / (name + '.py'))
    module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module); return module

R, P, B = load('records'), load('parent'), load('build-local')

def fixture(delayed=False):
    def place(point, step=-1, size=0, assignment=0):
        return dict(phase='affinity',rank=0,pid=100,point=point,sample=step,bytes=size,assignment=assignment,
            baseline_tid=101,candidate_tid=102,baseline_birth=10,candidate_birth=11,
            baseline_cpu=5 if assignment else 3,candidate_cpu=3 if assignment else 5,
            package0=0,package1=0,core0=1,core1=2,other_threads_checked=1,
            allowed_cpus=[0,1,2,3,4,5],reserved_cpus=[2,3,4,5],main_cpus=[0,1])
    rows=[dict(phase='environment',rank=0,requested_ib_tc=106,baseline_ib_tc=106,candidate_ib_tc=106,
               baseline_library_path_match=True,candidate_library_path_match=True,expected_library_sha256=R.LIBRARY_SHA),
          place('setup')]
    rows += [dict(phase='native_bits',rank=0,dtype=dtype,case=case,calls=count,bad_bytes=0)
             for dtype in ('bf16','f32') for case,count in R.CASES.items()]
    if not delayed:
        for dtype in ('bf16','f32'):
            for size in sorted(R.SIZES[dtype]):
                for step,algorithm in enumerate(('two-shot','one-shot','one-shot','two-shot')):
                    rows.append(place('timing',step,size,step//2))
                    rows.append(dict(phase='timing',rank=0,algorithm=algorithm,dtype=dtype,bytes=size,iters=1000,
                        sample=step//2,core_assignment=step//2,event_p50_us=1,event_p99_us=2,
                        eager_p50_us=3,graph_p50_us=4,graph_max_us=5))
    rows += [place('final',assignment=0 if delayed else 1),
             dict(phase='completed',rank=0,native_bits_pass=True,timing=not delayed)]
    return rows

class Controls(unittest.TestCase):
    def test_native_schema_and_negatives(self):
        for delayed,n,t,a in ((False,144,64,66),(True,16,0,2)):
            rows=fixture(delayed); result=R.complete(rows,0,delayed)
            self.assertEqual((len(rows),result['native_calls'],result['timing_rows'],result['affinity_attestations']),
                             (n,260,t,a))
        original=fixture()
        mutations=[]
        for key,value in (('baseline_ib_tc',0),('candidate_library_path_match',False),('expected_library_sha256','0'*64)):
            rows=copy.deepcopy(original);rows[0][key]=value;mutations.append(rows)
        rows=copy.deepcopy(original);rows[1]['core1']=rows[1]['core0'];mutations.append(rows)
        rows=copy.deepcopy(original);rows[1]['main_cpus']=[0,3];mutations.append(rows)
        rows=copy.deepcopy(original);rows[2]['bad_bytes']=1;mutations.append(rows)
        rows=copy.deepcopy(original);del rows[5];mutations.append(rows)
        rows=copy.deepcopy(original);del rows[14];mutations.append(rows)  # first timing lacks placement
        rows=copy.deepcopy(original);rows[15]['algorithm']='one-shot';mutations.append(rows)
        rows=copy.deepcopy(original);rows[16]['baseline_birth']+=1;mutations.append(rows)
        rows=copy.deepcopy(original);rows[18]['baseline_cpu']=3;rows[18]['candidate_cpu']=5;mutations.append(rows)
        for i,rows in enumerate(mutations):
            with self.subTest(mutation=i), self.assertRaises((AssertionError,KeyError)):
                R.complete(rows,0,False)

    def test_all_rank_failed_collection(self):
        calls=[];failures=[];keys=['normal-'+host for host in P.HOSTS]
        def close(key):
            calls.append(('close',key))
            if key==keys[1]: raise RuntimeError('CLOSE_FAILURE')
        def fetch(key):
            calls.append(('fetch',key))
            if key==keys[2]: raise RuntimeError('FETCH_FAILURE')
        self.assertFalse(P.collect_phase(keys,close,fetch,lambda phase,error:failures.append(phase)))
        self.assertEqual(calls,[('close',k) for k in keys]+[('fetch',k) for k in keys])
        self.assertEqual(failures,['rank-close-'+keys[1],'rank-evidence-'+keys[2]])

    def test_kernel_and_guardian_reuse(self):
        for name,pin in (('baseline.hip.cpp',B.BASELINE),('one-shot.hip.cpp',B.CANDIDATE)):
            source=(HERE/name).read_text()
            original=source.replace('#include <mscclpp/env.hpp>\n#include <dlfcn.h>\n','').replace(B.OBSERVERS,'')
            self.assertEqual(original.encode(),(OLD/name).read_bytes())
            self.assertEqual(hashlib.sha256(original.encode()).hexdigest(),pin)
        self.assertEqual((HERE/'remote-guardian.py').read_bytes(),
                         (OLD/'remote-guardian.py').read_bytes().replace(b'4096 if cpu else 40',b'4096 if cpu else 160'))
        source=(HERE/'paired-native.hip.cpp').read_text()
        self.assertLess(source.index('setenv("MSCCLPP_IB_TC", "106", 1)'),source.index('HIP_CHECK(hipSetDevice(0))'))
        self.assertLess(source.index('setenv("MSCCLPP_IB_TC", "106", 1)'),source.index('Library baseline(argv[1]'))

    def test_actual_default_and_unsealed_refusal(self):
        for name in ('parent.py','outer.py'):
            result=subprocess.run([PYTHON,'-B',str(HERE/name)],capture_output=True,timeout=30)
            self.assertEqual(result.returncode,0,result.stderr.decode())
            plan=json.loads(result.stdout)
            self.assertIn(plan['status'],('LOCAL_PLAN_ONLY','LOCAL_ONLY_PLAN'))
            refused=subprocess.run([PYTHON,'-B',str(HERE/name),'--run'],capture_output=True,timeout=10)
            self.assertNotEqual(refused.returncode,0)
            self.assertIn(b'REQUIRED' if name=='outer.py' else b'FROZEN_REVIEW_REQUIRED',refused.stderr)
        self.assertFalse((HERE/'manifest.json').exists())

if __name__=='__main__':
    unittest.main()
