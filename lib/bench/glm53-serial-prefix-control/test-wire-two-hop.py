#!/usr/bin/env python3
"""Actual two-hop CPU query contracts, no SSH/HTTP/runtime/GPU entrypoints."""
from copy import deepcopy
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
G = Path('/mnt/Home/src/nixos-config/artifacts/glm53-campaign')
SEALED = G / 'codex/serial-prefix-control-arm-v1'
RUN = G / 'runs/codex-serial-prefix-control-v1'
CONTEXT = RUN / 'queries/mapping-strix-3-1641921337817809.context.json'
CONTEXT_SHA = '7b1c35010b94c76a6cc9674e7dfc78740914ee76b7cc2ed43b81ae5e06ff7c37'
REMOTE_PYTHON = '/nix/store/wj1f56qky4pmjc7l0r6b6l7whnnw7hp6-python3-3.13.15/bin/python3'


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module); return module


transport = load('two_hop_actual_transport', HERE / 'transport.py')
driver = load('two_hop_actual_driver', HERE / 'driver.py')
wire = transport.wire


def context():
    if transport.sha(CONTEXT) != CONTEXT_SHA: raise ValueError('SEALED_MAPPING_CONTEXT_PIN')
    return json.loads(CONTEXT.read_text())


def raw(kind, c):
    if kind == 'mapping':
        return {'private_execstart': True, 'frozen_guards_match': True, 'runtime_mapping_matches': True,
            'pm4': '1', 'shadow_min_m': '16', 'war_source_sha256': deepcopy(c['war_source_sha256']),
            'war_flags': {k: {'present': False, 'explicit': None, 'default': False, 'effective_on_hip': False}
                          for k in ('SGLANG_ENABLE_WAR_BARRIER', 'SGLANG_FORCE_COARSE_WAR_BARRIER')},
            'scope': wire.MAPPING_SCOPE}
    return {'flags': deepcopy(c['required_source_readbacks']),
        'source_sha256': deepcopy(c['reference_source_sha256']),
        'scope': wire.FLAGS_SCOPE, 'raw_scope': wire.RAW_SCOPES[0]}


def frame(value, kind, c):
    return wire.frame(json.dumps(value, sort_keys=True).encode()+b'\n', kind, c)


# CPU child calls actual node.run, including its receive callback and cleanup.
# Only the modeled remote hostname/boot readback is mocked; process identity,
# durable ownership, output redaction, exec gating and local cleanup are real.
NODE_CPU = '''import importlib.util,json,socket,sys,urllib.request
from pathlib import Path
from types import SimpleNamespace as NS
sys.dont_write_bytecode=True
sys.path.insert(0,CONFIG['source'])
def forbidden(*a,**k):raise AssertionError('NETWORK_FORBIDDEN_CPU_TEST')
socket.socket.connect=forbidden;urllib.request.urlopen=forbidden
def load(n,p):
 s=importlib.util.spec_from_file_location(n,p);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m
n=load('actual_node',Path(CONFIG['source'])/'node-query.py')
o=load('actual_identity',Path(CONFIG['source'])/'ownership.py')
s=load('actual_owned',Path(CONFIG['source'])/'owned.py')
a=NS(out=Path(CONFIG['out']),bundle=Path(CONFIG['bundle']),query=Path(CONFIG['query']),context=Path(CONFIG['context']),kind=CONFIG['kind'],seconds=3,manifest_sha256='a'*64,query_sha256=CONFIG['query_sha256'])
c=json.loads(a.context.read_text());n.boot=lambda:c['boot'];n.socket.gethostname=lambda:c['host']
raise SystemExit(n.run(a,{'binding':{'remote_python':sys.executable}},s,o))
'''


class TwoHopCPU(unittest.TestCase):
    def routed(self, kind, value=None, context_change=None, post_node=None, bad_query_sha=False):
        """Actual Adapter._query with SSH intercepted by a local actual node.run."""
        with tempfile.TemporaryDirectory(prefix='serial-two-hop-cpu-') as t:
            root = Path(t); bundle = root/'bundle'; bundle.mkdir()
            (bundle/'checker.py').write_text('# No trace requests in these CPU tests.\n')
            c = context(); obj = transport.Adapter.__new__(transport.Adapter)
            obj.out=root/'out'; obj.bundle=bundle; obj.number=0; obj.manifest_sha='a'*64
            obj.b={'remote_python':REMOTE_PYTHON, 'runtime':c['runtime']}
            obj.expected=c['expected']; obj.boots={c['host']:c['boot']}; obj.driver=driver; obj.checker=None
            obj.manifest={'launcher_provenance':{k:{'sha256':v} for k,v in c['war_source_sha256'].items()},
                          'reference_sources':{k:{'sha256':v} for k,v in c['reference_source_sha256'].items()}}
            obj.plan={'required_source_readbacks':deepcopy(c['required_source_readbacks'])}
            if context_change: context_change(obj)
            stopped=[]; observations={}
            def stop(path):
                stopped.append(path)
                driver.fresh(path.with_name(path.name.replace('.launch.json','.cleanup.json')),
                    {'cleanup':{'status':'PASS','remaining_owned_descendants':[],
                     'exact_boot_birth_only':True,'model_signals':False,'anchor_reservation_claim':'NOT_ASSERTED'}})
            obj._stop_query=stop
            def owned(argv, name, seconds, receive):
                self.assertEqual(argv[0], 'ssh')  # Never executed; parse actual construction only.
                actual=shlex.split(argv[-1]); self.assertEqual(actual[:4], ['sudo','-n','setsid','--wait'])
                def option(key):return actual[actual.index(key)+1]
                config={'source':str(HERE),'out':str(root/'node'),'bundle':str(bundle),
                    'query':option('--query'),'context':option('--context'),'kind':option('--kind'),
                    'query_sha256':'0'*64 if bad_query_sha else option('--query-sha256')}
                source='CONFIG='+repr(config)+'\n'+NODE_CPU
                child=subprocess.run([REMOTE_PYTHON,'-B','-c',source],start_new_session=True,
                                     capture_output=True,timeout=15)
                observations['code']=child.returncode
                observations['node_files']={str(p.relative_to(root/'node')):p.read_bytes()
                    for p in (root/'node').rglob('*') if p.is_file()}
                self.assertEqual(json.loads(observations['node_files']['node-owned-cleanup.json'])['remaining_owned_descendants'],[])
                self.assertEqual(json.loads(observations['node_files']['query-owner.json'])['exec_gate'],
                                 'Command cannot execute before fsynced ownership receipt') if not bad_query_sha else None
                if child.returncode: raise ValueError('CPU_NODE_QUERY_REFUSED')
                rows=[json.loads(line) for line in child.stdout.splitlines()]
                self.assertEqual(len(rows),1)
                observations['node_projection']=deepcopy(rows[0])
                if post_node: post_node(rows[0])
                return [receive(json.dumps(row,sort_keys=True).encode()+b'\n') for row in rows]
            obj._owned=owned
            payload=raw(kind,c) if value is None else value
            query='import json\nprint('+repr(json.dumps(payload,sort_keys=True))+')\n'
            failure=None;result=None
            try:result=obj._query(c['host'],kind,query,3)
            except ValueError as e:failure=str(e)
            self.assertEqual(len(stopped),1)
            launch=json.loads(stopped[0].read_text())
            stem=stopped[0].name.removesuffix('.launch.json')
            self.assertEqual(launch['query_sha256'],transport.sha(stopped[0].with_name(stem+'.py')))
            self.assertEqual(launch['context_sha256'],transport.sha(stopped[0].with_name(stem+'.context.json')))
            self.assertTrue(stopped[0].with_name(stem+'.cleanup.json').exists())
            return result,failure,observations

    def test_exact_sealed_mapping_failure_reproduced_and_current_two_hop_accepts(self):
        c=context();value=raw('mapping',c)
        old=load('preserved_v1_wire_counterexample',SEALED/'src/wire.py')
        node=old.project('mapping',value,c);encoded=json.dumps(node,sort_keys=True).encode()+b'\n'
        self.assertEqual(len(encoded),648)
        self.assertEqual(hashlib.sha256(encoded).hexdigest(),'1a4e612b25f9c3762aa30b48f7843b3d6cae4f1338a8dc2e6fc740fe3373a58a')
        saved=json.loads((RUN/'owned/mapping-strix-3-1641921337817809-output.jsonl').read_text())
        self.assertEqual(old.frame(encoded,'mapping',c),saved)
        self.assertEqual(wire.frame(encoded,'mapping',c),node)

    def test_mapping_raw_and_sanitized_projection_idempotent(self):
        c=context();first=frame(raw('mapping',c),'mapping',c)
        self.assertEqual(set(first),{'private_execstart','frozen_guards_match','runtime_mapping_matches',
            'pm4','shadow_min_m','war_flags','war_source_sha256'})
        self.assertEqual(frame(first,'mapping',c),first)
        self.assertEqual(frame(frame(first,'mapping',c),'mapping',c),first)

    def test_flags_raw_and_sanitized_projection_idempotent(self):
        c=context();first=frame(raw('flags',c),'flags',c)
        self.assertEqual(set(first),{'flags','source_sha256'})
        self.assertEqual(frame(first,'flags',c),first)
        self.assertEqual(frame(frame(first,'flags',c),'flags',c),first)

    def test_mapping_raw_and_sanitized_negative_fields_and_bool_coercions(self):
        c=context()
        def mutations(v):
            yield {**v,'private_execstart':1}
            yield {**v,'pm4':1}
            yield {**v,'shadow_min_m':'0'}
            yield {**v,'unknown':'PRIVATE_CANARY'}
            yield {k:x for k,x in v.items() if k!='runtime_mapping_matches'}
            for field in ('present','default','effective_on_hip'):
                x=deepcopy(v);x['war_flags']['SGLANG_ENABLE_WAR_BARRIER'][field]=0;yield x
            x=deepcopy(v);x['war_source_sha256']['war_scheduler']='0'*64;yield x
            x=deepcopy(v);x['war_flags']['SGLANG_ENABLE_WAR_BARRIER']['extra']=False;yield x
        for v in (raw('mapping',c),frame(raw('mapping',c),'mapping',c)):
            for x in mutations(v):
                with self.subTest(keys=sorted(x)):
                    r=frame(x,'mapping',c);self.assertEqual(r['kind'],'redacted');self.assertNotIn('PRIVATE_CANARY',json.dumps(r))
        v=raw('mapping',c);v['scope']='unknown';self.assertEqual(frame(v,'mapping',c)['kind'],'redacted')

    def test_flags_raw_and_sanitized_negative_partial_unknown_source_and_type(self):
        c=context()
        for v in (raw('flags',c),frame(raw('flags',c),'flags',c)):
            bad=[{**v,'unknown':'PRIVATE_CANARY'},{k:x for k,x in v.items() if k!='source_sha256'}]
            for field in ('present','pinned_default','effective'):
                x=deepcopy(v);x['flags']['SGLANG_ENABLE_WAR_BARRIER'][field]=0;bad.append(x)
            x=deepcopy(v);x['source_sha256']['srt/environ.py']='0'*64;bad.append(x)
            x=deepcopy(v);x['flags']['SGLANG_ENABLE_WAR_BARRIER']['explicit']=False;bad.append(x)
            for x in bad:self.assertEqual(frame(x,'flags',c)['kind'],'redacted')
        v=raw('flags',c)
        for k in ('raw_scope','scope'):
            x=deepcopy(v);del x[k];self.assertEqual(frame(x,'flags',c)['kind'],'redacted')
        for k in ('raw_scope','scope'):
            x=deepcopy(v);x[k]='unknown';self.assertEqual(frame(x,'flags',c)['kind'],'redacted')

    def test_changed_or_malformed_context_rejected_on_both_hops(self):
        c=context()
        for kind,key in (('mapping','war_source_sha256'),('flags','reference_source_sha256')):
            value=raw(kind,c);safe=frame(value,kind,c)
            for candidate in (value,safe):
                bad=deepcopy(c);name=next(iter(bad[key]));bad[key][name]='0'*64
                self.assertEqual(frame(candidate,kind,bad)['kind'],'redacted')
                malformed=deepcopy(candidate);malformed['war_source_sha256' if kind=='mapping' else 'source_sha256'][name]='not-a-hash'
                bad[key][name]='not-a-hash';self.assertEqual(frame(malformed,kind,bad)['kind'],'redacted')
        bad=deepcopy(c);bad['required_source_readbacks']['SGLANG_ENABLE_WAR_BARRIER']['effective']=0
        self.assertEqual(frame(raw('flags',bad),'flags',bad)['kind'],'redacted')

    def test_actual_node_receive_and_actual_query_mapping_positive(self):
        result,error,proof=self.routed('mapping')
        self.assertIsNone(error);self.assertEqual(result,[proof['node_projection']]);self.assertNotIn('scope',result[0])

    def test_actual_node_receive_and_actual_query_flags_positive(self):
        result,error,proof=self.routed('flags')
        self.assertIsNone(error);self.assertEqual(result,[proof['node_projection']]);self.assertEqual(set(result[0]),{'flags','source_sha256'})

    def test_actual_node_bad_mapping_source_hash_refuses_and_query_cleanup_runs(self):
        value=raw('mapping',context());value['war_source_sha256']['war_scheduler']='0'*64
        result,error,proof=self.routed('mapping',value=value)
        self.assertIsNone(result);self.assertEqual(error,'CPU_NODE_QUERY_REFUSED');self.assertNotEqual(proof['code'],0)

    def test_actual_node_bad_flags_context_refuses_and_query_cleanup_runs(self):
        def change(obj):obj.plan['required_source_readbacks']['SGLANG_ENABLE_WAR_BARRIER']['effective']=True
        result,error,proof=self.routed('flags',context_change=change)
        self.assertIsNone(result);self.assertEqual(error,'CPU_NODE_QUERY_REFUSED')

    def test_actual_node_source_pin_failure_refuses_and_query_cleanup_runs(self):
        result,error,proof=self.routed('mapping',bad_query_sha=True)
        self.assertIsNone(result);self.assertEqual(error,'CPU_NODE_QUERY_REFUSED')
        self.assertNotIn('query-owner.json',proof['node_files'])

    def test_actual_local_query_rejects_changed_sanitized_mapping_and_flags(self):
        for kind in ('mapping','flags'):
            def mutate(v):
                if kind=='mapping':v['runtime_mapping_matches']=False
                else:v['flags']['SGLANG_ENABLE_WAR_BARRIER']['effective']=True
            result,error,proof=self.routed(kind,post_node=mutate)
            self.assertIsNone(result);self.assertEqual(error,'QUERY_TRANSFER_LOSS');self.assertEqual(proof['code'],0)

    def test_actual_node_partial_flags_or_unknown_mapping_redacted_before_transport(self):
        for kind in ('mapping','flags'):
            value=raw(kind,context())
            if kind=='flags':del value['raw_scope']
            else:value['unknown']='PRIVATE_CANARY'
            result,error,proof=self.routed(kind,value=value)
            self.assertIsNone(result);self.assertEqual(error,'CPU_NODE_QUERY_REFUSED')
            rows=json.loads(proof['node_files']['query-output.jsonl'])
            self.assertEqual(rows['kind'],'redacted');self.assertNotIn('PRIVATE_CANARY',json.dumps(rows))

    def test_actual_import_no_B_no_bytecode_env_does_not_create_wire_cache(self):
        manifest=json.loads((SEALED/'manifest.json').read_text())
        self.assertEqual(manifest['binding']['remote_python'],REMOTE_PYTHON)
        self.assertEqual(transport.sha(REMOTE_PYTHON),manifest['interpreters']['remote_python']['sha256'])
        for module in ('transport.py','node-query.py'):
            for historical in (False,True):
                with self.subTest(module=module,historical=historical),tempfile.TemporaryDirectory() as t:
                    root=Path(t);wire_path=root/'wire.py';wire_path.write_bytes((HERE/'wire.py').read_bytes())
                    source=(SEALED/'src'/module if historical else HERE/module).read_text()
                    # Compile module source directly so only the wire import can
                    # create the observed cache. Do not invoke either main.
                    p=root/module;p.write_text(source)
                    probe='import sys\nfrom pathlib import Path\nsys.dont_write_bytecode=False\nsys.path.insert(0,'+repr(str(root))+')\np=Path('+repr(str(p))+')\nexec(compile(p.read_text(),str(p),"exec"),{"__name__":"cpu_import_only","__file__":str(p)})\n'
                    env=dict(os.environ);env.pop('PYTHONDONTWRITEBYTECODE',None);env.pop('PYTHONPYCACHEPREFIX',None)
                    child=subprocess.run([REMOTE_PYTHON,'-c',probe],env=env,capture_output=True,timeout=15)
                    self.assertEqual(child.returncode,0,hashlib.sha256(child.stderr).hexdigest())
                    caches=list(root.rglob('*.pyc'))
                    self.assertEqual(bool(caches),historical)
                    if historical:self.assertEqual([p.name for p in caches],['wire.cpython-313.pyc'])


if __name__=='__main__':unittest.main()
