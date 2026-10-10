#!/usr/bin/env python3
"""Pinned producer -> immutable snapshot -> actual adapter, CPU only.

producer_fixture() is reusable by frozen-configuration mock reviews. Runtime
imports that would initialize torch are replaced only at the two pure graph
helper import edges; the producer function bodies execute unchanged.
"""
import ast
import asyncio
from copy import deepcopy
import hashlib
import importlib.util
import json
from pathlib import Path
import socket
import subprocess
import sys
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
G = Path('/mnt/Home/src/nixos-config/artifacts/glm53-campaign')
BUNDLE = G / 'codex/serial-prefix-control-arm-v2'
MANIFEST_SHA = 'f85f2f6b0d83bf572131f64b8796ed10e95340ba00ba8f3c64899619145ee288'
RUNTIME = Path('/nix/store/5m3ik9zgcdfks27k2zzpjbs7nx7pdrcb-sglang-rocm-gfx1151-0.5.20')
SOURCE = RUNTIME / 'lib/python3.13/site-packages/sglang'
SOURCE_PINS = {
    'srt/model_executor/graph_memory_usage.py': 'e98c9a6d7c4af6eff1302e0a592cd1724098b043cbd47cdb0c25780d3058ae9b',
    'srt/observability/startup_time.py': '930118e13fd1ceeaf4dd78a31533eff4a474bf63bd5e53a7958933431d49e87a',
    'srt/managers/scheduler_components/memory_usage.py': '82844af91ffed25cf1468ce3ee9afa4bf7d170432d6e7a3242971bb886848e40',
    'srt/entrypoints/http_server.py': '26b2357b12e382997e7ac3c475505147e2433974bc229c540b31291d6f872ad7',
    'srt/speculative/spec_info.py': '70b5ad7da7caa65afd07e361dd936c6a13d6093a7eabf3a57e1ed534fbf92840',
    'srt/speculative/spec_registry.py': '7a0c983c6f51b345cced1fa5848f0f30dd879509ecdce55c642fb4c2ead055cb',
}


def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module); return module


transport = load('serial_actual_server_transport', HERE / 'transport.py')


def pinned(relative):
    path = SOURCE / relative
    if sha(path) != SOURCE_PINS[relative]: raise ValueError('PRODUCER_SOURCE_PIN')
    return path


def pure_producer(relative, graph, names):
    path = pinned(relative); tree = ast.parse(path.read_text())
    imports = [n for n in tree.body if isinstance(n, ast.ImportFrom)
               and n.module == 'sglang.srt.model_executor.graph_memory_usage']
    assert len(imports) == 1 and {n.name for n in imports[0].names} == set(names)
    assert all(n.asname is None for n in imports[0].names)
    tree.body.remove(imports[0])
    scope = {name: getattr(graph, name) for name in names}
    exec(compile(tree, str(path), 'exec'), scope)
    return NS(**scope)


def producer_fixture():
    """Actual pure producer/endpoint bodies, modeled manager readbacks only.

    Returns full API info for the immutable snapshot projection, not a
    handwritten 21-field substitute. No request or runtime entrypoint runs.
    """
    graph = load('serial_actual_graph_producer', pinned('srt/model_executor/graph_memory_usage.py'))
    startup = pure_producer('srt/observability/startup_time.py', graph,
                            ('empty_graph_time_usage', 'merge_graph_time_usage'))
    memory = pure_producer('srt/managers/scheduler_components/memory_usage.py', graph,
                          ('merge_graph_memory_usage',))
    ranks = [startup.build_scheduler_startup_time(target_load_weight=10.0+r, draft_load_weight=0.0,
        kv_cache_allocation=2.0+r, scheduler_e2e=20.0+r,
        target_cuda_graph={'decode': .25+r/10}, draft_cuda_graph=None) for r in range(4)]
    engine = startup.build_engine_startup_time(ranks, tokenizer_e2e=25.0)
    states = [{'prefill_decode_interval': 1, 'memory_usage': memory.build_memory_usage(
        weight_gb=76.36+r/100, kv_cache_gb=2.33, startup_available_gb=29.19,
        token_capacity=196608, token_capacity_swa=None,
        target_graph_memory_usage={'decode': 1.16}, draft_graph_memory_usage=None)} for r in range(4)]
    resolved = {'model_path': '/models/GLM-5.3-Flash', 'context_length': 131072,
        'max_running_requests': 4, 'max_total_tokens': 196608, 'chunked_prefill_size': 1024,
        'mem_fraction_static': .83, 'tp_size': 4, 'nnodes': 4, 'speculative_algorithm': None,
        'speculative_num_steps': None, 'speculative_num_draft_tokens': None,
        'speculative_use_rejection_sampling': False, 'speculative_draft_model_path': None,
        'disable_overlap_schedule': False, 'enable_mixed_chunk': False, 'prefill_decode_interval': 1,
        'unapproved_resolved_option': 'PRIVATE_CANARY'}
    args = NS(resolved_dict=lambda: deepcopy(resolved), launch_command='PRIVATE_CANARY')
    async def internal_states(): return deepcopy(states)
    manager = NS(server_args=args, startup_time=engine, get_internal_state=internal_states)
    path = pinned('srt/entrypoints/http_server.py'); tree = ast.parse(path.read_text())
    nodes = [n for n in tree.body if isinstance(n, ast.AsyncFunctionDef) and n.name == 'server_info']
    assert len(nodes) == 1
    fn = nodes[0]; fn.decorator_list = []
    # Annotation edge only; actual endpoint body including merge order is intact.
    module = ast.Module(body=[ast.ImportFrom(module='__future__', names=[ast.alias(name='annotations')], level=0), fn], type_ignores=[])
    scope = {'_global_state': NS(tokenizer_manager=manager, scheduler_info={'max_total_num_tokens': 196608}),
        'msgspec_to_builtins': deepcopy, '__version__': '0.5.20', 'describe_kv_events_publisher': lambda _: None}
    exec(compile(ast.fix_missing_locations(module), str(path), 'exec'), scope)
    return asyncio.run(scope['server_info']())


def immutable_snapshot(info):
    if sha(BUNDLE / 'manifest.json') != MANIFEST_SHA: raise ValueError('SEALED_FIXTURE_MANIFEST_PIN')
    manifest = json.loads((BUNDLE / 'manifest.json').read_text())
    for name in ('src/lib/bench/glm53-generated-prefix-check.py', 'src/lib/bench/glm53-indexer-boundary-smoke.py'):
        if sha(BUNDLE / name) != manifest['files'][name]: raise ValueError('IMMUTABLE_SNAPSHOT_PIN')
    quality = load('serial_actual_immutable_snapshot', BUNDLE / 'src/lib/bench/glm53-generated-prefix-check.py')
    return quality.snapshot(info)


def configuration_fixture(info):
    """Actual Adapter._configuration and immutable q/n helpers; all I/O mocked."""
    if sha(BUNDLE / 'manifest.json') != MANIFEST_SHA: raise ValueError('SEALED_FIXTURE_MANIFEST_PIN')
    manifest = json.loads((BUNDLE / 'manifest.json').read_text())
    for name in ('bridge/src/lib/bench/glm53-quality-arm.py',
                 'bridge/src/lib/bench/glm53-numeric-control-arm.py',
                 'bridge/src/lib/bench/glm53-forced-reference-arm-v2.py',
                 'src/lib/bench/glm53-generated-prefix-check.py',
                 'src/lib/bench/glm53-indexer-boundary-smoke.py', 'launcher-provenance.json'):
        if sha(BUNDLE / name) != manifest['files'][name]: raise ValueError('IMMUTABLE_CONFIGURATION_FIXTURE_PIN')
    obj = transport.Adapter.__new__(transport.Adapter)
    obj.bundle = BUNDLE; obj.manifest = manifest; obj.b = manifest['binding']
    obj.plan = json.loads((BUNDLE / 'plan.json').read_text())
    obj.expected = json.loads((BUNDLE / 'expected-env.json').read_text())['plain']
    obj.boots = {host: f'00000000-0000-4000-8000-{rank+1:012d}' for host, rank in transport.HOST_RANKS}
    calls = []
    def http(endpoint, body=None, timeout=10):
        assert endpoint == '/server_info' and body is None
        return deepcopy(info)
    obj._http = http
    def query(host, kind, code, seconds, extra=None):
        compile(code, '<actual-configuration-query>', 'exec'); calls.append((host, kind))
        rank = dict(transport.HOST_RANKS)[host]
        ctx = {'host': host, 'rank': rank, 'boot': obj.boots[host], 'runtime': obj.b['runtime'],
            'expected': obj.expected, 'war_source_sha256': {k:manifest['launcher_provenance'][k]['sha256']
                for k in ('war_scheduler','war_environment','war_platform')},
            'reference_source_sha256': {k:v['sha256'] for k,v in manifest['reference_sources'].items()},
            'required_source_readbacks': obj.plan['required_source_readbacks']}
        if kind == 'configuration':
            value = {'rank':rank, 'pid':100+rank, 'birth':200+rank, 'hostname':host,
                'environment_matches':True, 'matched_keys':sorted(obj.expected)}
        elif kind == 'mapping':
            value = {'private_execstart':True,'frozen_guards_match':True,'runtime_mapping_matches':True,
                'pm4':'1','shadow_min_m':'16','war_source_sha256':ctx['war_source_sha256'],
                'war_flags':{k:{'present':False,'explicit':None,'default':False,'effective_on_hip':False}
                    for k in ('SGLANG_ENABLE_WAR_BARRIER','SGLANG_FORCE_COARSE_WAR_BARRIER')},
                'scope':transport.wire.MAPPING_SCOPE}
        elif kind == 'flags':
            value = {'flags':ctx['required_source_readbacks'], 'source_sha256':ctx['reference_source_sha256'],
                'scope':transport.wire.FLAGS_SCOPE,'raw_scope':transport.wire.RAW_SCOPES[0]}
        else:
            assert kind == 'sources'
            value = {'source_pins_match':True,'runtime':obj.b['runtime'],'hostname':host,'boot':obj.boots[host]}
        for hop in range(2):
            value = transport.wire.frame(json.dumps(value, sort_keys=True).encode()+b'\n',kind,ctx)
            assert value.get('kind') != 'redacted', (kind,hop)
        return [value]
    obj._query = query
    return obj._configuration(), calls


class ServerInfoCPU(unittest.TestCase):
    @classmethod
    def setUpClass(cls): cls.info = producer_fixture(); cls.safe = immutable_snapshot(cls.info)

    def test_actual_producers_snapshot_and_whole_configuration(self):
        with patch('urllib.request.urlopen', side_effect=AssertionError('HTTP_FORBIDDEN')), \
             patch.object(socket.socket,'connect',side_effect=AssertionError('NETWORK_FORBIDDEN')), \
             patch.object(subprocess,'Popen',side_effect=AssertionError('SSH_PROCESS_FORBIDDEN')):
            result,calls = configuration_fixture(self.info)
        self.assertEqual(result['server'], self.safe)
        self.assertEqual(len(self.safe),21);self.assertEqual(len(calls),16)
        self.assertEqual([kind for _,kind in calls[:8]],['configuration']*4+['mapping']*4)
        self.assertNotIn('PRIVATE_CANARY',json.dumps(result,allow_nan=False))
        self.assertFalse(any(name == 'torch' or name.startswith('torch.') for name in sys.modules))

    def test_actual_critical_path_and_graph_phase_aggregation(self):
        self.assertEqual(self.safe['startup_time'],{'load_weight':13.0,'kv_cache_allocation':5.0,
            'scheduler_e2e':23.0,'tokenizer_e2e':25.0,'cuda_graph':{'prefill':0.0,'decode':.55,
                'target_verify':0.0,'draft_prefill':0.0,'draft_decode':0.0,'draft_extend':0.0}})
        self.assertEqual(len(self.safe['scheduler_memory_usage']),4)
        self.assertTrue(all(set(row['graph']) == set(self.safe['startup_time']['cuda_graph'])
                            for row in self.safe['scheduler_memory_usage']))

    def test_preserved_v2_validator_reproduces_exact_error(self):
        old = ast.parse((BUNDLE/'src/transport.py').read_text())
        fn = next(n for n in old.body if isinstance(n,ast.FunctionDef) and n.name=='server_safe')
        scope={'check':transport.check,'re':transport.re}
        exec(compile(ast.Module(body=[fn],type_ignores=[]),'<immutable-v2-server-safe>','exec'),scope)
        with self.assertRaisesRegex(ValueError,'^SERVER_STRING_TYPE$'):scope['server_safe'](self.safe)
        encoded=(json.dumps({'status':'REFUSED_OR_FAILED','error_type':'ValueError',
            'error_sha256':hashlib.sha256(b'SERVER_STRING_TYPE').hexdigest()})+'\n').encode()
        self.assertEqual(len(encoded),144)
        self.assertEqual(hashlib.sha256(encoded).hexdigest(),
                         '9cf1b5dcf467d5e47f5b535cd1cd0f9fc72e9e503e248db39ec237d59c9cc839')

    def test_startup_exact_keys_and_legacy_scalar_refusals(self):
        for value in (None,'timestamp',0,[], {k:v for k,v in self.safe['startup_time'].items() if k!='tokenizer_e2e'},
                      dict(self.safe['startup_time'],unknown=0)):
            bad=deepcopy(self.safe);bad['startup_time']=value
            with self.assertRaises(ValueError):transport.server_safe(bad)

    def test_startup_scalar_nonfinite_bool_negative_refusals(self):
        for key in ('load_weight','kv_cache_allocation','scheduler_e2e','tokenizer_e2e'):
            for value in (True,False,float('nan'),float('inf'),float('-inf'),-1,-.1,'0',None):
                bad=deepcopy(self.safe);bad['startup_time'][key]=value
                with self.assertRaises(ValueError):transport.server_safe(bad)

    def test_all_graph_phases_typed_closed_nonnegative(self):
        for parent in ('startup_time','scheduler_memory_usage'):
            for phase in self.safe['startup_time']['cuda_graph']:
                for value in (True,float('nan'),float('inf'),-1,'0',None):
                    bad=deepcopy(self.safe);graph=(bad['startup_time']['cuda_graph'] if parent=='startup_time'
                                                   else bad['scheduler_memory_usage'][0]['graph'])
                    graph[phase]=value
                    with self.assertRaises(ValueError):transport.server_safe(bad)
            for mutate in ('extra','missing'):
                bad=deepcopy(self.safe);graph=(bad['startup_time']['cuda_graph'] if parent=='startup_time'
                                               else bad['scheduler_memory_usage'][0]['graph'])
                if mutate=='extra':graph['unknown']=0
                else:del graph['decode']
                with self.assertRaises(ValueError):transport.server_safe(bad)

    def test_actual_producer_unknown_phase_reaches_fail_closed_validator(self):
        info=producer_fixture()
        graph=load('serial_actual_unknown_graph',pinned('srt/model_executor/graph_memory_usage.py'))
        info['startup_time']['cuda_graph']=graph.merge_graph_time_usage({'decode':1.,'unknown':0.})
        with self.assertRaisesRegex(ValueError,'SERVER_GRAPH_KEYS'):configuration_fixture(info)

    def test_top_level_whitelist_complete_unknown_and_missing_refusals(self):
        for key in self.safe:
            bad=deepcopy(self.safe);del bad[key]
            with self.assertRaisesRegex(ValueError,'SERVER_SNAPSHOT_KEYS'):transport.server_safe(bad)
        with self.assertRaisesRegex(ValueError,'SERVER_SNAPSHOT_KEYS'):
            transport.server_safe(dict(self.safe,raw_environment='PRIVATE_CANARY'))

    def test_integer_boolean_fraction_and_string_domains(self):
        for key in ('context_length','max_running_requests','max_total_tokens','max_total_num_tokens',
                    'chunked_prefill_size','tp_size','nnodes','speculative_num_steps','speculative_num_draft_tokens',
                    'prefill_decode_interval','launch_prefill_decode_interval'):
            for value in (True,0.0,-1,'0'):
                bad=deepcopy(self.safe);bad[key]=value
                with self.assertRaises(ValueError):transport.server_safe(bad)
        for key in ('speculative_use_rejection_sampling','disable_overlap_schedule','enable_mixed_chunk'):
            bad=deepcopy(self.safe);bad[key]=0
            with self.assertRaises(ValueError):transport.server_safe(bad)
        for value in (True,float('nan'),float('inf'),-1,'0'):
            bad=deepcopy(self.safe);bad['mem_fraction_static']=value
            with self.assertRaises(ValueError):transport.server_safe(bad)
        for key in ('model_path','version','speculative_draft_model_path'):
            for value in (1,'','a\nb','a'*257):
                bad=deepcopy(self.safe);bad[key]=value
                with self.assertRaises(ValueError):transport.server_safe(bad)

    def test_speculative_enum_matches_actual_source_and_reserved_alias(self):
        tree=ast.parse(pinned('srt/speculative/spec_info.py').read_text())
        enum=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=='SpeculativeAlgorithm')
        names={n.targets[0].id for n in enum.body if isinstance(n,ast.Assign) and isinstance(n.targets[0],ast.Name)}
        registry=ast.parse(pinned('srt/speculative/spec_registry.py').read_text())
        aliases=next(n.value for n in registry.body if isinstance(n,ast.Assign)
                     and any(isinstance(t,ast.Name) and t.id=='_RESERVED_ALIASES' for t in n.targets))
        self.assertEqual(ast.literal_eval(aliases.args[0]),{'NEXTN'})
        for value in names|{'NEXTN'}:
            bad=deepcopy(self.safe);bad['speculative_algorithm']=value;transport.server_safe(bad)
        for value in (True,0,'unknown'):
            bad=deepcopy(self.safe);bad['speculative_algorithm']=value
            with self.assertRaises(ValueError):transport.server_safe(bad)

    def test_memory_exact_closure_capacity_and_nonfinite_refusals(self):
        for value in (None,{},[],self.safe['scheduler_memory_usage']*2):
            bad=deepcopy(self.safe);bad['scheduler_memory_usage']=value
            with self.assertRaises(ValueError):transport.server_safe(bad)
        for key in self.safe['scheduler_memory_usage'][0]:
            bad=deepcopy(self.safe);del bad['scheduler_memory_usage'][0][key]
            with self.assertRaises(ValueError):transport.server_safe(bad)
        for key in ('token_capacity','token_capacity_swa','weight','kvcache','startup_available'):
            for value in (True,-1,'0',float('nan'),float('inf')):
                bad=deepcopy(self.safe);bad['scheduler_memory_usage'][0][key]=value
                with self.assertRaises(ValueError):transport.server_safe(bad)
        for key in ('token_capacity','token_capacity_swa'):
            bad=deepcopy(self.safe);bad['scheduler_memory_usage'][0][key]=0.0
            with self.assertRaises(ValueError):transport.server_safe(bad)
        bad=deepcopy(self.safe);bad['scheduler_memory_usage'][0]['raw']=0
        with self.assertRaises(ValueError):transport.server_safe(bad)

    def test_configuration_stable_startup_projection_and_changed_source_identity(self):
        first,calls=configuration_fixture(self.info);second,_=configuration_fixture(deepcopy(self.info))
        self.assertEqual(first,second)
        for key in ('load_weight','tokenizer_e2e'):
            changed=deepcopy(self.info);changed['startup_time'][key]+=.001
            result,_=configuration_fixture(changed);self.assertNotEqual(result,first)


if __name__ == '__main__': unittest.main()
