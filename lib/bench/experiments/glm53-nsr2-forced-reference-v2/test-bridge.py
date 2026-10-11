#!/usr/bin/env python3
"""Actual reviewed-body reuse, fake collection handles and pre-lease refusals."""
import argparse
import ast
import contextlib
import hashlib
import io
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace as N
from unittest.mock import patch

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def fails(fn):
    try:
        fn()
    except (ValueError, RuntimeError):
        return
    raise AssertionError('NEGATIVE_ACCEPTED')


def functions(text):
    return {n.name: n for n in ast.parse(text).body if isinstance(n, ast.FunctionDef)}


def finally_body(node):
    result = [ast.dump(ast.Module(body=n.finalbody, type_ignores=[]), include_attributes=False)
              for n in ast.walk(node) if isinstance(n, ast.Try) and n.finalbody]
    assert result
    return result


def observer_controls(adapter, plan):
    # Removing the one collector insertion restores the reviewed finally body
    # exactly. Its exceptions are contained before the original cleanup loop.
    marked = dict(plan, kda_observer={})
    plain_live = functions(adapter.bridge_source(plan))['live']
    marked_live = functions(adapter.bridge_source(marked))['live']
    plain_try = next(n for n in plain_live.body if isinstance(n, ast.Try))
    marked_try = next(n for n in marked_live.body if isinstance(n, ast.Try))
    cleanup = next(n for n in ast.walk(marked_try.finalbody[1])
                   if isinstance(n, ast.If) and isinstance(n.test, ast.Name) and n.test.id == 'changed')
    added = cleanup.body.pop(0)
    assert isinstance(added, ast.Try) and len(added.handlers) == 1
    assert isinstance(added.handlers[0].type, ast.Name) and added.handlers[0].type.id == 'Exception'
    assert any(isinstance(n, ast.Name) and n.id == 'observer_collect' for n in ast.walk(added))
    assert ast.dump(ast.Module(body=plain_try.finalbody, type_ignores=[])) == ast.dump(
        ast.Module(body=marked_try.finalbody, type_ignores=[]))
    assert adapter.bridge_source(plan).count('observer_collect') == 0
    parent = load(HERE.parent / 'glm53-kda-cache-boundary-parent-v1/parent.py', 'observer_CPU_identity_parent')
    expected = {'GLM_RUNTIME': '/nix/store/CPU-only', adapter.OBSERVER_ENV: '/CPU-only/plan.json',
                'SGLANG_GLM53_LAYER_INPUT_CAPTURE_PLAN': None, 'SGLANG_GLM53_MOE_DECODE_OPERAND_PLAN': None}
    nodes = {}
    for host, rank in parent.RANKS.items():
        config = {key:dict(present=value is not None, matches_expected=True,
                          value_bytes=None if value is None else len(value.encode()),
                          value_sha256=None if value is None else hashlib.sha256(value.encode()).hexdigest())
                  for key,value in expected.items()}
        nodes[host] = dict(schema='GLM53_MOE_CANDIDATE_IDENTITY_V2', rank=rank,
            boot='00000000-0000-0000-0000-000000000001', main_pid=10+rank, main_birth=100+rank,
            scheduler=dict(pid=20+rank,birth=200+rank), cgroup='/system.slice/glm53-serve.service',
            dropins=[], scheduler_configuration=config)
    with tempfile.TemporaryDirectory(prefix='nsr2-observer-setup-CPU-') as tmp:
        out=Path(tmp); dest=out/'plain-arm'; dest.mkdir()
        capture_path=out/'plan.json'; capture_path.write_text(json.dumps({'capture_root':str(out/'raw-capture')}))
        selected={'capture_plan':{'path':str(capture_path),'sha256':adapter.sha(capture_path)}}
        for name in ('identity_parent','identity_query','fetch'):
            relative,pin=adapter.OBSERVER_SOURCES[name]
            selected[name]={'path':str(HERE.parents[1]/relative),'sha256':pin}
        calls=[]
        def owned_identity(argv,label,seconds):
            calls.append((label,seconds));assert seconds==15
            host=label.split('-',3)[3]
            value=json.loads(json.dumps(nodes[host]))
            value['scheduler_configuration']={key:dict(present=v is not None,matches_expected=True,
                value_bytes=None if v is None else len(v.encode()),
                value_sha256=None if v is None else hashlib.sha256(v.encode()).hexdigest())
                for key,v in state['expected'].items()}
            (dest/(label+'.json')).write_text(json.dumps(value))
        fake_plan={'bindings':{'runtime':expected['GLM_RUNTIME']}}
        with patch.object(adapter,'validate_observer_assets',lambda p:selected):
            state=adapter.observer_setup(fake_plan,out,dest,{'remote_python':'CPU-only'},N(SSH=['ssh']),owned_identity)
            configuration={'nodes':{host:dict(value['scheduler']) for host,value in nodes.items()}}
            adapter.observer_before(state,configuration)
            assert not state['before']['errors'] and len(calls)==4
            fails(lambda:adapter.observer_setup(fake_plan,out,dest,{'remote_python':'CPU-only'},N(SSH=['ssh']),owned_identity))
            configuration['nodes']['strix-4']['birth']+=1
            wrong=state['snapshot']('after',configuration)
            assert wrong['errors']==[{'phase':'identity-after-strix-4','error_type':'ValueError'}]
            assert len(calls)==8
    for mode in ('complete', 'identity-failure', 'fetch-failure', 'state-chain-failure'):
        with tempfile.TemporaryDirectory(prefix='nsr2-observer-CPU-') as tmp:
            out=Path(tmp); dest=out/'plain-arm'; dest.mkdir(); (out/'captures').mkdir()
            before={'nodes':nodes,'errors':[]}
            after=json.loads(json.dumps(before))
            if mode=='identity-failure': after['nodes']['strix-3']['scheduler']['birth']+=1
            marker={'capture_plan':{'path':str(out/'plan.json'),'sha256':'a'*64},'reader':{'path':'CPU-saved-reader'}}
            state=dict(marker=marker,root=out/'raw-capture',parent=parent,expected=expected,
                snapshot=lambda *args:after,copy_source='def copy_capture(*args, **kwargs): pass\n',
                q=N(SSH=['ssh']),remote_python='/CPU-python',before=before)
            calls=[]
            def run(argv,label,seconds):
                calls.append((label,seconds))
                if label.startswith('kda-fetch-'):
                    assert seconds==90 and 'binary_limit=134217728' in argv[-1]
                    target=out/'captures'/label.removeprefix('kda-fetch-'); target.mkdir()
                    (target/'samples.bin').write_bytes(b'preserved-partial')
                    if mode=='fetch-failure' and label=='kda-fetch-strix-4':raise RuntimeError('bounded CPU fetch')
                else:
                    assert label=='kda-saved-reader' and seconds==180
                    value=dict(schema='GLM53_KDA_PACKED_RANGE_SAVED_ANALYSIS_V1',
                        status='COMPLETE_PACKED_RANGE_COLLECTION_AND_EXACT_STATE_CHAIN',
                        collection_complete=True,required_state_chain_joins_exact=True,numeric_losses=['retained CPU fixture'])
                    if mode=='state-chain-failure':
                        value.update(status='INVALID_PACKED_STATE_CHAIN_WITH_DIFFERENCES_RETAINED',required_state_chain_joins_exact=False)
                    (out/'capture-localization.json').write_text(json.dumps(value))
                    if mode=='state-chain-failure':raise RuntimeError('saved reader retained negative result')
            receipt=adapter.observer_collect(state,out,dest,run,None)
            assert [name for name,_ in calls if name.startswith('kda-fetch-')]==['kda-fetch-'+host for host in parent.RANKS]
            assert all((out/'captures'/host/'samples.bin').read_bytes()==b'preserved-partial' for host in parent.RANKS)
            assert receipt['status']==('PASS' if mode=='complete' else 'FAIL')
            assert receipt['numeric_quality_or_performance_qualification'] is False and receipt['partials_retained'] is True
            if mode in ('complete','state-chain-failure'):
                assert receipt['analysis']['sha256']==adapter.sha(out/'capture-localization.json')
                assert json.loads((out/'capture-localization.json').read_bytes())['numeric_losses']==['retained CPU fixture']
            else: assert not (out/'capture-localization.json').exists()


def journal_controls(adapter, plan, old):
    reference = load(old / 'src/lib/bench/glm53-forced-reference-arm-v2.py', 'journal_CPU_original')
    parser_source = (HERE.parents[1] / 'glm53-cache-depth-check.py').read_text()
    original = reference.journal_source(123)
    augmented = adapter.diagnostic_journal_source(original, parser_source)
    fails(lambda: adapter.diagnostic_journal_source(original, parser_source + '\n'))
    fails(lambda: adapter.diagnostic_journal_source(original.replace('rows.append(row)', 'rows.extend([row])'), parser_source))
    depth = dict(rid_sha256='a'*64, host_monotonic_ns=10, stage='before_insert',
        finished=False, prefix_tokens=576, extend_start=576, extend_end=1600,
        branching_depth=None, raw_tracked_depth=1600, effective_cache_depth=1600,
        available_raw_token_count_at_stage=1600, raw_key_token_count=1024,
        key_floor=1024, key_floor_basis='actual_aligned_key', page_size=1024, is_bigram=False)
    forced = dict(row=0, position=0, token_id=42, seq_len=1600, request_sha256='a'*64,
        forward_mode='EXTEND', rank=0, raw_batch_size=4, raw_logprobs_before_forcing=True,
        unknown_secret='discard-this-value')
    entries = [dict(MESSAGE='WARNING ordinary discarded-secret', _PID='99', _BOOT_ID='b'*32)]
    entries.append(dict(MESSAGE='[TP0] GLM53_CACHE_DEPTH '+json.dumps(depth), _PID='99', _BOOT_ID='b'*32))
    entries.append(dict(MESSAGE='GLM53_FORCED_DECODE '+json.dumps(forced), _PID='99', _BOOT_ID='b'*32))
    # Keep malformed/unknown rows visible as hashes without persisting raw data.
    for changes, identity in [({'effective_cache_depth':True}, {}),
                              ({'effective_cache_depth':float('nan')}, {}),
                              ({'effective_cache_depth':float('inf')}, {}),
                              ({'unknown_secret':'discard-this-value'}, {}),
                              ({}, {'_PID':'bad'}), ({}, {'_BOOT_ID':'bad'}),
                              ({}, {'__REALTIME_TIMESTAMP':'bad'})]:
        entries.append(dict(MESSAGE='[TP0] GLM53_CACHE_DEPTH '+json.dumps(dict(depth, **changes)),
            **dict({'_PID':'99', '_BOOT_ID':'b'*32}, **identity)))
    entries.append(dict(MESSAGE='[TP9] GLM53_CACHE_DEPTH '+json.dumps(depth), _PID='99', _BOOT_ID='b'*32))
    entries.append(dict(MESSAGE='GLM53_FORCED_DECODE malformed discarded-secret', _PID='99'))
    entries.append(dict(MESSAGE='GLM53_FORCED_DECODE '+json.dumps(forced), _PID='99'))
    for entry in entries[:-1]:
        entry.setdefault('__REALTIME_TIMESTAMP','123000001')
        entry.setdefault('__MONOTONIC_TIMESTAMP','100')
    raw = '\n'.join(json.dumps(entry) for entry in entries)
    import subprocess
    def capture(text):
        calls = []
        def output(command, **kwargs):
            assert command == ['journalctl','-u','glm53-serve','--no-pager','-o','json','--since','@123']
            assert kwargs == {'text':True}
            calls.append(command)
            return raw
        stream = io.StringIO()
        with patch.object(subprocess, 'check_output', output), contextlib.redirect_stdout(stream):
            exec(compile(text, '<source-bound-journal-CPU>', 'exec'), {})
        assert len(calls) == 1
        return json.loads(stream.getvalue())
    prior, current = capture(original), capture(augmented)
    assert {key:current[key] for key in prior} == prior
    assert set(current) - set(prior) == {'cache_depth_records','forced_journal_identity','journal_since_utc_seconds'}
    assert current['journal_since_utc_seconds'] == 123
    assert current['forced_journal_identity'] == [
        dict(journal_index=3,boot_id='b'*32,journal_realtime_us=123000001,journal_monotonic_us=100),
        dict(journal_index=13,boot_id=None,journal_realtime_us=None,journal_monotonic_us=None)]
    rows = current['cache_depth_records']
    assert rows[0] == dict(kind='depth', tp_rank=0, row=depth, pid=99, boot_id='b'*32, journal_index=2,
                          journal_realtime_us=123000001,journal_monotonic_us=100)
    assert len(rows) == 9 and all(set(row) == {'kind','line_sha256','journal_index'} for row in rows[1:])
    assert 'discard-this-value' not in json.dumps(current) and 'discarded-secret' not in json.dumps(current)
    assert adapter.driver(Path('/unused-CPU-only'), plan).base(None).journal_source(123) == original
    with tempfile.TemporaryDirectory(prefix='nsr2-cache-parser-CPU-') as tmp:
        bundle = Path(tmp) / 'bundle'; bundle.mkdir()
        ordinary = json.loads(json.dumps(plan))
        adapter.prepare_diagnostic_assets(bundle, ordinary)
        assert ordinary == plan and not list(bundle.rglob('*'))
        diagnostic = json.loads(json.dumps(plan))
        proof_path = Path(tmp) / 'proof.json'
        package = dict(status='PASS_EXACT_STORE_OVERLAY_SOURCE_AND_BYTE_CLOSURE',
            baseline_runtime=plan['production_baseline'], candidate_runtime='CPU-runtime',
            cache_depth_diagnostic=adapter.CACHE_DEPTH_PROOF)
        proof_path.write_text(json.dumps(package))
        diagnostic['bindings'].update(runtime='CPU-runtime', bundle_path=str(bundle),
            package_correspondence={'path':str(proof_path),'sha256':adapter.sha(proof_path)})
        fails(lambda: adapter.validate_diagnostic_assets(diagnostic))
        adapter.prepare_diagnostic_assets(bundle, diagnostic)
        adapter.validate_diagnostic_assets(diagnostic)
        assert adapter.driver(bundle, diagnostic).base(None).journal_source(123) == augmented
        assert len(list(bundle.rglob('*.py'))) == 1
        wrong = json.loads(json.dumps(diagnostic)); wrong['cache_depth_journal']['parser']['sha256'] = '0'*64
        fails(lambda: adapter.validate_diagnostic_assets(wrong))
        wrong = json.loads(json.dumps(diagnostic)); wrong['bindings']['runtime'] = 'wrong-runtime'
        fails(lambda: adapter.validate_diagnostic_assets(wrong))
        package['cache_depth_diagnostic'] = dict(adapter.CACHE_DEPTH_PROOF, unknown=True)
        proof_path.write_text(json.dumps(package))
        diagnostic['bindings']['package_correspondence']['sha256'] = adapter.sha(proof_path)
        fails(lambda: adapter.validate_diagnostic_assets(diagnostic))
        parser_path = Path(diagnostic['cache_depth_journal']['parser']['path'])
        parser_path.write_text(parser_source + '\n')
        package['cache_depth_diagnostic'] = adapter.CACHE_DEPTH_PROOF
        proof_path.write_text(json.dumps(package))
        diagnostic['bindings']['package_correspondence']['sha256'] = adapter.sha(proof_path)
        fails(lambda: adapter.validate_diagnostic_assets(diagnostic))


def reset_controls(adapter, plan, old):
    candidate = HERE.parents[1] / 'glm53-forced-reference-arm-v2.py'
    assert adapter.sha(candidate) == adapter.RESET_HELPER_SHA
    original = ast.parse((old / adapter.RESET_HELPER).read_text())
    actual = ast.parse(candidate.read_text())
    actual.body = [node for node in actual.body if not (
        isinstance(node, ast.Import) and [alias.name for alias in node.names] == ['urllib.error'])]
    for tree in (original, actual):
        tree.body = [node for node in tree.body if not (
            isinstance(node, ast.FunctionDef) and node.name == 'reset_cache')]
    assert ast.dump(original) == ast.dump(actual)
    with tempfile.TemporaryDirectory(prefix='nsr2-reset-selection-CPU-') as tmp:
        bundle = Path(tmp)
        target = bundle / adapter.RESET_HELPER
        target.parent.mkdir(parents=True)
        baseline = (old / adapter.RESET_HELPER).read_bytes()
        target.write_bytes(baseline)
        selected = json.loads(json.dumps(plan))
        selected['bindings']['bundle_path'] = str(bundle)
        assert adapter.validate_reset_cache_asset(selected) is False
        adapter.prepare_reset_cache_asset(bundle, selected)
        assert adapter.validate_reset_cache_asset(selected) is True
        assert target.read_bytes() == candidate.read_bytes()
        # The actual adapter driver now selects the revised reset function.
        reference = adapter.driver(bundle, selected).base(bundle)
        calls, idle = [], []
        class Response:
            status = 200
            def __enter__(self): return self
            def __exit__(self, *args): pass
            def read(self): return b'Cache flushed.\n'
        def post(request, timeout):
            calls.append((request.full_url, request.get_method(), timeout))
            return Response()
        with patch.object(reference, 'verify', lambda _: None), \
             patch.object(reference, 'modules', lambda _: (N(wait_idle=lambda url: idle.append(url)), None, None, None)), \
             patch.object(reference.urllib.request, 'urlopen', post):
            assert reference.reset_cache(bundle, 'http://strix-3:31041', 15)['before_after_strict_idle']
        assert calls == [('http://strix-3:31041/flush_cache?timeout=10.0', 'POST', 15)]
        assert idle == ['http://strix-3:31041'] * 2
        for change in (lambda p: p.pop('cache_reset_policy'),
                       lambda p: p['cache_reset_policy'].update(server_idle_wait_seconds=0),
                       lambda p: p['reviewed_sources'].update(reference=plan['reviewed_sources']['reference'])):
            wrong = json.loads(json.dumps(selected)); change(wrong)
            fails(lambda: adapter.validate_reset_cache_asset(wrong))
        target.write_bytes(target.read_bytes() + b'\n# Unreviewed source\n')
        fails(lambda: adapter.validate_reset_cache_asset(selected))
        target.write_bytes(baseline)
        (bundle / 'bundle.json').write_text('{}')
        before = target.read_bytes()
        fails(lambda: adapter.prepare_reset_cache_asset(bundle, selected))
        assert target.read_bytes() == before
    assert adapter.sha(old / adapter.RESET_HELPER) == adapter.RESET_BASELINE_SHA


def quality_envelope_controls(adapter, plan, old):
    """Actual driver/module/configuration path on CPU transport fixtures."""
    from copy import deepcopy
    marker = adapter.quality_envelope_selection(plan, 'current-nsr2')
    selected = dict(plan, quality_envelope=marker)
    assert adapter.validate_quality_envelope(selected) == marker
    assert adapter.quality_envelope_selection(plan, None) is None
    for bad in (True, 0, '', 'historical', {}, []):
        fails(lambda:adapter.quality_envelope_selection(plan, bad))
    for change in (lambda m:m.update(name='other'),
                   lambda m:m['resolved_server'].update(tp_size=True),
                   lambda m:m['source_views']['glm53-quality-arm.py'].update(sha256='0'*64)):
        wrong=deepcopy(marker);change(wrong)
        fails(lambda:adapter.validate_quality_envelope(dict(plan,quality_envelope=wrong)))
    for factory in (adapter.bridge_source, adapter.outer_source):
        assert ast.dump(ast.parse(factory(selected))) == ast.dump(ast.parse(factory(plan)))
    q, _, _, _ = adapter.driver(old, selected).base(old).modules(old)
    original=functions((old/'src/lib/bench/glm53-quality-arm.py').read_text())
    changed=functions(adapter.quality_configuration_source((old/'src/lib/bench/glm53-quality-arm.py').read_text()))
    assert set(original)==set(changed)
    for name in original.keys()-{'configuration'}:
        assert ast.dump(original[name])==ast.dump(changed[name]), name
    remote = lambda node:next(x.value for x in ast.walk(node) if isinstance(x,ast.Constant)
        and isinstance(x.value,str) and "bad=[key for key,value in expected.items()" in x.value)
    assert remote(original['configuration'])==remote(changed['configuration'])
    info=deepcopy(adapter.CURRENT_QUALITY_SERVER)
    info.update(internal_states=[{'prefill_decode_interval':0,'memory_usage':1}],
                launch_command='MUST_NOT_BE_PERSISTED',api_key='MUST_NOT_BE_PERSISTED')
    checker=q.load_module(old/'src/lib/bench/glm53-generated-prefix-check.py','current_snapshot_CPU')
    observed=checker.snapshot(info)
    assert observed['cuda_graph_config']==info['cuda_graph_config']
    assert 'launch_command' not in observed and 'api_key' not in observed
    calls=[]
    q.remote_json=lambda *args:calls.append(args) or {'environment_matches':True}
    q.http_json=lambda url:info
    result=q.configuration(old,{'remote_python':'CPU-only'}, {'GLM_MAX_TOTAL_TOKENS':'131072'},
                           'CPU-no-transport','plain')
    assert result['status']=='PASS_MATCHED_CONFIGURATION' and len(calls)==4
    assert result['server']==observed
    for change in (lambda d:d.update(max_total_tokens=196608),
                   lambda d:d.update(mem_fraction_static=.83),
                   lambda d:d.update(page_size='64'),
                   lambda d:d.update(tp_size=True),
                   lambda d:d.update(pp_size=2),
                   lambda d:d.update(dp_size=4),
                   lambda d:d.update(disable_overlap_schedule=0),
                   lambda d:d.update(disable_cuda_graph_padding=True),
                   lambda d:d.update(prefill_decode_interval=1),
                   lambda d:d['internal_states'][0].update(prefill_decode_interval=1),
                   lambda d:d['cuda_graph_config']['decode'].update(bs=[True,2,4]),
                   lambda d:d['cuda_graph_config']['decode'].update(bs=[1,2,3,4]),
                   lambda d:d['cuda_graph_config']['prefill'].update(backend='full'),
                   lambda d:d.pop('cuda_graph_config'),
                   lambda d:d.pop('dp_size'),
                   lambda d:d.update(max_total_num_tokens=196608)):
        bad=deepcopy(info);change(bad)
        fails(lambda:checker.snapshot(bad))
    # Native historical source loading/snapshot behavior is still selected
    # when no marker exists, including its original non-graph whitelist.
    default_q,_,_,_=adapter.driver(old,plan).base(old).modules(old)
    original_checker=default_q.load_module(old/'src/lib/bench/glm53-generated-prefix-check.py','historical_snapshot_CPU')
    old_info=deepcopy(info);old_info.update(max_total_tokens=196608,max_total_num_tokens=196608,
        mem_fraction_static=.83,prefill_decode_interval=1,internal_states=[{'prefill_decode_interval':1}])
    assert 'cuda_graph_config' not in original_checker.snapshot(old_info)
    return {'driver_modules_and_actual_configuration_body_exercised':True,
            'native_resolved_graph_whitelist_and_typed_negatives':True,
            'configuration_remote_environment_body_unchanged':True,
            'bridge_outer_lifecycle_AST_unchanged':True,
            'all_other_quality_functions_AST_unchanged':True,
            'historical_default_snapshot_behavior_preserved':True,
            'raw_server_credentials_and_launch_command_not_retained':True,
            'fixture_transport_calls_are_not_live_observations':True}


def shared_reference_controls(adapter, plan, old):
    """Closed originals, actual source-view loop, and first-token loss controls."""
    from copy import deepcopy
    import math
    root = HERE.parents[1] / 'results/glm53-nsr2-moe-wmma-quality-original-ordinary-seal-actual-v3.json'
    reference = {'path': str(root), 'sha256': 'c400246e66df4e5baa8193f3aa1f07b2ec55be80dcfbf6ee87ff8801b0a8be0b'}
    viewed=[];source_view=adapter.view
    def required_view(text,path,name):
        assert name not in ('closed_ordinary_snapshot','closed_ordinary_lock')
        viewed.append(name);return source_view(text,path,name)
    with patch.object(adapter,'view',required_view):
        artifacts = adapter.shared_reference(reference)
    assert set(viewed)=={'closed_original_ordinary_validator','closed_ordinary_checker',
                         'closed_ordinary_bridge','closed_ordinary_envelope_view'}
    assert len(artifacts) == 18
    original_view = artifacts['source_envelope_view']
    assert original_view['original']['path'] == str(HERE / 'bridge-rebinding.py')
    assert original_view['source']['path'] != original_view['original']['path']
    assert original_view['source']['sha256'] == original_view['original']['sha256'] == \
        'ecb6af7efc8a4d62bc07ff31c1b5ab6e6b81cd396031e9abf5d0763fb57cdc43'
    assert adapter.sha(original_view['original']['path']) != original_view['original']['sha256']
    frozen = adapter.view(Path(original_view['source']['path']).read_text(),
                          original_view['source']['path'], 'pre_shared_reference_immutable')
    for factory in ('bridge_source', 'outer_source', 'prospective_protocol'):
        assert getattr(adapter, factory)(plan) == getattr(frozen, factory)(plan)
    with tempfile.TemporaryDirectory(prefix='shared-original-reference-CPU-') as tmp:
        directory = Path(tmp); bundle = directory / 'bundle'; bundle.mkdir()
        selected = deepcopy(plan)
        selected['bindings']['bundle_path'] = str(bundle)
        selected['quality_envelope'] = adapter.quality_envelope_selection(plan, 'current-nsr2')
        adapter.prepare_shared_reference_assets(bundle, selected, reference, artifacts)
        selected['reference_flag'] = adapter.SHARED_REFERENCE_SWITCH
        assert adapter.validate_shared_reference_assets(selected) == selected['ordinary_prefix_reference']
        for bad in ({'path': str(root), 'sha256': '0'*64}, {'path': str(root), 'sha256': True},
                    {'path': 'relative.json', 'sha256': reference['sha256']}):
            fails(lambda: adapter.shared_reference(bad))
        actual_root = json.loads(root.read_bytes())
        for change in (lambda v:v.update(actual_tool_exit=1), lambda v:v.update(actual_tool_exit=False),
                       lambda v:v['checks'].update(exact42_stop=False),
                       lambda v:v['seal_collection']['seal'].update(sha256='0'*64)):
            wrong = deepcopy(actual_root); change(wrong)
            path = directory / 'wrong.json'; path.write_text(json.dumps(wrong))
            fails(lambda:adapter.shared_reference({'path':str(path),'sha256':adapter.sha(path)}))
        source = adapter.bridge_source(selected); outer_source = adapter.outer_source(selected)
        compile(source, 'imported-bridge-CPU', 'exec'); compile(outer_source, 'imported-outer-CPU', 'exec')
        for factory, entry in ((adapter.bridge_source, 'live'), (adapter.outer_source, 'main')):
            changed = factory(selected)
            if entry == 'main':
                changed = changed.replace(
                    'Imported original ordinary NSR2 versus prescribed A/B, including fixed position0; no ordinary common-OFF neutrality, sampled-law, NEXTN, performance or exclusive-fleet claim',
                    'Same-hook-enabled ordinary versus prescribed DECODE numerical bridge; no flag-off, old-package, sampled-law, NEXTN, performance or exclusive-fleet claim')
            assert finally_body(functions(changed)[entry]) == finally_body(functions(factory(plan))[entry])
        # Execute the actual emitted pass loop, with only owned transport calls
        # mocked. NORMAL imports locally; derive really seals all original IDs.
        bridge = adapter.driver(bundle, selected)
        quality = load(old / 'src/lib/bench/glm53-generated-prefix-check.py', 'shared_quality_CPU')
        for name in ('normal', 'fixtures'):
            (bundle / name).mkdir()
            for kind in ('scores', 'full'):
                file = kind + ('-ids.json' if name == 'normal' else '-requests.json')
                (bundle / name / file).write_bytes((old / name / file).read_bytes())
        bridge.verify = lambda _: None
        bridge.modules = lambda _: (N(load_module=lambda *args:quality), None, None, None)
        out = directory / 'out'; out.mkdir(); dest = out / 'plain-arm'; dest.mkdir()
        for phase in ('NORMAL', 'A', 'B'): (out / 'plain' / phase).mkdir(parents=True)
        calls, events = [], []
        def command(name, extra): return [name, *extra]
        def run(argv, label, seconds):
            calls.append((argv[0], label, seconds))
            if argv[0] == 'derive': bridge.derive(bundle, out)
        import time
        live = functions(source)['live']
        loop = next(n for n in ast.walk(live) if isinstance(n, ast.For)
                    and isinstance(n.target, ast.Name) and n.target.id == 'pass_name'
                    and any(isinstance(v, ast.Constant) and v.value == 'reset-cache' for v in ast.walk(n)))
        namespace = dict(time=time, deadline=time.monotonic()+2130, check=adapter.check,
            manifest={'cache_reset_seconds':30,'phase_seconds':300,'bridge_protocol':{'derive_seconds':45}},
            args=N(url='CPU-no-network'), out=out, dest=dest, KINDS=('scores','full'), PASSES=('A','B'),
            command=command, run=run, event=events.append, import_normal_trace=bridge.import_normal_trace)
        exec(compile(ast.fix_missing_locations(ast.Module(body=[loop], type_ignores=[])),
                     '<actual-shared-pass-loop-CPU>', 'exec'), namespace)
        assert [v[1] for v in calls] == ['reset-NORMAL','seal-generated-IDs','reset-A','collect-A-scores',
                                       'collect-A-full','reset-B','collect-B-scores','collect-B-full']
        assert events == [{'event':'saved-ordinary-trace-import','kind':kind,'model_submission_performed':False}
                          for kind in ('scores','full')]
        for kind in ('scores','full'):
            original = artifacts['trace_'+kind]['source']
            assert (out/'plain/NORMAL'/(kind+'.json')).read_bytes() == Path(original['path']).read_bytes()
            trace = json.loads((out/'plain/NORMAL'/(kind+'.json')).read_bytes())
            assert trace['kind'] == 'exact-id-generated-trace-v1' and trace['ordinary_collection']['kind'] == kind
            for phase in ('A','B'):
                derived = bridge.derived_fixture(bundle,out,phase,kind)
                assert [row['expected_output_ids'] for row in quality.load_rows(derived)] == \
                       [row['output_ids'] for row in quality.load_rows(trace)]
        assert not list(out.rglob('*.owner.json')) and not list(out.rglob('*.cleanup.json'))
        fails(lambda:bridge.import_normal_trace('scores',out/'plain/NORMAL/scores.json'))
        # Exact copied bytes are sealed independently of original-path proof.
        item = Path(selected['ordinary_prefix_reference']['files']['trace_scores']['copy']['path'])
        item.write_bytes(item.read_bytes()+b'\n')
        fails(lambda:adapter.validate_shared_reference_assets(selected))
    # Small parser tensors exercise actual assessment arithmetic, not model
    # equality or a synthetic successful live receipt.
    with tempfile.TemporaryDirectory(prefix='shared-position0-CPU-') as tmp:
        bundle = Path(tmp); (bundle/'bridge-dependency.json').write_text(json.dumps({'calibrated_limits':plan['numerical_limits']}))
        out=bundle/'out'; out.mkdir()
        selected=dict(plan, ordinary_prefix_reference={})
        bridge=adapter.driver(bundle,selected); bridge.verify=lambda _:None
        quality=load(old/'src/lib/bench/glm53-generated-prefix-check.py','p0_actual_math_CPU')
        bridge.modules=lambda _:(N(load_module=lambda *args:quality),None,None,None)
        bridge.validate_normal=lambda bundle,kind,trace,quality:trace
        bridge.reference_function=lambda *args:lambda bundle,kind,phase,trace,quality:trace
        traces={}
        for kind,count,length in (('scores',10,32),('full',6,4)):
            traces[kind]={'groups':[[dict(label=str(i), input_ids=[1,2], output_ids=[0]*length,
                output_logprobs=[-math.log(2)]*length, output_vocab_logprobs=[[-math.log(2)]*2 for _ in range(length)])
                for i in range(count)]]}
        def assess(delta,all_rows=False):
            for phase in ('NORMAL','A','B'):
                (out/'plain'/phase).mkdir(parents=True,exist_ok=True)
                for kind,trace in traces.items():
                    value=deepcopy(trace)
                    if phase=='A':
                        for row in quality.load_rows(value) if all_rows else quality.load_rows(value)[:1]:
                            row['output_logprobs'][0]+=delta
                            row['output_vocab_logprobs'][0][0]+=delta
                    (out/'plain'/phase/(kind+'.json')).write_text(json.dumps(value))
            value=bridge.assess(bundle,out);adapter.validate_position_zero(value);return value
        baseline=assess(0)
        assert baseline['status']=='PASS_NORMAL_FORCED_BRIDGE'
        assert baseline['same_hook_enabled_normal_forced_bridge_assessed'] is False
        for value in (assess(.003),assess(.001,True)):
            assert value['status']=='FAIL_NORMAL_FORCED_BRIDGE'
            for kind in ('scores','full'):
                assert value['numerical_bridge'][kind]['comparisons']['A']['NORMAL_minus_forced']['max_abs_delta']==0
                assert value['numerical_bridge'][kind]['position_zero']['NORMAL-A']['within_fixed_limits'] is False
        wrong=deepcopy(baseline);wrong['numerical_bridge']['scores']['position_zero']['NORMAL-A']['limits']['max_abs_logprob']=.02
        fails(lambda:adapter.validate_position_zero(wrong))
        wrong=deepcopy(baseline);wrong['status']='FAIL_NORMAL_FORCED_BRIDGE'
        fails(lambda:adapter.validate_position_zero(wrong))
        bad=deepcopy(traces['scores']);bad['groups'][0][0]['output_logprobs'][0]=float('nan')
        fails(lambda:adapter.position_zero(traces['scores'],bad,'scores',quality))
        # Exercise the emitted outer completion predicate with parser fixtures,
        # exact imported originals and mocked independent cleanup. This is a
        # temporary CPU contract test, never a saved live control receipt.
        selected=deepcopy(plan);selected['bindings']['bundle_path']=str(bundle)
        selected['bindings']['bundle_sha256']='a'*64
        selected['quality_envelope']=adapter.quality_envelope_selection(plan,'current-nsr2')
        adapter.prepare_shared_reference_assets(bundle,selected,reference,artifacts)
        selected['reference_flag']=adapter.SHARED_REFERENCE_SWITCH
        outer=adapter.outer(bundle,selected)
        controls=bundle/'outer-contract';controls.mkdir();(controls/'plain-arm').mkdir()
        control=functions(adapter.outer_source(selected))['control_receipt']
        required=next(n for n in control.body if isinstance(n,ast.Assign)
                      and any(isinstance(t,ast.Name) and t.id=='required' for t in n.targets))
        names={}
        exec(compile(ast.fix_missing_locations(ast.Module(body=[required],type_ignores=[])),
                     '<actual-outer-required-files-CPU>','exec'),names)
        for relative in names['required']:
            path=controls/relative;path.parent.mkdir(parents=True,exist_ok=True);path.write_text('{}')
        def write(relative,value):
            (controls/relative).write_text(json.dumps(value))
        for kind in ('scores','full'):
            path=controls/'plain/NORMAL'/(kind+'.json');path.unlink()
            adapter.import_normal_trace(selected,kind,path)
        nodes={host:{} for host in ('strix-1','strix-2','strix-3','strix-4')}
        for side in ('configuration.json','configuration-after.json'):
            write('plain-arm/'+side,{'nodes':nodes})
        write('normal-c4-coverage.json',{'status':'UNASSESSED_0038_ABSENT_IN_NSR2',
            'normal_every_position_c4_assessed':False,'full_normal_c4_assessed':False,
            'scope':'No ordinary graph C4 proof. All-rank forced C4 positions remain mandatory.'})
        write('forced-coverage.json',{'status':'PASS_DUPLICATE_DECODE_COVERAGE',
            'per_rank':{host:{'forced_positions':688,'decode_positions':656,
                'passes':{phase:{'forced_positions':344,'decode_positions':328,
                    'c4_score_decode_records':[1,1]} for phase in ('A','B')}} for host in nodes}})
        outer.cleanup_zero=lambda _:True
        flags=('sampling_distribution_tested','thresholds_widened',
            'normal_unforced_hook_preservation_assessed','candidate_quality_tested','extend_recollected',
            'reference_flag_off_equivalence_assessed','old_package_equivalence_assessed',
            'normal_every_position_c4_assessed','exclusive_fleet_assessed')
        def outer_receipt(value):
            write('normal-forced-bridge.json',value)
            receipt=dict(bundle_sha256='a'*64,restored=True,status=value['status'],
                reference_switch=adapter.SHARED_REFERENCE_SWITCH,
                same_hook_enabled_normal_forced_bridge_assessed=False,original_ordinary_reference_imported=True,
                **{name:False for name in flags})
            receipt['files']={str(path.relative_to(controls)):adapter.sha(path)
                for path in controls.rglob('*') if path.is_file() and path.name!=outer.RECEIPT}
            write(outer.RECEIPT,receipt)
            return receipt
        for value in (baseline,assess(.003)):
            outer_receipt(value)
            checked=outer.control_receipt(controls,0 if value['status']=='PASS_NORMAL_FORCED_BRIDGE' else 1)
            assert checked['valid_completed_control'] is True
            assert checked['same_hook_enabled_normal_forced_bridge_assessed'] is False
            assert checked['original_ordinary_reference_imported'] is True
        def rejected_outer():
            try:outer.control_receipt(controls,0)
            except (AssertionError,ValueError):return
            raise AssertionError('OUTER_IMPORTED_CONTRACT_NEGATIVE_ACCEPTED')
        receipt=outer_receipt(baseline);receipt['same_hook_enabled_normal_forced_bridge_assessed']=True
        write(outer.RECEIPT,receipt);rejected_outer()
        outer_receipt(baseline)
        import_receipt=controls/'plain/NORMAL/scores-import.json'
        saved=import_receipt.read_bytes();import_receipt.write_text('{}')
        # Reseal the inventory so the actual import-receipt check is exercised.
        outer_receipt(baseline);rejected_outer();import_receipt.write_bytes(saved)
        outer_receipt(baseline);outer.cleanup_zero=lambda _:False;rejected_outer()
    return {'actual_closed_root_receipt':reference,'original_closure_files_rehashed':130,
        'authenticated_archive_used_instead_of_changed_W_source':True,'immutable_original_G_dependency_retained':True,
        'all_source_refs_authenticated_only_consumed_three_modules_executed':True,
        'default_source_views_and_protocol_exact':True,'unchanged_owned_restoration_finally_AST':True,
        'actual_emitted_loop_imports_two_exact_traces_and_derives_all320_24_IDs':True,
        'no_fictional_model_submission_or_owner_records_for_import':True,
        'position0_only_max_and_mean_losses_fail_while_positive_positions_exact':True,
        'all_three_fixed_comparisons_and_six_full_position0_diagnostics':True,
        'actual_outer_control_receipt_accepts_both_numerical_statuses_and_rejects_false_scope_import_cleanup':True,
        'wrong_proof_types_hashes_and_copied_bytes_refused':True,'native_or_model_quality_qualification':False}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--quality-envelope-only', action='store_true')
    parser.add_argument('--shared-reference-only', action='store_true')
    args = parser.parse_args()
    adapter = load(HERE / 'bridge-rebinding.py', 'nsr2_bridge_CPU_adapter')
    plan = adapter.contract()
    import subprocess
    import urllib.request
    def forbidden(*args, **kwargs):
        raise AssertionError('CHILD_LEASE_NETWORK_FORBIDDEN')
    with patch.object(subprocess, 'Popen', forbidden), \
         patch.object(urllib.request, 'urlopen', forbidden):
        if args.shared_reference_only:
            checks=shared_reference_controls(adapter,plan,Path(plan['historical_bundle']))
            value={'schema':'GLM53_NSR2_SHARED_ORDINARY_REFERENCE_ADAPTER_CPU_V1',
                'status':'PASS_CLOSED_REFERENCE_IMPORT_AND_FIXED_POSITION0_CPU_ONLY',
                'source_sha256':{name:adapter.sha(HERE/name) for name in ('bridge-rebinding.py','test-bridge.py')},
                'checks':checks,'child_network_lease_model_calls':0}
            with args.out.open('x') as stream:
                json.dump(value,stream,sort_keys=True,indent=2);stream.write('\n')
            print(json.dumps({'status':value['status'],'sha256':adapter.sha(args.out)}));return
        if args.quality_envelope_only:
            checks=quality_envelope_controls(adapter,plan,Path(plan['historical_bundle']))
            value={'schema':'GLM53_NSR2_CURRENT_QUALITY_ENVELOPE_ADAPTER_CPU_V1',
                   'status':'PASS_TYPED_SOURCE_VIEW_AND_UNCHANGED_LIFECYCLE_CPU_ONLY',
                   'source_sha256':{name:adapter.sha(HERE/name) for name in ('bridge-rebinding.py','test-bridge.py')},
                   'checks':checks,'child_network_lease_model_calls':0}
            with args.out.open('x') as stream:
                json.dump(value,stream,sort_keys=True,indent=2);stream.write('\n')
            print(json.dumps({'status':value['status'],'sha256':adapter.sha(args.out)}))
            return
        fails(lambda: adapter.contract(bound=True))
        # Verify exact prior file provenance; do not reclassify its failed model result.
        old = Path(plan['historical_bundle'])
        manifest = json.loads((old / 'bundle.json').read_bytes())
        for name, pin in manifest['files'].items():
            assert adapter.sha(old / name) == pin
        reset_controls(adapter, plan, old)
        journal_controls(adapter, plan, old)
        observer_controls(adapter, plan)
        for name, factory, changed in [('bridge', adapter.bridge_source, {'live', 'assess'}),
                                      ('outer', adapter.outer_source, {'control_receipt', 'output_paths', 'main'})]:
            original = functions(Path(plan['reviewed_sources'][name]['path']).read_text())
            current = functions(factory(plan))
            assert set(original) == set(current)
            for key in original.keys() - changed:
                assert ast.dump(original[key]) == ast.dump(current[key]), key
            entry = 'live' if name == 'bridge' else 'main'
            assert finally_body(original[entry]) == finally_body(current[entry])
        # Exercise the actual rebinding/collector/derivation bodies with fake
        # transport handles. Logprobs here are parser fixtures, not model data.
        with tempfile.TemporaryDirectory(prefix='nsr2-bridge-CPU-') as tmp:
            bundle = Path(tmp); (bundle / 'normal').mkdir()
            bridge = adapter.driver(bundle, plan)
            quality = load(old / 'src/lib/bench/glm53-generated-prefix-check.py', 'nsr2_bridge_quality_CPU')
            original = json.loads((old / 'fixtures/scores-requests.json').read_bytes())
            fixture = bridge.normal_fixture(original, quality)
            (bundle / 'normal/scores-ids.json').write_text(json.dumps(fixture))
            groups = []
            for selected, source_group in zip(fixture['groups'], original['groups'], strict=True):
                groups.append([dict(label=case['label'], input_ids=case['input_ids'],
                    sampling_params=quality.sampling(case), output_ids=source['expected_output_ids'],
                    output_logprobs=[-1.] * len(source['expected_output_ids']),
                    output_top_logprobs=[[[-1., 0], [-2., 1], [-3., 2]]] * len(source['expected_output_ids']))
                    for case, source in zip(selected, source_group, strict=True)])
            seen, warms = set(), []
            for case in quality.load_rows(fixture):
                key = json.dumps(case['input_ids'])
                if key not in seen:
                    seen.add(key); warms.append({'label': case['label'], 'qualification': False})
            trace = dict(status='CAPTURED', server={'speculative_algorithm':None}, groups=groups, warmups=warms)
            idle, calls = [], []
            real_collect = quality.collect
            quality.collect = lambda args: calls.append(args) or trace
            fake_q = N(wait_idle=lambda url:idle.append(url), load_module=lambda *a:quality)
            bridge.verify = lambda _: None
            bridge.modules = lambda _: (fake_q, None, None, None)
            assert bridge.collect_normal(bundle, 'scores', 'mock-no-network', 300) is trace
            assert len(idle) == 2 and len(calls) == 1 and calls[0].expect_spec is False
            assert calls[0].warm_prefixes is True
            for pass_name in ('A', 'B'):
                derived = bridge.make_derived(original, trace, pass_name, 'scores', 'a'*64)
                assert sum(len(c['expected_output_ids']) for g in derived['groups'] for c in g) == 320
                for group, observed in zip(derived['groups'], trace['groups'], strict=True):
                    for case, row in zip(group, observed, strict=True):
                        assert case['body']['sampling_params']['custom_params']['glm53_forced_decode_ids'] == row['output_ids']
                        assert case['body']['input_ids'] == row['input_ids']
            groups[0][0]['output_logprobs'][0] = float('nan')
            fails(lambda: bridge.validate_normal(bundle, 'scores', trace, quality))
            quality.collect = real_collect
        stale = json.loads(json.dumps(plan)); stale['numerical_limits']['scores']['absolute_cap'] = .021
        # Test the code without placing anything into a campaign/frozen namespace.
        with tempfile.TemporaryDirectory(prefix='nsr2-bridge-negative-CPU-') as tmp:
            path = Path(tmp) / 'wrong.json'; path.write_text(json.dumps(stale))
            fails(lambda: adapter.contract(path))
        # Every actual rank must retain unchanged source defaults.
        flags = {'flags': {name: {'pinned_default':False,'effective':False} for name in
            ('SGLANG_ENABLE_WAR_BARRIER','SGLANG_SANITIZE_NAN_LOGITS','SGLANG_RETURN_ORIGINAL_LOGPROB')}}
        initial = {'nodes':{str(i):{'reference_flags':flags} for i in range(4)}}
        adapter.validate_current_reference_flags(initial)
        del initial['nodes']['0']['reference_flags']['flags']['SGLANG_ENABLE_WAR_BARRIER']
        fails(lambda: adapter.validate_current_reference_flags(initial))
        initial['nodes']['0'] = {'reference_flags':{'flags':{'x':{'pinned_default':False,'effective':True}}}}
        fails(lambda: adapter.validate_current_reference_flags(initial))
    value = dict(schema='GLM53_NSR2_DIAGNOSTIC_BRIDGE_SOURCE_CPU_V1',
        status='PASS_ACTUAL_SOURCE_BODY_REUSE_AND_FAKE_HANDLE_CONTROLS',
        groups=['reviewed complete historical manifest/source bytes',
            'all untouched functions and exact owned/restoration finally AST retained',
            'actual ordinary collector and all320 forced-ID derivation on fake handles',
            'pre-lease null binding, widened limit, nonfinite and reference-default refusals',
            'same journal query and exact original numerical records with typed metadata sidecars',
            'conditional exact parser/package binding and malformed identity/schema/hash refusals',
            'fresh reset helper selection, actual deferred POST, unchanged other bodies and sealed/source/policy refusals',
            'actual observer setup closes over the owned runner, preserves all four queries and refuses scheduler mismatch/reused namespace',
            'observer finally insertion retains restoration AST; all-rank fetch attempts and partial/numerical losses survive identity/fetch/reader failures'],
        source_sha256={name:adapter.sha(HERE/name) for name in
            ('bridge-rebinding.py','bridge-driver.py','bridge-outer.py','bridge-plan-unbound.json','test-bridge.py')},
        no_actual_model_numerical_sampling_law_C4_graph_or_health_qualification=True,
        GPU_network_lease_build_calls=0)
    with args.out.open('x') as stream:
        json.dump(value, stream, sort_keys=True, indent=2); stream.write('\n')
    print(json.dumps({'status':value['status'],'sha256':adapter.sha(args.out)}))


if __name__ == '__main__':
    main()
