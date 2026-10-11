#!/usr/bin/env python3
"""Actual reviewed-body reuse, fake collection handles and pre-lease refusals."""
import argparse
import ast
import contextlib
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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    adapter = load(HERE / 'bridge-rebinding.py', 'nsr2_bridge_CPU_adapter')
    plan = adapter.contract()
    import subprocess
    import urllib.request
    def forbidden(*args, **kwargs):
        raise AssertionError('CHILD_LEASE_NETWORK_FORBIDDEN')
    with patch.object(subprocess, 'Popen', forbidden), \
         patch.object(urllib.request, 'urlopen', forbidden):
        fails(lambda: adapter.contract(bound=True))
        # Verify exact prior file provenance; do not reclassify its failed model result.
        old = Path(plan['historical_bundle'])
        manifest = json.loads((old / 'bundle.json').read_bytes())
        for name, pin in manifest['files'].items():
            assert adapter.sha(old / name) == pin
        reset_controls(adapter, plan, old)
        journal_controls(adapter, plan, old)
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
            'fresh reset helper selection, actual deferred POST, unchanged other bodies and sealed/source/policy refusals'],
        source_sha256={name:adapter.sha(HERE/name) for name in
            ('bridge-rebinding.py','bridge-driver.py','bridge-outer.py','bridge-plan-unbound.json','test-bridge.py')},
        no_actual_model_numerical_sampling_law_C4_graph_or_health_qualification=True,
        GPU_network_lease_build_calls=0)
    with args.out.open('x') as stream:
        json.dump(value, stream, sort_keys=True, indent=2); stream.write('\n')
    print(json.dumps({'status':value['status'],'sha256':adapter.sha(args.out)}))


if __name__ == '__main__':
    main()
