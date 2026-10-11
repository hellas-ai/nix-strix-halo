#!/usr/bin/env python3
"""Actual reviewed-body reuse, fake collection handles and pre-lease refusals."""
import argparse
import ast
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
            'pre-lease null binding, widened limit, nonfinite and reference-default refusals'],
        source_sha256={name:adapter.sha(HERE/name) for name in
            ('bridge-rebinding.py','bridge-driver.py','bridge-outer.py','bridge-plan-unbound.json','test-bridge.py')},
        no_actual_model_numerical_sampling_law_C4_graph_or_health_qualification=True,
        GPU_network_lease_build_calls=0)
    with args.out.open('x') as stream:
        json.dump(value, stream, sort_keys=True, indent=2); stream.write('\n')
    print(json.dumps({'status':value['status'],'sha256':adapter.sha(args.out)}))


if __name__ == '__main__':
    main()
