#!/usr/bin/env python3
"""Bind only saved redacted failure evidence, source defaults and CPU proof."""
import ast
import argparse
import hashlib
import json
from pathlib import Path
import sys
sys.dont_write_bytecode = True

HERE = Path(__file__).resolve().parents[2]
G = Path('/mnt/Home/src/nixos-config/artifacts/glm53-campaign')
SOURCE = Path('/nix/store/5m3ik9zgcdfks27k2zzpjbs7nx7pdrcb-sglang-rocm-gfx1151-0.5.20/lib/python3.13/site-packages/sglang')
EXPECTED_DIAG = '28ee4997877f1849b3a28615e7ba4e046844c6b7daec17d7e05311dadee66756'
EXPECTED_TRACE = '3d97933c30cda988a5a469693c4fe5462cf5896d17386329ef00b5dce703a80d'


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load(path):
    return json.loads(path.read_bytes())


def pin(path):
    return {'path': str(path), 'sha256': sha(path)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--receipt', type=Path,
        default=HERE / 'lib/bench/results/glm53-unified-cache-geometry-lifecycle-source-review-v1.json')
    args = parser.parse_args()
    diagnostic_path = G / 'runs/codex-serial-prefix-control-v3-diagnostic-v4/result.json'
    assert sha(diagnostic_path) == EXPECTED_DIAG
    diagnostic = load(diagnostic_path)
    configuration_path, = (G / 'runs/codex-serial-prefix-control-v3').glob('configuration-stage-*.json')
    configuration = load(configuration_path)
    frozen = G / 'codex/serial-prefix-control-arm-v3'
    expected = load(frozen / 'expected-env.json')['plain']
    allowed = ('GLM_RADIX_CACHE', 'SGLANG_GLM53_PREFILL_GEOMETRY_TRACE')
    assert all(expected[key] == '1' for key in allowed)
    nodes = {}
    for host, entries in sorted(diagnostic['nodes'].items()):
        node, = [entry['node_diagnostic'] for entry in entries if 'node_diagnostic' in entry]
        candidate = node['candidate']
        config = configuration['nodes'][host]
        assert all(config[key] == candidate[key] for key in ('pid', 'birth', 'boot', 'rank'))
        assert node['current_boot'] == candidate['boot']
        assert config['environment_matches'] is True and set(allowed) <= set(config['matched_keys'])
        journal = node['journal']
        assert journal['candidate_partial_trace_counts'] == {'completed': 22, 'reset_completed': 1, 'submitted': 24}
        locations = [row for row in journal['candidate_traceback_locations'] if row['file'] == 'srt/managers/glm53_prefill_geometry_trace.py']
        location, = locations
        assert location['function'] == 'complete' and location['line'] == 310 and location['source_sha256'] == EXPECTED_TRACE
        assertions = [row for row in journal['selected_events'] if row.get('known_trace_assertions')]
        assertion, = assertions
        assert assertion['pid'] == candidate['pid']
        assert assertion['known_trace_assertions'] == ['COW source lacks a tracked cache donation']
        assert assertion['timestamp_us'] == location['timestamp_us']
        exits = [row['timestamp_us'] for row in journal['selected_events']
                 if 'main_exited' in row['tags'] and row['timestamp_us'] > assertion['timestamp_us']]
        assert exits and assertion['timestamp_us'] < min(exits) < 1791598252000000
        last = journal['last16_partial_trace_summaries'][-2:]
        assert [(row['event_id'], row['kind'], row['mode'], row['live_M']) for row in last] == [
            (22, 'submitted', 'EXTEND', 716), (23, 'submitted', 'DECODE', 1)]
        nodes[host] = {'candidate': candidate, 'same_boot': True,
            'assertion_timestamp_us': assertion['timestamp_us'], 'first_exit_timestamp_us': min(exits),
            'trace_counts': journal['candidate_partial_trace_counts'],
            'last_submitted': [{key: row[key] for key in ('event_id', 'mode', 'live_M', 'serial', 'record_sha256')} for row in last],
            'matched_expected_settings': {key: expected[key] for key in allowed}}
    memory = SOURCE / 'srt/arg_groups/fields/memory.py'
    serving = SOURCE / 'srt/arg_groups/fields/serving.py'
    wanted = {'disable_radix_cache', 'radix_cache_backend', 'enable_hierarchical_cache',
        'enable_unified_cache_external_linker', 'enable_lmcache', 'enable_flexkv',
        'enable_session_radix_cache', 'enable_streaming_session'}
    defaults = {}
    for path in (memory, serving):
        for node in ast.walk(ast.parse(path.read_bytes())):
            if isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name) and node.target.id in wanted:
                defaults[node.target.id] = {'value': ast.literal_eval(node.value), 'line': node.lineno,
                    'source_relative': str(path.relative_to(SOURCE))}
    assert set(defaults) == wanted
    assert all(row['value'] is False for key, row in defaults.items() if key != 'radix_cache_backend')
    assert defaults['radix_cache_backend']['value'] is None
    environ = SOURCE / 'srt/environ.py'
    cpp, = [node for node in ast.walk(ast.parse(environ.read_bytes())) if isinstance(node, ast.Assign)
        and any(isinstance(target, ast.Name) and target.id == 'SGLANG_EXPERIMENTAL_CPP_RADIX_TREE' for target in node.targets)]
    assert isinstance(cpp.value, ast.Call) and isinstance(cpp.value.func, ast.Name) and cpp.value.func.id == 'EnvBool'
    assert [ast.literal_eval(value) for value in cpp.value.args] == [False]
    defaults['SGLANG_EXPERIMENTAL_CPP_RADIX_TREE'] = {'value': False, 'line': cpp.lineno,
        'source_relative': 'srt/environ.py', 'actual_scheduler_value_recorded': False}
    cpu_path = HERE / 'lib/bench/results/glm53-unified-cache-geometry-lifecycle-cpu-v2.json'
    cpu = load(cpu_path)
    test_path = HERE / 'pkgs/sglang/glm53/tests/test-unified-cache-geometry-lifecycle.py'
    patch_path = HERE / 'pkgs/sglang/glm53/patches/0064-glm53-unified-cache-geometry-lifecycle.patch'
    assert cpu['test_sha256'] == sha(test_path) and cpu['patch_sha256'] == sha(patch_path)
    assert cpu['status'] == 'PASS_CPU_SOURCE_ENTRYPOINTS_NATIVE_UNTESTED'
    assert cpu['GPU_initialized'] is False and cpu['GPU_qualified'] is False
    payload = {'version': 1, 'status': 'OBSERVED_TRACER_FAILURE_SOURCE_MISMATCH_CPU_REPRODUCED',
        'observed_failure': {'class': 'AssertionError', 'file': 'srt/managers/glm53_prefill_geometry_trace.py',
            'function': 'complete', 'line': 310, 'exact_literal': 'COW source lacks a tracked cache donation'},
        'nodes': nodes, 'inputs': [pin(diagnostic_path), pin(configuration_path), pin(frozen / 'manifest.json'),
            pin(frozen / 'expected-env.json'), pin(cpu_path)],
        'source_pins': [pin(SOURCE / path) for path in ('srt/mem_cache/registry.py',
            'srt/mem_cache/mamba_radix_cache.py', 'srt/mem_cache/unified_radix_cache.py',
            'srt/mem_cache/unified_cache/components/mamba.py', 'srt/managers/glm53_prefill_geometry_trace.py',
            'srt/managers/schedule_batch.py', 'srt/mem_cache/common.py')],
        'defaults_source_pins': [pin(memory), pin(serving), pin(environ)], 'source_defaults': defaults,
        'cache_class_scope': 'SOURCE_SELECTED_UNIFIED_FULL_MAMBA; concrete runtime Python class not observed. Default factory bodies tested with construction/import edges stubbed; nondefault alternatives were not exhaustively attested.',
        'observer_defect': 'Legacy lifecycle hooks do not execute along the default unified cache/component flow; shared forward hooks still execute. Actual method-body CPU replay reproduces the missing-donor assertion.',
        'model_state_corruption': 'UNASSESSED; donor metadata coverage does not inspect full state or establish numerical equality.',
        'old_collection_qualification': 'INVALID; no retry, replacement, numerical comparison or incomplete-cohort PASS.',
        'proposal': {'patch': pin(patch_path), 'CPU_test': pin(test_path), 'script': pin(Path(__file__)),
            'trace_sampler_reference_unchanged': True, 'complete310_preserved': True,
            'default_off_CPU_effects_equal': True, 'package_wired_or_built': False,
            'deployed': False, 'live_qualification': False}}
    out = args.receipt
    with out.open('x') as stream:
        json.dump(payload, stream, indent=2, sort_keys=True); stream.write('\n')
    print(json.dumps({'path': str(out), 'sha256': sha(out), 'status': payload['status']}))


if __name__ == '__main__':
    main()
