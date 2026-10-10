#!/usr/bin/env python3
"""Local source/CPU qualification only; does not prepare a runtime bundle."""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import re
import subprocess
import sys

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
G = Path('/mnt/Home/src/nixos-config/artifacts/glm53-campaign')


def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    value = importlib.util.module_from_spec(spec); spec.loader.exec_module(value); return value


def qualify():
    prepare = load('serial_adapter_source_qualification', HERE / 'prepare-adapter.py')
    driver = load('serial_adapter_fixed_source_plan', HERE / 'driver.py')
    binding = G / 'codex/serial-prefix-runtime-root-binding-v1.json'
    if sha(binding) != '4d5ae6fb448ecec1eae489bccef55528dc11d8629fb50208a2b525cfea753d30':
        raise ValueError('ACTUAL_REVIEWED_BINDING_PIN')
    reviewed = json.loads(binding.read_text()); prepare.binding_valid(reviewed)
    suites = {}
    for name, count in (('test-driver.py', 10), ('test-geometry.py', 12), ('test-parent.py', 6),
                        ('test-adapter.py', 21), ('test-wire-two-hop.py', 14), ('test-server-info.py', 12)):
        result = subprocess.run([sys.executable, '-B', str(HERE / name)], capture_output=True, timeout=30)
        raw = result.stdout + result.stderr
        if result.returncode != 0 or re.findall(rb'Ran ([0-9]+) tests?', raw) != [str(count).encode()] or not raw.rstrip().endswith(b'OK'):
            raise ValueError('CPU_TEST_FAILED_' + hashlib.sha256(raw).hexdigest())
        suites[name] = {'status': 'PASS', 'tests': count, 'source_sha256': sha(HERE / name),
                        'captured_output_sha256': hashlib.sha256(raw).hexdigest()}
    files = {name: sha(HERE / name) for name in (*prepare.SOURCES, 'pending-binding.json')}
    policy = driver.source_plan(prepare.ORIGIN); policy.pop('inputs')
    producer = load('serial_pinned_producer_fixture_source', HERE / 'test-server-info.py')
    for name, digest in producer.SOURCE_PINS.items():
        if sha(producer.SOURCE / name) != digest: raise ValueError('PRODUCER_SOURCE_PIN')
    return {'schema': 'GLM53_SERIAL_CONCRETE_ADAPTER_SOURCE_CPU_V4', 'status': 'PASS_75_CPU_TESTS_SOURCE_ONLY',
        'source_files': files, 'cpu_suites': suites, 'prospective_fixed_policy': policy,
        'runtime_only_binding': {'path': str(binding), 'sha256': sha(binding), 'binding_valid': True,
            'private_adapter_bundle_prepared': False, 'live_adapter_approval_implied': False},
        'package_proof_dependencies': {k: reviewed[k] for k in ('root_review_receipt', 'installed_cpu_receipt',
            'trace_source_receipt', 'checker', 'source_binary_correspondence')},
        'scoped_correspondence': {'status': 'PASS_COMPLETE_SOURCE_CORRESPONDENCE',
            'rebuilt_MSAR_ELF_byte_identical': False, 'host_and_gfx1151_text_and_rodata_identical': True,
            'execution_or_numerical_qualification': False},
        'bridge_dependencies': {'bundle_path': str(prepare.BRIDGE), 'bundle_sha256': sha(prepare.BRIDGE / 'bundle.json'),
            'helper_files': {n: sha(prepare.BRIDGE / 'src/lib/bench' / n) for n in prepare.HELPERS},
            'guard_files': {n: sha(prepare.BRIDGE / 'guards' / n) for n in ('glm_arm.sh', 'glm_rank.sh', 'CLUSTER_NOTES.md')}},
        'actual_server_producer_fixture': {'runtime': str(producer.RUNTIME),
            'source_sha256': producer.SOURCE_PINS, 'immutable_fixture_bundle': str(producer.BUNDLE),
            'manifest_sha256': producer.MANIFEST_SHA, 'snapshot_fields': 21, 'startup_fields': 5,
            'graph_phases': 6, 'memory_fields': 6,
            'actual_function_bodies': ['build_scheduler_startup_time', 'aggregate_scheduler_startup_times',
                'build_engine_startup_time', 'merge_graph_memory_usage', 'build_memory_usage', 'server_info'],
            'mocked_edges': ['Two pure graph helper package imports bound to actual pure producer',
                'Tokenizer manager readbacks and server args resolved_dict',
                'msgspec serialization represented by deepcopy for JSON primitives',
                'HTTP callback and all16 SSH query results; generated query code compiled only'],
            'old_failure_stdout_bytes': 144,
            'old_failure_stdout_sha256': '9cf1b5dcf467d5e47f5b535cd1cd0f9fc72e9e503e248db39ec237d59c9cc839',
            'sealed_v2_requalified': False},
        'private_ownership_origin': {n: sha(HERE.parent / 'glm53-metadata-parent' / n)
                                   for n in ('owned-process.py', 'owned-query.py')},
        'ownership_deltas': ['PID-fd signal additionally checks boot', 'Only collector worker inherits the actual EX FD',
            'Dedicated serialized supervisor discovers and cleans adopted setsid survivors',
            'Stderr hash records capped at1024 with whole-stream hash/byte summary; no raw bytes',
            'Aggregate receipt explicitly disclaims historical leader reservation'],
        'concrete_CPU_contracts': ['Actual EX/unlocked/SH/foreign-open-description controls',
            'Exec gate child checks durable own receipt', 'Successful leader escaped child cleanup',
            'Timeout/nonzero descendant cleanup', 'Actual node controller fake CPU query receipt/redaction/cleanup',
            'Actual reset accepted HTTP ACK and both idle gates feeds actual driver.reset_receipt',
            'Malformed ACK/non-200/pre/post idle refusal', 'Untrimmed42 plus finish_reason stop only',
            'Exact local child and remote query cleanup filename bijections with strict PASS/zero certificates',
            'Missing/extra/FAIL/corrupt ledgers remain invalid; invalid bytes preserved through separate independent stop retry',
            'Typed positive gated session owner identity/hash/marker required for each local certificate',
            'Main controller identity accounted separately; aggregate does not claim historical leader reservation',
            'Frozen local interpreter path/hash checked before adapter execution',
            'Actual CLI rejects lexical traversal and symlink/relative paths before query',
            'Actual source journal filter excludes raw canary before node-local archive',
            'Actual node.run receive then actual Adapter._query receive accept raw-to-sanitized mapping and flags',
            'Exact saved v1 mapping redaction reproduced without modifying the invalid archive',
            'Complete raw or complete sanitized forms only; partial/unknown schemas and bool/int coercion rejected',
            'Changed source/context/query pins and post-node frame mutations still attempt independent query cleanup',
            'Pinned Python3.13 no-B import with bytecode environment absent creates no wire cache; historical source negative does',
            'Pinned actual structured startup/memory producers through actual server_info and immutable quality.snapshot',
            'Actual Adapter._configuration with16 mocked queries and two wire projections accepts exact21-field closure',
            'Exact startup5/graph6/memory6 schemas reject missing/unknown/type/bool/nonfinite/negative values',
            'Immutable v2 server validator and exact144-byte redacted failure reproduced; old archive unchanged',
            'Complete schema-checked synthetic archive above256KiB, checked transfer/loss rejection',
            'Actual local fake install/remove child failures retain independent restoration attempts'],
        'adapter_runtime_bundle_frozen': False, 'live_actions': False, 'GPU_initialized': False,
        'model_quality_pass': False, 'sampling_law_pass': False, 'C4_qualified': False, 'NEXTN_qualified': False,
        'PM4_backend_attested': False, 'state_contents_attested': False, 'per_layer_dispatch_attested': False,
        'limits': ['Local owned fake children and synthetic traces are not a fleet/GPU execution.',
            'Runtime package source/binary review is separate from prospective adapter review.',
            'Private bridge shell service/Nix internals do not acquire individual observer receipts.',
            'Root must independently review/freeze an exact new adapter before any live invocation.',
            'No exclusive fleet or model-cause claim; no counters or profiler used.']}


def main():
    p = argparse.ArgumentParser(description=__doc__); p.add_argument('--out', type=Path, required=True); args = p.parse_args()
    out = args.out.absolute()
    if out.resolve().is_relative_to(Path('/nix/store')) or out.resolve().is_relative_to(G / 'codex/normal-forced-bridge-arm-v1'):
        raise ValueError('PROTECTED_OUTPUT')
    driver = load('serial_qualification_fresh_writer', HERE / 'driver.py')
    receipt = qualify()
    driver.fresh(out, receipt)
    print(json.dumps({'status': receipt['status'], 'sha256': sha(out),
                      'adapter_prepared': False, 'live_actions': False}, sort_keys=True))


if __name__ == '__main__': main()
