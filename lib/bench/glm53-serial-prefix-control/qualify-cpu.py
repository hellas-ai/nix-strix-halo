#!/usr/bin/env python3
"""Run local-only source tests and write a fresh, non-runnable receipt."""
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
BRIDGE = G / 'codex/normal-forced-bridge-arm-v1'
ORIGIN = G / 'runs/codex-normal-forced-bridge-v1/plain/NORMAL'
SPEC = Path('/mnt/Home/src/nix-strix-halo-glm53-mtp')


def sha(path): return hashlib.sha256(path.read_bytes()).hexdigest()


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    return module


def qualification():
    driver = load(HERE / 'driver.py', 'serial_qualification_driver')
    geometry = load(HERE / 'geometry.py', 'serial_qualification_geometry')
    policy = driver.source_plan(ORIGIN)
    inputs = policy.pop('inputs')
    policy['input_hash_algorithms'] = {'historical_proposal': 'SHA256(default json.dumps(list).encode())',
        'ID_seal': 'SHA256(compact sorted-key JSON)', '0063_trace': 'SHA256(concatenated uint32 little-endian IDs)'}
    policy['input_pins'] = [{'tokens': len(ids), 'historical_SHA': hashlib.sha256(json.dumps(ids).encode()).hexdigest(),
                           'trace_uint32LE_SHA': geometry.digest_ids(ids)} for ids in inputs]
    suites = {}
    for name, count in (('test-driver.py', 10), ('test-geometry.py', 12), ('test-parent.py', 6)):
        # These source tests perform no transport/GPU/service/child-ownership
        # operations. This bounded child only runs stdlib/mocked CPU cases.
        result = subprocess.run([sys.executable, '-B', str(HERE / name)], capture_output=True, timeout=30)
        output = result.stdout + result.stderr
        counts = re.findall(rb'Ran ([0-9]+) tests?', output)
        if result.returncode != 0 or counts != [str(count).encode()] or not output.rstrip().endswith(b'OK'):
            raise ValueError('CPU_SUITE_FAILED_' + hashlib.sha256(output).hexdigest())
        suites[name] = {'tests': count, 'status': 'PASS', 'source_sha256': sha(HERE / name),
                        'captured_output_sha256': hashlib.sha256(output).hexdigest()}
    names = ('driver.py', 'geometry.py', 'parent.py', 'README.md', 'qualify-cpu.py',
             'test-driver.py', 'test-geometry.py', 'test-parent.py')
    checker = SPEC / 'lib/bench/glm53-prefill-geometry-trace-check.py'
    receipt = SPEC / 'lib/bench/results/glm53-prefill-geometry-trace-source-v1.json'
    return {'schema': 'GLM53_SERIAL_PREFIX_SOURCE_CPU_V1', 'status': 'SOURCE_ONLY_28_CPU_TESTS_PASS',
        'source_files': {n: sha(HERE / n) for n in names}, 'cpu_suites': suites, 'prospective_policy': policy,
        'dependencies': {'immutable_bridge_bundle_sha256': sha(BRIDGE / 'bundle.json'),
            'immutable_bridge_parser_sha256': sha(BRIDGE / 'src/lib/bench/glm53-generated-prefix-check.py'),
            'immutable_bridge_owned_process_sha256': sha(BRIDGE / 'support/owned-process.py'),
            'tracing_source_commit': '5e24f67b', 'source_checker_path': str(checker),
            'source_checker_sha256': sha(checker), 'tracing_source_receipt_sha256': sha(receipt)},
        'runtime_or_schema_package_frozen': False, 'concrete_transport_or_launcher_implemented': False,
        'owned_process_callback_newly_qualified': False, 'GPU_run': False, 'live_calls': False,
        'numeric_model_or_sampling_law_qualified': False,
        'limits': ['Fake8-ID CPU vectors; production constant154880 has no override.',
            'Synthetic records through the committed trace checker are source/parser controls, not live traces.',
            'Parent adapters are mocked call-order/restoration checks, not a concrete lease/cleanup implementation.',
            'Exact immutable adapter binding and package/source review are required before any live execution.']}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    driver = load(HERE / 'driver.py', 'serial_qualification_writer')
    output = args.out.absolute()
    if any(output.resolve().is_relative_to(p.resolve()) for p in (BRIDGE, ORIGIN.parent, Path('/nix/store'))):
        raise ValueError('OUTPUT_PROTECTED')
    driver.fresh(output, qualification())
    print(json.dumps({'status': 'SOURCE_ONLY_28_CPU_TESTS_PASS', 'sha256': sha(output)}, sort_keys=True))


if __name__ == '__main__': main()
