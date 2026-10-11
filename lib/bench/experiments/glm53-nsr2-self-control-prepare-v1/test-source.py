#!/usr/bin/env python3
"""CPU source/readback fixtures only; no bundle, lease, child or model actions."""
import argparse
import ast
from copy import deepcopy
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
from unittest.mock import patch

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    return module


def refused(fn, expected):
    try:
        fn()
    except ValueError as error:
        assert str(error) == expected
    else:
        raise AssertionError('NEGATIVE_ACCEPTED')


def main():
    parser = argparse.ArgumentParser(description=__doc__); parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    module = load(HERE / 'prepare.py', 'nsr2_prepare_CPU')
    import fcntl
    import subprocess
    import urllib.request
    def forbidden(*args, **kwargs):
        raise AssertionError('CHILD_LEASE_NETWORK_OR_PREPARATION_FORBIDDEN')
    with patch.object(subprocess, 'Popen', forbidden), patch.object(fcntl, 'flock', forbidden), \
         patch.object(urllib.request, 'urlopen', forbidden), patch.object(shutil := module.shutil, 'copyfile', forbidden), \
         patch.object(Path, 'mkdir', forbidden):
        adapter, plan, stage, pins, runtime = module.sources()
        refused(lambda: module.prepare(None, None), 'ACTUAL_STAGE_REQUIRED_BEFORE_PREPARATION')
        assert len(pins) == 36 and stage['bindings']['stage_receipt'] is None
        # The actual stage controller still uses the exact prior owned body;
        # only its bound input file and source identity differ.
        controller = load(HERE / 'stage.py', 'nsr2_preparation_stage_CPU').controller().controller()
        # Isolate only the prospective output namespace; completed campaign
        # archives and all source/receipt/helper paths remain untouched.
        with tempfile.TemporaryDirectory(prefix='nsr2-stage-plan-CPU-') as temporary, \
             patch.object(controller, 'G', Path(temporary)):
            result = controller.plan()
        assert result['file_pins'] == pins and result['source_sha256'] == module.sha(HERE / 'stage.py')
        assert result['whole_root_outer_bound_seconds'] == 1000
        assert result['lease_or_child_opened'] is False
        base = ast.parse(controller.reused_run_original).body[0]
        changed = ast.parse(controller.reused_run_source).body[0]
        def cleanup(node):
            return [ast.dump(ast.Module(body=n.finalbody, type_ignores=[]), include_attributes=False)
                    for n in ast.walk(node) if isinstance(n, ast.Try) and n.finalbody]
        assert cleanup(base) == cleanup(changed)
        # Actual inherited entry bodies have exactly one contract-path delta.
        for name in ('bridge-driver.py', 'bridge-outer.py'):
            text = module.entry_source(name)
            compile(text, name, 'exec')
            old = ast.parse((module.REFERENCE / name).read_text())
            new = ast.parse(text)
            calls = [node for node in ast.walk(new) if isinstance(node, ast.Call)
                     and isinstance(node.func, ast.Attribute) and node.func.attr == 'contract']
            assert len(calls) == 1 and len(calls[0].args) == 1
            calls[0].args = []
            assert ast.dump(new) == ast.dump(old)
        # Exercise the actual receipt parser, without creating a stage archive.
        lease = dict(device=41, inode=123, inherited_fd=4, same_open_description_EX=True,
                     separate_shared_and_exclusive_opens_blocked=True)
        receipt = dict(schema='GLM53_NSR2_DIAGNOSTIC_RUNTIME_STAGE_RESULT_V1',
            status='PINNED_NSR2_DIAGNOSTIC_RUNTIME_STAGED', failures=[], same_four_production_identities=True,
            changes_to_serving=False, GPU_or_RDMA_initialization=False,
            copy_store_path=stage['bindings']['launcher'], binding_plan_sha256=module.sha(module.PLAN),
            verified_hosts={host:dict(schema='GLM53_NSR2_DIAGNOSTIC_RUNTIME_STAGE_VERIFY_V1',
                files={name:True for name in pins}, GPU_or_RDMA_initialization=False, serving_mutations=False)
                for host in module.HOSTS},
            owned_closure={'cleanup':{'status':'PASS','remaining_owned_descendants':[]}, 'lease':lease})
        source = dict(source_sha256=module.sha(HERE / 'stage.py'), binding_plan_sha256=module.sha(module.PLAN),
                      file_pins=pins, runtime=stage['bindings']['runtime'], copy_store_path=stage['bindings']['launcher'])
        path = Path('/not-a-live-stage/result.json')
        def fixture_read(actual):
            return source if actual.name == 'source-plan.json' else lease
        with patch.object(module, 'pinned', lambda _:receipt), patch.object(module, 'read', fixture_read):
            assert module.stage_receipt(path, 'a'*64, stage, pins) == {'path':str(path),'sha256':'a'*64}
            for change, code in (
                (lambda r:r.update(status='FAILED_NSR2_DIAGNOSTIC_RUNTIME_STAGE'), 'ACTUAL_STAGE_NOT_QUALIFIED'),
                (lambda r:r['verified_hosts'].pop('strix-4'), 'INCOMPLETE_STAGE_HOSTS'),
                (lambda r:r['verified_hosts']['strix-3']['files'].update({next(iter(pins)):False}), 'STAGE_HASH_READBACK_CHANGED'),
                (lambda r:r['owned_closure']['cleanup'].update(remaining_owned_descendants=[123]), 'STAGE_OWNED_NOT_ZERO'),
                (lambda r:r['owned_closure']['lease'].update(same_open_description_EX=False), 'STAGE_ACTUAL_EX_PROOF_MISSING')):
                original = deepcopy(receipt); change(receipt)
                refused(lambda:module.stage_receipt(path, 'a'*64, stage, pins), code)
                receipt.clear(); receipt.update(original)
            for occupied in (module.BUNDLE, module.BINDING):
                with patch.object(module.os.path, 'lexists', lambda p: p == occupied), \
                     patch.object(module, 'sources', lambda: (adapter, plan, stage, pins, runtime)):
                    refused(lambda: module.prepare(path, 'a'*64), 'FRESH_NAMESPACE_REQUIRED')
        # Before stage completion the reviewed outer entry still cannot acquire
        # a lease; no actual fresh fixture preparation occurred in these checks.
        refused(lambda: adapter.contract(bound=True), 'UNBOUND_BEFORE_LEASE_OR_CHILD')
    value = dict(schema='GLM53_NSR2_SELF_CONTROL_PREPARATION_CPU_V1',
        status='PASS_COMPLETED_BUILD_PINS_AND_ACTUAL_SOURCE_REFUSALS',
        groups=['actual two completed build receipts and36 immutable stage pins',
                'actual inherited stage plan and exact cleanup/finally AST',
                'actual bridge entrypoint contract-path-only AST delta',
                'actual typed stage receipt parser with failure/host/hash/owner/EX negatives',
                'null-stage and bundle/binding collision refusals before any writes or lease'],
        source_sha256={name:module.sha(HERE/name) for name in
            ('prepare.py','stage.py','stage-plan-proposal.json','test-source.py')},
        runtime_build_receipt_sha256=stage['bindings']['runtime_build_receipt']['sha256'],
        launcher_build_receipt_sha256=stage['bindings']['launcher_build_receipt']['sha256'],
        private_fixture_generation_performed=False, no_live_numerical_health_or_lease_qualification=True,
        child_network_lease_build_model_calls=0)
    with args.out.open('x') as stream:
        json.dump(value, stream, sort_keys=True, indent=2); stream.write('\n')
    print(json.dumps({'status':value['status'],'sha256':module.sha(args.out)}))


if __name__ == '__main__':
    main()
