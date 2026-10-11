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


def observer_stage_receipt(module):
    """Real closed stage readbacks; mutations are isolated CPU fixtures."""
    plan = module.G / 'codex/nsr2-cache-depth-bridge-root/nsr2-kda-packed-stage-plan-v1.json'
    path = module.G / 'runs/codex-nsr2-kda-packed-runtime-stage-v1/result.json'
    plan_pin = 'c43dcc6687a535c91b34cdcc21f3048886195132f13d7d188b267b76c177bff5'
    result_pin = '3c88128b9c57d40fe8c3cd689404fd1b63f0f975e3fe72e34a54d7f3c3b6c844'
    source_pin = '4a61ecd92ad1ad4c65454b2d0e957804bc12f50332657b83ab5c7a068c920e49'
    assert module.sha(plan) == plan_pin and module.sha(path) == result_pin
    source_path = path.parent / 'source-plan.json'
    assert module.sha(source_path) == source_pin
    stage, source = module.read(plan), module.read(source_path)
    assert stage['kda_observer']['enabled'] is True
    assert source['source_sha256'] == '09e4cfdecea4706bf458d98110e9b80a6ee950caf6106a16ac824e1fed5fbee3'
    pins = source['file_pins']; assert len(pins) == 87
    expected = {'path': str(path), 'sha256': result_pin}
    original_read = module.read
    with patch.object(module, 'PLAN', plan):
        assert module.stage_receipt(path, result_pin, stage, pins) == expected
        def fixture_read(value):
            return source if Path(value) == source_path else original_read(value)
        with patch.object(module, 'read', fixture_read):
            source['source_sha256'] = module.sha(HERE / 'stage.py')
            assert module.stage_receipt(path, result_pin, stage, pins) == expected
            source['source_sha256'] = '0' * 64
            refused(lambda: module.stage_receipt(path, result_pin, stage, pins), 'STAGE_SOURCE_BINDING_CHANGED')
            source['source_sha256'] = '09e4cfdecea4706bf458d98110e9b80a6ee950caf6106a16ac824e1fed5fbee3'
            unmarked = deepcopy(stage); unmarked.pop('kda_observer')
            refused(lambda: module.stage_receipt(path, result_pin, unmarked, pins), 'STAGE_SOURCE_BINDING_CHANGED')
    return {'stage_plan': {'path': str(plan), 'sha256': plan_pin},
            'stage_result': expected, 'source_plan': {'path': str(source_path), 'sha256': source_pin},
            'direct_observer_and_existing_wrapper_sources_accepted': True,
            'wrong_source_and_unmarked_direct_source_refused': True,
            'live_actions_performed': 0}


def wmma_environment(module):
    """Optional proof/flag policy using typed CPU dictionaries, no build claim."""
    profile=module.read(module.REFERENCE/'profile.json')
    selected={'enabled':True,**{k:profile['moe_wmma'][k] for k in
        ('patch_sha256','baseline_sources_sha256','patched_sources_sha256')}}
    admission={'enabled':True,**{k:profile['admission_fix'][k] for k in
        ('source','baseline_source_sha256','patched_source_sha256','patch_sha256')}}
    runtime=dict(runtime='/CPU-common-0016',moe_wmma=selected,admission_fix=admission,
                 construction_correspondence={'path':'/CPU-proof','sha256':'0'*64})
    proof=dict(schema='GLM53_NSR2_FORCED_REFERENCE_PACKAGE_CORRESPONDENCE_V1',
        status='PASS_EXACT_STORE_OVERLAY_SOURCE_AND_BYTE_CLOSURE',baseline_runtime=profile['baseline_runtime'],
        candidate_runtime=runtime['runtime'],moe_wmma=selected,admission_fix=admission)
    expected={k:'1' for k in module.UNSUPPORTED_NSR2_ENV};expected['GLM_CONTEXT_LENGTH']='131072'
    with patch.object(module,'pinned',lambda _:proof):
        off,removed=module.launch_environment(expected,runtime)
        assert off=={'GLM_CONTEXT_LENGTH':'131072','SGLANG_GLM53_MOE_WMMA':'0'}
        assert set(removed)==module.UNSUPPORTED_NSR2_ENV-{'SGLANG_GLM53_MOE_WMMA'}
        for flag in ('0','1'):
            actual,_=module.launch_environment(expected,runtime,{'moe_wmma':{'runtime_flag':flag}})
            assert actual['SGLANG_GLM53_MOE_WMMA']==flag
        for flag in (True,1,'true','2'):
            refused(lambda:module.launch_environment(expected,runtime,{'moe_wmma':{'runtime_flag':flag}}),
                    'MOE_WMMA_RUNTIME_FLAG')
        refused(lambda:module.launch_environment(expected,runtime,{'moe_wmma':{'runtime_flag':'1','extra':1}}),
                'MOE_WMMA_RUNTIME_FLAG')
        wrong=deepcopy(runtime);wrong['moe_wmma']['patch_sha256']='f'*64
        refused(lambda:module.moe_wmma_binding(wrong,proof),'MOE_WMMA_VARIANT_NOT_BOUND')
        original=deepcopy(proof);proof.pop('moe_wmma')
        plain={k:v for k,v in runtime.items() if k!='moe_wmma'}
        actual,removed=module.launch_environment(expected,plain)
        assert actual=={'GLM_CONTEXT_LENGTH':'131072'} and set(removed)==module.UNSUPPORTED_NSR2_ENV
        refused(lambda:module.launch_environment(expected,plain,{'moe_wmma':{'runtime_flag':'1'}}),
                'MOE_WMMA_VARIANT_NOT_BOUND')
        proof.clear();proof.update(original)
    return {'source_proof_exact':True,'default0_overrides_historical1':True,
            'explicit0_and1_retained_only_for_same_proof':True,'wrong_flag_proof_and_unselected_marker_refused':True,
            'old_plain_environment_exactly_preserved':True,'native_numerical_or_build_qualification':False}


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
        assert 'kda_observer' not in stage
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
        assert set(result['file_pins']) == set(pins) # original marker-free union stays exact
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
        observer = observer_stage_receipt(module)
        wmma = wmma_environment(module)
    value = dict(schema='GLM53_NSR2_SELF_CONTROL_PREPARATION_CPU_V1',
        status='PASS_COMPLETED_BUILD_PINS_AND_ACTUAL_SOURCE_REFUSALS',
        groups=['actual two completed build receipts and36 immutable stage pins',
                'actual inherited stage plan and exact cleanup/finally AST',
                'actual bridge entrypoint contract-path-only AST delta',
                'actual typed stage receipt parser with failure/host/hash/owner/EX negatives',
                'actual completed observer stage direct source and wrapper accepted; wrong/unmarked source refused',
                'null-stage and bundle/binding collision refusals before any writes or lease'],
        source_sha256={name:module.sha(HERE/name) for name in
            ('prepare.py','stage.py','stage-plan-proposal.json','test-source.py')},
        runtime_build_receipt_sha256=stage['bindings']['runtime_build_receipt']['sha256'],
        launcher_build_receipt_sha256=stage['bindings']['launcher_build_receipt']['sha256'],
        private_fixture_generation_performed=False, no_live_numerical_health_or_lease_qualification=True,
        default_kda_observer_enabled=False,
        observer_stage_receipt=observer,optional_moe_wmma_CPU=wmma,
        child_network_lease_build_model_calls=0)
    with args.out.open('x') as stream:
        json.dump(value, stream, sort_keys=True, indent=2); stream.write('\n')
    print(json.dumps({'status':value['status'],'sha256':module.sha(args.out)}))


if __name__ == '__main__':
    main()
