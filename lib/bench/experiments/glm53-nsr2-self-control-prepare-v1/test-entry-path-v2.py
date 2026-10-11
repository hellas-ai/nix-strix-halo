#!/usr/bin/env python3
"""Actual fresh entrypoint path and label binding; CPU fake handles only."""
import argparse
import ast
import contextlib
from copy import deepcopy
import importlib.util
import io
import json
from pathlib import Path
import sys
import tempfile
import warnings
from types import SimpleNamespace as N
from unittest.mock import patch

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent


def observer_controls(prepare, historical):
    """Actual built CPU/source chain; future launcher readbacks are fake."""
    path=HERE.parents[1]/'results/glm53-nsr2-kda-packed-source-build-actual-v1.json'
    assert prepare.sha(path)=='c3eabf89ddfdadbda4ec118fe916e362b638041948ae890b9244d275cc8df4a0'
    built=prepare.read(path);stage=prepare.read(prepare.PLAN)
    marker={'enabled':True,'immediate_base':built['immediate_observer_base'],
            'plan':built['artifacts']['nsr2-kda-packed-plan-v1.json'],
            'installed_cpu':built['artifacts']['nsr2-kda-packed-installed-cpu-v1.json']}
    stage['kda_observer']=marker
    stage['bindings'].update(runtime=built['runtime'],launcher='/nix/store/CPU-future-observer-launcher',
        runtime_build_receipt={'path':str(path),'sha256':prepare.sha(path)},
        launcher_build_receipt={'path':'CPU-observer-launcher-build','sha256':'a'*64})
    reader=prepare.load(prepare.LAUNCH/'launcher-source.py','CPU_actual_observer_chain')
    proof,policy,chain=prepare.observer_build(built,stage,reader)
    assert proof['candidate_runtime']==policy['runtime']==built['immediate_observer_base']!=built['runtime']
    assert chain['observer_correspondence']['all_other_package_entries_byte_identical'] is True
    assert chain['observer_source_plan']==marker['plan'] and chain['observer_installed_CPU']==marker['installed_cpu']
    assert proof['admission_fix']['enabled'] is True and proof['cache_depth_diagnostic']['enabled'] is True
    # A hooked candidate mamba file is an observer hash, never the old donor
    # hook's inherited hash relabeled as the candidate's current source.
    source=prepare.pinned(marker['plan']);site=Path(built['runtime'])/'lib/python3.13/site-packages/sglang'
    mamba='srt/mem_cache/unified_cache/components/mamba.py'
    assert chain['runtime_file_pins'][str(site/mamba)]==source['applied_source_sha256'][mamba]
    assert source['applied_source_sha256'][mamba]!=source['original_source_sha256'][mamba]
    expected,removed=prepare.launch_environment(historical,policy)
    with patch.object(reader,'runtime_evidence',lambda *_:chain):
        loader=prepare.load
        def selected_reader(path,name):
            return reader if path==prepare.LAUNCH/'launcher-source.py' else loader(path,name)
        with patch.object(prepare,'load',selected_reader):
            assert prepare.launch_environment(historical,built,stage)==(expected,removed)
    assert len(removed)==21 and expected['SGLANG_GLM53_CACHE_DEPTH_DIAGNOSTIC']=='1'
    assert 'SGLANG_GLM53_KDA_CACHE_BOUNDARY_PLAN' not in expected # added only after the root asset helper binds its path
    def refused(fn,code):
        try:fn()
        except ValueError as error:assert str(error)==code
        else:raise AssertionError('UNPROVEN_OBSERVER_ACCEPTED')
    with patch.object(reader,'runtime_evidence',lambda *_:chain):
        for change in (lambda x:x.update(status='FAILED'),lambda x:x['actual_build'].update(exit=True),
                       lambda x:x.update(runtime='wrong'),lambda x:x.update(immediate_observer_base='wrong'),
                       lambda x:x['artifacts']['nsr2-kda-packed-plan-v1.json'].update(sha256='0'*64),
                       lambda x:x['artifacts']['nsr2-kda-packed-installed-cpu-v1.json'].update(sha256='0'*64)):
            invalid=deepcopy(built);change(invalid)
            refused(lambda:prepare.observer_build(invalid,stage,reader),'KDA_OBSERVER_BUILD_NOT_ACTUAL_PASS')
        invalid=deepcopy(built);invalid['upstream_package_correspondence']['candidate_runtime']=built['runtime']
        refused(lambda:prepare.observer_build(invalid,stage,reader),'KDA_OBSERVER_UPSTREAM_NOT_BOUND')
    # Execute sources() itself, including an explicit union rather than a
    # guessed number. The only fake object is a not-yet-built launcher.
    external={name:row for name,row in stage['reviewed_sources'].items() if name not in ('builder','node_source')}
    script={'path':stage['bindings']['launcher']+'/bin/glm53-serve','sha256':'b'*64}
    copied={name:{'path':stage['bindings']['launcher']+'/share/nsr2-forced-reference/'+filename,'sha256':marker[key]['sha256']}
            for name,filename,key in (('observer_source_plan','kda-observer-plan.json','plan'),
                                      ('observer_installed_CPU','kda-observer-installed-cpu.json','installed_cpu'))}
    evidence={'schema':reader.SCHEMA,'status':'CPU_ONLY_FUTURE_LAUNCHER_FIXTURE','original_sources':external,
              'launcher_script':script,**copied,'file_pins':dict(chain['runtime_file_pins'])}
    evidence['file_pins'].update({row['path']:row['sha256'] for row in (*external.values(),script,*copied.values())})
    stored={'path':stage['bindings']['launcher']+'/share/nsr2-forced-reference/launcher-source.json','sha256':'c'*64}
    compiled={'schema':'GLM53_NSR2_DIAGNOSTIC_LAUNCHER_ROOT_BUILD_ACTUAL_V1',
              'status':'PASS_CPU_NIX_LAUNCHER_BUILD_AND_SOURCE_GATE','actual_tool_exit':0,
              'runtime':built['runtime'],'launcher':stage['bindings']['launcher'],
              'runtime_build_receipt':stage['bindings']['runtime_build_receipt'],'launcher_source':stored}
    adapter=N(contract=lambda:{'production_baseline':stage['production_baseline']})
    fake_reader=N(SCHEMA=reader.SCHEMA,qualify=lambda *_:evidence,runtime_evidence=lambda *_:chain)
    actual_load,actual_read,actual_pin=prepare.load,prepare.read,prepare.pinned
    def selected_load(path,name):
        if path==prepare.REFERENCE/'bridge-rebinding.py':return adapter
        if path==prepare.LAUNCH/'launcher-source.py':return fake_reader
        return actual_load(path,name)
    def selected_read(path):return stage if path==prepare.PLAN else actual_read(path)
    def selected_pin(row):
        if row['path']=='CPU-observer-launcher-build':return compiled
        if row==stored:return evidence
        return actual_pin(row)
    with patch.object(prepare,'load',selected_load),patch.object(prepare,'read',selected_read), \
         patch.object(prepare,'pinned',selected_pin):
        pins=prepare.sources()[3]
        exact={**evidence['file_pins'],stored['path']:stored['sha256']}
        assert pins==exact
        key=str(site/mamba);good=evidence['file_pins'][key]
        evidence['file_pins'][key]=source['original_source_sha256'][mamba]
        refused(prepare.sources,'WRONG_OBSERVER_STAGE_PIN_UNION');evidence['file_pins'][key]=good
        evidence['file_pins']['CPU-extra-unproven-file']='e'*64
        refused(prepare.sources,'WRONG_OBSERVER_STAGE_PIN_UNION');evidence['file_pins'].pop('CPU-extra-unproven-file')
        saved=stage.pop('kda_observer')
        refused(prepare.sources,'RUNTIME_BUILD_NOT_ACTUAL_PASS');stage['kda_observer']=saved
    # Actual stage plan parser and unchanged controller; only the prospective
    # output root and unbuilt launcher readbacks are isolated CPU fixtures.
    stage_reader=prepare.load(prepare.LAUNCH/'stage.py','CPU_observer_stage')
    controller=stage_reader.controller()
    fake_reader.sources=lambda value:reader.sources(value)
    actual_read=controller.read
    def stage_read(path):
        if str(path)==stored['path']:return evidence
        if str(path)=='CPU-observer-launcher-build':return compiled
        if Path(path)==HERE.parents[1]/'results/glm53-nsr2-kda-packed-source-build-actual-v1.json':return built
        return actual_read(path)
    original_sha=stage_reader.sha
    def stage_sha(path):
        if str(path)==stored['path']:return stored['sha256']
        if str(path)=='CPU-observer-launcher-build':return 'a'*64
        return original_sha(path)
    with tempfile.TemporaryDirectory(prefix='nsr2-observer-stage-CPU-') as temporary:
        contract_path=Path(temporary)/'plan.json';contract_path.write_text(json.dumps(stage))
        with patch.object(stage_reader,'CONTRACT',contract_path),patch.object(controller,'G',Path(temporary)), \
             patch.object(controller,'read',stage_read),patch.object(stage_reader,'sha',stage_sha), \
             patch.object(stage_reader,'load',lambda *_:fake_reader):
            parsed=stage_reader.plan(controller)
            assert parsed['file_pins']==pins and parsed['lease_or_child_opened'] is False
            good=built['schema'];built['schema']='wrong'
            try:stage_reader.plan(controller)
            except AssertionError:pass
            else:raise AssertionError('WRONG_OBSERVER_BUILD_SCHEMA_ACCEPTED')
            built['schema']=good
            evidence['file_pins']['CPU-extra-stage-pin']='f'*64
            try:stage_reader.plan(controller)
            except AssertionError as error:assert str(error)=='WRONG_OBSERVER_STAGE_PIN_UNION'
            else:raise AssertionError('UNPROVEN_STAGE_UNION_ACCEPTED')
            evidence['file_pins'].pop('CPU-extra-stage-pin')
    return {'actual_build_receipt':{'path':str(path),'sha256':prepare.sha(path)},
            'marker':marker,'proof_runtime':chain['proof_runtime'],'candidate_runtime':built['runtime'],
            'exact_runtime_pin_count':len(chain['runtime_file_pins']),'exact_future_stage_union_count':len(pins),
            'future_launcher_readbacks_are_CPU_fixtures':True,'native_or_loaded_runtime_qualified':False}


def temporary_assembly(prepare, args):
    with tempfile.TemporaryDirectory(prefix='nsr2-reset-assembly-CPU-') as temporary:
        campaign = Path(temporary); (campaign / 'codex').mkdir()
        bundle = campaign / 'codex/nsr2-cache-reset-temporary-assembly'
        binding = bundle.with_name(bundle.name + '-bindings.json')
        with patch.object(prepare, 'G', campaign), patch.object(prepare, 'BUNDLE', bundle), \
             patch.object(prepare, 'BINDING', binding), patch.object(prepare, 'PLAN', args.stage_plan.resolve()):
            assembled = prepare.prepare(args.stage_receipt.resolve(), args.stage_receipt_sha256)
            adapter = prepare.load(bundle / 'src/lib/bench/bridge-rebinding.py', 'CPU_assembled_adapter')
            plan = adapter.contract(binding, bound=True)
            manifest = adapter.verify_bundle(bundle, plan)
            expected_policy = {'server_idle_wait_seconds': 10.0, 'minimum_client_seconds': 15,
                               'error_body_read_limit': 257, 'retries': 0}
            selected = 'src/lib/bench/glm53-forced-reference-arm-v2.py'
            selected_sha = '96bbf7582d32b617b452262264ad34a9c377bfe3e9a3137aca7e59ce092347f1'
            assert plan['cache_reset_policy'] == expected_policy
            assert plan['reviewed_sources']['reference'] == {'path': str(bundle / selected), 'sha256': selected_sha}
            assert manifest['files'][selected] == prepare.sha(bundle / selected) == selected_sha
            driver = adapter.driver(bundle, plan)
            reference = driver.base(bundle)
            assert reference.reset_cache.__code__.co_filename == str(bundle / selected)
            historical = Path(plan['historical_bundle'])
            prior_files = prepare.read(historical / 'bundle.json')['files']
            numerical, helpers = {}, {}
            for name, pin in prior_files.items():
                if name.startswith(('fixtures/', 'normal/', 'baseline/', 'plan/')):
                    assert (bundle / name).read_bytes() == (historical / name).read_bytes()
                    numerical[name] = prepare.sha(bundle / name)
                    assert numerical[name] == pin
                if name.startswith(('support/', 'src/lib/bench/')) and name not in (
                        selected, 'src/lib/bench/glm53-normal-forced-bridge-arm.py'):
                    assert (bundle / name).read_bytes() == (historical / name).read_bytes()
                    helpers[name] = prepare.sha(bundle / name)
                    assert helpers[name] == pin
            assert numerical and helpers
            assert assembled['lease_child_network_model_actions'] == 0
            result = {'schema': 'GLM53_NSR2_CACHE_RESET_TEMPORARY_ASSEMBLY_CPU_V1',
                      'status': 'PASS_ACTUAL_PREPARE_BOUND_CONTRACT_AND_SEALED_BUNDLE',
                      'stage_plan': {'path': str(args.stage_plan.resolve()), 'sha256': prepare.sha(args.stage_plan)},
                      'stage_receipt': {'path': str(args.stage_receipt.resolve()), 'sha256': args.stage_receipt_sha256},
                      'selected_reference_sha256': selected_sha, 'cache_reset_policy': expected_policy,
                      'file_count': assembled['file_count'], 'original_numerical_file_pins': numerical,
                      'unchanged_inherited_helper_pins': helpers,
                      'actual_driver_reference_uses_copied_reset_source': True,
                      'source_sha256': {name: prepare.sha(HERE/name) for name in ('prepare.py','test-entry-path-v2.py')},
                      'temporary_bundle_only': True, 'lease_child_network_model_actions': 0,
                      'scope': 'CPU assembly/source selection only; no stage, request, reset, live health or numerical qualification.'}
    assert not campaign.exists()
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__); parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--stage-plan', type=Path)
    parser.add_argument('--stage-receipt', type=Path)
    parser.add_argument('--stage-receipt-sha256')
    args = parser.parse_args()
    stage_args = (args.stage_plan, args.stage_receipt, args.stage_receipt_sha256)
    if any(value is not None for value in stage_args) and not all(value is not None for value in stage_args):
        parser.error('--stage-plan, --stage-receipt and --stage-receipt-sha256 are required together')
    spec = importlib.util.spec_from_file_location('nsr2_path_CPU', HERE / 'prepare.py')
    prepare = importlib.util.module_from_spec(spec); spec.loader.exec_module(prepare)
    calls = []
    def contract(path, bound=False):
        assert path == prepare.BINDING and path.parent == prepare.BUNDLE.parent
        calls.append(('contract', str(path), bound))
        return {'bindings': {'bundle_path': str(prepare.BUNDLE)}}
    fake = N(contract=contract, check=prepare.check,
             driver=lambda bundle, plan: N(main=lambda: calls.append(('driver', str(bundle)))))
    loader = N(exec_module=lambda module: None)
    import subprocess, urllib.request, fcntl
    def forbidden(*args, **kwargs):
        raise AssertionError('NETWORK_CHILD_LEASE_FORBIDDEN')
    with patch.object(subprocess, 'Popen', forbidden), patch.object(urllib.request, 'urlopen', forbidden), \
         patch.object(fcntl, 'flock', forbidden):
        if args.stage_plan is not None:
            result = temporary_assembly(prepare, args)
            with args.out.open('x') as stream:
                json.dump(result, stream, sort_keys=True, indent=2); stream.write('\n')
            print(json.dumps({'status': result['status'], 'sha256': prepare.sha(args.out)}))
            return
        for name in ('bridge-driver.py', 'bridge-outer.py'):
            source = prepare.entry_source(name)
            path = prepare.BUNDLE / 'src/lib/bench' / name
            with patch.object(importlib.util, 'spec_from_file_location', lambda *a: N(loader=loader)), \
                 patch.object(importlib.util, 'module_from_spec', lambda *a: fake), \
                 patch.object(sys, 'argv', [str(path)]), contextlib.redirect_stdout(io.StringIO()):
                scope = {'__file__': str(path), '__name__': 'CPU_entry'}
                exec(compile(source, str(path), 'exec'), scope)
                scope['main']()
        assert calls == [('contract', str(prepare.BINDING), True), ('driver', str(prepare.BUNDLE)),
                         ('contract', str(prepare.BINDING), False)]
        old_path = prepare.BUNDLE / 'src/lib/bench/bridge-outer.py'
        assert old_path.parents[3] / prepare.BINDING.name != prepare.BINDING
        assert old_path.parents[4] / prepare.BINDING.name == prepare.BINDING
        # Exact metadata-only delta in the source view; all other bytes retained.
        old = (prepare.REFERENCE / 'bridge-rebinding.py').read_text()
        fresh = prepare.rebinding_source()
        normalized = fresh.replace("G / 'codex/nsr2-normal-forced-bridge-v2'",
                                   "G / 'codex/nsr2-normal-forced-bridge-v1'")
        normalized = normalized.replace("'codex-nsr2-normal-forced-bridge-v2' if label is None",
                                        "'codex-nsr2-normal-forced-bridge-v1' if label is None")
        assert normalized == old
        module = N(__file__=str(prepare.BUNDLE / 'src/lib/bench/bridge-rebinding.py'))
        scope = {'__file__': module.__file__, '__name__': 'CPU_rebinding'}
        exec(compile(fresh, module.__file__, 'exec'), scope)
        plan = scope['contract'](prepare.REFERENCE / 'bridge-plan-unbound.json')
        outer = scope['outer_source'](plan)
        assert "G / 'codex/nsr2-normal-forced-bridge-v2'" in outer
        assert "'codex-nsr2-normal-forced-bridge-v2' if label is None" in outer
        prior = scope['view'](scope['outer_source'](plan), Path(module.__file__), 'CPU_outer')
        with tempfile.TemporaryDirectory(prefix='nsr2-entry-CPU-') as temporary:
            prior.G = Path(temporary)
            out, checks = prior.output_paths()
        assert out == prior.G / 'runs/codex-nsr2-normal-forced-bridge-v2'
        assert checks == out.with_name(out.name + '-root-checks')
        original_ast = ast.parse(old); actual_ast = ast.parse(fresh)
        for node in ast.walk(actual_ast):
            if isinstance(node, ast.Constant) and isinstance(node.value, str):
                node.value = node.value.replace('nsr2-normal-forced-bridge-v2', 'nsr2-normal-forced-bridge-v1')
        assert ast.dump(original_ast) == ast.dump(actual_ast)
        # A new package uses the same entrypoints and owned lifecycle. Resolve
        # its sibling binding and matched bundle/output paths independently.
        fresh_bundle = prepare.G / 'codex/nsr2-admission-bridge-cpu'
        fresh_binding = fresh_bundle.with_name(fresh_bundle.name + '-bindings.json')
        calls.clear()
        with patch.object(prepare, 'BUNDLE', fresh_bundle), patch.object(prepare, 'BINDING', fresh_binding):
            for name in ('bridge-driver.py', 'bridge-outer.py'):
                path = fresh_bundle / 'src/lib/bench' / name
                with patch.object(importlib.util, 'spec_from_file_location', lambda *a: N(loader=loader)), \
                     patch.object(importlib.util, 'module_from_spec', lambda *a: fake), \
                     patch.object(sys, 'argv', [str(path)]), contextlib.redirect_stdout(io.StringIO()):
                    entry = {'__file__': str(path), '__name__': 'CPU_fresh_entry'}
                    exec(compile(prepare.entry_source(name), str(path), 'exec'), entry)
                    entry['main']()
            assert calls == [('contract', str(fresh_binding), True), ('driver', str(fresh_bundle)),
                             ('contract', str(fresh_binding), False)]
            scope = {'__file__': str(fresh_bundle / 'src/lib/bench/bridge-rebinding.py'), '__name__': 'CPU_fresh_rebinding'}
            exec(compile(prepare.rebinding_source(), scope['__file__'], 'exec'), scope)
            fresh_outer = scope['view'](scope['outer_source'](plan), Path(scope['__file__']), 'CPU_fresh_outer')
            with tempfile.TemporaryDirectory(prefix='nsr2-fresh-entry-CPU-') as temporary:
                fresh_outer.G = Path(temporary)
                out, checks = fresh_outer.output_paths()
            assert out == fresh_outer.G / 'runs/codex-nsr2-admission-bridge-cpu'
            assert checks == out.with_name(out.name + '-root-checks')
        # Historical/default environment is unchanged. Cleanup requires the
        # exact optional source proof, not a caller's enabled flag alone.
        historical = json.loads((Path(plan['historical_bundle']) / 'expected-env.json').read_bytes())['plain']
        profile = json.loads((prepare.REFERENCE / 'profile.json').read_bytes())
        baseline = Path(profile['baseline_runtime']) / 'lib/python3.13/site-packages/sglang'
        selected = profile['admission_fix']
        proof = {'schema':'GLM53_NSR2_FORCED_REFERENCE_PACKAGE_CORRESPONDENCE_V1',
                 'status':'PASS_EXACT_STORE_OVERLAY_SOURCE_AND_BYTE_CLOSURE',
                 'baseline_runtime':profile['baseline_runtime'], 'candidate_runtime':'CPU-candidate'}
        runtime = {'runtime':'CPU-candidate', 'construction_correspondence':{'path':'CPU-proof','sha256':'a'*64}}
        with patch.object(prepare, 'pinned', lambda _:proof):
            unchanged, removed = prepare.launch_environment(historical, runtime)
            assert unchanged == historical and removed == {} and unchanged is not historical
            admission = {'enabled':True, **{key:selected[key] for key in
                         ('source','baseline_source_sha256','patched_source_sha256','patch_sha256')}}
            runtime['admission_fix'] = admission
            def refuses():
                try: prepare.launch_environment(historical, runtime)
                except ValueError as error:
                    assert str(error) == 'ADMISSION_VARIANT_NOT_BOUND'
                else: raise AssertionError('UNPROVEN_CLEANUP_ACCEPTED')
            refuses()  # Runtime flag without a matching package receipt.
            proof['admission_fix'] = admission
            clean, removed = prepare.launch_environment(historical, runtime)
            assert len(removed) == 22 and set(removed) == prepare.UNSUPPORTED_NSR2_ENV
            assert clean == {key:value for key,value in historical.items() if key not in removed}
            assert removed == {key:historical[key] for key in sorted(prepare.UNSUPPORTED_NSR2_ENV)}
            assert historical == unchanged
            for key in ('GLM_EXTRA_ARGS', 'GLM_PM4', 'NCCL_MIN_NCHANNELS', 'SPT_NOENV',
                        'SGLANG_GLM53_FORCE_DECODE_REFERENCE','SGLANG_GLM53_BF16_SHADOW_MIN_M',
                        'SGLANG_GLM53_FUSED_QKVBFG','SGLANG_GLM53_WMMA_GEMV',
                        'SGLANG_GLM53_MOE_GEMV_MAX_ROWS','SGLANG_GLM53_KDA_NOSYNC',
                        'SGLANG_GLM53_ROUTER_GEMV','SGLANG_ROCM_TRITON_RMSNORM',
                        'SGLANG_DSV41_MSAR','SGLANG_DSV41_MSAR_PROXY_CPU'):
                assert clean[key] == historical[key]
            for key, bad in (('enabled',1), ('patched_source_sha256','0'*64)):
                saved = admission[key]; admission[key] = bad; refuses(); admission[key] = saved
            saved = proof['status']; proof['status'] = 'FAILED'; refuses(); proof['status'] = saved
            # Bind the optional checkpoint change independently. Default and
            # admission-only results remain exactly as above; no new env flag.
            selected_grid = profile['checkpoint_grid_fix']
            checkpoint = {'enabled':True, **{key:selected_grid[key] for key in
                ('source','baseline_source_sha256','patched_source_sha256','patch_sha256',
                 'original0039_intent_sha256')}}
            runtime['checkpoint_grid_fix'] = checkpoint
            def checkpoint_refuses(fn):
                try: fn()
                except ValueError as error:
                    assert str(error) == 'CHECKPOINT_GRID_VARIANT_NOT_BOUND'
                else: raise AssertionError('UNPROVEN_CHECKPOINT_ACCEPTED')
            checkpoint_refuses(lambda:prepare.launch_environment(historical,runtime))
            proof['checkpoint_grid_fix'] = checkpoint
            assert prepare.launch_environment(historical,runtime) == (clean,removed)
            for key,bad in (('enabled',1),('source','wrong'),('baseline_source_sha256','0'*64),
                            ('patched_source_sha256','0'*64),('patch_sha256','0'*64),
                            ('original0039_intent_sha256','0'*64)):
                saved=checkpoint[key]; checkpoint[key]=bad
                checkpoint_refuses(lambda:prepare.launch_environment(historical,runtime));checkpoint[key]=saved
            for owner in (runtime,proof):
                saved=owner.pop('checkpoint_grid_fix')
                checkpoint_refuses(lambda:prepare.launch_environment(historical,runtime))
                owner['checkpoint_grid_fix']=saved
            saved=runtime['checkpoint_grid_fix'];runtime['checkpoint_grid_fix']=dict(checkpoint,patch_sha256='b'*64)
            checkpoint_refuses(lambda:prepare.launch_environment(historical,runtime))
            runtime['checkpoint_grid_fix']=saved
            selected_depth = profile['cache_depth_diagnostic']
            diagnostic = json.loads(json.dumps({'enabled': True, **{key:selected_depth[key] for key in
                ('patch_sha256','baseline_sources_sha256','patched_sources_sha256')}}))
            runtime['cache_depth_diagnostic'] = diagnostic
            def depth_refuses(fn):
                try: fn()
                except ValueError as error:
                    assert str(error) == 'CACHE_DEPTH_VARIANT_NOT_BOUND'
                else: raise AssertionError('UNPROVEN_CACHE_DEPTH_ACCEPTED')
            depth_refuses(lambda:prepare.launch_environment(historical,runtime))
            proof['cache_depth_diagnostic'] = diagnostic
            diagnostic_clean, diagnostic_removed = prepare.launch_environment(historical,runtime)
            diagnostic_flag = 'SGLANG_GLM53_CACHE_DEPTH_DIAGNOSTIC'
            assert diagnostic_clean == dict(clean, **{diagnostic_flag:'1'})
            assert diagnostic_removed == {key:value for key,value in removed.items() if key!=diagnostic_flag}
            assert len(diagnostic_removed)==21 and historical[diagnostic_flag]=='0'
            for key,bad in (('enabled',1),('patch_sha256','0'*64),
                            ('baseline_sources_sha256',{}),('patched_sources_sha256',{})):
                saved=diagnostic[key];diagnostic[key]=bad
                depth_refuses(lambda:prepare.launch_environment(historical,runtime));diagnostic[key]=saved
            for map_key in ('baseline_sources_sha256','patched_sources_sha256'):
                source_key=next(iter(diagnostic[map_key]));saved=diagnostic[map_key][source_key]
                diagnostic[map_key][source_key]='0'*64
                depth_refuses(lambda:prepare.launch_environment(historical,runtime))
                diagnostic[map_key][source_key]=saved
            diagnostic['unexpected']=True
            depth_refuses(lambda:prepare.launch_environment(historical,runtime));diagnostic.pop('unexpected')
            for key,bad in (('schema','wrong'),('status','FAILED'),('candidate_runtime','wrong'),
                            ('baseline_runtime','wrong')):
                saved=proof[key];proof[key]=bad
                depth_refuses(lambda:prepare.cache_depth_binding(runtime,proof));proof[key]=saved
            for owner in (runtime,proof):
                saved=owner.pop('cache_depth_diagnostic')
                depth_refuses(lambda:prepare.launch_environment(historical,runtime))
                owner['cache_depth_diagnostic']=saved
            # Actual sources() body: only source readers/qualifier readbacks
            # are fake. All schemas, optional fields and pin counts execute.
            stage={'bindings':{'stage_receipt':None,'runtime':'CPU-candidate','launcher':'CPU-launcher',
                'runtime_build_receipt':{'path':'CPU-runtime','sha256':'a'*64},
                'launcher_build_receipt':{'path':'CPU-launcher','sha256':'b'*64}}}
            bound_runtime={**runtime,'schema':'GLM53_NSR2_FORCED_REFERENCE_ROOT_BUILD_ACTUAL_V1',
                'status':'PASS_CPU_NIX_BUILD_AND_EXACT_NSR2_PACKAGE_CLOSURE','actual_tool_exit':0,
                'production_baseline':profile['baseline_runtime']}
            launcher={'schema':'GLM53_NSR2_DIAGNOSTIC_LAUNCHER_ROOT_BUILD_ACTUAL_V1',
                'status':'PASS_CPU_NIX_LAUNCHER_BUILD_AND_SOURCE_GATE','actual_tool_exit':0,
                'runtime':'CPU-candidate','launcher':'CPU-launcher',
                'runtime_build_receipt':stage['bindings']['runtime_build_receipt'],
                'launcher_source':{'path':'CPU-launcher-source','sha256':'c'*64}}
            evidence={'status':'CPU-QUALIFIER','file_pins':{}}
            adapter=N(contract=lambda:{'production_baseline':profile['baseline_runtime']})
            reader=N(qualify=lambda *_:evidence)
            original_read=prepare.read
            def fixture_read(path):
                return stage if path==prepare.PLAN else original_read(path)
            def fixture_pinned(row):
                return {'CPU-runtime':bound_runtime,'CPU-launcher':launcher,
                        'CPU-launcher-source':evidence,'CPU-proof':proof}[row['path']]
            def fixture_load(path,_):
                assert path in (prepare.REFERENCE/'bridge-rebinding.py',prepare.LAUNCH/'launcher-source.py')
                return adapter if path.parent==prepare.REFERENCE else reader
            counts=[]
            with patch.object(prepare,'load',fixture_load),patch.object(prepare,'read',fixture_read), \
                 patch.object(prepare,'pinned',fixture_pinned):
                for has_admission,has_checkpoint,has_depth in (
                    (False,False,False),(True,False,False),(False,True,False),(True,True,False),
                    (False,False,True),(True,False,True),(False,True,True),(True,True,True)):
                    for field,value,enabled in (('admission_fix',admission,has_admission),
                                                ('checkpoint_grid_fix',checkpoint,has_checkpoint),
                                                ('cache_depth_diagnostic',diagnostic,has_depth)):
                        for owner in (bound_runtime,proof):
                            if enabled:owner[field]=value
                            else:owner.pop(field,None)
                    count=36+int(has_admission)+int(has_checkpoint)+3*int(has_depth)
                    evidence['file_pins']={f'CPU-pin-{i}':'d'*64 for i in range(count-1)}
                    assert len(prepare.sources()[3])==count
                    actual_env=prepare.launch_environment(historical,bound_runtime)
                    expected_env,expected_removed = ((clean,removed) if has_admission else (historical,{}))
                    if has_depth:
                        expected_env=dict(expected_env,**{diagnostic_flag:'1'})
                        expected_removed={key:value for key,value in expected_removed.items() if key!=diagnostic_flag}
                    assert actual_env == (expected_env,expected_removed)
                    counts.append({'admission':has_admission,'checkpoint':has_checkpoint,
                                   'cache_depth_diagnostic':has_depth,'stage_pins':count})
                for owner in (bound_runtime,proof):
                    saved=owner.pop('checkpoint_grid_fix')
                    checkpoint_refuses(prepare.sources);owner['checkpoint_grid_fix']=saved
                saved=bound_runtime['checkpoint_grid_fix']
                bound_runtime['checkpoint_grid_fix']=dict(checkpoint,patch_sha256='e'*64)
                checkpoint_refuses(prepare.sources);bound_runtime['checkpoint_grid_fix']=saved
                saved=checkpoint['original0039_intent_sha256'];checkpoint['original0039_intent_sha256']='f'*64
                checkpoint_refuses(prepare.sources);checkpoint['original0039_intent_sha256']=saved
                for owner in (bound_runtime,proof):
                    saved=owner.pop('cache_depth_diagnostic')
                    depth_refuses(prepare.sources);owner['cache_depth_diagnostic']=saved
                saved=bound_runtime['cache_depth_diagnostic']
                bound_runtime['cache_depth_diagnostic']=dict(diagnostic,patch_sha256='e'*64)
                depth_refuses(prepare.sources);bound_runtime['cache_depth_diagnostic']=saved
                evidence['file_pins'].pop('CPU-pin-0')
                try:prepare.sources()
                except ValueError as error:assert str(error)=='WRONG_STAGE_PIN_COUNT'
                else:raise AssertionError('WRONG_OPTIONAL_PIN_COUNT_ACCEPTED')
            assert set(historical)-set(clean)==prepare.UNSUPPORTED_NSR2_ENV
        # Resolve registry-derived names and generic boolean/integer helper
        # callers as well as literals. No serving/native module is imported.
        trees = {}
        for path in baseline.rglob('*.py'):
            with warnings.catch_warnings():
                warnings.simplefilter('ignore', SyntaxWarning)
                trees[str(path.relative_to(baseline))] = ast.parse(path.read_text())
        strings = {node.value for tree in trees.values() for node in ast.walk(tree)
                   if isinstance(node, ast.Constant) and isinstance(node.value,str)}
        assert not any(any(name in value for name in prepare.UNSUPPORTED_NSR2_ENV) for value in strings)
        env_tree = trees['srt/environ.py']
        env_class = next(node for node in env_tree.body if isinstance(node,ast.ClassDef) and node.name=='Envs')
        fields = sorted({target.id for node in env_class.body if isinstance(node,ast.Assign)
                         for target in node.targets if isinstance(target,ast.Name)})
        env_field = next(node for node in env_tree.body if isinstance(node,ast.ClassDef) and node.name=='EnvField')
        methods = [node for node in env_field.body if isinstance(node,ast.FunctionDef)
                   and node.name in ('__set_name__','get')]
        actual_reads = []
        space = {'os':N(getenv=lambda name:actual_reads.append(name)), 'EnvField':N(_allow_set_name=True)}
        header = ast.ImportFrom(module='__future__',names=[ast.alias(name='annotations')],level=0)
        exec(compile(ast.fix_missing_locations(ast.Module(body=[header,*methods],type_ignores=[])),
                     str(baseline/'srt/environ.py'),'exec'),space)
        for name in fields:
            field = N(_set_to_none=False,_resolve_default=lambda:False)
            space['__set_name__'](field,None,name); space['get'](field)
        assert actual_reads == fields and prepare.UNSUPPORTED_NSR2_ENV.isdisjoint(fields)
        helper_calls = 0; dynamic_calls = []
        for name, tree in trees.items():
            if not name.startswith(('srt/','kernels/')): continue
            for node in ast.walk(tree):
                if isinstance(node,ast.Call) and isinstance(node.func,(ast.Name,ast.Attribute)):
                    called = node.func.id if isinstance(node.func,ast.Name) else node.func.attr
                    if called in ('get_bool_env_var','get_int_env_var','_env_enabled','_get_env'):
                        if node.args and isinstance(node.args[0],ast.Constant) and isinstance(node.args[0].value,str):
                            assert node.args[0].value not in prepare.UNSUPPORTED_NSR2_ENV
                            helper_calls += 1
                        else:
                            dynamic_calls.append((name,ast.unparse(node)))
        assert dynamic_calls == [('srt/managers/scheduler.py','get_int_env_var(env_var, default_size)')]
        # Execute the actual backend-key selector for every branch, including
        # its disabled path. Its variable key is not an arbitrary GLM knob.
        selector = next(node for node in ast.walk(trees['srt/managers/scheduler.py'])
                        if isinstance(node,ast.FunctionDef) and node.name=='init_deterministic_inference_config')
        backend_keys=[]; deterministic=N(enable_deterministic_inference=True)
        scope={'get_exec':lambda:N(deterministic=deterministic),
               'get_int_env_var':lambda name,default:backend_keys.append(name) or default}
        exec(compile(ast.fix_missing_locations(ast.Module(body=[selector],type_ignores=[])),
                     str(baseline/'srt/managers/scheduler.py'),'exec'),scope)
        for backend in ('flashinfer','triton','other'):
            scope['attention_backends']=lambda:(backend,None)
            scope['init_deterministic_inference_config'](N())
        deterministic.enable_deterministic_inference=False
        scope['init_deterministic_inference_config'](N())
        assert backend_keys == ['SGLANG_FLASHINFER_PREFILL_SPLIT_TILE_SIZE',
                                'SGLANG_TRITON_PREFILL_TRUNCATION_ALIGN_SIZE']
        assert prepare.UNSUPPORTED_NSR2_ENV.isdisjoint(backend_keys)
        dumper = trees['srt/debug_utils/dumper.py']
        prefix = next(node for node in ast.walk(dumper) if isinstance(node,ast.FunctionDef)
                      and node.name=='_env_prefix' and any(isinstance(n,ast.Return) and
                      isinstance(n.value,ast.Constant) and n.value.value=='DUMPER_' for n in node.body))
        prefix.decorator_list=[]
        scope={}; exec(compile(ast.fix_missing_locations(ast.Module(body=[prefix],type_ignores=[])),
                              str(baseline/'srt/debug_utils/dumper.py'),'exec'),scope)
        assert scope['_env_prefix'](None)=='DUMPER_'
        resolution = {'scope':'Pinned NSR2 standard serving sources; no arbitrary external hooks.',
            'python_sources_parsed':len(trees), 'descriptor_actual_key_reads':len(actual_reads),
            'constant_key_helper_calls':helper_calls, 'dynamic_backend_actual_key_reads':backend_keys,
            'dynamic_dumper_prefix':'DUMPER_',
            'removed_values':removed,
            'source_sha256':{name:prepare.sha(baseline/name) for name in
                ('srt/environ.py','srt/utils/common.py','srt/managers/scheduler.py',
                 'srt/debug_utils/dumper.py','kernels/kernel_api_logging.py')}}
        observer = observer_controls(prepare,historical)
    result = {'schema': 'GLM53_NSR2_FRESH_BRIDGE_PATH_CPU_V2',
              'status': 'PASS_ACTUAL_ENTRY_PATH_MATCHED_NAMESPACE_AND_SUPPORTED_ENV',
              'groups': ['actual driver and default outer bodies resolve sibling binding with fake handles',
                         'original path mistake reproduced; corrected path exact',
                         'exact two metadata substitutions and actual fresh outer output/checks paths',
                         'new package resolves its own sibling binding and matched bundle/output paths',
                         'default environment unchanged; exact22 removal and supported-value preservation only with proven admission',
                         'actual sources body binds optional checkpoint pins and36/37/38 counts; missing/mismatch refusals',
                         'actual sources binds optional0060 exact proof and+3 pins; only proven diagnostic retains flag1',
                         'actual observer root/installed source chain, upstream policy scope and exact stage union; fake future-launcher refusals',
                         'actual descriptor key resolution, constant-key helper callers and dynamic debug prefix'],
              'optional_variant_stage_pin_counts':counts,
              'environment_source_resolution':resolution,
              'kda_observer_CPU_chain':observer,
              'source_sha256': {name: prepare.sha(HERE/name) for name in ('prepare.py','test-entry-path-v2.py')},
              'no_bundle_generation_or_child_lease_network_model_calls': True}
    with args.out.open('x') as stream:
        json.dump(result, stream, sort_keys=True, indent=2); stream.write('\n')
    print(json.dumps({'status': result['status'], 'sha256': prepare.sha(args.out)}))


if __name__ == '__main__':
    main()
