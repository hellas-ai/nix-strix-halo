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
from types import ModuleType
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


def wmma_flag_preparation(module):
    """Actual common package/stage inputs; no fresh bundle or live operations."""
    import io
    import subprocess
    from contextlib import redirect_stdout
    baseline_commit = '1e6f841982b9428ffd8725502ae791815a285d29'
    relative = str((HERE / 'prepare.py').relative_to(HERE.parents[3]))
    original_source = subprocess.check_output(['git', 'show', baseline_commit + ':' + relative],
                                             cwd=HERE.parents[3], text=True)
    assert hashlib.sha256(original_source.encode()).hexdigest() == \
        '413877f34f81d31c07337ee10c8ae9d7e9237a45900a75d55a6e9bc6259926ec'
    original = ModuleType('immutable_pre_flag_selection'); original.__file__ = str(HERE / 'prepare.py')
    exec(compile(original_source, original.__file__, 'exec'), original.__dict__)
    # The optional envelope has its own baseline/AST controls below. Only
    # normalize the necessary current adapter source-pin substitution here.
    current_source = (HERE / 'prepare.py').read_text()
    adapter_pin = module.sha(module.REFERENCE / 'bridge-rebinding.py')
    before, after = ast.parse(original_source), ast.parse(current_source.replace(adapter_pin,
        'ba919a5995388d0ede671092c8719a82b71f4ecc75caa179833bcec096e22515'))
    defs = lambda tree: {n.name: ast.dump(n, include_attributes=False) for n in tree.body
                         if isinstance(n, (ast.FunctionDef, ast.ClassDef))}
    old_defs, new_defs = defs(before), defs(after)
    changed = {name for name in old_defs if old_defs[name] != new_defs[name]}
    assert changed == {'sources','launch_environment','prepare','main','stage_receipt'}
    assert set(new_defs) - set(old_defs) == {'moe_wmma_preparation','mhc_prefill_binding','mhc_prefill_preparation'}
    path = module.G / 'codex/nsr2-cache-depth-bridge-root/nsr2-moe-wmma-stage-plan-v2.json'
    raw = module.G / 'runs/codex-nsr2-moe-wmma-runtime-stage-v1/result.json'
    plan_pin = '4cd069a3329e5df3dbbe59b818ef1f21210b3856bfbc85b4fdf1346acdea8b37'
    raw_pin = 'd88a041d71826eaabdb5247340bf2321896fa9bd7699dbc88ad94825a04f6e6d'
    assert module.sha(path) == plan_pin and module.sha(raw) == raw_pin
    with patch.object(module, 'PLAN', path), patch.object(original, 'PLAN', path):
        adapter, plan, stage, pins, runtime = module.sources()
        assert len(pins) == 40 and 'moe_wmma' not in stage
        expected = module.read(Path(plan['historical_bundle']) / 'expected-env.json')['plain']
        assert module.launch_environment(expected, runtime, stage) == \
               original.launch_environment(expected, runtime, stage)
        assert module.launch_environment(expected, runtime, stage)[0]['SGLANG_GLM53_MOE_WMMA'] == '0'
        for flag in ('0', '1'):
            legacy = dict(stage, moe_wmma={'runtime_flag': flag})
            assert module.launch_environment(expected, runtime, legacy) == \
                   original.launch_environment(expected, runtime, legacy)
            selected = module.moe_wmma_preparation(runtime, stage, flag)
            actual, _ = module.launch_environment(expected, runtime, stage, moe_wmma=flag)
            assert actual['SGLANG_GLM53_MOE_WMMA'] == flag and selected == {
                'schema': 'GLM53_NSR2_MOE_WMMA_PREPARATION_SELECTION_V1', 'runtime_flag': flag,
                'runtime': runtime['runtime'],
                'construction_correspondence': runtime['construction_correspondence'],
                'stage_plan_sha256': plan_pin}
            assert module.stage_receipt(raw, raw_pin, stage, pins) == {'path':str(raw),'sha256':raw_pin}
            # Run the actual prepare prefix through the write barrier. Source,
            # stage and marker construction run; no namespace is created.
            fresh_plan = deepcopy(plan)
            with patch.object(module, 'sources', return_value=(adapter, fresh_plan, stage, pins, runtime)), \
                 patch.object(module.os.path, 'lexists', return_value=False):
                try:
                    module.prepare(raw, raw_pin, moe_wmma=flag)
                except AssertionError as error:
                    assert str(error) == 'CHILD_LEASE_NETWORK_OR_PREPARATION_FORBIDDEN'
                else:
                    raise AssertionError('BUNDLE_WRITE_BARRIER_NOT_REACHED')
            assert fresh_plan['moe_wmma_preparation'] == selected
            # The existing adapter accepts the fresh marker without changing
            # any reviewed source, threshold or completed stage reference.
            source_plan = deepcopy(plan); source_plan['moe_wmma_preparation'] = selected
            source_plan_path = Path('/CPU-only-quality-source-plan.json')
            old_read = Path.read_bytes
            def read_plan(actual):
                return json.dumps(source_plan).encode() if actual == source_plan_path else old_read(actual)
            with patch.object(Path, 'read_bytes', read_plan):
                assert adapter.contract(source_plan_path) == source_plan
            environment_readback(plan, actual)
            with patch.object(module, 'sources', return_value=(adapter, plan, stage, pins, runtime)), \
                 patch.object(sys, 'argv', ['prepare.py', '--moe-wmma', flag]), \
                 redirect_stdout(stream := io.StringIO()):
                module.main()
            assert json.loads(stream.getvalue())['moe_wmma_preparation'] == selected
        # None keeps the exact old no-argument source-plan stdout.
        outputs = []
        for m in (original, module):
            with patch.object(m, 'sources', return_value=(adapter, plan, stage, pins, runtime)), \
                 patch.object(sys, 'argv', ['prepare.py']), redirect_stdout(stream := io.StringIO()):
                m.main()
            outputs.append(stream.getvalue())
        assert outputs[0] == outputs[1]
        for bad in (True, False, 0, 1, '', '2', 'true', [], {}):
            refused(lambda:module.moe_wmma_preparation(runtime, stage, bad), 'MOE_WMMA_RUNTIME_FLAG')
            with patch.object(module, 'sources', side_effect=AssertionError('SOURCES_BEFORE_VALIDATION')):
                refused(lambda:module.prepare(raw, raw_pin, moe_wmma=bad), 'MOE_WMMA_RUNTIME_FLAG')
        wrong_runtime = deepcopy(runtime); wrong_runtime['runtime'] = '/wrong-runtime'
        refused(lambda:module.moe_wmma_preparation(wrong_runtime, stage, '1'),
                'MOE_WMMA_PREPARATION_RUNTIME_CHANGED')
        wrong = deepcopy(runtime); wrong['moe_wmma']['patch_sha256'] = '0'*64
        refused(lambda:module.moe_wmma_preparation(wrong, stage, '1'), 'MOE_WMMA_VARIANT_NOT_BOUND')
        refused(lambda:module.moe_wmma_preparation(runtime, dict(stage, moe_wmma={'runtime_flag':'0'}), '1'),
                'MOE_WMMA_PREPARATION_CONFLICT')
        proof = module.pinned(runtime['construction_correspondence']); proof.pop('moe_wmma')
        plain = {k:v for k,v in runtime.items() if k != 'moe_wmma'}
        with patch.object(module, 'pinned', return_value=proof):
            refused(lambda:module.moe_wmma_preparation(plain, stage, '0'), 'MOE_WMMA_VARIANT_NOT_BOUND')
    assert module.sha(path) == plan_pin and module.sha(raw) == raw_pin
    return {'baseline_commit':baseline_commit,'baseline_prepare_sha256':hashlib.sha256(original_source.encode()).hexdigest(),
            'actual_stage_plan':{'path':str(path),'sha256':plan_pin},
            'actual_stage_result':{'path':str(raw),'sha256':raw_pin},
            'package_and_launcher_source_gate':True,'same40_source_pins_for_both_flags':True,
            'explicit0_and1_reuse_unchanged_completed_stage':True,'adapter_contract_marker_accepted':True,
            'actual_CLI_source_plan_selects_both_flags':True,
            'actual_prepare_prefix_marker_before_write_barrier':True,'actual_scheduler_readback_body_exercised':True,
            'default_environment_and_stdout_equal_immutable_baseline':True,
            'unchanged_functions':sorted(set(old_defs)-changed),'changed_functions':sorted(changed),
            'bad_flag_missing_or_changed_proof_runtime_and_conflict_refused':True,
            'historical_full_test_not_rerun':'Existing stale original-builder refusal remains separate.',
            'bundle_preparation_or_live_model_actions':False,'local_git_source_reads':1}


def environment_readback(plan, expected):
    """Execute the existing remote environment body against CPU proc fixtures."""
    import io
    import subprocess
    from contextlib import redirect_stdout
    path = Path(plan['historical_bundle']) / 'src/lib/bench/glm53-quality-arm.py'
    tree = ast.parse(path.read_text())
    method = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'configuration')
    code = next(n.value for n in ast.walk(method) if isinstance(n, ast.Constant)
                and isinstance(n.value, str) and "bad=[key for key,value in expected.items()" in n.value)
    fake = {'/sys/fs/cgroup/CPU/cgroup.procs':'123', '/proc/123/stat':'123 (CPU) '+' '.join(['0']*19+['456']),
            '/proc/123/task/123/comm':'CPU'}
    old_text, old_bytes, old_rglob, old_iterdir = Path.read_text, Path.read_bytes, Path.rglob, Path.iterdir
    def text(p, *a, **k): return fake[str(p)] if str(p) in fake else old_text(p,*a,**k)
    def bytes_(p):
        if str(p) == '/proc/123/cmdline': return b'sglang::scheduler_TP0\0'
        if str(p) == '/proc/123/environ': return '\0'.join(k+'='+v for k,v in observed.items()).encode()
        return old_bytes(p)
    def rglob(p, pattern):
        return iter([Path('/sys/fs/cgroup/CPU/cgroup.procs')]) if str(p)=='/sys/fs/cgroup/CPU' else old_rglob(p,pattern)
    def iterdir(p): return iter([Path('/proc/123/task/123')]) if str(p)=='/proc/123/task' else old_iterdir(p)
    code = code.replace('EXPECTED', repr(expected)).replace('RANK', '0')
    with patch.object(Path,'read_text',text), patch.object(Path,'read_bytes',bytes_), \
         patch.object(Path,'rglob',rglob), patch.object(Path,'iterdir',iterdir), \
         patch.object(subprocess,'check_output',return_value='/CPU'):
        observed = dict(expected)
        with redirect_stdout(stream := io.StringIO()): exec(compile(code,'<actual-readback-CPU>','exec'),{})
        result = json.loads(stream.getvalue())
        assert result['environment_matches'] is True and 'SGLANG_GLM53_MOE_WMMA' in result['matched_keys']
        observed['SGLANG_GLM53_MOE_WMMA'] = '1' if expected['SGLANG_GLM53_MOE_WMMA']=='0' else '0'
        try: exec(compile(code,'<actual-readback-CPU>','exec'),{})
        except AssertionError as error: assert str(error)=='Whitelisted environment mismatch keys: SGLANG_GLM53_MOE_WMMA'
        else: raise AssertionError('WRONG_READBACK_FLAG_ACCEPTED')


def current_envelope_preparation(module):
    import io
    import subprocess
    from contextlib import redirect_stdout
    baseline_commit='789f669d77071477a12abccf8a461987cec3f846'
    relative=str((HERE/'prepare.py').relative_to(HERE.parents[3]))
    source=subprocess.check_output(['git','show',baseline_commit+':'+relative],
                                   cwd=HERE.parents[3],text=True)
    assert hashlib.sha256(source.encode()).hexdigest()=='8ee85b95f0400dc562f70e8a23768702bde2d00d181d5fd649d9dc5181078fcb'
    original=ModuleType('immutable_pre_current_envelope');original.__file__=str(HERE/'prepare.py')
    exec(compile(source,original.__file__,'exec'),original.__dict__)
    defs=lambda s:{n.name:ast.dump(n,include_attributes=False) for n in ast.parse(s).body if isinstance(n,ast.FunctionDef)}
    old_defs,new_defs=defs(source),defs((HERE/'prepare.py').read_text())
    assert set(new_defs)-set(old_defs)=={'mhc_prefill_binding','mhc_prefill_preparation'}
    changed={name for name in old_defs if old_defs[name]!=new_defs[name]}
    assert changed=={'sources','launch_environment','prepare','main','stage_receipt'}
    # Focused mHC controls compare every closure predicate outside the explicit stage-source allowlist.
    path=module.G/'codex/nsr2-cache-depth-bridge-root/nsr2-moe-wmma-stage-plan-v2.json'
    raw=module.G/'runs/codex-nsr2-moe-wmma-runtime-stage-v1/result.json'
    stage_pin='4cd069a3329e5df3dbbe59b818ef1f21210b3856bfbc85b4fdf1346acdea8b37'
    raw_pin='d88a041d71826eaabdb5247340bf2321896fa9bd7699dbc88ad94825a04f6e6d'
    assert module.sha(path)==stage_pin and module.sha(raw)==raw_pin
    with patch.object(module,'PLAN',path),patch.object(original,'PLAN',path):
        adapter,plan,stage,pins,runtime=module.sources()
        expected=module.read(Path(plan['historical_bundle'])/'expected-env.json')['plain']
        assert module.launch_environment(expected,runtime,stage)==original.launch_environment(expected,runtime,stage)
        marker=adapter.quality_envelope_selection(plan,'current-nsr2')
        outputs=[]
        for m in (original,module):
            with patch.object(m,'sources',return_value=(adapter,plan,stage,pins,runtime)), \
                 patch.object(sys,'argv',['prepare.py']),redirect_stdout(stream:=io.StringIO()):
                m.main()
            outputs.append(stream.getvalue())
        assert outputs[0]==outputs[1]
        for flag in ('0','1'):
            actual,_=module.launch_environment(expected,runtime,stage,moe_wmma=flag,quality_envelope='current-nsr2')
            prior,_=original.launch_environment(expected,runtime,stage,moe_wmma=flag)
            assert {k:v for k,v in actual.items() if k not in marker['launch_environment']}== \
                   {k:v for k,v in prior.items() if k not in marker['launch_environment']}
            assert all(actual[k]==v for k,v in marker['launch_environment'].items())
            assert actual['SGLANG_GLM53_MOE_WMMA']==flag
            assert module.stage_receipt(raw,raw_pin,stage,pins)=={'path':str(raw),'sha256':raw_pin}
            fresh=deepcopy(plan)
            with patch.object(module,'sources',return_value=(adapter,fresh,stage,pins,runtime)), \
                 patch.object(module.os.path,'lexists',return_value=False):
                try:module.prepare(raw,raw_pin,moe_wmma=flag,quality_envelope='current-nsr2')
                except AssertionError as e:assert str(e)=='CHILD_LEASE_NETWORK_OR_PREPARATION_FORBIDDEN'
                else:raise AssertionError('BUNDLE_WRITE_BARRIER_NOT_REACHED')
            assert fresh['quality_envelope']==marker
            assert fresh['bindings']['stage_receipt']=={'path':str(raw),'sha256':raw_pin}
            assert fresh['configuration']['graph_bs_decode']==[1,2,4]
            # Actual downstream contract validates the sealed marker; this is
            # an in-memory source-plan fixture, not a prepared bundle receipt.
            virtual=Path('/CPU-current-envelope-plan.json');read_bytes=Path.read_bytes
            def bytes_(p):return json.dumps(fresh).encode() if p==virtual else read_bytes(p)
            with patch.object(Path,'read_bytes',bytes_):
                assert adapter.contract(virtual)==fresh
            environment_readback(plan,actual)
        with patch.object(module,'sources',return_value=(adapter,plan,stage,pins,runtime)), \
             patch.object(sys,'argv',['prepare.py','--quality-envelope','current-nsr2']), \
             redirect_stdout(stream:=io.StringIO()):module.main()
        assert json.loads(stream.getvalue())['quality_envelope']==marker
        for bad in (True,False,1,'','other',[],{}):
            with patch.object(module,'sources',side_effect=AssertionError('SOURCES_BEFORE_VALIDATION')):
                refused(lambda:module.prepare(raw,raw_pin,quality_envelope=bad),'QUALITY_ENVELOPE_SELECTION')
            refused(lambda:module.launch_environment(expected,runtime,stage,quality_envelope=bad),'QUALITY_ENVELOPE_SELECTION')
    assert module.sha(path)==stage_pin and module.sha(raw)==raw_pin
    return {'baseline_commit':baseline_commit,'baseline_prepare_sha256':hashlib.sha256(source.encode()).hexdigest(),
            'actual_stage_plan':{'path':str(path),'sha256':stage_pin},
            'actual_stage_result':{'path':str(raw),'sha256':raw_pin},
            'default_environment_and_stdout_equal_immutable_baseline':True,
            'both_WMMA_flags_retain_same_completed_stage_and_all_other_env':True,
            'actual_prepare_marker_before_write_barrier_and_adapter_contract':True,
            'actual_scheduler_env_body_exercised':True,'actual_CLI_source_plan_selection':True,
            'invalid_constructor_refused_before_sources_or_writes':True,
            'unchanged_functions':sorted(set(old_defs)-changed),'changed_functions':sorted(changed),
            'completed_stage_closure_predicates_AST_unchanged_outside_source_allowlist':True,
            'private_bundle_preparation_and_live_actions':False,'local_git_source_reads':1}


def shared_reference_preparation(module):
    """Actual closed evidence and constructor/CLI barriers; no bundle writes."""
    import io
    import subprocess
    from contextlib import redirect_stdout
    relative = str((HERE/'prepare.py').relative_to(HERE.parents[3]))
    baseline = subprocess.check_output(['git','show','131d7820:'+relative],cwd=HERE.parents[3],text=True)
    assert hashlib.sha256(baseline.encode()).hexdigest() == '7c13ea9775e2ac1fb0dd94ad8d080c56f167302af184c2e643e8ffe04c03083d'
    original=ModuleType('pre_shared_reference_preparation');original.__file__=str(HERE/'prepare.py')
    exec(compile(baseline,original.__file__,'exec'),original.__dict__)
    actual=(HERE/'prepare.py').read_text().replace(module.sha(module.REFERENCE/'bridge-rebinding.py'),
        'ecb6af7efc8a4d62bc07ff31c1b5ab6e6b81cd396031e9abf5d0763fb57cdc43')
    defs=lambda text:{n.name:ast.dump(n,include_attributes=False) for n in ast.parse(text).body
                     if isinstance(n,(ast.FunctionDef,ast.ClassDef))}
    before,after=defs(baseline),defs(actual)
    assert set(after)-set(before)=={'mhc_prefill_binding','mhc_prefill_preparation'}
    assert {n for n in before if before[n]!=after[n]}=={'sources','launch_environment','prepare','main','stage_receipt'}
    stage_path=module.G/'codex/nsr2-cache-depth-bridge-root/nsr2-moe-wmma-stage-plan-v2.json'
    stage_result=module.G/'runs/codex-nsr2-moe-wmma-runtime-stage-v1/result.json'
    stage_pin='d88a041d71826eaabdb5247340bf2321896fa9bd7699dbc88ad94825a04f6e6d'
    reference=HERE.parents[1]/'results/glm53-nsr2-moe-wmma-quality-original-ordinary-seal-actual-v3.json'
    reference_pin='c400246e66df4e5baa8193f3aa1f07b2ec55be80dcfbf6ee87ff8801b0a8be0b'
    with patch.object(module,'sources',side_effect=AssertionError('SOURCE_OR_WRITE_BARRIER')):
        for kwargs in ({'ordinary_prefix_reference':reference},
                       {'ordinary_prefix_reference_sha256':reference_pin}):
            refused(lambda:module.prepare(None,None,**kwargs),'SHARED_REFERENCE_ALL_OR_NONE')
        for argv in (['prepare.py','--ordinary-prefix-reference',str(reference)],
                     ['prepare.py','--ordinary-prefix-reference-sha256',reference_pin]):
            with patch.object(sys,'argv',argv):
                refused(module.main,'SHARED_REFERENCE_ALL_OR_NONE')
    with patch.object(module,'PLAN',stage_path):
        adapter,plan,stage,pins,runtime=module.sources()
        assert len(pins)==40 and module.sha(stage_result)==stage_pin
        before_stage=stage_path.read_bytes(),stage_result.read_bytes()
        for flag in ('0','1'):
            copied_plan=deepcopy(plan)
            with patch.object(module,'sources',return_value=(adapter,copied_plan,stage,pins,runtime)), \
                 patch.object(module.os.path,'lexists',return_value=False):
                try:
                    module.prepare(stage_result,stage_pin,moe_wmma=flag,quality_envelope='current-nsr2',
                        ordinary_prefix_reference=reference,ordinary_prefix_reference_sha256=reference_pin)
                except AssertionError as error:
                    assert str(error)=='CHILD_LEASE_NETWORK_OR_PREPARATION_FORBIDDEN'
                else: raise AssertionError('MISSING_BUNDLE_WRITE_BARRIER')
            assert copied_plan['moe_wmma_preparation']['runtime_flag']==flag
            assert copied_plan['bindings']['stage_receipt']=={'path':str(stage_result),'sha256':stage_pin}
            assert copied_plan['quality_envelope']==adapter.quality_envelope_selection(plan,'current-nsr2')
        with patch.object(module,'sources',return_value=(adapter,deepcopy(plan),stage,pins,runtime)):
            refused(lambda:module.prepare(stage_result,stage_pin,ordinary_prefix_reference=reference,
                ordinary_prefix_reference_sha256=reference_pin),'SHARED_REFERENCE_CURRENT_ENVELOPE_REQUIRED')
            refused(lambda:module.prepare(stage_result,stage_pin,quality_envelope='current-nsr2',
                ordinary_prefix_reference=reference,ordinary_prefix_reference_sha256='0'*64),'SHARED_REFERENCE_CHANGED')
        outputs=[]
        for m in (original,module):
            with patch.object(m,'PLAN',stage_path), \
                 patch.object(m,'sources',return_value=(adapter,deepcopy(plan),stage,pins,runtime)), \
                 patch.object(sys,'argv',['prepare.py']),redirect_stdout(stream:=io.StringIO()):m.main()
            outputs.append(stream.getvalue())
        assert outputs[0]==outputs[1]
        with patch.object(module,'sources',return_value=(adapter,deepcopy(plan),stage,pins,runtime)), \
             patch.object(sys,'argv',['prepare.py','--quality-envelope','current-nsr2',
                '--ordinary-prefix-reference',str(reference),'--ordinary-prefix-reference-sha256',reference_pin]), \
             redirect_stdout(stream:=io.StringIO()):module.main()
        assert json.loads(stream.getvalue())['ordinary_prefix_reference']=={'path':str(reference),'sha256':reference_pin}
        assert before_stage==(stage_path.read_bytes(),stage_result.read_bytes())
    return {'actual_closed_reference':{'path':str(reference),'sha256':reference_pin},
        'default_stdout_exact_against_immutable131d7820':True,'stage_closure_predicates_AST_unchanged_outside_source_allowlist_and_other_functions_exact':True,
        'all_or_none_wrong_hash_and_missing_current_envelope_refuse_before_bundle_write':True,
        'actual_closed_stage_proof_unchanged_for_both_flags':True,
        'actual_constructor_prefix_and_optional_CLI_exercised':True,'campaign_bundle_generation':False,
        'network_native_lease_model_actions':0}


def mhc_prefill_preparation_controls(module):
    """Actual package pins, synthetic stage binding only; no bundle/stage claim."""
    import io
    import subprocess
    from contextlib import redirect_stdout
    relative=str((HERE/'prepare.py').relative_to(HERE.parents[3]))
    source=subprocess.check_output(['git','show','bd3e191ee7e839fa2b0cec80db9bc7d04c7b0cb0:'+relative],cwd=HERE.parents[3])
    assert hashlib.sha256(source).hexdigest()=='633060b994d546921d6d3c830a71182af3bc8b6058368eca409d6a73809bdfcc'
    original=ModuleType('immutable_pre_mhc_preparation');original.__file__=str(HERE/'prepare.py')
    exec(compile(source,original.__file__,'exec'),original.__dict__)
    definitions=lambda raw:{n.name:ast.dump(n,include_attributes=False) for n in ast.parse(raw).body if isinstance(n,ast.FunctionDef)}
    before,after=definitions(source),definitions((HERE/'prepare.py').read_bytes())
    assert set(after)-set(before)=={'mhc_prefill_binding','mhc_prefill_preparation'}
    assert {n for n in before if before[n]!=after[n]}=={'sources','launch_environment','prepare','main','stage_receipt'}
    assert before['rebinding_source']==after['rebinding_source']
    def without_stage_source_allowlist(raw):
        node=deepcopy(next(n for n in ast.parse(raw).body if isinstance(n,ast.FunctionDef) and n.name=='stage_receipt'))
        node.body=[n for n in node.body if not (isinstance(n,ast.Assign) and
            any(isinstance(target,ast.Name) and target.id=='stage_sources' for target in n.targets))
            and not (isinstance(n,ast.If) and ast.unparse(n.test)=="stage.get('kda_observer') is not None")]
        return ast.dump(node,include_attributes=False)
    assert without_stage_source_allowlist(source)==without_stage_source_allowlist((HERE/'prepare.py').read_bytes())
    runtime_path=Path('/nix/store/8j7hmswnk40m27lgc05cx4n92ffr6yz6-sglang-rocm-gfx1151-nsr2-forced-reference-admission-moe-wmma-mhc-prefill-0.5.20')
    proof_path=runtime_path/'share/nsr2-forced-reference/correspondence.json'
    assert module.sha(proof_path)=='83a0f18aa0451525b34d66848df58615c62976c6a0b78fbd59a474fd0fa4631c'
    proof=module.read(proof_path)
    runtime={'runtime':str(runtime_path),'construction_correspondence':{'path':str(proof_path),'sha256':module.sha(proof_path)},
             **{name:proof[name] for name in ('admission_fix','moe_wmma','mhc_prefill')}}
    stage={'bindings':{'runtime':str(runtime_path)}}
    stage_bytes=json.dumps(stage,sort_keys=True)
    expected={name:'1' for name in module.UNSUPPORTED_NSR2_ENV};expected['GLM_CONTEXT_LENGTH']='131072'
    off,removed=module.launch_environment(expected,runtime,stage)
    assert off['SGLANG_GLM53_MHC_PREFILL']=='0' and off['SGLANG_GLM53_MHC_TILES']=='32,32,64,4'
    assert off['SGLANG_GLM53_MOE_WMMA']=='0'
    assert set(removed)==module.UNSUPPORTED_NSR2_ENV-{'SGLANG_GLM53_MOE_WMMA','SGLANG_GLM53_MHC_PREFILL'}
    for flag in ('0','1'):
        selected=module.mhc_prefill_preparation(runtime,stage,flag)
        actual,_=module.launch_environment(dict(expected,SGLANG_GLM53_MHC_TILES='ambient-wrong'),runtime,stage,
            moe_wmma='1',mhc_prefill=flag)
        assert selected['runtime_flag']==flag and selected['tiles']=='32,32,64,4'
        assert actual['SGLANG_GLM53_MHC_PREFILL']==flag and actual['SGLANG_GLM53_MHC_TILES']=='32,32,64,4'
        assert actual['SGLANG_GLM53_MOE_WMMA']=='1' and json.dumps(stage,sort_keys=True)==stage_bytes
        legacy=dict(stage,mhc_prefill={'runtime_flag':flag,'tiles':'32,32,64,4'})
        assert module.launch_environment(expected,runtime,legacy)[0]['SGLANG_GLM53_MHC_PREFILL']==flag
    for bad in (True,False,0,1,'','true','2',[],{}):
        refused(lambda:module.mhc_prefill_preparation(runtime,stage,bad),'MHC_PREFILL_RUNTIME_FLAG')
        with patch.object(module,'sources',side_effect=AssertionError('SOURCES_BEFORE_VALIDATION')):
            refused(lambda:module.prepare(None,None,mhc_prefill=bad),'MHC_PREFILL_RUNTIME_FLAG')
    for marker in ({'runtime_flag':'1','tiles':'wrong'},{'runtime_flag':1,'tiles':'32,32,64,4'},
                   {'runtime_flag':'1','tiles':'32,32,64,4','extra':True}):
        refused(lambda:module.launch_environment(expected,runtime,dict(stage,mhc_prefill=marker)),
                'MHC_PREFILL_RUNTIME_FLAG_OR_TILES')
    wrong=deepcopy(runtime);wrong['mhc_prefill']['patch_sha256']='0'*64
    refused(lambda:module.mhc_prefill_preparation(wrong,stage,'1'),'MHC_PREFILL_VARIANT_NOT_BOUND')
    refused(lambda:module.mhc_prefill_preparation(runtime,dict(stage,bindings={'runtime':'/wrong'}),'1'),
            'MHC_PREFILL_PREPARATION_RUNTIME_CHANGED')
    refused(lambda:module.mhc_prefill_preparation(runtime,dict(stage,mhc_prefill={'runtime_flag':'0','tiles':'32,32,64,4'}),'1'),
            'MHC_PREFILL_PREPARATION_CONFLICT')
    # Compare marker-free and existing0016 policies to the immutable original.
    for path in ('/nix/store/ajv2h3162fr88r4cwp15hhfszk18g00l-sglang-rocm-gfx1151-nsr2-forced-reference-0.5.20',
                 '/nix/store/lfbvgfjnchn2vlyivb1xvsyqcmgrkcy3-sglang-rocm-gfx1151-nsr2-forced-reference-admission-moe-wmma-0.5.20'):
        row=module.read(Path(path)/'share/nsr2-forced-reference/correspondence.json')
        old_runtime={'runtime':path,'construction_correspondence':{'path':str(Path(path)/'share/nsr2-forced-reference/correspondence.json'),
            'sha256':module.sha(Path(path)/'share/nsr2-forced-reference/correspondence.json')},
            **{name:row[name] for name in ('admission_fix','moe_wmma') if name in row}}
        assert module.launch_environment(expected,old_runtime)==original.launch_environment(expected,old_runtime)
        refused(lambda:module.mhc_prefill_preparation(old_runtime,{'bindings':{'runtime':path}},'1'),
                'MHC_PREFILL_VARIANT_NOT_BOUND')
    # Source-only CLI: real proof selection, no synthetic completed-stage PASS.
    adapter=module.load(module.REFERENCE/'bridge-rebinding.py','mhc_prepare_current_adapter_CPU')
    plan=adapter.contract()
    cli_stage=dict(stage,bindings=dict(stage['bindings'],launcher='/CPU-unbuilt-launcher',stage_receipt=None))
    forbidden=lambda *a,**k:(_ for _ in ()).throw(AssertionError('BUNDLE_STAGE_CHILD_LEASE_NETWORK_FORBIDDEN'))
    for flag in ('0','1'):
        with patch.object(module,'sources',return_value=(adapter,deepcopy(plan),cli_stage,{},runtime)), \
             patch.object(Path,'mkdir',forbidden),patch.object(module.shutil,'copyfile',forbidden), \
             patch.object(sys,'argv',['prepare.py','--mhc-prefill',flag]),redirect_stdout(stream:=io.StringIO()):
            module.main()
        assert json.loads(stream.getvalue())['mhc_prefill_preparation']==module.mhc_prefill_preparation(runtime,stage,flag)
    # Exercise the actual sources()/stage.plan() entry bodies against real
    # completed package and launcher packets, never synthetic successful ones.
    root=HERE.parents[1]/'results'
    runtime_receipt=root/'glm53-nsr2-mhc-prefill-nix-build-actual-v1.json'
    launcher_receipt=root/'glm53-nsr2-mhc-prefill-launcher-build-actual-v1.json'
    runtime_pin='9a8f25ef1a0a7a9afca935e89f60e11d9e67062a477e861da2362026044f08e9'
    launcher_pin='e492c2e02c05c3b9d4d093effb86144a29aab0712f9aaf875765b58365a75152'
    assert module.sha(runtime_receipt)==runtime_pin and module.sha(launcher_receipt)==launcher_pin
    runtime_actual=module.read(runtime_receipt);launcher_actual=module.read(launcher_receipt)
    stage_plan=module.G/'codex/nsr2-cache-depth-bridge-root/nsr2-mhc-prefill-stage-plan-v2.json'
    assert module.sha(stage_plan)=='791e97a85b03c3ef2401905cc2b18f37fcfabe21abf2309fd0aa4d77ae78572c'
    bound=module.read(stage_plan)
    assert bound['bindings']['runtime_build_receipt']=={'path':str(runtime_receipt),'sha256':runtime_pin}
    assert bound['bindings']['launcher_build_receipt']=={'path':str(launcher_receipt),'sha256':launcher_pin}
    assert bound['bindings']['runtime']==str(runtime_path) and bound['bindings']['launcher']==launcher_actual['launcher']
    assert bound['bindings']['stage_receipt'] is None and 'mhc_prefill' not in bound
    stage_wrapper=module.load(HERE/'stage.py','mhc_actual_stage_wrapper_CPU')
    stage_controller=stage_wrapper.controller()
    owned=stage_controller.controller()
    old_read=module.read;stage_read=owned.read
    with patch.object(module,'PLAN',stage_plan), \
         patch.object(stage_controller,'CONTRACT',stage_plan), \
         patch.object(stage_controller,'LABEL','codex-nsr2-mhc-prefill-CPU-receipt-boundary-only'), \
         patch.object(owned,'G',Path('/CPU-no-campaign-or-live-operations')):
        actual_adapter,actual_plan,actual_stage,pins,actual_runtime=module.sources()
        actual_stage_plan=stage_controller.plan(owned,require_frozen=True)
        assert actual_runtime==runtime_actual and actual_stage['bindings']==bound['bindings']
        assert len(pins)==41 and actual_stage_plan['file_pins']==pins
        assert actual_stage_plan['runtime_build_receipt_sha256']==runtime_pin
        assert actual_stage_plan['launcher_build_receipt_sha256']==launcher_pin
        assert actual_stage_plan['whole_root_outer_bound_seconds']==1000
        assert actual_stage_plan['lease_or_child_opened'] is False
        for mutation in ('schema','runtime_type','exit_bool','status','baseline','proof_pin'):
            wrong_runtime=deepcopy(runtime_actual);wrong_proof=deepcopy(proof)
            if mutation=='schema':wrong_runtime['schema']='WRONG_BUILD_SCHEMA'
            if mutation=='runtime_type':wrong_runtime['runtime']=True
            if mutation=='exit_bool':wrong_runtime['actual_tool_exit']=False
            if mutation=='status':wrong_runtime['status']='WRONG_BUILD_STATUS'
            if mutation=='baseline':wrong_proof['baseline_runtime']='/wrong-baseline'
            if mutation=='proof_pin':wrong_runtime['construction_correspondence']['sha256']='0'*64
            def modified_read(path):
                if Path(path)==runtime_receipt:return wrong_runtime
                if Path(path)==proof_path:return wrong_proof
                return old_read(path)
            def modified_stage_read(path):
                if Path(path)==runtime_receipt:return wrong_runtime
                if Path(path)==proof_path:return wrong_proof
                return stage_read(path)
            with patch.object(module,'read',modified_read),patch.object(owned,'read',modified_stage_read):
                for check_boundary in (module.sources,lambda:stage_controller.plan(owned,require_frozen=True)):
                    try:check_boundary()
                    except (AssertionError,ValueError):pass
                    else:raise AssertionError('WRONG_ACTUAL_RECEIPT_BOUNDARY_ACCEPTED_'+mutation)
    # Pin historical source provenance explicitly; newer current bytes are
    # never reported as the old completed-stage controller or wrapper.
    old_stage=subprocess.check_output(['git','show','bd3e191ee7e839fa2b0cec80db9bc7d04c7b0cb0:'+str(
        (module.LAUNCH/'stage.py').relative_to(HERE.parents[3]))],cwd=HERE.parents[3])
    old_wrapper=subprocess.check_output(['git','show','bd3e191ee7e839fa2b0cec80db9bc7d04c7b0cb0:'+str(
        (HERE/'stage.py').relative_to(HERE.parents[3]))],cwd=HERE.parents[3])
    assert hashlib.sha256(old_stage).hexdigest()=='09e4cfdecea4706bf458d98110e9b80a6ee950caf6106a16ac824e1fed5fbee3'
    assert hashlib.sha256(old_wrapper).hexdigest()=='98e6ebd515501f701e475531d86e8db4e8c4a6a75defa84764b3e8080fee123a'
    old_stage_defs=definitions(old_stage);new_stage_defs=definitions((module.LAUNCH/'stage.py').read_bytes())
    assert old_stage_defs.keys()==new_stage_defs.keys()
    assert all(old_stage_defs[name]==new_stage_defs[name] for name in old_stage_defs if name!='plan')
    # Existing real closed observer stage remains qualified only in its marked
    # scope after the controller metadata update.
    observer_stage_receipt(module)
    return dict(actual_package_proof_sha256=module.sha(proof_path),synthetic_stage_binding_not_qualified=True,
        marker_free_and_existing_WMMA_defaults_equal_immutable_bd3=True,
        explicit_flags_same_package_fixed_tiles_and_unchanged_stage=True,
        wrong_option_proof_runtime_marker_tiles_and_uninstalled_option_refused=True,
        real_actual_sources_and_stage_plan_41pins_same_receipt_paths_checked=True,
        wrong_actual_schema_type_exit_status_baseline_and_proof_refused=True,
        stage_controller_and_owned_bodies_unchanged_except_plan_metadata=True,
        historical_stage_receipt_full_predicates_preserved=True,bundle_generation_or_live_actions=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__); parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--mhc-prefill-only',action='store_true')
    parser.add_argument('--wmma-flag-only', action='store_true')
    parser.add_argument('--quality-envelope-only', action='store_true')
    parser.add_argument('--shared-reference-only', action='store_true')
    args = parser.parse_args()
    module = load(HERE / 'prepare.py', 'nsr2_prepare_CPU')
    import fcntl
    import subprocess
    import urllib.request
    def forbidden(*args, **kwargs):
        raise AssertionError('CHILD_LEASE_NETWORK_OR_PREPARATION_FORBIDDEN')
    if args.mhc_prefill_only or args.wmma_flag_only or args.quality_envelope_only or args.shared_reference_only:
        # Source-only git retrieval is explicitly scoped; all campaign child,
        # write, network and lease operations below remain prohibited.
        original_popen = subprocess.Popen
        def source_popen(argv, *a, **k):
            assert argv[:2] == ['git','show'] and len(argv) == 3
            return original_popen(argv,*a,**k)
        with patch.object(subprocess, 'Popen', source_popen), patch.object(fcntl, 'flock', forbidden), \
             patch.object(urllib.request, 'urlopen', forbidden), patch.object(module.shutil, 'copyfile', forbidden), \
             patch.object(Path, 'mkdir', forbidden):
            result = (mhc_prefill_preparation_controls(module) if args.mhc_prefill_only else
                      shared_reference_preparation(module) if args.shared_reference_only else
                      current_envelope_preparation(module) if args.quality_envelope_only else wmma_flag_preparation(module))
        if args.mhc_prefill_only:
            value=dict(schema='GLM53_NSR2_MHC_PREFILL_PREPARATION_SOURCE_CPU_V1',status='PASS_SOURCE_CPU_ONLY',
                source_sha256={name:module.sha(HERE/name) for name in ('prepare.py','test-source.py')},checks=result,
                private_fixture_generation_performed=False,quality_or_performance_qualification=False)
            with args.out.open('x') as stream:json.dump(value,stream,sort_keys=True,indent=2);stream.write('\n')
            print(json.dumps({'status':value['status'],'sha256':module.sha(args.out)}));return
        if args.shared_reference_only:
            value={'schema':'GLM53_NSR2_SHARED_ORDINARY_REFERENCE_PREPARATION_CPU_V1',
                'status':'PASS_CLOSED_REFERENCE_SELECTION_AND_PRE_WRITE_REFUSALS_CPU_ONLY',
                'source_sha256':{name:module.sha(HERE/name) for name in ('prepare.py','test-source.py')},
                'checks':result,'private_fixture_generation_performed':False,'quality_or_performance_qualification':False}
            with args.out.open('x') as stream:
                json.dump(value,stream,sort_keys=True,indent=2);stream.write('\n')
            print(json.dumps({'status':value['status'],'sha256':module.sha(args.out)}));return
        value = {'schema':('GLM53_NSR2_CURRENT_QUALITY_ENVELOPE_PREPARATION_CPU_V1' if args.quality_envelope_only
                          else 'GLM53_NSR2_MOE_WMMA_FLAG_PREPARATION_CPU_V1'),
                 'status':('PASS_CURRENT_ENVELOPE_SOURCE_SELECTION_AND_UNCHANGED_STAGE_CPU_ONLY' if args.quality_envelope_only
                           else 'PASS_SOURCE_FLAG_SELECTION_AND_UNCHANGED_STAGE_CPU_ONLY'),
                 'source_sha256':{name:module.sha(HERE/name) for name in ('prepare.py','test-source.py')},
                 'checks':result,'private_fixture_generation_performed':False,
                 'quality_or_performance_qualification':False}
        with args.out.open('x') as stream:
            json.dump(value,stream,sort_keys=True,indent=2);stream.write('\n')
        print(json.dumps({'status':value['status'],'sha256':module.sha(args.out)}))
        return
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
