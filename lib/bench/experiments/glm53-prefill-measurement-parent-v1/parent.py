#!/usr/bin/env python3
"""One NSR2 cold OMP prefill, existing metrics and reviewed restoration.

Default local plan only; root binds actual current-runtime scope before --run.
Owned/EX/removal/restoration come from the completed OMP parent.
"""
import argparse
import ast
import inspect
import os
import stat
import hashlib
import importlib.util
import json
import re
import shlex
import shutil
import signal
import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True
G = Path('/mnt/Home/src/nixos-config/artifacts/glm53-campaign')
HERE = Path(__file__).resolve().parent
BENCH = Path('/mnt/Home/src/nix-strix-halo-glm53-roofline/lib/bench')
ASSETS = BENCH / 'experiments/glm53-prefill-measurement-v1'
MEASURE = ASSETS / 'measure.py'
MEASURE_SHA = 'cf624bcbb83d510b9529b9da5366f90806acd7844bc97c727aa91ca433baef0b'
SOURCE_PLAN = ASSETS / 'source-plan.json'
SOURCE_PLAN_SHA = '31a3f4057427d45214cb976a939cb1b27a11f0081b57016aade109ea7260ed56'
COMPONENT_GUARDIAN = BENCH / 'experiments/glm53-kda-boundary-replay-owned-v1/remote-guardian.py'
COMPONENT_GUARDIAN_SHA = '3c9776a1553cbebac7d4fbed15ecfc17401e3967afd918f4664b9990fb9730f9'
W = G / 'codex/omp-static-graph-fixture-v2'
IDENTITY_SOURCE = BENCH / 'glm53-moe-operand-capture-arm-v2.py'
IDENTITY_SHA = '93a8a199074d025669cc504de4d363efd5117c3b84a70040a73f3a5d47044799'
LABEL = 'codex-prefill-current-nsr2-v3'
SEMANTIC_NONCE = None  # Original LABEL behavior unless root binds a common nonce.
PREFILL_CHUNK = None  # Explicit typed1024/4096; None preserves historical effective1024.
MOE_WMMA = None  # Explicit0/1 only after same-package overlay/stage binding.
MHC_PREFILL = None  # Explicit0/1 only with MOE_WMMA1 and exact0017 package/stage.
NATIVE_FIRST_OUTPUT = False  # Explicit one-token native distribution diagnostic.
REAL_OMP = False  # One long-context multi-turn coding task, same owned request lane.
COMPONENT_CHECKS = False  # Serial synthetic mHC numerics, serving stopped, one existing guardian.
FIRST_OUTPUT_INPUTS = FIRST_OUTPUT_INPUTS_SHA = None  # Immutable exact original OMP IDs.
COLLECTION_PLAN = COLLECTION_PLAN_SHA = None  # Optional original ordinary token seal only.
ORDINARY_PHASES = ('source_modules', 'configuration_before', 'strict_idle_before', 'collect',
                   'validate_trace', 'strict_idle_after', 'configuration_after',
                   'compare_configuration', 'write_trace')
BUNDLE = G / 'codex/corrected-cache-tail-frozen-v5'
BUNDLE_SHA = '8d9dd7b8b43237288d3e2362e613ab0838120d18bae2772057e9b50fa50e6e95'
LOCK_SOURCE = G / 'prefill/codex/fp8-route-transpose-graph-fixture-v1/parent-arm.py'
LOCK_SHA = '82703f4fc8cd541f39b740bdbddbf5576a303f72209f664d0e3f0e6473c45803'
# Root binds a fresh source copy to actual existing-runtime scope evidence.
RUNTIME = SERVE = STAGE = STAGE_SHA = None
PYTHON = '/nix/store/d64q19q1xjdwfhqx6czvrjgrhq0n3lcc-python3-3.14.7/bin/python3'
HOSTS = ('strix-1', 'strix-2', 'strix-3', 'strix-4')
SSH = ['ssh', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=5', '-o', 'ControlMaster=no', '-o', 'ControlPath=none']
SOURCE_PINS = {
    'glm53-session-check.py': 'ef8b7476d70c7e9fb42a9d363bd733a1f7a7bc743ec0100041207437182f3925',
    'glm53-api-check.py': 'a8bbacd654559f83c9770c305cb38ab17bfbeee0c25e94d7df43801a622ea0ef',
}
PROMPT_SHA = 'ce26cd0ab0d95b7f56f86b272a3bb80f5262f39c925c827e4271e9f7e309b5e4'


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    obj = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(obj)
    return obj


def ordinary_source_plan():
    original = G / 'codex/normal-forced-bridge-arm-v1'
    return {'schema': 'GLM53_ORIGINAL_NSR2_ORDINARY_SEAL_COLLECTION_PLAN_V1',
        'runtime': '/nix/store/nsr2b0ff9ddc2zsgkgj0pyrf8i4jmz68-sglang-rocm-gfx1151-0.5.20',
        'serve': '/nix/store/y217sbfy6293ji4z1zc898186dlfd3v9-glm53-serve',
        'source_refs': {
            'checker': {'path': str(original/'src/lib/bench/glm53-generated-prefix-check.py'),
                'sha256': '33f2b302d9dace617df1600131e2d7e89ac7eb756a58d9b3c43426a05ecaec5a'},
            'snapshot': {'path': str(original/'src/lib/bench/glm53-indexer-boundary-smoke.py'),
                'sha256': '5835ba9d1bef7d601d7cbed0864317dac90367a182695511d6f256305fefd6ef'},
            'bridge': {'path': str(original/'src/lib/bench/glm53-normal-forced-bridge-arm.py'),
                'sha256': '106e2024bc25cce277f156e91bc3f5a42427ba994c3dc80e4a7119f9fd8da5e2'},
            'envelope_view': {'path': str(BENCH/'experiments/glm53-nsr2-forced-reference-v2/bridge-rebinding.py'),
                'sha256': 'ecb6af7efc8a4d62bc07ff31c1b5ab6e6b81cd396031e9abf5d0763fb57cdc43'},
            'lock': {'path': str(LOCK_SOURCE), 'sha256': LOCK_SHA}},
        'fixtures': {
            'scores': {'path': str(original/'normal/scores-ids.json'),
                'sha256': '58702b4312a390a0980d13928cfd4d588f40da0ac4ab2d721cd64132a29083dd'},
            'full': {'path': str(original/'normal/full-ids.json'),
                'sha256': '60e1c753d0321ca175ef840e741c464b21dcf409fb8a735d4d8574c99f3ec6ce'}},
        'outputs': {'scores': 320, 'full': 24}, 'vocabulary': 154880,
        'phase_seconds': 300, 'HTTP_seconds': 150, 'phase_order': ['scores', 'full'],
        'warm_prefixes': True, 'expect_spec': False,
        'cache_policy': 'Fresh candidate process; original per-phase unique-prefix warmups, no salt or flush changes.',
        'envelope': {'pool': 131072, 'memory_fraction': .75, 'chunk': 1024, 'cadence': 0,
            'max_requests': 4, 'page_size': 64, 'tp': 4, 'pp': 1, 'dp': 1,
            'overlap': True, 'prefill_backend': 'disabled', 'decode_backend': 'full',
            'decode_bs': [1, 2, 4]},
        'original_unforced_requests': True, 'numerical_quality_or_performance_qualified': False}


def ordinary_plan():
    assert PREFILL_CHUNK is None or (type(PREFILL_CHUNK) is int and PREFILL_CHUNK in (1024,4096)), 'INVALID_PREFILL_CHUNK'
    assert COLLECTION_PLAN is None or PREFILL_CHUNK in (None,1024), 'ORDINARY_COLLECTION_FIXED_CHUNK'
    assert (COLLECTION_PLAN is None) == (COLLECTION_PLAN_SHA is None), 'ORDINARY_PLAN_ALL_OR_NONE'
    if COLLECTION_PLAN is None:
        return None
    assert (type(COLLECTION_PLAN) is str or isinstance(COLLECTION_PLAN, Path)) and type(COLLECTION_PLAN_SHA) is str \
        and re.fullmatch('[0-9a-f]{64}', COLLECTION_PLAN_SHA), 'ORDINARY_PLAN_PIN'
    assert sha(Path(COLLECTION_PLAN)) == COLLECTION_PLAN_SHA, 'ORDINARY_PLAN_PIN'
    value = json.loads(Path(COLLECTION_PLAN).read_bytes())
    assert json.dumps(value, sort_keys=True, allow_nan=False) == json.dumps(ordinary_source_plan(), sort_keys=True), 'ORDINARY_SOURCE_PLAN_CHANGED'
    for row in [*value['source_refs'].values(), *value['fixtures'].values()]:
        assert sha(Path(row['path'])) == row['sha256'], 'ORDINARY_SOURCE_OR_FIXTURE_CHANGED'
    assert MOE_WMMA is None and (RUNTIME is None or RUNTIME == value['runtime']) \
        and (SERVE is None or SERVE == value['serve']), 'ORIGINAL_ORDINARY_NSR2_REQUIRED'
    return value


def ordinary_modules(plan):
    rows = plan['source_refs']
    checker = module('original_ordinary_checker', Path(rows['checker']['path']))
    boundary = module('original_ordinary_snapshot', Path(rows['snapshot']['path']))
    adapter = module('original_ordinary_envelope_view', Path(rows['envelope_view']['path']))
    checker.snapshot = lambda info: adapter.current_quality_snapshot(info, boundary.server_snapshot)
    return checker, module('original_ordinary_bridge_validation', Path(rows['bridge']['path'])), adapter


def collect_ordinary(kind, out):
    assert kind in ('scores', 'full') and isinstance(out, Path), 'ORDINARY_REQUEST_ARGUMENTS'
    plan = ordinary_plan()
    assert plan is not None and RUNTIME == plan['runtime'] and SERVE == plan['serve'], 'ORIGINAL_ORDINARY_NSR2_REQUIRED'
    source_plan()
    helper = module('original_ordinary_existing_binding', MEASURE)
    helper.RUNTIME, helper.SERVE, helper.STAGE, helper.STAGE_SHA, helper.LABEL = RUNTIME, SERVE, STAGE, STAGE_SHA, LABEL
    helper.bound()
    lock = module('original_ordinary_inherited_lock', Path(plan['source_refs']['lock']['path']))
    lease = lock.lock_attested()  # Same inherited EX description, before HTTP.
    assert out == G/'runs'/LABEL/('ordinary-'+kind+'.json') and not out.exists() \
        and not any(p.is_symlink() for p in (out, *out.parents)), 'FRESH_ORDINARY_OUTPUT'
    phase, started, trace, validated, loads = 'source_modules', time.monotonic(), None, False, None
    def error_metadata(exc):
        name, message = type(exc).__name__, str(exc).encode()
        return {'type': name if name in ('AssertionError', 'ValueError', 'TypeError', 'KeyError', 'RuntimeError',
                'OSError', 'TimeoutError', 'HTTPError', 'URLError', 'JSONDecodeError', 'KeyboardInterrupt') else 'OTHER',
                'type_sha256': hashlib.sha256(name.encode()).hexdigest(),
                'message_sha256': hashlib.sha256(message).hexdigest(), 'message_bytes': len(message)}
    def save(path, value):
        text = json.dumps(value, sort_keys=True, allow_nan=False)+'\n'
        created = False
        try:
            with path.open('x') as stream:
                created = True; stream.write(text)
            return {'path': str(path), 'sha256': sha(path)}
        except BaseException:
            if created: path.unlink()
            raise
    def partial_copy(value):
        retained, observations = dict(value), dict(value['observations'])
        errors = observations['errors']
        assert type(errors) is list and all(type(error) is str for error in errors), 'ORDINARY_MONITOR_ERROR_TYPES'
        observations['errors'] = []
        for error in errors:
            name = error.split(': ', 1)[0]
            raw = error.encode()
            observations['errors'].append({
                'type': name if name in ('AssertionError', 'ValueError', 'TypeError', 'KeyError', 'RuntimeError',
                    'OSError', 'TimeoutError', 'HTTPError', 'URLError', 'JSONDecodeError', 'KeyboardInterrupt') else 'OTHER',
                'type_sha256': hashlib.sha256(name.encode()).hexdigest(),
                'error_sha256': hashlib.sha256(raw).hexdigest(), 'error_bytes': len(raw)})
        retained['observations'] = observations
        return retained
    def sanitized(data):
        def tag(value):
            return type(value).__name__ if type(value) in (dict, list, str, int, float, bool, type(None)) else 'OTHER'
        raw = data.get('loads') if type(data) is dict else None
        rows = []
        for row in raw[:4] if type(raw) is list else []:
            fields = {}
            for key in helper.IDLE_KEYS:
                value = row.get(key) if type(row) is dict else None
                numeric = value if type(value) is int and -(2**63) <= value < 2**63 else None
                fields[key] = {'type': tag(value) if type(row) is dict and key in row else 'missing', 'value': numeric}
            rows.append(fields)
        return {'phase': phase, 'loads_type': tag(raw), 'row_count': len(raw) if type(raw) is list else None,
                'truncated_rows': type(raw) is list and len(raw)>4, 'rows': rows}
    url = 'http://192.168.23.25:31041'
    def configuration():
        observed = checker.snapshot(checker.http_json(url+'/server_info', timeout=10))
        return {key: observed[key] for key in adapter.CURRENT_QUALITY_SERVER}
    def idle():
        nonlocal loads
        sample = out.with_name('ordinary-'+kind+'-'+phase+'-idle.json')
        assert not sample.exists() and not sample.is_symlink() \
            and not sample.with_suffix('.samples.jsonl').exists() and not sample.with_suffix('.samples.jsonl').is_symlink() \
            and not any(sample.parent.glob(sample.stem+'-sample-*.json')), 'FRESH_ORDINARY_IDLE_SAMPLES'
        try:
            # Preserve the pinned loop; its ledger repr(last) must not persist transport text.
            from types import FunctionType
            wait = FunctionType(lock.wait_idle.__code__, dict(lock.wait_idle.__globals__, repr=error_metadata),
                                argdefs=lock.wait_idle.__defaults__)
            wait(sample, budget=15)
        finally:
            if sample.exists():
                data = json.loads(sample.read_bytes())
                loads = sanitized(data)
        assert type(data.get('loads')) is list and data['loads'] and all(
            type(row.get(key)) is int and row[key] == 0 for row in data['loads'] for key in helper.IDLE_KEYS), 'ORDINARY_STRICT_IDLE'
        return data
    try:
        checker, bridge, adapter = ordinary_modules(plan)
        phase = 'configuration_before'; before = configuration()
        phase = 'strict_idle_before'; idle_before = idle()
        from types import SimpleNamespace
        args = SimpleNamespace(fixtures=Path(plan['fixtures'][kind]['path']), url=url,
            timeout=plan['HTTP_seconds'], expect_spec=False, warm_prefixes=True,
            vocab_size=plan['vocabulary'] if kind == 'full' else 0)
        phase = 'collect'; trace = checker.collect(args)
        original = Path(plan['fixtures'][kind]['path']).parents[1]
        phase = 'validate_trace'; bridge.validate_normal(original, kind, trace, checker); validated = True
        phase = 'strict_idle_after'; idle_after = idle()
        phase = 'configuration_after'; after = configuration()
        phase = 'compare_configuration'; assert after == before, 'ORDINARY_CONFIGURATION_CHANGED'
        trace['ordinary_collection'] = {'schema': 'GLM53_ORIGINAL_NSR2_ORDINARY_COLLECTION_V1',
            'kind': kind, 'runtime': RUNTIME, 'serve': SERVE, 'plan_sha256': COLLECTION_PLAN_SHA,
            'caller_lock': lease, 'configuration_before': before, 'configuration_after': after,
            'strict_idle_before': idle_before, 'strict_idle_after': idle_after,
            'original_unforced_requests': True, 'quality_or_performance_qualified': False}
        phase = 'write_trace'; written = save(out, trace)
    except BaseException as exc:
        partial, diagnostic_errors = None, []
        if trace is not None:
            try:
                partial = save(out.with_name('ordinary-'+kind+'.partial.json'), {
                    'schema': 'GLM53_ORIGINAL_NSR2_ORDINARY_PARTIAL_TRACE_V1', 'status': 'PARTIAL_UNQUALIFIED',
                    'kind': kind, 'plan_sha256': COLLECTION_PLAN_SHA, 'phase': phase, 'trace': partial_copy(trace),
                    'fixture_validation_completed': validated, 'quality_or_performance_qualified': False})
            except BaseException as error: diagnostic_errors.append(error_metadata(error))
        pinned = {str(Path(__file__)): ('parent', sha(Path(__file__)))}
        pinned.update({row['path']: (name, row['sha256']) for name, row in plan['source_refs'].items()})
        frames, tb = [], exc.__traceback__
        while tb is not None and len(frames)<16:
            name = tb.tb_frame.f_code.co_filename; source = pinned.get(name)
            frames.append({'source': source[0] if source else None, 'source_sha256': source[1] if source else None,
                'filename_sha256': hashlib.sha256(name.encode()).hexdigest(), 'line': tb.tb_lineno,
                'function_sha256': hashlib.sha256(tb.tb_frame.f_code.co_name.encode()).hexdigest()})
            tb = tb.tb_next
        save(out.with_name('ordinary-'+kind+'-failure.json'), {
            'schema': 'GLM53_ORIGINAL_NSR2_ORDINARY_FAILURE_V1', 'status': 'FAILED_COLLECTION_UNQUALIFIED',
            'kind': kind, 'phase': phase, 'elapsed_s': time.monotonic()-started,
            'source_parent_sha256': sha(Path(__file__)), 'plan_sha256': COLLECTION_PLAN_SHA, 'caller_lock': lease,
            'exception': error_metadata(exc), 'frames': frames, 'loads': loads,
            'trace_returned': trace is not None, 'fixture_validation_completed': validated,
            'partial_trace': partial, 'diagnostic_errors': diagnostic_errors, 'quality_or_performance_qualified': False})
        raise
    return {'status': 'COMPLETE_ORIGINAL_NSR2_ORDINARY_COLLECTION', 'kind': kind,
            'trace_sha256': written['sha256'], 'outputs': plan['outputs'][kind]}


def ordinary_failure_evidence(out):
    refs = []
    for kind in ('scores', 'full'):
        path = out/('ordinary-'+kind+'-failure.json')
        if not path.exists(): continue
        assert not path.is_symlink() and path.stat().st_size <= 65536, 'ORDINARY_FAILURE_FILE'
        value = json.loads(path.read_bytes())
        assert value['schema'] == 'GLM53_ORIGINAL_NSR2_ORDINARY_FAILURE_V1' \
            and value['status'] == 'FAILED_COLLECTION_UNQUALIFIED' and value['kind'] == kind \
            and value['phase'] in ORDINARY_PHASES and value['quality_or_performance_qualified'] is False, 'ORDINARY_FAILURE_SCHEMA'
        assert value['source_parent_sha256'] == sha(out/'parent-arm.py') \
            and value['plan_sha256'] == COLLECTION_PLAN_SHA \
            and value['caller_lock'] == json.loads((out/'caller-lock.json').read_bytes()), 'ORDINARY_FAILURE_BINDING'
        partial = value['partial_trace']
        if partial is not None:
            actual = out/('ordinary-'+kind+'.partial.json')
            assert partial['path'] == str(actual) and not actual.is_symlink() \
                and sha(actual) == partial['sha256'], 'ORDINARY_PARTIAL_BINDING'
        refs.append({'kind': kind, 'phase': value['phase'], 'failure': {'path': str(path), 'sha256': sha(path)},
                     'partial_trace': partial})
    return refs


def ordinary_seal(out):
    plan = ordinary_plan(); assert plan is not None
    checker, bridge, adapter = ordinary_modules(plan)
    phases = {}
    for kind in plan['phase_order']:
        path = out/('ordinary-'+kind+'.json'); trace = json.loads(path.read_bytes())
        bridge.validate_normal(Path(plan['fixtures'][kind]['path']).parents[1], kind, trace, checker)
        observed = trace['ordinary_collection']
        assert observed['schema'] == 'GLM53_ORIGINAL_NSR2_ORDINARY_COLLECTION_V1' and observed['kind'] == kind
        assert observed['runtime'] == plan['runtime'] and observed['serve'] == plan['serve'] \
            and observed['plan_sha256'] == COLLECTION_PLAN_SHA and observed['original_unforced_requests'] is True
        assert observed['quality_or_performance_qualified'] is False
        assert all(json.dumps(observed[key], sort_keys=True, allow_nan=False) ==
                   json.dumps(adapter.CURRENT_QUALITY_SERVER, sort_keys=True)
                   for key in ('configuration_before', 'configuration_after'))
        for sample in ('strict_idle_before', 'strict_idle_after'):
            assert type(observed[sample].get('loads')) is list and observed[sample]['loads'] and all(
                type(row.get(key)) is int and row[key] == 0 for row in observed[sample]['loads'] for key in
                ('num_running_reqs','num_waiting_reqs','num_waiting_uncached_tokens','num_used_tokens',
                 'num_total_tokens','num_active_tokens','num_prealloc_ready_tokens'))
        lease = observed['caller_lock']; caller = json.loads((out/'caller-lock.json').read_bytes())
        assert lease == caller and lease['same_open_description_exclusive'] is True \
            and lease['separate_shared_open_blocked'] is True
        phases[kind] = {'path': str(path), 'sha256': sha(path), 'fixture': plan['fixtures'][kind],
                        'outputs': plan['outputs'][kind], 'all_output_positions_retained': True}
    return {'schema': 'GLM53_ORIGINAL_NSR2_SHARED_TOKEN_SEAL_V1',
        'status': 'COMPLETE_ORIGINAL_NSR2_ORDINARY_TOKEN_SEAL', 'plan_sha256': COLLECTION_PLAN_SHA,
        'runtime': plan['runtime'], 'serve': plan['serve'], 'phase_order': plan['phase_order'],
        'phases': phases, 'numerical_quality_or_performance_qualified': False,
        'restoration_and_root_terminal_qualification': 'Required separately; collection only.'}


def ordinary_completion(out):
    seal = ordinary_seal(out)
    assert json.loads((out/'ordinary-token-seal.json').read_bytes()) == seal, 'ORDINARY_SEAL_CHANGED'
    return {'ordinary_plan_sha256': COLLECTION_PLAN_SHA,
        'ordinary_seal_sha256': sha(out/'ordinary-token-seal.json'),
        'ordinary_scores_sha256': seal['phases']['scores']['sha256'],
        'ordinary_full_sha256': seal['phases']['full']['sha256'],
        'original_unforced_token_seal_only': True}


def candidate_env(adaptive):
    assert adaptive == '0'
    assert PREFILL_CHUNK is None or (type(PREFILL_CHUNK) is int and PREFILL_CHUNK in (1024,4096)), 'INVALID_PREFILL_CHUNK'
    result = dict(GLM_RUNTIME=RUNTIME, GLM_SERVE_BIN=SERVE+'/bin/glm53-serve',
                GLM_CONTEXT_LENGTH='131072', GLM_MAX_TOTAL_TOKENS='131072',
                GLM_MEMORY_FRACTION='0.75', GLM_PREFILL_CHUNK=str(1024 if PREFILL_CHUNK is None else PREFILL_CHUNK),
                GLM_MAX_REQUESTS='4', GLM_RADIX_CACHE='1', GLM_CUDA_GRAPH='1',
                SGLANG_ENABLE_METRICS_DEVICE_TIMER='1', SPT_NOENV='1',
                GLM_EXTRA_ARGS='--prefill-decode-interval 0 --cuda-graph-bs-decode 1 2 4 '
                               '--enable-metrics --enable-metrics-for-all-schedulers --enable-cache-report')
    if MOE_WMMA is not None:
        assert type(MOE_WMMA) is str and MOE_WMMA in ('0','1'), 'INVALID_MOE_WMMA_FLAG'
        result.update(SGLANG_GLM53_MOE_WMMA=MOE_WMMA, SGLANG_GLM53_MOE_WMMA_BLOCK_M='auto',
            SGLANG_GLM53_MOE_WMMA_BLOCK_N='0', SGLANG_GLM53_MOE_WMMA_WARPS='0',
            SGLANG_GLM53_MOE_WMMA_BLOCK_K='0', SGLANG_GLM53_MOE_WMMA_GROUP_M='8',
            SGLANG_GLM53_MOE_WMMA_STAGES='1')
    if MHC_PREFILL is not None:
        assert type(MHC_PREFILL) is str and MHC_PREFILL in ('0','1'), 'INVALID_MHC_PREFILL_FLAG'
        assert MOE_WMMA == '1', 'MHC_PREFILL_REQUIRES_MOE_WMMA1'
        result.update(SGLANG_GLM53_MHC_PREFILL=MHC_PREFILL, SGLANG_GLM53_MHC_TILES='32,32,64,4')
    return result


def launch_argv(src, env):
    return ['env', 'GLM_COPY_PATHS=' + SERVE, 'GLM_WAIT=600', 'GLM_UNIT=glm53-serve',
            'bash', str(src / 'glm_arm.sh'), RUNTIME,
            *(key + '=' + value for key, value in sorted(env.items()) if key != 'GLM_RUNTIME')]


def measurement_argv(src, out):
    result = [PYTHON, '-B', str(src/'measure.py'), '--request', '--campaign-lock-held',
              '--out', str(out/'cold.json')]
    if NATIVE_FIRST_OUTPUT:
        result += ['--native-first-output','--first-output-inputs',FIRST_OUTPUT_INPUTS,
                   '--first-output-inputs-sha256',FIRST_OUTPUT_INPUTS_SHA]
    if REAL_OMP:result += ['--real-omp']
    return result


def request_owned(base, argv, log, timeout, ownership, lock_receipt):
    """Forward the caller's same open EX description to this request child only."""
    fd = lock_receipt['inherited_fd']
    assert type(fd) is int and fd >= 0
    row = os.fstat(fd)
    assert (row.st_dev, row.st_ino) == (lock_receipt['device'], lock_receipt['inode'])
    assert lock_receipt['separate_shared_open_blocked'] is True
    assert lock_receipt['same_open_description_exclusive'] is True
    text = inspect.getsource(base.run_owned)
    old = 'def run_owned(argv,log,timeout,ownership,record_mode=None,depth=None):'
    assert text.count(old) == text.count('pass_fds=(gate_read,)') == 1
    text = text.replace(old, old[:-2] + ',*,inherited_fds=()):')
    text = text.replace('pass_fds=(gate_read,)', 'pass_fds=(gate_read,*inherited_fds)')
    namespace = dict(base.__dict__)
    exec(compile(text, '<pinned-run-owned-request-fd-forwarding>', 'exec'), namespace)
    return namespace['run_owned'](argv, log, timeout, ownership, inherited_fds=(fd,))


def selected_environment(raw, expected):
    """Fixed runtime/timer/title-protection values and local Prometheus directory."""
    import hashlib, os, stat
    from pathlib import Path
    assert type(raw) is bytes and len(raw)<=262144
    metric_keys={'GLM_RUNTIME','SGLANG_ENABLE_METRICS_DEVICE_TIMER','SPT_NOENV'}
    tuning={'SGLANG_GLM53_MOE_WMMA_BLOCK_M':'auto','SGLANG_GLM53_MOE_WMMA_BLOCK_N':'0',
        'SGLANG_GLM53_MOE_WMMA_WARPS':'0','SGLANG_GLM53_MOE_WMMA_BLOCK_K':'0',
        'SGLANG_GLM53_MOE_WMMA_GROUP_M':'8','SGLANG_GLM53_MOE_WMMA_STAGES':'1'}
    wmma_keys = metric_keys|set(tuning)|{'SGLANG_GLM53_MOE_WMMA'}
    mhc_keys = {'SGLANG_GLM53_MHC_PREFILL','SGLANG_GLM53_MHC_TILES'}
    keys=set(expected)
    if 'GLM_PREFILL_CHUNK' in keys:
        assert type(expected['GLM_PREFILL_CHUNK']) is str and expected['GLM_PREFILL_CHUNK'] in ('1024','4096'), 'INVALID_PREFILL_CHUNK_READBACK'
        keys.remove('GLM_PREFILL_CHUNK')
    assert keys in (metric_keys, wmma_keys, wmma_keys|mhc_keys)
    if keys!=metric_keys:
        assert expected['SGLANG_GLM53_MOE_WMMA'] in ('0','1')
        assert all(expected[k]==v for k,v in tuning.items())
    if keys==wmma_keys|mhc_keys:
        assert expected['SGLANG_GLM53_MOE_WMMA'] == '1'
        assert type(expected['SGLANG_GLM53_MHC_PREFILL']) is str and expected['SGLANG_GLM53_MHC_PREFILL'] in ('0','1')
        assert expected['SGLANG_GLM53_MHC_TILES'] == '32,32,64,4'
    seen={}
    for item in raw.split(b'\0'):
        key,sep,value=item.partition(b'=')
        if sep and key in {k.encode() for k in expected}|{b'PROMETHEUS_MULTIPROC_DIR'}:
            assert key not in seen;seen[key]=value
    result={}
    for key,wanted in expected.items():
        actual=seen.get(key.encode())
        assert actual==wanted.encode(), 'FIXED_METRIC_ENVIRONMENT'
        result[key]=dict(value_bytes=len(actual),value_sha256=hashlib.sha256(actual).hexdigest())
    raw_path=seen.get(b'PROMETHEUS_MULTIPROC_DIR')
    assert raw_path is not None and 0<len(raw_path)<=4096
    path=Path(os.fsdecode(raw_path))
    assert path.is_absolute() and path.parent==Path('/tmp') and path.name.startswith('tmp')
    assert not any(p.is_symlink() for p in (path,*path.parents))
    # The owned read-only query runs via sudo; the serving unit runs as grw1000.
    st=path.stat();assert stat.S_ISDIR(st.st_mode) and st.st_uid==1000 and stat.S_IMODE(st.st_mode)==0o700
    result['PROMETHEUS_MULTIPROC_DIR']=dict(value_sha256=hashlib.sha256(raw_path).hexdigest(),
        value_bytes=len(raw_path),device=st.st_dev,inode=st.st_ino,uid=st.st_uid,mode=stat.S_IMODE(st.st_mode))
    return result


def source_plan():
    assert sha(MEASURE)==MEASURE_SHA and sha(SOURCE_PLAN)==SOURCE_PLAN_SHA
    assert sha(IDENTITY_SOURCE)==IDENTITY_SHA and sha(LOCK_SOURCE)==LOCK_SHA
    helper=module('prefill_measurement_source',MEASURE)
    helper.LABEL,helper.SEMANTIC_NONCE,helper.MOE_WMMA=LABEL,SEMANTIC_NONCE,MOE_WMMA
    helper.MHC_PREFILL=MHC_PREFILL
    helper.PREFILL_CHUNK=PREFILL_CHUNK
    helper.NATIVE_FIRST_OUTPUT=NATIVE_FIRST_OUTPUT
    helper.REAL_OMP=REAL_OMP
    if COMPONENT_CHECKS:
        helper.COMPONENT_CHECKS=True
    helper.FIRST_OUTPUT_INPUTS,helper.FIRST_OUTPUT_INPUTS_SHA=FIRST_OUTPUT_INPUTS,FIRST_OUTPUT_INPUTS_SHA
    return helper.plan()


def binding():
    assert all(globals()[k] is not None for k in ('RUNTIME','SERVE','STAGE','STAGE_SHA')), 'PREFILL_ROOT_SCOPE_UNBOUND'
    helper=module('prefill_measurement_binding',MEASURE)
    helper.RUNTIME,helper.SERVE,helper.STAGE,helper.STAGE_SHA,helper.LABEL=RUNTIME,SERVE,STAGE,STAGE_SHA,LABEL
    helper.SEMANTIC_NONCE,helper.MOE_WMMA=SEMANTIC_NONCE,MOE_WMMA
    helper.MHC_PREFILL=MHC_PREFILL
    helper.PREFILL_CHUNK=PREFILL_CHUNK
    helper.NATIVE_FIRST_OUTPUT=NATIVE_FIRST_OUTPUT
    helper.REAL_OMP=REAL_OMP
    if COMPONENT_CHECKS:
        helper.COMPONENT_CHECKS=True
    helper.FIRST_OUTPUT_INPUTS,helper.FIRST_OUTPUT_INPUTS_SHA=FIRST_OUTPUT_INPUTS,FIRST_OUTPUT_INPUTS_SHA
    if COMPONENT_CHECKS:
        assert COMPONENT_CHECKS is True and not REAL_OMP and not NATIVE_FIRST_OUTPUT and COLLECTION_PLAN is None, 'EXCLUSIVE_COMPONENT_CHECKS_MODE'
        assert RUNTIME==helper.COMPONENT_RUNTIME and MOE_WMMA=='1' and MHC_PREFILL in ('0','1'), 'COMPONENT_EXACT_8J7_BINDING'
        assert sha(COMPONENT_GUARDIAN)==COMPONENT_GUARDIAN_SHA, 'COMPONENT_GUARDIAN_SOURCE_PIN'
        for name,pin in helper.COMPONENT_SCRIPTS.items():assert sha(BENCH/name)==pin, 'COMPONENT_SCRIPT_PIN'
    assert type(NATIVE_FIRST_OUTPUT) is bool and type(REAL_OMP) is bool and sum((NATIVE_FIRST_OUTPUT,REAL_OMP,COLLECTION_PLAN is not None))<=1, 'EXCLUSIVE_REQUEST_DIAGNOSTIC'
    if REAL_OMP:helper.real_omp_plan()
    if NATIVE_FIRST_OUTPUT:helper.first_output_plan(require_bound=True)
    helper.bound()
    ordinary_plan()
    assert not (G/'runs'/LABEL).exists(), 'FRESH_PREFILL_LABEL'
    return helper


def local_plan():
    if COMPONENT_CHECKS:
        assert COMPONENT_CHECKS is True and not REAL_OMP and not NATIVE_FIRST_OUTPUT and COLLECTION_PLAN is None, 'EXCLUSIVE_COMPONENT_CHECKS_MODE'
        return dict(status='LOCAL_PLAN_ONLY',source_sha256=sha(Path(__file__)),source_plan=source_plan(),
            binding_pending=any(v is None for v in (RUNTIME,SERVE,STAGE,STAGE_SHA)),label=LABEL,
            whole_outer_seconds=4200,primary_bounds_seconds=dict(stop_four=120,stage=60,helper=1240,
                guardian_total=1270,owned_remote_launch=1300,remote_cleanup=30,fetch=60,removal=360,restoration=600),
            synthetic_component_checks_only=True,lease_child_http_gpu_or_service_work=False)
    ordinary = ordinary_plan()
    if ordinary is not None:
        source_plan()
        return dict(status='LOCAL_PLAN_ONLY', source_sha256=sha(Path(__file__)),
            root_bindings=dict(runtime=RUNTIME, serve=SERVE, scope_attestation=STAGE, scope_sha256=STAGE_SHA),
            binding_pending=any(v is None for v in (RUNTIME, SERVE, STAGE, STAGE_SHA)), label=LABEL,
            ordinary_plan=ordinary, ordinary_plan_sha256=COLLECTION_PLAN_SHA,
            whole_outer_seconds=4200, primary_bounds_seconds=dict(startup=720, collection_each=300,
                removal=360, restoration=600), candidate_identity_sets=2, metric_snapshot_sets=0,
            original_ordinary_token_seal_only=True, lease_child_http_gpu_or_service_work=False)
    value=source_plan()
    if REAL_OMP:
        assert COLLECTION_PLAN is None and not NATIVE_FIRST_OUTPUT, 'EXCLUSIVE_REQUEST_DIAGNOSTIC'
        return dict(status='LOCAL_PLAN_ONLY',source_sha256=sha(Path(__file__)),
            root_bindings=dict(runtime=RUNTIME,serve=SERVE,scope_attestation=STAGE,scope_sha256=STAGE_SHA),
            binding_pending=any(v is None for v in (RUNTIME,SERVE,STAGE,STAGE_SHA)),label=LABEL,
            helper_sha256=MEASURE_SHA,source_plan_sha256=SOURCE_PLAN_SHA,source_plan=value,
            metric_snapshot_sets=3,candidate_identity_sets=2,whole_outer_seconds=4200,
            primary_bounds_seconds=dict(startup=720,request=900,removal=360,restoration=600),
            real_omp_task=True,task_oracle_only=True,performance_qualification=False,
            lease_child_http_gpu_or_service_work=False)
    if NATIVE_FIRST_OUTPUT:
        assert COLLECTION_PLAN is None, 'EXCLUSIVE_REQUEST_DIAGNOSTIC'
        return dict(status='LOCAL_PLAN_ONLY',source_sha256=sha(Path(__file__)),
            root_bindings=dict(runtime=RUNTIME,serve=SERVE,scope_attestation=STAGE,scope_sha256=STAGE_SHA),
            binding_pending=any(v is None for v in (RUNTIME,SERVE,STAGE,STAGE_SHA)),label=LABEL,
            helper_sha256=MEASURE_SHA,source_plan_sha256=SOURCE_PLAN_SHA,source_plan=value,
            metric_snapshot_sets=3,candidate_identity_sets=2,whole_outer_seconds=4200,
            primary_bounds_seconds=dict(startup=720,request=900,removal=360,restoration=600),
            native_first_output_diagnostic=True,timing_qualification=False,
            lease_child_http_gpu_or_service_work=False)
    return dict(status='LOCAL_PLAN_ONLY',source_sha256=sha(Path(__file__)),
        root_bindings=dict(runtime=RUNTIME,serve=SERVE,scope_attestation=STAGE,scope_sha256=STAGE_SHA),
        binding_pending=any(v is None for v in (RUNTIME,SERVE,STAGE,STAGE_SHA)),label=LABEL,
        helper_sha256=MEASURE_SHA,source_plan_sha256=SOURCE_PLAN_SHA,
        original_parent_sha256='0f8e5ebaf6c7a2ca33287a909f744fc764fc5bd8487e6fea6b172218a6e2398c',
        metric_snapshot_sets=3,candidate_identity_sets=2,whole_outer_seconds=4200,
        primary_bounds_seconds=dict(startup=720,request=900,removal=360,restoration=600),
        source_plan=value,lease_child_http_gpu_or_service_work=False)


def bind_helper(destination):
    text=MEASURE.read_text()
    old='RUNTIME = SERVE = STAGE = STAGE_SHA = LABEL = None'
    assert text.count(old)==1
    text=text.replace(old,'\n'.join(k+' = '+repr(globals()[k]) for k in ('RUNTIME','SERVE','STAGE','STAGE_SHA','LABEL')))
    assert text.count('SEMANTIC_NONCE = None')==1
    text=text.replace('SEMANTIC_NONCE = None','SEMANTIC_NONCE = '+repr(SEMANTIC_NONCE))
    assert text.count('MOE_WMMA = None')==1
    text=text.replace('MOE_WMMA = None','MOE_WMMA = '+repr(MOE_WMMA))
    assert text.count('PREFILL_CHUNK = None')==1
    text=text.replace('PREFILL_CHUNK = None','PREFILL_CHUNK = '+repr(PREFILL_CHUNK))
    assert text.count('MHC_PREFILL = None')==1
    text=text.replace('MHC_PREFILL = None','MHC_PREFILL = '+repr(MHC_PREFILL))
    assert text.count('REAL_OMP = False')==1
    text=text.replace('REAL_OMP = False','REAL_OMP = '+repr(REAL_OMP))
    assert text.count('NATIVE_FIRST_OUTPUT = False')==1
    text=text.replace('NATIVE_FIRST_OUTPUT = False','NATIVE_FIRST_OUTPUT = '+repr(NATIVE_FIRST_OUTPUT))
    assert text.count('FIRST_OUTPUT_INPUTS = FIRST_OUTPUT_INPUTS_SHA = None')==1
    text=text.replace('FIRST_OUTPUT_INPUTS = FIRST_OUTPUT_INPUTS_SHA = None',
                      'FIRST_OUTPUT_INPUTS = '+repr(FIRST_OUTPUT_INPUTS)+'\nFIRST_OUTPUT_INPUTS_SHA = '+repr(FIRST_OUTPUT_INPUTS_SHA))
    if COMPONENT_CHECKS:
        assert text.count('COMPONENT_CHECKS = False')==1
        text=text.replace('COMPONENT_CHECKS = False','COMPONENT_CHECKS = True')
    with destination.open('x') as stream:stream.write(text)
    shutil.copy2(SOURCE_PLAN,destination.with_name('source-plan.json'))
    return module('prefill_copied_bound_helper',destination)


def identity_code(destination, rank):
    original=module('prefill_existing_identity',IDENTITY_SOURCE)
    text=inspect.getsource(original.identity_query)
    anchor='    configuration=selected_environment(raw,expected)\n'
    assert text.count(anchor)==1
    text=text.replace(anchor,
        '    with Path(f"/proc/{a[\'MainPID\']}/environ").open(\'rb\') as f: main_environment=f.read(262145)\n'
        '    assert len(main_environment)<=262144 and not any(v.startswith(b"PROMETHEUS_MULTIPROC_DIR=") for v in main_environment.split(b"\\0")), "NO_INHERITED_SHARED_PROMETHEUS_DIRECTORY"\n'+anchor)
    expected={'GLM_RUNTIME':RUNTIME,'SGLANG_ENABLE_METRICS_DEVICE_TIMER':'1','SPT_NOENV':'1'}
    if PREFILL_CHUNK is not None:
        expected['GLM_PREFILL_CHUNK']=candidate_env('0')['GLM_PREFILL_CHUNK']
    if MOE_WMMA is not None:
        expected.update({k:v for k,v in candidate_env('0').items() if k.startswith('SGLANG_GLM53_MOE_WMMA')})
    if MHC_PREFILL is not None:
        expected.update({k:v for k,v in candidate_env('0').items() if k.startswith('SGLANG_GLM53_MHC_')})
    return inspect.getsource(selected_environment)+'\n'+text+'\nidentity_query('+repr(str(destination))+','+str(rank)+','+repr(expected)+')\n'




def real_omp_request_scope(checks, out):
    """Task metadata only; the original lifetime and result values stay separate."""
    assert REAL_OMP is True
    completed=checks['session_completed'] and checks['metric_scope_complete']
    return dict(schema='GLM53_REAL_OMP_PARENT_REQUEST_SCOPE_V1',
        kind='real_omp_long_context_multiturn_tool_coding',
        task_completion='COMPLETE_TASK_WITH_CURRENT_PUBLIC_ORACLE' if completed else 'FAILED_OR_INCOMPLETE_TASK',
        first_attempt='Three fixed turns, one requested first-turn task, no oracle feedback or retry.',
        oracle_current_case_count=11,historical_Pi_28_plus_8_equivalence=False,
        request_report=dict(path=str(out/'cold.json'),schema='GLM53_REAL_OMP_TASK_RESULT_V1'),
        completion_report=dict(path=str(out/'prefill-metrics.json'),schema='GLM53_REAL_OMP_COMPLETION_V1'),
        task_completion_is_independent_of_final_restoration_result=True,
        supervisor_status='COMPLETE_CURRENT_NSR2_PREFILL is the unchanged legacy wrapper lifecycle label, not cold-prefill or task-quality proof; inspect parent/request/completion reports.',
        single_cold_prefill_assessed=False,native_cold114990_assessed=False,
        ordinary_distribution_quality_assessed=False,performance_qualified=False,
        hardware_roofline_claim=False)


def component_sequence(run,base,helper,src,out,before):
    """One existing guardian owns all four checks; cleanup precedes restoration."""
    for host in HOSTS:
        code=inspect.getsource(helper.component_stopped)+'\nimport subprocess,json\n'+\
            "subprocess.run(['systemctl','stop','glm53-serve'],check=True,timeout=25)\n"+\
            'print(json.dumps(component_stopped('+repr(host)+','+repr(before[host]['boot'])+')))'
        run([*SSH,host,shlex.join(['sudo','-n',PYTHON,'-B','-c',code])],'component-stop-'+host+'.jsonl',30)
    fixture=src/'component-fixture';fixture.mkdir()
    shutil.copy2(src/'measure.py',fixture/'remote-helper.py')
    for name in helper.COMPONENT_SCRIPTS:shutil.copy2(BENCH/name,fixture/name)
    plan=dict(runtime=RUNTIME,remote_helper_sha256=sha(fixture/'remote-helper.py'),
              component_checks=helper.component_checks_profile(),boot=before['strix-3']['boot'])
    base.atom(fixture/'plan.json',plan)
    text=COMPONENT_GUARDIAN.read_text()
    for old,new in [('RUNTIME=None','RUNTIME='+repr(RUNTIME)),('FIXTURE_SECONDS=600','FIXTURE_SECONDS=1240'),
                    ('GUARDIAN_BOUND_SECONDS=630','GUARDIAN_BOUND_SECONDS=1270'),('LAUNCH_WAIT_SECONDS=635','LAUNCH_WAIT_SECONDS=1275')]:
        assert text.count(old)==1;text=text.replace(old,new)
    guardian=src/'component-guardian.py';guardian.write_text(text)
    remote='/tmp/glm53-safe-gate-'+LABEL+'-mhc';created=launched=False
    scp=['scp',*SSH[1:]]
    try:
        run([*SSH,'strix-3',shlex.join(['mkdir','-m','700',remote])],'component-mkdir.jsonl',10);created=True
        run([*scp,'-r',str(fixture),'strix-3:'+remote+'/fixture'],'component-stage.jsonl',25)
        run([*scp,str(guardian),'strix-3:'+remote+'/remote-guardian.py'],'component-guardian-stage.jsonl',10)
        code='import hashlib;from pathlib import Path;assert hashlib.sha256(Path('+repr(remote+'/remote-guardian.py')+').read_bytes()).hexdigest()=='+repr(sha(guardian))
        run([*SSH,'strix-3',shlex.join([PYTHON,'-B','-c',code])],'component-guardian-pin.jsonl',10)
        launched=True
        run([*SSH,'strix-3',shlex.join([PYTHON,remote+'/remote-guardian.py','launch','--out',remote,
             '--helper-sha',plan['remote_helper_sha256'],'--plan-sha',sha(fixture/'plan.json')])],'component-launch.jsonl',1300)
    finally:
        try:
            if launched:
                run([*SSH,'strix-3',shlex.join([PYTHON,remote+'/remote-guardian.py','stop','--out',remote])],
                    'component-cleanup.jsonl',30)
        finally:
            if created:
                # No raw fixture/guardian logs are transferred.
                for name in ('gpu.json','remote-result.json','remote-idle-before.json','fixture-owner.json','guardian-owner.json'):
                    run([*scp,'strix-3:'+remote+'/'+name,str(out/('component-'+name))],'component-fetch-'+name+'.jsonl',10)
    numerics=json.loads((out/'component-gpu.json').read_bytes())
    remote_result=json.loads((out/'component-remote-result.json').read_bytes())
    stopped=json.loads((out/'component-remote-idle-before.json').read_bytes())
    assert stopped==dict(host='strix-3',boot=before['strix-3']['boot'],unit_inactive=True,main_pid_zero=True,cgroup_empty=True)
    base.atom(out/'component-checks.json',helper.component_completion(numerics,remote_result,stopped))


def execute(args):
    binding()  # Refuse before inherited lock attestation/output/children.
    assert args.label == LABEL and re.fullmatch('codex-prefill-[a-z0-9-]+', args.label)
    assert sha(BUNDLE / 'manifest.json') == BUNDLE_SHA and sha(LOCK_SOURCE) == LOCK_SHA
    for name, pin in json.loads((BUNDLE / 'manifest.json').read_text())['files'].items():
        assert sha(BUNDLE / name) == pin, name
    base = module('adaptive_session_base', BUNDLE / 'src/parent-arm.py')
    lock = module('adaptive_session_lock', LOCK_SOURCE)
    lock_receipt = lock.lock_attested()
    out = G / 'runs' / args.label
    out.mkdir()  # Existing outputs are never reused.
    src = out / 'src'
    src.mkdir()
    for name in ('checkpoint-support.py', 'owned-process.py', 'glm_arm.sh', 'glm_rank.sh'):
        shutil.copy2(BUNDLE / 'src' / name, src / name)
    for name, pin in SOURCE_PINS.items():
        assert sha(W / name) == pin
        shutil.copy2(W / name, src / name)
    helper = bind_helper(src / 'measure.py')
    assert sha(W / 'code115k.txt') == PROMPT_SHA
    shutil.copy2(W / 'code115k.txt', src / 'code115k.txt')
    shutil.copy2(Path(__file__), out / 'parent-arm.py')
    if COLLECTION_PLAN is not None:
        shutil.copy2(Path(COLLECTION_PLAN), src/'ordinary-collection-plan.json')
    support = module('adaptive_session_support', src / 'checkpoint-support.py')
    support.idle = lock.idle  # Reuse the reviewed seven-counter authoritative idle gate.
    ownership = module('adaptive_session_owned', src / 'owned-process.py')
    expected = candidate_env(args.adaptive)
    base.atom(out / 'caller-lock.json', lock_receipt)
    base.atom(out / 'expected-env.json', expected)
    base.atom(out / 'source-sha256.json', {str(p.relative_to(out)): sha(p) for p in out.rglob('*') if p.is_file()})

    def run(argv, name, timeout, mode=None):
        return base.run_owned(argv, out / name, timeout, ownership, mode)

    def snapshot(label):
        rows = {}
        for host in HOSTS:
            command = shlex.join(['sudo', '-n', PYTHON, '-B', '-c', support.SNAPSHOT])
            values = run([*SSH, host, command], label + '-' + host + '.jsonl', 12, 'snapshot')
            assert len(values) == 1
            rows[host] = values[0]
        base.atom(out / (label + '.json'), rows)
        return rows

    def chat42(timeout=25):
        support.chat42(out / 'production-chat.json', timeout=timeout)
        choice = json.loads((out / 'production-chat.json').read_text())['choices'][0]
        assert choice['message'].get('content') == '42' and choice['finish_reason'] == 'stop'

    def candidate_snapshot(label):
        rows={}
        for host,(rank,_) in helper.HOSTS.items():
            dest=out/(label+'-'+host+'.json')
            code=identity_code(dest,rank)
            run([*SSH,host,shlex.join(['sudo','-n',PYTHON,'-B','-c',code])],label+'-'+host+'.jsonl',15)
            rows[host]=json.loads(dest.read_bytes())
            assert rows[host]['rank']==rank and rows[host]['boot']==before[host]['boot']
        base.atom(out/(label+'.json'),rows)
        return rows

    def metrics(label):
        rows={}
        for host in helper.HOSTS:
            dest=out/(label+'-'+host+'.json')
            code='import importlib.util,json;from pathlib import Path;'+\
                's=importlib.util.spec_from_file_location("prefill_owned_query",'+repr(str(src/'measure.py'))+');'+\
                'm=importlib.util.module_from_spec(s);s.loader.exec_module(m);v=m.query('+repr(host)+');'+\
                'f=Path('+repr(str(dest))+').open("x");json.dump(v,f,sort_keys=True);f.write("\\n");f.close();'+\
                'print(json.dumps({"status":"NODE_METRICS_SAVED"}))'
            run([*SSH,host,shlex.join(['sudo','-n',PYTHON,'-B','-c',code])],label+'-'+host+'.jsonl',10)
            rows[host]=json.loads(dest.read_bytes())
        base.atom(out/(label+'.json'),rows)
        return rows

    changed = False
    before = None
    failures = []
    checks = dict(session_completed=False, metric_scope_complete=False, same_four_boots_and_dropins=False,
                  restored_exact42_stop=False, restored_strict_idle=False, owned_cleanup_zero=False)

    if COLLECTION_PLAN is not None:
        checks.pop('metric_scope_complete'); checks['ordinary_seal_complete'] = False

    def interrupted(signum, frame):
        raise RuntimeError('Parent interrupted')

    signal.signal(signal.SIGTERM, interrupted)
    signal.signal(signal.SIGINT, interrupted)
    try:
        support.idle(out / 'idle-before.json')
        before = snapshot('before')
        assert all(row['dropins']==[] for row in before.values()), 'DECLARATIVE_BASELINE_NO_DROPINS'
        changed = True
        if COMPONENT_CHECKS:
            component_sequence(run,base,helper,src,out,before)
            checks['session_completed']=checks['metric_scope_complete']=True
        else:
            run(launch_argv(src, expected), 'launch.jsonl', 720)
            support.wait_idle(out / 'idle-candidate.json')
            candidate_before=candidate_snapshot('candidate-before')
            assert all((candidate_before[h]['main_pid'],candidate_before[h]['main_birth'])!=(before[h]['pid'],before[h]['birth'])
                       for h in HOSTS), 'FRESH_CANDIDATE_GENERATION'
            if COLLECTION_PLAN is not None:
                for kind in ('scores', 'full'):
                    argv = [PYTHON, '-B', str(out/'parent-arm.py'), '--collect-ordinary', kind,
                            '--campaign-lock-held', '--out', str(out/('ordinary-'+kind+'.json')),
                            '--ordinary-seal-plan', str(COLLECTION_PLAN),
                            '--ordinary-seal-plan-sha256', COLLECTION_PLAN_SHA]
                    request_owned(base, argv, out/('ordinary-'+kind+'.jsonl'), 300, ownership, lock_receipt)
                checks['session_completed'] = True
                support.wait_idle(out/'idle-after-session.json')
                candidate_after=candidate_snapshot('candidate-after')
                assert candidate_after==candidate_before, 'CANDIDATE_IDENTITY_OR_DIRECTORY_CHANGED'
                base.atom(out/'ordinary-token-seal.json', ordinary_seal(out))
                checks['ordinary_seal_complete'] = True
            else:
                metric_before=metrics('metrics-before')
                request_owned(base, measurement_argv(src, out), out/'request.jsonl', 900, ownership, lock_receipt)
                checks['session_completed'] = True
                support.wait_idle(out / 'idle-after-session.json')
                metric_after=metrics('metrics-after')
                metric_repeat=metrics('metrics-after-repeat')
                candidate_after=candidate_snapshot('candidate-after')
                assert candidate_after==candidate_before, 'CANDIDATE_IDENTITY_OR_DIRECTORY_CHANGED'
                if REAL_OMP:
                    report=helper.real_omp_completion(metric_before,metric_after,metric_repeat,json.loads((out/'cold.json').read_bytes()))
                elif NATIVE_FIRST_OUTPUT:
                    report=helper.first_output_completion(metric_before,metric_after,metric_repeat,json.loads((out/'cold.json').read_bytes()))
                else:
                    report=helper.assess(metric_before,metric_after,metric_repeat,json.loads((out/'cold.json').read_bytes()))
                base.atom(out/'prefill-metrics.json',report)
                checks['metric_scope_complete'] = True
    except BaseException as exc:
        failures.append(dict(phase='candidate', error_type=type(exc).__name__))
        if COLLECTION_PLAN is not None:
            try: failures[-1]['ordinary_failure_evidence'] = ordinary_failure_evidence(out)
            except BaseException as error:
                failures[-1]['ordinary_failure_evidence_error_type'] = type(error).__name__
    finally:
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
        signal.signal(signal.SIGINT, signal.SIG_IGN)
        if changed:
            try:
                run(['env', 'GLM_UNIT=glm53-serve', 'bash', str(src / 'glm_arm.sh'), '--remove'], 'restore.jsonl', 360)
            except BaseException as exc:
                failures.append(dict(phase='remove', error_type=type(exc).__name__))
            deadline = time.monotonic() + 600
            while time.monotonic() < deadline:
                try:
                    chat42(min(25, max(.001, deadline - time.monotonic())))
                    checks['restored_exact42_stop'] = True
                    break
                except Exception:
                    time.sleep(min(2, max(0, deadline - time.monotonic())))
        else:
            try:
                chat42()
                checks['restored_exact42_stop'] = True
            except BaseException as exc:
                failures.append(dict(phase='chat42', error_type=type(exc).__name__))
        try:
            after = snapshot('after')
            assert before is not None and all(before[h]['boot'] == after[h]['boot'] and before[h]['dropins'] == after[h]['dropins'] for h in HOSTS)
            checks['same_four_boots_and_dropins'] = True
        except BaseException as exc:
            failures.append(dict(phase='final-snapshot', error_type=type(exc).__name__))
        try:
            support.wait_idle(out / 'idle-after-restored-chat.json')
            checks['restored_strict_idle'] = True
        except BaseException as exc:
            failures.append(dict(phase='final-idle', error_type=type(exc).__name__))
        owners = {p.name.removesuffix('.owner.json') for p in out.glob('*.owner.json')}
        cleanups = {p.name.removesuffix('.cleanup.json') for p in out.glob('*.cleanup.json')}
        receipts = [json.loads(p.read_text()) for p in out.glob('*.cleanup.json')]
        checks['owned_cleanup_zero'] = bool(owners) and owners == cleanups and all(r['status'] == 'PASS' and r['remaining_owned_descendants'] == [] for r in receipts)
        result = int(bool(failures) or not all(checks.values()))
        base.atom(out / 'parent-result.json', dict(exit=result, adaptive=args.adaptive, failures=failures, checks=checks,
                  measurement_scope=('synthetic mHC numerics on stopped strix3; no model or timing qualification' if COMPONENT_CHECKS else
                                     ('real OMP long-context three-turn coding task; current public oracle only' if REAL_OMP else
                                     ('original ordinary NSR2 token-seal collection only' if COLLECTION_PLAN is not None else
                                      'cold initial OMP prompt; host and per-rank event diagnostic only'))),
                  numerical_equivalence='UNASSESSED', model_quality='UNASSESSED', retained_PM4_backend='UNATTESTED', fleet_exclusive=False,
                  production_PIDs_may_change_due_to_arm_restart=True, caller_lock_required_until_return=True,
                  **({'request_scope':real_omp_request_scope(checks,out)} if REAL_OMP else {})))
    return result


def main():
    global COLLECTION_PLAN, COLLECTION_PLAN_SHA, NATIVE_FIRST_OUTPUT, FIRST_OUTPUT_INPUTS, FIRST_OUTPUT_INPUTS_SHA
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', action='store_true')
    parser.add_argument('--campaign-lock-held', action='store_true')
    parser.add_argument('--adaptive', choices=('0',), default='0')
    parser.add_argument('--label', default=LABEL)
    parser.add_argument('--ordinary-seal-plan', type=Path)
    parser.add_argument('--ordinary-seal-plan-sha256')
    parser.add_argument('--ordinary-seal-plan-template', action='store_true')
    parser.add_argument('--collect-ordinary', choices=('scores', 'full'))
    parser.add_argument('--out', type=Path)
    parser.add_argument('--native-first-output', action='store_true')
    parser.add_argument('--first-output-inputs', type=Path)
    parser.add_argument('--first-output-inputs-sha256')
    args=parser.parse_args()
    if COMPONENT_CHECKS:
        assert not (args.native_first_output or args.collect_ordinary or args.ordinary_seal_plan or args.ordinary_seal_plan_template), 'EXCLUSIVE_COMPONENT_CHECKS_MODE'
    assert (args.first_output_inputs is None)==(args.first_output_inputs_sha256 is None), 'FIRST_OUTPUT_INPUTS_ALL_OR_NONE'
    if args.native_first_output:NATIVE_FIRST_OUTPUT=True
    if args.first_output_inputs is not None:
        assert NATIVE_FIRST_OUTPUT, 'FIRST_OUTPUT_INPUTS_REQUIRE_DIAGNOSTIC'
        assert FIRST_OUTPUT_INPUTS is None or (str(args.first_output_inputs)==FIRST_OUTPUT_INPUTS and
               args.first_output_inputs_sha256==FIRST_OUTPUT_INPUTS_SHA), 'FIRST_OUTPUT_FROZEN_INPUT_BINDING'
        FIRST_OUTPUT_INPUTS,FIRST_OUTPUT_INPUTS_SHA=str(args.first_output_inputs),args.first_output_inputs_sha256
    assert (args.ordinary_seal_plan is None) == (args.ordinary_seal_plan_sha256 is None), 'ORDINARY_PLAN_ALL_OR_NONE'
    if args.ordinary_seal_plan is not None:
        COLLECTION_PLAN, COLLECTION_PLAN_SHA = str(args.ordinary_seal_plan), args.ordinary_seal_plan_sha256
    assert type(NATIVE_FIRST_OUTPUT) is bool and not (NATIVE_FIRST_OUTPUT and
        (COLLECTION_PLAN is not None or args.collect_ordinary is not None or args.ordinary_seal_plan_template)), 'EXCLUSIVE_REQUEST_DIAGNOSTIC'
    if args.ordinary_seal_plan_template:
        assert not args.run and args.collect_ordinary is None
        print(json.dumps(ordinary_source_plan(), indent=2, sort_keys=True)); return 0
    if args.collect_ordinary is not None:
        assert not args.run and args.campaign_lock_held
        print(json.dumps(collect_ordinary(args.collect_ordinary, args.out), sort_keys=True)); return 0
    if not args.run:
        print(json.dumps(local_plan(),indent=2,sort_keys=True));return 0
    assert args.campaign_lock_held
    return execute(args)


if __name__ == '__main__':
    raise SystemExit(main())
