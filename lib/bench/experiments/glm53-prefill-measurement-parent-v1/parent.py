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
MEASURE_SHA = '4637acc3bdb9b264c673d25620a8bbbeda327886a3f67ecad4f3f3a4c2be1cef'
SOURCE_PLAN = ASSETS / 'source-plan.json'
SOURCE_PLAN_SHA = 'd10981413edfc6228f7afb5e374943558e22ba008021bfb3982bade0446a0dc2'
W = G / 'codex/omp-static-graph-fixture-v2'
IDENTITY_SOURCE = BENCH / 'glm53-moe-operand-capture-arm-v2.py'
IDENTITY_SHA = '93a8a199074d025669cc504de4d363efd5117c3b84a70040a73f3a5d47044799'
LABEL = 'codex-prefill-current-nsr2-v3'
SEMANTIC_NONCE = None  # Original LABEL behavior unless root binds a common nonce.
MOE_WMMA = None  # Explicit0/1 only after same-package overlay/stage binding.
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


def candidate_env(adaptive):
    assert adaptive == '0'
    result = dict(GLM_RUNTIME=RUNTIME, GLM_SERVE_BIN=SERVE+'/bin/glm53-serve',
                GLM_CONTEXT_LENGTH='131072', GLM_MAX_TOTAL_TOKENS='131072',
                GLM_MEMORY_FRACTION='0.75', GLM_PREFILL_CHUNK='1024',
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
    return result


def launch_argv(src, env):
    return ['env', 'GLM_COPY_PATHS=' + SERVE, 'GLM_WAIT=600', 'GLM_UNIT=glm53-serve',
            'bash', str(src / 'glm_arm.sh'), RUNTIME,
            *(key + '=' + value for key, value in sorted(env.items()) if key != 'GLM_RUNTIME')]


def measurement_argv(src, out):
    return [PYTHON, '-B', str(src/'measure.py'), '--request', '--campaign-lock-held',
            '--out', str(out/'cold.json')]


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
    assert set(expected) in (metric_keys, metric_keys|set(tuning)|{'SGLANG_GLM53_MOE_WMMA'})
    if set(expected)!=metric_keys:
        assert expected['SGLANG_GLM53_MOE_WMMA'] in ('0','1')
        assert all(expected[k]==v for k,v in tuning.items())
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
    return helper.plan()


def binding():
    assert all(globals()[k] is not None for k in ('RUNTIME','SERVE','STAGE','STAGE_SHA')), 'PREFILL_ROOT_SCOPE_UNBOUND'
    helper=module('prefill_measurement_binding',MEASURE)
    helper.RUNTIME,helper.SERVE,helper.STAGE,helper.STAGE_SHA,helper.LABEL=RUNTIME,SERVE,STAGE,STAGE_SHA,LABEL
    helper.SEMANTIC_NONCE,helper.MOE_WMMA=SEMANTIC_NONCE,MOE_WMMA
    helper.bound()
    assert not (G/'runs'/LABEL).exists(), 'FRESH_PREFILL_LABEL'
    return helper


def local_plan():
    value=source_plan()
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
    if MOE_WMMA is not None:
        expected.update({k:v for k,v in candidate_env('0').items() if k.startswith('SGLANG_GLM53_MOE_WMMA')})
    return inspect.getsource(selected_environment)+'\n'+text+'\nidentity_query('+repr(str(destination))+','+str(rank)+','+repr(expected)+')\n'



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

    def interrupted(signum, frame):
        raise RuntimeError('Parent interrupted')

    signal.signal(signal.SIGTERM, interrupted)
    signal.signal(signal.SIGINT, interrupted)
    try:
        support.idle(out / 'idle-before.json')
        before = snapshot('before')
        assert all(row['dropins']==[] for row in before.values()), 'DECLARATIVE_BASELINE_NO_DROPINS'
        changed = True
        run(launch_argv(src, expected), 'launch.jsonl', 720)
        support.wait_idle(out / 'idle-candidate.json')
        candidate_before=candidate_snapshot('candidate-before')
        assert all((candidate_before[h]['main_pid'],candidate_before[h]['main_birth'])!=(before[h]['pid'],before[h]['birth'])
                   for h in HOSTS), 'FRESH_CANDIDATE_GENERATION'
        metric_before=metrics('metrics-before')
        request_owned(base, measurement_argv(src, out), out/'request.jsonl', 900, ownership, lock_receipt)
        checks['session_completed'] = True
        support.wait_idle(out / 'idle-after-session.json')
        metric_after=metrics('metrics-after')
        metric_repeat=metrics('metrics-after-repeat')
        candidate_after=candidate_snapshot('candidate-after')
        assert candidate_after==candidate_before, 'CANDIDATE_IDENTITY_OR_DIRECTORY_CHANGED'
        report=helper.assess(metric_before,metric_after,metric_repeat,json.loads((out/'cold.json').read_bytes()))
        base.atom(out/'prefill-metrics.json',report)
        checks['metric_scope_complete'] = True
    except BaseException as exc:
        failures.append(dict(phase='candidate', error_type=type(exc).__name__))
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
                  measurement_scope='cold initial OMP prompt; host and per-rank event diagnostic only',
                  numerical_equivalence='UNASSESSED', model_quality='UNASSESSED', retained_PM4_backend='UNATTESTED', fleet_exclusive=False,
                  production_PIDs_may_change_due_to_arm_restart=True, caller_lock_required_until_return=True))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', action='store_true')
    parser.add_argument('--campaign-lock-held', action='store_true')
    parser.add_argument('--adaptive', choices=('0',), default='0')
    parser.add_argument('--label', default=LABEL)
    args=parser.parse_args()
    if not args.run:
        print(json.dumps(local_plan(),indent=2,sort_keys=True));return 0
    assert args.campaign_lock_held
    return execute(args)


if __name__ == '__main__':
    raise SystemExit(main())
