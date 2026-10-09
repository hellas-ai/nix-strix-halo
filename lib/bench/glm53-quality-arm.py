#!/usr/bin/env python3
"""Freeze a quality bundle offline, then run one restoring stage under a caller lease.

Only prepare is offline. plain/nextn/replay are parent-operated live commands.
Each live stage restores production and checks exact chat 42 and unchanged boots
before returning, including failure, timeout and SIGINT/SIGTERM paths.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import errno
import fcntl
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import re
import shlex
import shutil
import signal
import subprocess
import sys
import time
import urllib.request

CAMPAIGN = Path('/mnt/Home/src/nixos-config/artifacts/glm53-campaign')
HOST_RANKS = [('strix-3', 0), ('strix-4', 1), ('strix-2', 2), ('strix-1', 3)]
SSH = ['ssh', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=5']
SOURCE_FILES = [
    'lib/bench/glm53-quality-arm.py', 'lib/bench/glm53-quality-fixtures.py',
    'lib/bench/test-glm53-quality-arm.py',
    'lib/bench/results/glm53-quality-protocol-2026-10-09.json',
    'lib/bench/test-glm53-quality-fixtures.py', 'lib/bench/glm53-generated-prefix-check.py',
    'lib/bench/test-glm53-generated-prefix-check.py', 'lib/bench/glm53-indexer-boundary-smoke.py',
    'pkgs/sglang/glm53/tests/spec-graph-http-smoke.py',
]
COMMON_ENV = {
    'GLM_UNIT': 'glm53-serve', 'GLM_MEMORY_FRACTION': '0.83', 'GLM_MAX_TOTAL_TOKENS': '196608',
    'GLM_CONTEXT_LENGTH': '131072', 'GLM_MAX_REQUESTS': '4', 'GLM_PREFILL_CHUNK': '1024',
    'GLM_PM4': '1', 'GLM_RADIX_CACHE': '1', 'GLM_CUDA_GRAPH': '1', 'SPT_NOENV': '1',
    'SGLANG_GLM53_ADAPTIVE_PREFILL': '0', 'SGLANG_GLM53_INDEXER_16K_GRAPH': '0',
    'SGLANG_GLM53_CACHE_DEPTH_DIAGNOSTIC': '0',
    'SGLANG_GLM53_HIP_SPEC_SAMPLING': '1', 'SGLANG_GLM53_HIP_PARALLEL_SPEC_SAMPLING': '0',
    'SGLANG_GLM53_MTP_VERIFY_WIDTHS': '4,4,2,2', 'SGLANG_GLM53_GRAPH_TIMING': '1',
    'SGLANG_GLM53_GRAPH_TIMING_EVERY': '32', 'SGLANG_GLM53_GRAPH_TIMING_SLOTS': '8',
    'SGLANG_GLM53_MOE_WMMA': '1', 'SGLANG_GLM53_MHC_PREFILL': '1',
    'SGLANG_GLM53_MHC_SINGLE_PART': '1', 'SGLANG_GLM53_MHC_COMBINE_NORM': '1',
    'SGLANG_GLM53_WMMA_GEMV_MAX_ROWS': '32', 'SGLANG_GLM53_WMMA_GEMV_MIN_ROWS': '1',
    'SGLANG_GLM53_WMMA_GEMV_TUNED': '1', 'SGLANG_GLM53_ROUTER_GEMV_MAX_ROWS': '32',
    'SGLANG_GLM53_MOE_GROUPED': '1', 'SGLANG_GLM53_SPARSE_MLA_RDNA': '1',
    'SGLANG_GLM53_MOE_SKIP_ZERO_ROUTES': '1', 'SGLANG_GLM53_WMMA_PAD_WEIGHTS': '1',
    'SGLANG_GLM53_LIVE_ROWS': '1', 'SGLANG_GLM53_FUSED_QKVBFG': '1',
    'SGLANG_DSV41_MSAR': '1', 'SGLANG_DSV41_MSAR_PROXY_CPU': 'auto',
    'SGLANG_GLM53_WMMA_GEMV': '1', 'SGLANG_GLM53_MOE_GEMV_MAX_ROWS': '16',
    'SGLANG_GLM53_KDA_NOSYNC': '1', 'SGLANG_GLM53_ROUTER_GEMV': '1',
    'SGLANG_GLM53_BF16_SHADOW_MIN_M': '16', 'SGLANG_ROCM_TRITON_RMSNORM': '1',
    'NCCL_MIN_NCHANNELS': '4', 'NCCL_MAX_NCHANNELS': '4',
}
PLAIN_ARGS = '--prefill-decode-interval 1 --cuda-graph-bs-decode 1 2 3 4'
NEXTN_ARGS = PLAIN_ARGS + (' --speculative-algorithm NEXTN --speculative-num-steps 3'
    ' --speculative-eagle-topk 1 --speculative-num-draft-tokens 4 --speculative-use-rejection-sampling')
TIMING_FIELDS = (
    'forward_mode', 'raw_batch_size', 'raw_num_tokens', 'captured_key_size', 'capture_size_unit',
    'captured_num_tokens', 'captured_tokens_per_request', 'ragged_verify', 'attention_variant',
    'lora_variant', 'stream_index', 'live_context_lengths', 'live_context_max', 'sampled_step',
    'rank', 'worker', 'pid', 'diagnostic', 'gpu_interval', 'scope', 'host_graph_submit_ms',
    'host_runner_submit_ms', 'host_submit_end_monotonic_ns', 'graph_gpu_elapsed_ms',
    'collected_on_step', 'samples_dropped_busy_ring',
)


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write(path, value):
    Path(path).write_text(json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + '\n')


def check(condition, message):
    if not condition:
        raise RuntimeError(message)


def load_module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def require_lease(fd, lock):
    """Prove the supplied open description already owns this exact exclusive flock.

    A fresh descriptor must conflict, while reassertion on the inherited one must
    succeed. An unlocked FD and another process's locked FD both fail. Never
    unlock the inherited description; child subprocesses close it by default.
    """
    actual, expected = os.fstat(fd), Path(lock).stat()
    check((actual.st_dev, actual.st_ino) == (expected.st_dev, expected.st_ino), 'Lease FD is not cluster.lock')
    with open(lock, 'rb') as independent:
        try:
            fcntl.flock(independent, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as error:
            if error.errno not in (errno.EACCES, errno.EAGAIN):
                raise
        else:
            fcntl.flock(independent, fcntl.LOCK_UN)
            raise RuntimeError('Caller has not acquired the exclusive cluster lease')
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError as error:
        raise RuntimeError('Cluster lease belongs to another open description') from error
    os.set_inheritable(fd, False)


def proc_group_members(pgid):
    members = []
    for path in Path('/proc').iterdir():
        if not path.name.isdecimal():
            continue
        try:
            tail = (path / 'stat').read_text().rsplit(')', 1)[1].split()
            if int(tail[2]) == pgid and tail[0] != 'Z':
                members.append(int(path.name))
        except (FileNotFoundError, ProcessLookupError, PermissionError):
            continue
    return members


def terminate_owned_group(child, grace=2):
    # Caller has not reaped the leader; its PID reserves the group identity.
    for sig, seconds in ((signal.SIGTERM, grace), (signal.SIGKILL, grace)):
        if not proc_group_members(child.pid):
            break
        try:
            os.killpg(child.pid, sig)
        except ProcessLookupError:
            break
        end = time.monotonic() + seconds
        while proc_group_members(child.pid) and time.monotonic() < end:
            time.sleep(.05)
    check(not proc_group_members(child.pid), 'Owned process group still has live members')


def run_owned(argv, log, timeout, env=None):
    """Bound a process tree on success as well as failure; never broad pkill."""
    with Path(log).open('a') as output:
        child = subprocess.Popen(argv, stdout=output, stderr=subprocess.STDOUT,
            start_new_session=True, env=env, close_fds=True)
        end, heartbeat = time.monotonic() + timeout, time.monotonic() + 15
        try:
            while True:
                state = os.waitid(os.P_PID, child.pid, os.WEXITED | os.WNOHANG | os.WNOWAIT)
                if state is not None:
                    code = state.si_status if state.si_code == os.CLD_EXITED else -state.si_status
                    break
                if time.monotonic() >= end:
                    raise subprocess.TimeoutExpired(argv, timeout)
                if time.monotonic() >= heartbeat:
                    print(json.dumps({'event': 'phase-heartbeat', 'log': Path(log).name}), flush=True)
                    heartbeat = time.monotonic() + 15
                time.sleep(.05)
        finally:
            # Includes descendants remaining after a successful shell leader.
            terminate_owned_group(child)
            child.wait(timeout=5)
        if code:
            raise subprocess.CalledProcessError(code, argv)


def environments(runtime, serve):
    common = dict(COMMON_ENV, GLM_RUNTIME=str(runtime), GLM_SERVE_BIN=str(serve / 'bin/glm53-serve'))
    return {name: dict(common, GLM_EXTRA_ARGS=args) for name, args in
        (('plain', PLAIN_ARGS), ('nextn', NEXTN_ARGS), ('replay', PLAIN_ARGS))}


def validate_protocol(protocol, plan, source_root):
    check(protocol['plan_sha256'] == digest(plan / 'plan.json'), 'Protocol/plan hash mismatch')
    for name, sha in protocol['source_helpers'].items():
        check(digest(source_root / name) == sha, 'Protocol source helper changed: ' + name)
    names = [step['stage'] for step in protocol['steps']]
    check(len(names) == 22 and names.count('nextn') == 6 and names.count('plain') == 8,
        'Unexpected frozen protocol stages')
    for step in protocol['steps']:
        check(step['argv'][0] == 'python3' and step['argv'][1] in SOURCE_FILES, 'Unexpected protocol command')
    check(protocol['draw_family']['max_total_draw_seconds_per_arm'] == 450, 'Draw budget changed')


def prepare(args):
    root = args.source_root.resolve()
    plan = args.plan.resolve()
    runtime, serve = args.runtime.resolve(), args.serve.resolve()
    for path in (runtime, serve):
        check(re.fullmatch(r'/nix/store/[a-z0-9]{32}-[A-Za-z0-9+._-]+', str(path)) is not None,
            'Runtime/launcher must be exact store pins')
    check((runtime / 'bin/sglang-python').is_file(), 'Runtime wrapper missing')
    launcher = serve / 'bin/glm53-serve'
    text = launcher.read_text()
    check('GLM_SGLANG_BIN=' + str(runtime) + '/bin/sglang' in text, 'Launcher/runtime pin mismatch')
    python_match = re.search(r'export GLM_PYTHON=(/nix/store/[a-z0-9]{32}-[^\s]+/bin/python3)', text)
    check(python_match is not None, 'Launcher base Python pin missing')
    protocol_path = args.protocol or root / 'lib/bench/results/glm53-quality-protocol-2026-10-09.json'
    protocol = json.loads(protocol_path.read_bytes())
    validate_protocol(protocol, plan, root)
    args.out.mkdir(parents=True, exist_ok=False)
    (args.out / 'src').mkdir()
    shutil.copytree(plan, args.out / 'plan')
    shutil.copyfile(protocol_path, args.out / 'protocol.json')
    for name in SOURCE_FILES:
        dest = args.out / 'src' / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(root / name, dest)
    (args.out / 'guards').mkdir()
    for name in ('glm_arm.sh', 'glm_rank.sh', 'CLUSTER_NOTES.md'):
        shutil.copyfile(args.campaign / name, args.out / 'guards' / name)
    envs = environments(runtime, serve)
    write(args.out / 'expected-env.json', envs)
    run_owned([sys.executable, str(args.out / 'src/lib/bench/test-glm53-quality-arm.py')],
        args.out / 'driver-cpu.log', 120)
    run_owned([sys.executable, str(args.out / 'src/lib/bench/test-glm53-quality-fixtures.py'),
        '--plan', str(args.out / 'plan')], args.out / 'offline-preflight.log', 120)
    # Exact installed-source CPU checks, with device visibility and networking
    # unavailable to the fixture. These import torch CPU and AST-load methods.
    source = runtime / 'lib/python3.13/site-packages/sglang'
    cpu_env = dict(os.environ, ROCR_VISIBLE_DEVICES='', HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1')
    run_owned([str(runtime / 'bin/sglang-python'),
        str(args.out / 'src/lib/bench/test-glm53-generated-prefix-check.py'), '--source', str(source)],
        args.out / 'installed-source-cpu.log', 180, env=cpu_env)
    files = {str(p.relative_to(args.out)): digest(p) for p in args.out.rglob('*') if p.is_file()}
    manifest = {'status': 'PREPARED_NOT_RUN', 'campaign': str(args.campaign.resolve()),
        'runtime': str(runtime), 'serve': str(serve), 'remote_python': python_match.group(1),
        'launcher_sha256': digest(launcher), 'source_root': str(root), 'files': files,
        'draw_soft_seconds_per_arm': 450, 'draw_hard_phase_seconds': [200, 290],
        'stage_quality_seconds': {'plain': 1200, 'nextn': 1200, 'replay': 600},
        'startup_seconds': 720, 'restore_remove_seconds': 360, 'restore_chat_seconds': 620,
        'limits': protocol['pass_meaning']}
    write(args.out / 'bundle.json', manifest)
    print(json.dumps({'status': 'PREPARED_NOT_RUN', 'bundle': str(args.out), 'sha256': digest(args.out / 'bundle.json')}))


def verify_bundle(bundle):
    manifest = json.loads((bundle / 'bundle.json').read_bytes())
    for name, sha in manifest['files'].items():
        check(digest(bundle / name) == sha, 'Frozen bundle modified: ' + name)
    check(digest(Path(manifest['serve']) / 'bin/glm53-serve') == manifest['launcher_sha256'], 'Pinned launcher modified')
    return manifest


def command_steps(bundle, out, url, stage):
    protocol = json.loads((bundle / 'protocol.json').read_bytes())
    allowed = {'plain': {'plain', 'offline-before-nextn', 'offline-plain'},
        'nextn': {'nextn', 'offline-nextn'}, 'replay': {'plain-after-nextn', 'offline-compare'}}[stage]
    replace = {'<arm_url>': url, '<plain_arm_url>': url,
        '<plain_out>': str(out / 'plain'), '<nextn_out>': str(out / 'nextn'),
        '<replay_out>': str(out / 'replay'), '<comparison_out>': str(out / 'comparisons'),
        '<selection_dir>': str(out / 'selection'), '<plain_laws_dir>': str(out / 'plain-laws'),
        '<nextn_laws_dir>': str(out / 'nextn-laws')}
    steps = []
    frozen_plan = '/mnt/Home/src/nixos-config/artifacts/glm53-campaign/codex/quality-plan-v1'
    for index, step in enumerate(protocol['steps']):
        if step['stage'] not in allowed:
            continue
        argv = [sys.executable, str(bundle / 'src' / step['argv'][1])]
        for word in step['argv'][2:]:
            for key, value in replace.items():
                word = word.replace(key, value)
            word = word.replace(frozen_plan, str(bundle / 'plan'))
            check('<' not in word, 'Unexpanded protocol placeholder')
            argv.append(word)
        seconds = 300
        if 'draws' in argv:
            seconds = 200 if argv[argv.index('--max-seconds') + 1] == '180' else 290
        elif 'laws' in argv or 'select' in argv or 'compare' in argv:
            seconds = 90
        steps.append({'index': index, 'stage': step['stage'], 'argv': argv,
            'purpose': step['purpose'], 'timeout': seconds})
    return steps


def http_json(url, body=None, timeout=10):
    request = urllib.request.Request(url, data=None if body is None else json.dumps(body).encode(),
        headers={} if body is None else {'Content-Type': 'application/json'})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.load(response)


def wait_idle(url, seconds=30):
    deadline = time.monotonic() + seconds
    while True:
        loads = http_json(url + '/v1/loads?include=core')['loads']
        keys = ('num_running_reqs', 'num_waiting_reqs', 'num_waiting_uncached_tokens', 'num_active_tokens')
        check(isinstance(loads, list) and bool(loads), 'Idle load counters unavailable')
        check(all(all(type(row.get(key)) is int and row[key] >= 0 for key in keys) for row in loads),
            'Idle load counters must be nonnegative integers for all four fields')
        if all(all(row[key] == 0 for key in keys) for row in loads):
            return
        check(time.monotonic() < deadline, 'Server is busy; caller must wait for idle')
        time.sleep(.5)


def boots(remote_python, verify=False):
    script = "cat /proc/sys/kernel/random/boot_id"
    if verify:
        script = ('test ! -e /run/systemd/system/glm53-serve.service.d/99-glm53.conf && '
            'systemctl is-active --quiet glm53-serve && ' + script)
    result = {}
    for host, _ in HOST_RANKS:
        value = subprocess.check_output(SSH + [host, script], text=True, timeout=15).strip()
        check(re.fullmatch(r'[a-f0-9-]{36}', value) is not None, 'Invalid boot ID')
        result[host] = value
    return result


def remote_json(host, python, code, timeout=20):
    # Only print restricted JSON; never record raw environ/cmdline/server args.
    return json.loads(subprocess.check_output(SSH + [host, 'sudo -n ' + shlex.quote(python)
        + ' -c ' + shlex.quote(code)], text=True, timeout=timeout))


def configuration(bundle, manifest, expected, url, stage):
    records = {}
    for host, rank in HOST_RANKS:
        code = '''import json,os,re,subprocess
from pathlib import Path
expected=EXPECTED
rank=RANK
cgroup=subprocess.check_output(['systemctl','show','glm53-serve','-p','ControlGroup','--value'],text=True).strip()
assert cgroup.startswith('/') and cgroup!='/'
pids={int(p) for f in (Path('/sys/fs/cgroup')/cgroup.lstrip('/')).rglob('cgroup.procs') for p in f.read_text().split()}
found=[]
for pid in pids:
 try:
  command=Path(f'/proc/{pid}/cmdline').read_bytes().replace(b'\\0',b' ').decode()
  if command.startswith('sglang::scheduler'): found.append((pid,command))
 except FileNotFoundError: pass
assert len(found)==1, 'Expected one scheduler in serving cgroup'
pid,command=found[0]
assert re.findall(r'(?:^|_)TP(\\d+)(?:_|\\s|$)',command)==[str(rank)], 'Scheduler rank mismatch'
birth=int(Path(f'/proc/{pid}/stat').read_text().rsplit(')',1)[1].split()[19])
env=dict(x.split('=',1) for x in Path(f'/proc/{pid}/environ').read_bytes().decode().split('\\0') if '=' in x)
bad=[key for key,value in expected.items() if env.get(key)!=value]
assert not bad, 'Whitelisted environment mismatch keys: '+','.join(bad)
assert env.get('ROCP_TOOL_ATTACH')!='1', 'Unexpected profiler attachment'
assert not any((p/'comm').read_text().strip()=='rocp-bg-attach' for p in Path(f'/proc/{pid}/task').iterdir())
assert int(Path(f'/proc/{pid}/stat').read_text().rsplit(')',1)[1].split()[19])==birth
print(json.dumps({'rank':rank,'pid':pid,'birth':birth,'hostname':os.uname().nodename,
 'environment_matches':True,'matched_keys':sorted(expected)}))
'''.replace('EXPECTED', repr(expected)).replace('RANK', str(rank))
        records[host] = remote_json(host, manifest['remote_python'], code)
    quality = load_module(bundle / 'src/lib/bench/glm53-generated-prefix-check.py', 'arm_quality')
    server = quality.snapshot(http_json(url + '/server_info'))
    wanted = {'chunked_prefill_size': 1024, 'context_length': 131072, 'max_running_requests': 4,
        'max_total_num_tokens': 196608, 'mem_fraction_static': .83, 'prefill_decode_interval': 1,
        'tp_size': 4, 'nnodes': 4}
    for key, value in wanted.items():
        check(server.get(key) == value, 'Resolved server configuration mismatch: ' + key)
    if stage == 'nextn':
        check(server['speculative_algorithm'] in ('NEXTN', 'EAGLE')
            and server['speculative_use_rejection_sampling'] is True
            and server['speculative_num_steps'] == 3 and server['speculative_num_draft_tokens'] == 4,
            'Resolved NEXTN sampling configuration mismatch')
    else:
        check(server['speculative_algorithm'] is None, 'Resolved plain configuration mismatch')
    return {'status': 'PASS_MATCHED_CONFIGURATION', 'nodes': records, 'server': server}


def journal_source(since):
    # Execute filtering remotely before stdout crosses SSH or touches a file.
    return '''import json,subprocess
fields=FIELDS
raw=subprocess.check_output(['journalctl','-u','glm53-serve','--no-pager','-o','cat','--since','@SINCE'],text=True)
rows=[]
warnings=errors=0
for line in raw.splitlines():
 warnings += int('WARNING' in line)
 errors += int('ERROR' in line or 'Traceback (most recent call last)' in line)
 if 'GLM53_GRAPH_TIMING ' not in line: continue
 try: row=json.loads(line.split('GLM53_GRAPH_TIMING ',1)[1])
 except ValueError: continue
 rows.append({key:row[key] for key in fields if key in row})
print(json.dumps({'lines_seen':len(raw.splitlines()),'warning_lines':warnings,'error_lines':errors,'timings':rows}))
'''.replace('FIELDS', repr(TIMING_FIELDS)).replace('SINCE', str(int(since)))


def collect_journals(manifest, since, dest):
    result = {}
    def collect(item):
        host, _ = item
        return host, remote_json(host, manifest['remote_python'], journal_source(since), timeout=45)
    with ThreadPoolExecutor(max_workers=4) as pool:
        for host, row in pool.map(collect, HOST_RANKS):
            result[host] = row
            write(dest / (host + '-journal-safe.json'), row)
    return result


def clock_marks(manifest):
    code = "import json,time; print(json.dumps({'host_monotonic_ns':time.perf_counter_ns()}))"
    marks = {}
    def collect(item):
        host, _ = item
        return host, remote_json(host, manifest['remote_python'], code)
    with ThreadPoolExecutor(max_workers=4) as pool:
        for host, row in pool.map(collect, HOST_RANKS):
            check(type(row.get('host_monotonic_ns')) is int and row['host_monotonic_ns'] > 0,
                'Numeric remote clock mark unavailable')
            marks[host] = row['host_monotonic_ns']
    return marks


def timing_coverage(journals, stage, draw_window):
    rows = [row for result in journals.values() for row in result['timings']]
    mode = 'TARGET_VERIFY' if stage == 'nextn' else 'DECODE'
    check(draw_window is not None, 'C4 draw-phase clock bracket missing')
    per_rank = {}
    for host, rank in HOST_RANKS:
        low, high = draw_window['before'][host], draw_window['after'][host]
        check(type(low) is int and type(high) is int and 0 < low < high, 'Invalid C4 draw-phase clock bracket')
        selected = [row for row in journals[host]['timings'] if row.get('rank') == rank
            and row.get('worker') == 'target' and row.get('forward_mode') == mode
            and row.get('raw_batch_size') == 4 and type(row.get('host_submit_end_monotonic_ns')) is int
            and low <= row['host_submit_end_monotonic_ns'] <= high]
        check(selected, 'Actual C4 draw-phase target ' + mode + ' graph timing missing on ' + host)
        for row in selected:
            check(row['raw_num_tokens'] > 0 and row['graph_gpu_elapsed_ms'] > 0, 'Invalid actual C4 timing metadata')
            check(row['raw_num_tokens'] == (8 if stage == 'nextn' else 4),
                'C4 target live rows do not match the frozen width policy')
        per_rank[host] = {'rank': rank, 'samples': len(selected)}
    return {'status': 'OBSERVED_C4_DRAW_TARGET_GRAPH', 'mode': mode, 'per_rank': per_rank,
        'draft_samples': sum(row.get('worker') == 'draft' for row in rows),
        'limit': 'Sampled launch-stream graph span includes dependencies and TP waits; no physical DRAM or kernel-busy claim.'}


def chat42(url, dest, seconds=600):
    end = time.monotonic() + seconds
    while True:
        try:
            body = {'model': 'glm-5.3-flash', 'messages': [{'role': 'user',
                'content': 'What is 6*7? Answer with just the number.'}], 'max_tokens': 96, 'temperature': 0}
            reply = http_json(url + '/v1/chat/completions', body, timeout=20)
            check((reply['choices'][0]['message'].get('content') or '').strip() == '42', 'Production chat did not answer exactly 42')
            write(dest, {'status': 'PASS', 'answer': '42'})
            return
        except Exception:
            check(time.monotonic() < end, 'Production exact chat 42 restoration failed')
            time.sleep(2)


def tree_hashes(root):
    return {str(path.relative_to(root)): digest(path) for path in root.rglob('*.json') if path.is_file()}


def prior_receipt(out, stage, bundle_sha):
    path = out / (stage + '-receipt.json')
    receipt = json.loads(path.read_bytes())
    check(receipt['status'] == 'PASS_STAGE' and receipt['bundle_sha256'] == bundle_sha
        and receipt['restored'] is True, 'Prior stage did not pass and restore')
    for name, sha in receipt['quality_files'].items():
        check(digest(out / name) == sha, 'Prior quality artifact changed: ' + name)
    return receipt


def live(args):
    bundle, out = args.bundle.resolve(), args.out.resolve()
    manifest = verify_bundle(bundle)
    campaign = Path(manifest['campaign'])
    require_lease(args.lock_fd, campaign / 'cluster.lock')
    check(args.url.rstrip('/') == 'http://strix-3:31041', 'This restoring cluster driver uses the fixed rank0 URL')
    bundle_sha = digest(bundle / 'bundle.json')
    if args.stage == 'plain':
        out.mkdir(parents=True, exist_ok=False)
        for name in ('plain', 'selection', 'plain-laws', 'nextn-laws', 'comparisons'):
            (out / name).mkdir()
    else:
        prior_receipt(out, 'plain', bundle_sha)
        if args.stage == 'replay':
            prior_receipt(out, 'nextn', bundle_sha)
        freeze = json.loads((out / 'anchor-freeze.json').read_bytes())
        check(freeze['status'] == 'FROZEN_BEFORE_NEXTN' and freeze['bundle_sha256'] == bundle_sha,
            'Plain anchor freeze is missing or belongs to another bundle')
    dest = out / (args.stage + '-arm')
    dest.mkdir()
    if args.stage != 'plain':
        (out / args.stage).mkdir()
    write(dest / 'invocation.json', {'stage': args.stage, 'bundle_sha256': bundle_sha,
        'runtime': manifest['runtime'], 'serve': manifest['serve']})
    expected = json.loads((bundle / 'expected-env.json').read_bytes())[args.stage]
    write(dest / 'expected-env.json', expected)
    events = dest / 'phases.jsonl'
    def event(value):
        value = dict(value, wall_time=time.time())
        with events.open('a') as stream:
            stream.write(json.dumps(value, sort_keys=True, allow_nan=False) + '\n')
        print(json.dumps(value), flush=True)
    def interrupted(signum, frame):
        raise RuntimeError('Parent quality arm interrupted by signal ' + str(signum))
    old_handlers = {sig: signal.signal(sig, interrupted) for sig in (signal.SIGTERM, signal.SIGINT)}
    changed, restored, status, failure, journals, draw_window = False, False, 'FAIL_STAGE', None, None, None
    before, start_epoch = None, int(time.time())
    try:
        wait_idle(args.url)
        before = boots(manifest['remote_python'], verify=True)
        write(dest / 'boots-before.json', before)
        # Campaign helper snapshots detect concurrent edits before mutation.
        for name in ('glm_arm.sh', 'glm_rank.sh'):
            check(digest(campaign / name) == digest(bundle / 'guards' / name), 'Campaign guard changed: ' + name)
        with (campaign / 'runs/sequence.log').open('a') as stream:
            stream.write(f'{time.time():.3f} {out.name}/{args.stage} quality arm acquired lease\n')
        launch_env = dict(os.environ, GLM_UNIT='glm53-serve', GLM_COPY_PATHS=manifest['serve'], GLM_WAIT='600')
        launch = ['bash', str(bundle / 'guards/glm_arm.sh'), manifest['runtime']]
        launch.extend(key + '=' + value for key, value in sorted(expected.items()) if key != 'GLM_RUNTIME')
        event({'event': 'startup-start', 'timeout': manifest['startup_seconds']})
        changed = True  # A failed/partial launch still requires full restoration.
        run_owned(launch, dest / 'arm.log', manifest['startup_seconds'], env=launch_env)
        event({'event': 'startup-complete'})
        wait_idle(args.url)
        write(dest / 'configuration.json', configuration(bundle, manifest, expected, args.url, args.stage))
        deadline = time.monotonic() + manifest['stage_quality_seconds'][args.stage]
        steps = command_steps(bundle, out, args.url, args.stage)
        for step in steps:
            remaining = deadline - time.monotonic()
            check(remaining > 0, 'Predeclared stage quality budget exhausted')
            event({'event': 'phase-start', 'index': step['index'], 'purpose': step['purpose'],
                'timeout': min(step['timeout'], remaining)})
            c4_draw = 'draws' in step['argv'] and any(word.endswith('/c4-laws.json') for word in step['argv'])
            if c4_draw:
                draw_window = {'protocol_index': step['index'], 'before': clock_marks(manifest)}
                event({'event': 'c4-draw-clock-before', **draw_window})
                remaining = deadline - time.monotonic()
                check(remaining > 0, 'Stage budget exhausted while collecting C4 clock marks')
            run_owned(step['argv'], dest / f"phase-{step['index']:02d}.log", min(step['timeout'], remaining))
            if c4_draw:
                draw_window['after'] = clock_marks(manifest)
                write(dest / 'c4-draw-clock-bracket.json', draw_window)
                event({'event': 'c4-draw-clock-after', **draw_window})
            argv = step['argv']
            output = Path(argv[argv.index('--out') + 1])
            hashes = tree_hashes(output) if output.is_dir() else {str(output.relative_to(out)): digest(output)}
            event({'event': 'phase-complete', 'index': step['index'], 'output_hashes': hashes})
        if args.stage == 'plain':
            # Bind every selected anchor and plain law before any candidate load.
            write(out / 'anchor-freeze.json', {'status': 'FROZEN_BEFORE_NEXTN', 'bundle_sha256': bundle_sha,
                'selection_sha256': digest(out / 'selection/selection.json'),
                'confirmation_ids_sha256': digest(out / 'selection/confirm-ids.json'),
                'plain_law_manifest_sha256': digest(out / 'plain-laws/law-manifest.json')})
        journals = collect_journals(manifest, start_epoch, dest)
        if args.stage != 'replay':
            write(dest / 'actual-c4-coverage.json', timing_coverage(journals, args.stage, draw_window))
        status = 'PASS_STAGE'
    except Exception as error:
        # No exception values that could contain env, server args or SSH output.
        failure = {'type': type(error).__name__, 'reason': str(error) if isinstance(error, RuntimeError)
            else 'Phase failed; inspect the bounded phase log and receipt'}
        write(dest / 'failure.json', failure)
        event({'event': 'stage-failed', **failure})
    finally:
        # Restoration must complete despite repeat Ctrl-C/TERM; keep the lease.
        for sig in old_handlers:
            signal.signal(sig, signal.SIG_IGN)
        try:
            if changed:
                if journals is None:
                    try:
                        collect_journals(manifest, start_epoch, dest)
                    except Exception as error:
                        write(dest / 'journal-collection-failure.json', {'type': type(error).__name__})
                event({'event': 'restore-start'})
                restore_errors = []
                remove_env = dict(os.environ, GLM_UNIT='glm53-serve')
                # Attempt all three even if removal reports a partial failure.
                # A chat alone cannot certify production: drop-ins and boots
                # must be checked independently on all four nodes.
                operations = [
                    ('remove', lambda: run_owned(['bash', str(bundle / 'guards/glm_arm.sh'), '--remove'],
                        dest / 'restore.log', manifest['restore_remove_seconds'], env=remove_env)),
                    ('chat42', lambda: chat42(args.url, dest / 'production-chat.json', seconds=600)),
                    ('idle-after-chat', lambda: wait_idle(args.url)),
                ]
                for name, operation in operations:
                    try:
                        operation()
                    except Exception as error:
                        restore_errors.append({'step': name, 'type': type(error).__name__})
                try:
                    after = boots(manifest['remote_python'], verify=True)
                    write(dest / 'boots-after.json', after)
                    check(after == before, 'Boot IDs changed; arm evidence is VOID')
                except Exception as error:
                    restore_errors.append({'step': 'production-and-boots', 'type': type(error).__name__,
                        'reason': str(error) if isinstance(error, RuntimeError) else 'Restoration validation failed'})
                if restore_errors:
                    status = 'FAIL_RESTORATION'
                    write(dest / 'restore-failure.json', {'errors': restore_errors})
                else:
                    restored = True
                    event({'event': 'restore-complete', 'answer': '42', 'same_boots': True})
        finally:
            for sig, previous in old_handlers.items():
                signal.signal(sig, previous)
    receipt = {'status': status, 'stage': args.stage, 'bundle_sha256': bundle_sha, 'restored': restored,
        'failure': failure, 'quality_files': {args.stage + '/' + name: sha
            for name, sha in tree_hashes(out / args.stage).items()}}
    if args.stage == 'plain' and (out / 'anchor-freeze.json').exists():
        receipt['quality_files'].update({str(p.relative_to(out)): digest(p) for p in
            [out / 'anchor-freeze.json', *(out / 'selection').glob('*.json'), *(out / 'plain-laws').glob('*.json')]})
    if args.stage == 'nextn':
        receipt['quality_files'].update({'nextn-laws/' + name: sha for name, sha
            in tree_hashes(out / 'nextn-laws').items()})
    if args.stage == 'replay':
        receipt['quality_files'].update({'comparisons/' + name: sha for name, sha
            in tree_hashes(out / 'comparisons').items()})
    write(out / (args.stage + '-receipt.json'), receipt)
    with (campaign / 'runs/sequence.log').open('a') as stream:
        stream.write(f'{time.time():.3f} {out.name}/{args.stage} quality arm finished {status}; restored={restored}\n')
    print(json.dumps({'status': status, 'restored': restored, 'receipt': str(out / (args.stage + '-receipt.json'))}))
    return 0 if status == 'PASS_STAGE' and restored else 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest='command', required=True)
    prepare_parser = subs.add_parser('prepare', help='Offline snapshots and installed-source CPU checks only')
    prepare_parser.add_argument('--runtime', type=Path, required=True)
    prepare_parser.add_argument('--serve', type=Path, required=True)
    prepare_parser.add_argument('--plan', type=Path, required=True)
    prepare_parser.add_argument('--out', type=Path, required=True)
    prepare_parser.add_argument('--campaign', type=Path, default=CAMPAIGN)
    prepare_parser.add_argument('--source-root', type=Path, default=Path(__file__).resolve().parents[2])
    prepare_parser.add_argument('--protocol', type=Path)
    live_parser = subs.add_parser('run', help='Parent-operated live stage; always restores inside inherited lease')
    live_parser.add_argument('--stage', choices=('plain', 'nextn', 'replay'), required=True)
    live_parser.add_argument('--bundle', type=Path, required=True)
    live_parser.add_argument('--out', type=Path, required=True)
    live_parser.add_argument('--lock-fd', type=int, required=True)
    live_parser.add_argument('--url', default='http://strix-3:31041')
    args = parser.parse_args()
    if args.command == 'prepare':
        prepare(args)
    else:
        raise SystemExit(live(args))


if __name__ == '__main__':
    main()
