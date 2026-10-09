#!/usr/bin/env python3
"""Freeze offline; parent runs one restoring plain forced-DECODE reference.

No NEXTN, anchor selection, sampled-law test or performance claim follows from
this prospective reference. All live commands require the inherited lease.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import re
import shutil
import signal
import sys
import time

sys.dont_write_bytecode = True
RUNTIME = '/nix/store/zm7d3v2fi4wn4xswc0b5pxsj8wy896gx-sglang-rocm-gfx1151-0.5.20'
SERVE = '/nix/store/fz2x8xncsh9gd9mfsld4j8mfil5p8ff1-glm53-serve'
NUMERIC_SHA = '42caa9c243ee643472ec85ba9eb1b5976a06f918e9eda9de4bff5febf9bd289b'
FIXTURE_SHA = 'dcff3266df023376e21904e548bc2533e2080c02adc30c60174617a415ee00e4'
OWNER_RUN_SHA = '6490e76374fc883b9e176351bbc775f21a4e860e0faada57f6ffb7b8b6c27416'
OWNER_SHA = '4b62cd7dabd86e6a2d3f3a330e76ddc194482d1ae6e849e29fc8976b3b83829f'
PATCH_SHA = '12902655f08310796b28583a1e1ac2f8c89cefbd5cb9da6aa9b3eb5db9646350'
TEST_SHA = 'c3e0dc61d3a898b88d42da6264e4d128e668a98b3b7eebc1945dcf1c1ea15597'
SELF = 'lib/bench/glm53-forced-reference-arm.py'
TEST = 'lib/bench/test-glm53-forced-reference-arm.py'
FIELDS = ('row', 'position', 'token_id', 'seq_len', 'request_sha256', 'forward_mode',
          'rank', 'raw_batch_size', 'raw_logprobs_before_forcing')
REFERENCE_FLAGS = ('SGLANG_ENABLE_WAR_BARRIER', 'SGLANG_SANITIZE_NAN_LOGITS',
                   'SGLANG_RETURN_ORIGINAL_LOGPROB')


def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + '.tmp')
    with temporary.open('w') as stream:
        json.dump(value, stream, sort_keys=True, indent=2, allow_nan=False)
        stream.write('\n'); stream.flush(); os.fsync(stream.fileno())
    temporary.replace(path)


def check(value, message):
    if not value: raise RuntimeError(message)


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def modules(bundle):
    return (load(bundle / 'src/lib/bench/glm53-quality-arm.py', 'forced_q_guards'),
            load(bundle / 'src/lib/bench/glm53-numeric-control-arm.py', 'forced_n_guards'),
            load(bundle / 'support/parent-arm.py', 'forced_owned_runner'),
            load(bundle / 'support/owned-process.py', 'forced_owned_process'))


def fixture_check(directory):
    manifest = json.loads((directory / 'manifest.json').read_bytes())
    check(sha(directory / 'manifest.json') == FIXTURE_SHA, 'Wrong exact fixture-v4 manifest')
    check(manifest['installed_hook'] and manifest['source'] == RUNTIME + '/lib/python3.13/site-packages/sglang',
          'Fixture source/runtime mismatch')
    for kind, row in manifest['fixtures'].items():
        check(sha(directory / (kind + '-requests.json')) == row['fixture_sha256'], 'Frozen requests changed')
    for name, expected in manifest['proposal_sources_sha256'].items():
        check(sha(directory / 'src' / name) == expected, 'Frozen proposal inventory changed')
    check(manifest['proposal_sources_sha256']['pkgs/sglang/glm53/patches/0061-glm53-forced-decode-reference.patch'] == PATCH_SHA,
          'Wrong corrected patch bytes')
    check(manifest['proposal_sources_sha256']['pkgs/sglang/glm53/tests/test-forced-decode-reference.py'] == TEST_SHA,
          'Wrong corrected test bytes')
    for name, expected in manifest['source_sha256'].items():
        check(sha(Path(manifest['source']) / name) == expected, 'Installed fixture source changed')
    return manifest


def reference_sources():
    source = Path(RUNTIME) / 'lib/python3.13/site-packages/sglang'
    names = ('srt/environ.py', 'srt/layers/sampler.py', 'srt/utils/async_probe.py',
             'srt/utils/common.py', 'srt/sampling/glm53_forced_decode_reference.py')
    text = (source / names[0]).read_text()
    for flag in REFERENCE_FLAGS:
        check(re.search(r'\b' + flag + r'\s*=\s*EnvBool\(False\)', text) is not None,
              'Pinned reference flag default changed')
    return {name: {'path': str(source / name), 'sha256': sha(source / name)} for name in names}


def reference_flag_source(pid, birth, sources):
    return '''import hashlib,json
from pathlib import Path
pid=PID;birth=BIRTH
def current_birth():return int(Path(f'/proc/{pid}/stat').read_text().rsplit(')',1)[1].split()[19])
assert current_birth()==birth,'Reference scheduler identity changed'
env=dict(x.split('=',1) for x in Path(f'/proc/{pid}/environ').read_bytes().decode().split('\\0') if '=' in x)
observed={}
for name in FLAGS:
 value=env.get(name)
 allowed=('true','1','false','0') if name=='SGLANG_RETURN_ORIGINAL_LOGPROB' else ('true','1','yes','y','false','0','no','n')
 assert value is None or value.lower() in allowed,'Reference flag has unsupported boolean value'
 observed[name]={'present':value is not None,'explicit':None if value is None else value.lower(),
  'pinned_default':False,'effective':False if value is None else value.lower() in ('true','1','yes','y')}
for name,row in SOURCES.items():assert hashlib.sha256(Path(row['path']).read_bytes()).hexdigest()==row['sha256'],'Reference source changed'
assert current_birth()==birth,'Reference scheduler identity changed'
print(json.dumps({'flags':observed,'source_sha256':{name:row['sha256'] for name,row in SOURCES.items()},
 'raw_scope':'Untempered, unmasked target logsoftmax after enabled NaN sanitation' if observed['SGLANG_SANITIZE_NAN_LOGITS']['effective'] else 'Untempered, unmasked target logsoftmax; NaN sanitation disabled',
 'scope':'Tracked source-derived settings; no environment or launch arguments dumped.'}))
'''.replace('PID', str(pid)).replace('BIRTH', str(birth)).replace('FLAGS', repr(REFERENCE_FLAGS)).replace('SOURCES', repr(sources))


def prepare(args):
    base, out, fixtures = args.support_bundle.resolve(), args.out.resolve(), args.fixtures.resolve()
    check(sha(base / 'bundle.json') == NUMERIC_SHA, 'Expected exact numeric-control v2 support')
    n = load(base / 'src/lib/bench/glm53-numeric-control-arm.py', 'forced_prepare_n')
    base_manifest = n.verify(base)
    fixture_check(fixtures)
    owner_bundle = args.owner_bundle.resolve()
    check(sha(owner_bundle / 'src/parent-arm.py') == OWNER_RUN_SHA and sha(owner_bundle / 'src/owned-process.py') == OWNER_SHA,
          'Expected exact corrected-cache v4 ownership support')
    out.mkdir(parents=True, exist_ok=False)
    shutil.copytree(base / 'src', out / 'src', ignore=shutil.ignore_patterns('__pycache__'))
    shutil.copytree(fixtures, out / 'fixtures', ignore=shutil.ignore_patterns('__pycache__'))
    for name in (SELF, TEST): shutil.copyfile(args.source_root.resolve() / name, out / 'src' / name)
    (out / 'support').mkdir()
    for name in ('parent-arm.py', 'owned-process.py'):
        shutil.copyfile(owner_bundle / 'src' / name, out / 'support' / name)
    shutil.copytree(base / 'baseline', out / 'baseline')
    q = load(out / 'src/lib/bench/glm53-quality-arm.py', 'forced_prepare_q')
    original = Path(base_manifest['base_bundle'])
    expected = json.loads((original / 'expected-env.json').read_bytes())['plain']
    expected.update(GLM_RUNTIME=RUNTIME, GLM_SERVE_BIN=SERVE + '/bin/glm53-serve',
                    SGLANG_GLM53_FORCE_DECODE_REFERENCE='1')
    check(expected['GLM_PM4'] == '1' and expected['SGLANG_GLM53_BF16_SHADOW_MIN_M'] == '16'
        and expected['SGLANG_GLM53_ADAPTIVE_PREFILL'] == expected['SGLANG_GLM53_INDEXER_16K_GRAPH'] == '0'
        and expected['SGLANG_GLM53_CACHE_DEPTH_DIAGNOSTIC'] == '0', 'Original plain flags changed')
    manifest = dict(base_manifest, runtime=RUNTIME, serve=SERVE)
    provenance = n.launcher_provenance(manifest)
    n.private_guards(original, out, provenance)
    arm = out / 'guards/glm_arm.sh'
    text = arm.read_text()
    needle = '> "$G/logs/copy-$1.log" 2>&1'
    check(text.count(needle) == 1, 'Unexpected private Nix-copy redirection')
    arm.write_text(text.replace(needle, '> /dev/null 2>&1'))
    write(out / 'expected-env.json', {'plain': expected})
    write(out / 'launcher-provenance.json', provenance)
    write(out / 'reference-source.json', reference_sources())
    for name in ('launcher', 'node', 'bootstrap_source'):
        dest = out / 'nix-source' / name
        dest.parent.mkdir(exist_ok=True)
        shutil.copyfile(provenance[name]['path'], dest)
    python_match = re.search(r'export GLM_PYTHON=(/nix/store/[^\s]+/bin/python3)', Path(provenance['launcher']['path']).read_text())
    check(python_match is not None, 'Pinned launcher Python missing')
    manifest = {'status': 'PREPARED_NOT_LIVE', 'campaign': base_manifest['campaign'], 'runtime': RUNTIME,
        'serve': SERVE, 'remote_python': python_match.group(1), 'support_bundle_sha256': NUMERIC_SHA,
        'fixture_manifest_sha256': FIXTURE_SHA, 'startup_seconds': 720, 'phase_seconds': 300,
        'reference_seconds': 1200, 'remove_seconds': 360, 'chat_seconds': 600,
        'threshold_policy': {'absolute_cap': .02, 'mean_cap': .005, 'thresholds_widened': False,
                            'forced_vs_original_metrics': 'Diagnostic only; no candidate or sampled-law gate.'},
        'coverage_policy': 'Every prescribed position on every rank; actual batch4 DECODE within each C4 score group. Full C4 geometry is reported separately.',
        'experimental_changes': {'runtime': RUNTIME, 'serve': SERVE, 'SGLANG_GLM53_FORCE_DECODE_REFERENCE': '1'},
        'overlap': {'disable_overlap_schedule': False, 'enable_mixed_chunk': False}}
    write(out / 'prepare-context.json', manifest)
    cpu_env = dict(os.environ, ROCR_VISIBLE_DEVICES='', HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', PYTHONDONTWRITEBYTECODE='1')
    q.run_owned([sys.executable, str(out / 'src' / TEST)], out / 'driver-cpu.log', 120, env=cpu_env)
    test = out / 'fixtures/src/pkgs/sglang/glm53/tests/test-forced-decode-reference.py'
    q.run_owned([RUNTIME + '/bin/sglang-python', str(test), '--source', RUNTIME + '/lib/python3.13/site-packages/sglang',
        '--fixtures', str(out / 'fixtures')], out / 'installed-source-cpu.log', 180, env=cpu_env)
    manifest['files'] = {str(path.relative_to(out)): sha(path) for path in out.rglob('*') if path.is_file()}
    write(out / 'bundle.json', manifest)
    print(json.dumps({'status': 'PREPARED_NOT_LIVE', 'bundle': str(out), 'sha256': sha(out / 'bundle.json')}))


def verify(bundle):
    manifest = json.loads((bundle / 'bundle.json').read_bytes())
    check(manifest['runtime'] == RUNTIME and manifest['serve'] == SERVE, 'Wrong pinned forced-reference runtime')
    for name, expected in manifest['files'].items(): check(sha(bundle / name) == expected, 'Frozen reference file changed: ' + name)
    fixture_check(bundle / 'fixtures')
    provenance = json.loads((bundle / 'launcher-provenance.json').read_bytes())
    for name, row in provenance.items():
        if isinstance(row, dict) and 'sha256' in row:
            check(sha(row['path']) == row['sha256'], 'Pinned Nix provenance changed: ' + name)
    for name, row in json.loads((bundle / 'reference-source.json').read_bytes()).items():
        check(sha(row['path']) == row['sha256'], 'Pinned reference source changed: ' + name)
    return manifest


def configuration(bundle, url):
    manifest = verify(bundle)
    q, n, _, _ = modules(bundle)
    expected = json.loads((bundle / 'expected-env.json').read_bytes())['plain']
    result = n.configuration(q, bundle, manifest, expected, url)
    sources = json.loads((bundle / 'reference-source.json').read_bytes())
    for host, row in result['nodes'].items():
        row['reference_flags'] = q.remote_json(host, manifest['remote_python'],
            reference_flag_source(row['pid'], row['birth'], sources))
    return result


def collect(bundle, kind, url, timeout):
    verify(bundle)
    q, _, _, _ = modules(bundle)
    quality = q.load_module(bundle / 'src/lib/bench/glm53-generated-prefix-check.py', 'forced_collection')
    fixture = json.loads((bundle / 'fixtures' / (kind + '-requests.json')).read_bytes())
    q.wait_idle(url)
    server = quality.snapshot(q.http_json(url + '/server_info', timeout=timeout))
    check(server['speculative_algorithm'] is None, 'Forced collection requires plain target')
    warmups, seen = [], set()
    for case in quality.load_rows(fixture):
        key = case['input_ids_sha256']
        if key in seen: continue
        seen.add(key)
        response = q.http_json(url + '/generate', case['unscored_ordinary_warm_body'], timeout=timeout)
        check(response['meta_info']['completion_tokens'] == 1, 'Unscored ordinary warm incomplete')
        warmups.append({'input_ids_sha256': key, 'qualification': False, 'tokens': 1})
    def generate(case):
        body = dict(case['body'])
        vocab = 154880 if kind == 'full' else 0
        if vocab: body['token_ids_logprob'] = list(range(vocab))
        params = body['sampling_params']
        parser_case = dict(params, label=case['label'], input_ids=body['input_ids'])
        response = q.http_json(url + '/generate', body, timeout=timeout)
        row = quality.parse_generation(response, parser_case, vocab, False)
        check(row['output_ids'] == case['expected_output_ids'], 'Prescribed output IDs differ')
        row.update(request_sha256=case['expected_request_sha256'],
                   input_ids_sha256=case['input_ids_sha256'], forced_reference=True)
        return row
    groups = []
    for index, group in enumerate(fixture['groups']):
        with ThreadPoolExecutor(max_workers=len(group)) as pool: groups.append(list(pool.map(generate, group)))
        print(json.dumps({'event': 'reference-group-complete', 'kind': kind, 'group': index, 'rows': len(group)}), flush=True)
    q.wait_idle(url)
    check(sum(len(row['output_ids']) for row in quality.load_rows({'groups': groups})) == fixture['committed_outputs'], 'Incomplete forced collection')
    return {'status': 'CAPTURED_FORCED_REFERENCE', 'kind': 'exact-id-generated-trace-v1',
        'groups': groups, 'server': server, 'vocab_size': 154880 if kind == 'full' else 0,
        'source_trace_sha256': fixture['source_trace_sha256'], 'warmups': warmups,
        'sampling_distribution_tested': False}


def journal_source(since):
    # journalctl JSON's trusted numeric PID supplies process identity. All raw
    # unit messages and unknown hook fields are filtered/hashed on the node.
    return '''import hashlib,json,re,subprocess
fields=FIELDS
raw=subprocess.check_output(['journalctl','-u','glm53-serve','--no-pager','-o','json','--since','@SINCE'],text=True)
rows=[];invalid=[];warnings=errors=0
for line in raw.splitlines():
 try: entry=json.loads(line);message=entry.get('MESSAGE','')
 except (ValueError,TypeError): continue
 if not isinstance(message,str): continue
 warnings+=int('WARNING' in message);errors+=int('ERROR' in message or 'Traceback (most recent call last)' in message)
 if 'GLM53_FORCED_DECODE ' not in message: continue
 try:
  original=json.loads(message.split('GLM53_FORCED_DECODE ',1)[1])
  row={key:original[key] for key in fields}
  assert all(type(row[key]) is int and row[key]>=0 for key in ('row','position','token_id','seq_len','rank','raw_batch_size'))
  assert row['rank']<4 and 1<=row['raw_batch_size']<=4 and row['row']<row['raw_batch_size'] and row['token_id']<154880
  assert row['forward_mode'] in ('EXTEND','DECODE') and row['raw_logprobs_before_forcing'] is True
  assert isinstance(row['request_sha256'],str) and re.fullmatch('[0-9a-f]{64}',row['request_sha256'])
  assert str(entry['_PID']).isdigit() and int(entry['_PID'])>0
  row['pid']=int(entry['_PID'])
  unknown={key:value for key,value in original.items() if key not in fields}
  row['unknown_fields_count']=len(unknown)
  row['unknown_fields_sha256']=hashlib.sha256(json.dumps(unknown,sort_keys=True,separators=(',',':')).encode()).hexdigest()
  rows.append(row)
 except (ValueError,KeyError,TypeError,AssertionError):invalid.append(hashlib.sha256(message.encode()).hexdigest())
print(json.dumps({'records':rows,'invalid_hook_sha256':invalid,'warning_lines':warnings,'error_lines':errors}))
'''.replace('FIELDS', repr(FIELDS)).replace('SINCE', str(int(since)))


def journals(bundle, since, dest):
    manifest = verify(bundle)
    q, _, _, _ = modules(bundle)
    dest.mkdir(parents=True, exist_ok=True)
    result = {}
    def remote(item):
        host, _ = item
        return host, q.remote_json(host, manifest['remote_python'], journal_source(since), timeout=45)
    with ThreadPoolExecutor(max_workers=4) as pool:
        for host, row in pool.map(remote, q.HOST_RANKS):
            write(dest / (host + '-forced-journal.json'), row); result[host] = row
    return result


def coverage(bundle, collected, initial):
    q, _, _, _ = modules(bundle)
    expected, c4_groups, full_c4_groups = {}, [], []
    for kind in ('scores', 'full'):
        fixture = json.loads((bundle / 'fixtures' / (kind + '-requests.json')).read_bytes())
        for group in fixture['groups']:
            hashes = {case['expected_request_sha256'] for case in group}
            if len(group) == 4:
                (c4_groups if kind == 'scores' else full_c4_groups).append(hashes)
            for case in group:
                rid = case['expected_request_sha256']; prompt = len(case['body']['input_ids'])
                for position, token in enumerate(case['expected_output_ids']):
                    expected[(rid, position)] = ('EXTEND' if position == 0 else 'DECODE', token, prompt + position)
    check(len(expected) == 344, 'Wrong prescribed position budget')
    per_rank = {}
    for host, rank in q.HOST_RANKS:
        journal = collected[host]
        check(not journal['invalid_hook_sha256'], 'Invalid forced hook record')
        seen = {}; actual = []
        for row in journal['records']:
            check(row['rank'] == rank and row['pid'] == initial['nodes'][host]['pid'], 'Forced record scheduler/rank mismatch')
            key = (row['request_sha256'], row['position'])
            check(key in expected and key not in seen, 'Unknown or duplicate forced reference position')
            check((row['forward_mode'], row['token_id'], row['seq_len']) == expected[key], 'Forced record mode/ID/sequence mismatch')
            check(row['raw_logprobs_before_forcing'] is True, 'Raw-before-forcing proof absent')
            seen[key] = row; actual.append(row)
        check(set(seen) == set(expected), 'Missing forced reference positions')
        c4 = [sum(row['raw_batch_size'] == 4 and row['forward_mode'] == 'DECODE' and row['request_sha256'] in group
                  for row in actual) for group in c4_groups]
        check(all(count > 0 for count in c4), 'Actual batch4 DECODE missing from a C4 score group')
        full_c4 = [sum(row['raw_batch_size'] == 4 and row['forward_mode'] == 'DECODE' and row['request_sha256'] in group
                       for row in actual) for group in full_c4_groups]
        per_rank[host] = {'rank': rank, 'forced_positions': len(seen), 'decode_positions': sum(key[1] > 0 for key in seen),
                         'c4_score_decode_records': c4, 'full_c4_decode_records': full_c4}
    return {'status': 'PASS_EXACT_FORCED_REFERENCE_COVERAGE', 'per_rank': per_rank,
            'full_c4_geometry': 'Reported counts; no claim if zero.', 'sampling_distribution_tested': False}


def assess(bundle, out):
    q, _, _, _ = modules(bundle)
    quality = q.load_module(bundle / 'src/lib/bench/glm53-generated-prefix-check.py', 'forced_assessment')
    report, prefill = {}, {}
    for kind in ('scores', 'full'):
        original = json.loads((bundle / 'baseline' / (kind + '.json')).read_bytes())
        reference = json.loads((out / 'plain' / (kind + '.json')).read_bytes())
        old = {row['label']: row for row in quality.load_rows(original)}
        errors, points = [], []
        for row in quality.load_rows(reference):
            before = old[row['label']]
            check(row['input_ids'] == before['input_ids'] and row['output_ids'] == before['output_ids'], 'Original prefix/output IDs changed')
            errors.extend(a - b for a, b in zip(before['output_logprobs'][1:], row['output_logprobs'][1:], strict=True))
            if kind == 'full':
                for pos in (1, 3):
                    points.append({'label': row['label'], 'position': pos,
                        **quality.vector_metrics(before['output_vocab_logprobs'][pos], row['output_vocab_logprobs'][pos])})
        check(len(errors) == (310 if kind == 'scores' else 18) and len(points) == (0 if kind == 'scores' else 12), 'Incomplete numeric prefix coverage')
        import math
        report[kind] = {'outputs_after_prefill': len(errors), 'max_abs_delta': max(abs(value) for value in errors),
            'mean_nll_delta': -math.fsum(errors) / len(errors), 'rms_delta': math.sqrt(math.fsum(x*x for x in errors)/len(errors)),
            'full_points': points}
        replay = json.loads((out / 'plain' / (kind + '-prefill-replay.json')).read_bytes())
        check(replay['trace_sha256'] == sha(out / 'plain' / (kind + '.json')) and replay['geometry'] == 'serial',
              'Wrong forced trace or geometry replayed')
        paired = quality.paired_metrics(reference, replay)
        check(paired['tokens_after_prefill'] == len(errors), 'Incomplete forced-prefill replay')
        replay_points = []
        labels = {row['label']: row for row in quality.load_rows(reference)}
        for point in replay['points']:
            check(point['position'] in (1, 3), 'Unexpected full-vector replay position')
            row = labels[point['label']]
            replay_points.append({'label': row['label'], 'position': point['position'],
                **quality.vector_metrics(row['output_vocab_logprobs'][point['position']], point['logprobs'])})
        check(len(replay_points) == len(points) and len({(row['label'], row['position']) for row in replay_points}) == len(points),
              'Incomplete or repeated full-vector replay points')
        prefill[kind] = dict(paired, full_points=replay_points)
    # The frozen reference full trace is suitable for its existing exact-ID
    # serial prefill replay. Preserve positions1,3 and the12-point budget.
    return {'status': 'REFERENCE_DIAGNOSTICS_ONLY', 'original_vs_forced': report, 'forced_vs_prefill': prefill,
            'thresholds_widened': False, 'original_caps': {'max_abs': .02, 'abs_mean_nll': .005},
            'candidate_quality_tested': False, 'sampling_distribution_tested': False}


def live(args):
    bundle, out = args.bundle.resolve(), args.out.resolve()
    manifest = verify(bundle); q, n, owner_run, owner = modules(bundle)
    q.require_lease(args.lock_fd, Path(manifest['campaign']) / 'cluster.lock')
    check(args.url.rstrip('/') == 'http://strix-3:31041', 'Fixed restoring rank0 URL required')
    out.mkdir(parents=True, exist_ok=False); (out / 'plain').mkdir(); dest = out / 'plain-arm'; dest.mkdir()
    expected = json.loads((bundle / 'expected-env.json').read_bytes())['plain']
    write(dest / 'expected-env.json', expected)
    def event(value):
        value = dict(value, wall_time=time.time(), monotonic_ns=time.perf_counter_ns())
        with (dest / 'phases.jsonl').open('a') as stream: stream.write(json.dumps(value, sort_keys=True) + '\n')
        print(json.dumps(value), flush=True)
    def run(argv, label, seconds):
        event({'event': 'phase-start', 'phase': label, 'timeout': seconds})
        result = owner_run.run_owned(argv, dest / (label + '.jsonl'), seconds, owner)
        event({'event': 'phase-complete', 'phase': label})
        return result
    def command(name, extra):
        return [sys.executable, str(bundle / 'src' / SELF), name, '--bundle', str(bundle), *extra]
    def interrupted(signum, frame): raise RuntimeError('Forced-reference parent interrupted')
    handlers = {sig: signal.signal(sig, interrupted) for sig in (signal.SIGTERM, signal.SIGINT)}
    changed, restored, status, failure = False, False, 'FAIL_STAGE', None
    before, initial, collected, start_epoch = None, None, False, int(time.time())
    try:
        q.wait_idle(args.url); before = q.boots(manifest['remote_python'], verify=True); write(dest / 'boots-before.json', before)
        verify(bundle)
        launch = ['env', 'GLM_UNIT=glm53-serve', 'GLM_COPY_PATHS=' + SERVE, 'GLM_WAIT=600',
                  'bash', str(bundle / 'guards/glm_arm.sh'), RUNTIME]
        launch.extend(key + '=' + value for key, value in sorted(expected.items()) if key != 'GLM_RUNTIME')
        changed = True; run(launch, 'launch', manifest['startup_seconds']); q.wait_idle(args.url)
        run(command('configuration', ['--url', args.url, '--out', str(dest / 'configuration.json')]), 'configuration', 120)
        initial = json.loads((dest / 'configuration.json').read_bytes())
        deadline = time.monotonic() + manifest['reference_seconds']
        for kind in ('scores', 'full'):
            remaining = deadline - time.monotonic(); check(remaining > 0, 'Reference stage deadline exhausted')
            run(command('collect', ['--kind', kind, '--url', args.url, '--out', str(out / 'plain' / (kind + '.json'))]),
                'collect-' + kind, min(manifest['phase_seconds'], remaining))
        # Existing serial full replay keeps12 exact generated-prefix probes.
        helper = bundle / 'src/lib/bench/glm53-generated-prefix-check.py'
        for kind in ('scores', 'full'):
            remaining = deadline - time.monotonic(); check(remaining > 0, 'Reference replay deadline exhausted')
            argv = [sys.executable, str(helper), 'replay', '--url', args.url, '--trace', str(out / 'plain' / (kind + '.json')),
                    '--geometry', 'serial', '--out', str(out / 'plain' / (kind + '-prefill-replay.json'))]
            if kind == 'full': argv.extend(['--point-positions', '1,3', '--point-budget', '12'])
            run(argv, 'replay-' + kind, min(manifest['phase_seconds'], remaining))
        q.wait_idle(args.url)
        run(command('configuration', ['--url', args.url, '--out', str(dest / 'configuration-after.json')]), 'configuration-after', 120)
        final = json.loads((dest / 'configuration-after.json').read_bytes())
        check(final['nodes'] == initial['nodes'], 'Scheduler identity or tracked configuration changed')
        run(command('journals', ['--since', str(start_epoch), '--out', str(dest)]), 'journals', 120); collected = True
        rows = {host: json.loads((dest / (host + '-forced-journal.json')).read_bytes()) for host, _ in q.HOST_RANKS}
        write(out / 'forced-coverage.json', coverage(bundle, rows, initial))
        write(out / 'reference-diagnostics.json', assess(bundle, out))
        verify(bundle); status = 'PASS_STRUCTURAL_FORCED_REFERENCE'
    except Exception as error:
        status = 'FAIL_STAGE'; failure = {'type': type(error).__name__, 'reason': str(error) if isinstance(error, RuntimeError)
                                        else 'Bounded phase failed; inspect filtered receipts'}
        write(dest / 'failure.json', failure); event({'event': 'stage-failed', **failure})
    finally:
        for sig in handlers: signal.signal(sig, signal.SIG_IGN)
        try:
            if changed:
                if not collected:
                    try: run(command('journals', ['--since', str(start_epoch), '--out', str(dest)]), 'journals-failure', 120)
                    except Exception as error: write(dest / 'journal-failure.json', {'type': type(error).__name__})
                errors = []
                for label, operation in (
                    ('remove', lambda: run(['env', 'GLM_UNIT=glm53-serve', 'bash', str(bundle / 'guards/glm_arm.sh'), '--remove'], 'restore', manifest['remove_seconds'])),
                    ('chat42', lambda: q.chat42(args.url, dest / 'production-chat.json', seconds=manifest['chat_seconds'])),
                    ('idle-after-chat', lambda: q.wait_idle(args.url)),
                ):
                    try: operation()
                    except Exception as error: errors.append({'step': label, 'type': type(error).__name__})
                try:
                    after = q.boots(manifest['remote_python'], verify=True); write(dest / 'boots-after.json', after)
                    check(after == before, 'Boot IDs changed; reference evidence is VOID')
                except Exception as error: errors.append({'step': 'production-and-boots', 'type': type(error).__name__})
                try: verify(bundle)
                except Exception as error: errors.append({'step': 'frozen-source-after', 'type': type(error).__name__})
                receipts = [json.loads(path.read_bytes()) for path in dest.glob('*.cleanup.json')]
                if not receipts or len(receipts) != len(list(dest.glob('*.owner.json'))) or any(
                    row['status'] != 'PASS' or row['remaining_owned_descendants'] for row in receipts):
                    errors.append({'step': 'owned-cleanup', 'type': 'UnprovenCleanup'})
                if errors: status = 'FAIL_RESTORATION'; write(dest / 'restore-failure.json', {'errors': errors})
                else: restored = True; event({'event': 'restore-complete', 'answer': '42', 'same_four_boots': True})
        finally:
            for sig, handler in handlers.items(): signal.signal(sig, handler)
    receipt = {'status': status, 'restored': restored, 'failure': failure, 'bundle_sha256': sha(bundle / 'bundle.json'),
        'sampling_distribution_tested': False, 'thresholds_widened': False,
        'files': {str(path.relative_to(out)): sha(path) for path in out.rglob('*') if path.is_file()}}
    write(out / 'forced-reference-receipt.json', receipt)
    print(json.dumps({'status': status, 'restored': restored, 'receipt': str(out / 'forced-reference-receipt.json')}))
    return 0 if restored and status == 'PASS_STRUCTURAL_FORCED_REFERENCE' else 1


def main():
    p = argparse.ArgumentParser(description=__doc__); subs = p.add_subparsers(dest='command', required=True)
    prep = subs.add_parser('prepare')
    for name in ('support-bundle', 'owner-bundle', 'fixtures', 'out'): prep.add_argument('--' + name, type=Path, required=True)
    prep.add_argument('--source-root', type=Path, default=Path(__file__).resolve().parents[2])
    run = subs.add_parser('run'); run.add_argument('--lock-fd', type=int, required=True)
    for name in ('configuration', 'collect', 'journals'): subs.add_parser(name)
    for name in ('run', 'configuration', 'collect', 'journals'):
        parser = subs.choices[name]; parser.add_argument('--bundle', type=Path, required=True); parser.add_argument('--out', type=Path, required=True)
        if name != 'journals': parser.add_argument('--url', default='http://strix-3:31041')
    subs.choices['collect'].add_argument('--kind', choices=('scores', 'full'), required=True)
    subs.choices['collect'].add_argument('--timeout', type=float, default=150)
    subs.choices['journals'].add_argument('--since', type=int, required=True)
    a = p.parse_args()
    if a.command == 'prepare': prepare(a)
    elif a.command == 'run': raise SystemExit(live(a))
    elif a.command == 'configuration': write(a.out, configuration(a.bundle.resolve(), a.url))
    elif a.command == 'collect': write(a.out, collect(a.bundle.resolve(), a.kind, a.url, a.timeout))
    else: journals(a.bundle.resolve(), a.since, a.out)


if __name__ == '__main__': main()
