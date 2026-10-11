#!/usr/bin/env python3
"""Freeze offline; parent runs a restoring duplicate-DECODE control.

No NEXTN, anchor selection, sampled-law test or performance claim follows from
this prospective reference. All live commands require the inherited lease.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
import errno
import fcntl
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import re
import shutil
import shlex
import signal
import sys
import time
import urllib.error
import urllib.request

sys.dont_write_bytecode = True
RUNTIME = '/nix/store/zm7d3v2fi4wn4xswc0b5pxsj8wy896gx-sglang-rocm-gfx1151-0.5.20'
SERVE = '/nix/store/fz2x8xncsh9gd9mfsld4j8mfil5p8ff1-glm53-serve'
NUMERIC_SHA = '42caa9c243ee643472ec85ba9eb1b5976a06f918e9eda9de4bff5febf9bd289b'
FIXTURE_SHA = 'dcff3266df023376e21904e548bc2533e2080c02adc30c60174617a415ee00e4'
OWNER_RUN_SHA = '6490e76374fc883b9e176351bbc775f21a4e860e0faada57f6ffb7b8b6c27416'
OWNER_SHA = '4b62cd7dabd86e6a2d3f3a330e76ddc194482d1ae6e849e29fc8976b3b83829f'
PATCH_SHA = '12902655f08310796b28583a1e1ac2f8c89cefbd5cb9da6aa9b3eb5db9646350'
TEST_SHA = 'c3e0dc61d3a898b88d42da6264e4d128e668a98b3b7eebc1945dcf1c1ea15597'
SELF = 'lib/bench/glm53-forced-reference-arm-v2.py'
TEST = 'lib/bench/test-glm53-forced-reference-arm-v2.py'
BASE_SHA = 'f2ab4b1c3d4d09686a0d72bcebe55932b3295a7f3879f79455f9c06f29720165'
PASSES = ('A', 'B')
VOCAB_SIZE = 154880
KINDS = ('scores', 'full')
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


def require_exclusive_lease(q, fd, lock):
    # The existing helper reasserts EX on the supplied description and can
    # thereby upgrade its SH lock. First prove an EX lock already exists:
    # a fresh shared probe must conflict, without changing the supplied FD.
    with Path(lock).open('rb') as probe:
        try:
            fcntl.flock(probe, fcntl.LOCK_SH | fcntl.LOCK_NB)
        except OSError as error:
            if error.errno not in (errno.EACCES, errno.EAGAIN): raise
        else:
            fcntl.flock(probe, fcntl.LOCK_UN)
            raise RuntimeError('Caller must already hold an exclusive cluster lease')
    q.require_lease(fd, lock)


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
    base, out = args.base_bundle.resolve(), args.out.resolve()
    check(sha(base / 'bundle.json') == BASE_SHA, 'Expected exact unmodified forced-reference v1')
    prior = load(base / 'src/lib/bench/glm53-forced-reference-arm.py', 'immutable_v1_prepare')
    base_manifest = prior.verify(base)
    out.mkdir(parents=True, exist_ok=False)
    for name in base_manifest['files']:
        dest = out / name; dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(base / name, dest)
    shutil.copyfile(base / 'bundle.json', out / 'base-v1-bundle.json')
    for name in (SELF, TEST, 'docs/glm53-duplicate-decode-control-v2.md'):
        dest = out / 'src' / name; dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(args.source_root.resolve() / name, dest)
    q = load(out / 'src/lib/bench/glm53-quality-arm.py', 'duplicate_prepare_q')
    arm = out / 'guards/glm_arm.sh'
    text = arm.read_text()
    needle = 'G=' + shlex.quote(str(base / 'guards'))
    check(text.count(needle) == 1, 'Unexpected frozen v1 private guard path')
    arm.write_text(text.replace(needle, 'G=' + shlex.quote(str(out / 'guards'))))
    for pass_name in PASSES:
        directory = out / 'passes' / pass_name; directory.mkdir(parents=True)
        manifest = json.loads((out / 'fixtures/manifest.json').read_bytes())
        for kind in KINDS:
            value = make_pass_fixture(json.loads((out / 'fixtures' / (kind + '-requests.json')).read_bytes()), pass_name, kind)
            path = directory / (kind + '-requests.json'); write(path, value)
            manifest['fixtures'][kind]['fixture_sha256'] = sha(path)
        manifest['prospective_pass'] = pass_name
        manifest['parent_fixture_manifest_sha256'] = FIXTURE_SHA
        write(directory / 'manifest.json', manifest)
    source = Path(RUNTIME) / 'lib/python3.13/site-packages/sglang'
    write(out / 'cache-reset-source.json', {name: {'path': str(source / name), 'sha256': sha(source / name)}
        for name in ('srt/entrypoints/http_server.py', 'srt/managers/scheduler.py')})
    manifest = dict(base_manifest, base_bundle_sha256=BASE_SHA, base_bundle_path=str(base), passes=list(PASSES),
        startup_seconds=720, phase_seconds=300, cache_reset_seconds=30,
        reference_seconds=1260, assessment_seconds=300, remove_seconds=360, chat_seconds=600,
        threshold_policy=threshold_policy(),
        prospective_phases=['reset-A', 'A-scores', 'A-full', 'reset-B', 'B-scores', 'B-full'],
        cache_preparation='Strict idle and confirmed cache reset before each pass, then identical v1 ordinary unique-prefix warms/group order.',
        normal_unforced_hook_preservation_assessed=False,
        extend_recollected=False, sampled_law_pass=False, candidate_quality_tested=False,
        coverage_policy='All 688 unique positions on every rank: 344/328 DECODE per pass, actual batch4 DECODE in each pass/C4 score group. Full C4 counts remain diagnostic.',
        relative_to_v1_configuration_changes={})
    manifest.pop('files')
    write(out / 'duplicate-prepare-context.json', manifest)
    cpu_env = dict(os.environ, ROCR_VISIBLE_DEVICES='', HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', PYTHONDONTWRITEBYTECODE='1')
    q.run_owned([sys.executable, str(out / 'src' / TEST)], out / 'duplicate-driver-cpu.log', 120, env=cpu_env)
    test = out / 'fixtures/src/pkgs/sglang/glm53/tests/test-forced-decode-reference.py'
    for pass_name in PASSES:
        q.run_owned([RUNTIME + '/bin/sglang-python', str(test), '--source', str(source),
            '--fixtures', str(out / 'passes' / pass_name)], out / ('installed-source-pass-' + pass_name + '.log'), 180, env=cpu_env)
    manifest['files'] = {str(path.relative_to(out)): sha(path) for path in out.rglob('*') if path.is_file()}
    write(out / 'bundle.json', manifest)
    prior.verify(base); check(sha(base / 'bundle.json') == BASE_SHA, 'Immutable v1 changed during preparation')
    verify(out)
    print(json.dumps({'status': 'PREPARED_NOT_LIVE', 'bundle': str(out), 'sha256': sha(out / 'bundle.json')}))


def threshold_policy():
    return {'absolute_floor': .002, 'absolute_cap': .02, 'mean_floor': .0005, 'mean_cap': .005,
            'max_formula': 'max(.002, 2*control_max_abs + 1e-5)',
            'mean_formula': 'max(.0005, 2*abs(control_mean_nll) + 1e-5)',
            'thresholds_widened': False, 'full_vector_metrics': 'Diagnostic only; no vector/sampled-law PASS.'}


def make_pass_fixture(original, pass_name, kind):
    check(pass_name in PASSES and kind in KINDS, 'Unknown prospective pass/kind')
    value = deepcopy(original); value['prospective_pass'] = pass_name
    for group in value['groups']:
        for case in group:
            rid = 'glm53-duplicate-decode-v2-' + pass_name + '-' + kind + '-' + case['label']
            case['body']['rid'] = rid
            case['expected_request_sha256'] = hashlib.sha256(rid.encode()).hexdigest()
    return value


def pass_fixture(bundle, pass_name, kind):
    check(pass_name in PASSES and kind in KINDS, 'Unknown prospective pass/kind')
    original = json.loads((bundle / 'fixtures' / (kind + '-requests.json')).read_bytes())
    value = json.loads((bundle / 'passes' / pass_name / (kind + '-requests.json')).read_bytes())
    check(value == make_pass_fixture(original, pass_name, kind), 'Pass fixture differs from exact original IDs/parameters/warm/group order')
    return value


def verify(bundle):
    manifest = json.loads((bundle / 'bundle.json').read_bytes())
    check(manifest['runtime'] == RUNTIME and manifest['serve'] == SERVE, 'Wrong pinned forced-reference runtime')
    for name, expected in manifest['files'].items(): check(sha(bundle / name) == expected, 'Frozen reference file changed: ' + name)
    fixture_check(bundle / 'fixtures')
    check(manifest['base_bundle_sha256'] == BASE_SHA and sha(bundle / 'base-v1-bundle.json') == BASE_SHA,
          'Wrong immutable v1 source inventory')
    check(manifest['threshold_policy'] == threshold_policy(), 'Prospective thresholds changed')
    check(manifest['passes'] == list(PASSES), 'Wrong prospective passes')
    originals = json.loads((bundle / 'base-v1-bundle.json').read_bytes())['files']
    for name, expected in originals.items():
        if name != 'guards/glm_arm.sh':
            check(sha(bundle / name) == expected, 'Inherited v1 bytes changed: ' + name)
    check('G=' + shlex.quote(str(bundle / 'guards')) in (bundle / 'guards/glm_arm.sh').read_text(),
          'Private v2 rank guard path absent')
    for pass_name in PASSES:
        compatibility = json.loads((bundle / 'passes' / pass_name / 'manifest.json').read_bytes())
        expected = json.loads((bundle / 'fixtures/manifest.json').read_bytes())
        for kind in KINDS:
            pass_fixture(bundle, pass_name, kind)
            expected['fixtures'][kind]['fixture_sha256'] = sha(bundle / 'passes' / pass_name / (kind + '-requests.json'))
        expected.update(prospective_pass=pass_name, parent_fixture_manifest_sha256=FIXTURE_SHA)
        check(compatibility == expected, 'Derived pass constructor-test inventory differs')
    provenance = json.loads((bundle / 'launcher-provenance.json').read_bytes())
    for name, row in provenance.items():
        if isinstance(row, dict) and 'sha256' in row:
            check(sha(row['path']) == row['sha256'], 'Pinned Nix provenance changed: ' + name)
    for name, row in json.loads((bundle / 'reference-source.json').read_bytes()).items():
        check(sha(row['path']) == row['sha256'], 'Pinned reference source changed: ' + name)
    for name, row in json.loads((bundle / 'cache-reset-source.json').read_bytes()).items():
        check(sha(row['path']) == row['sha256'], 'Pinned cache reset source changed: ' + name)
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


def collect(bundle, kind, pass_name, url, timeout):
    verify(bundle)
    q, _, _, _ = modules(bundle)
    quality = q.load_module(bundle / 'src/lib/bench/glm53-generated-prefix-check.py', 'forced_collection')
    fixture = pass_fixture(bundle, pass_name, kind)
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
        print(json.dumps({'event': 'reference-group-complete', 'pass': pass_name, 'kind': kind, 'group': index, 'rows': len(group)}), flush=True)
    q.wait_idle(url)
    check(sum(len(row['output_ids']) for row in quality.load_rows({'groups': groups})) == fixture['committed_outputs'], 'Incomplete forced collection')
    return {'status': 'CAPTURED_FORCED_REFERENCE', 'kind': 'exact-id-generated-trace-v1',
        'groups': groups, 'server': server, 'vocab_size': 154880 if kind == 'full' else 0,
        'source_trace_sha256': fixture['source_trace_sha256'], 'warmups': warmups,
        'prospective_pass': pass_name, 'request_fixture_sha256': sha(bundle / 'passes' / pass_name / (kind + '-requests.json')),
        'sampling_distribution_tested': False}


def reset_cache(bundle, url, timeout):
    verify(bundle); q, _, _, _ = modules(bundle)
    check(url.rstrip('/') == 'http://strix-3:31041', 'Fixed rank0 cache-reset URL required')
    check(type(timeout) in (int, float) and math.isfinite(timeout) and timeout >= 15,
          'Cache reset client timeout must be finite and at least 15 seconds')
    q.wait_idle(url)
    # Deployed endpoint returns plaintext, so do not pass it to http_json.
    request = urllib.request.Request(url.rstrip('/') + '/flush_cache?timeout=10.0', method='POST')
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            text = response.read()
            check(response.status == 200 and text.startswith(b'Cache flushed.\n'), 'Cache reset not acknowledged')
    except urllib.error.HTTPError as exc:
        reason = 'RESPONSE_READ_FAILED'
        try:
            body = exc.read(257)
            reasons = {b'Another flush_cache is already in progress.': 'ALREADY_PENDING',
                       b'Timed out waiting for idle state.': 'IDLE_WAIT_TIMEOUT',
                       b'Flush cache failed.\n': 'FLUSH_REJECTED'}
            reason = 'RESPONSE_TOO_LARGE' if len(body) > 256 else reasons.get(body, 'UNCLASSIFIED_RESPONSE')
        except Exception:
            pass
        finally:
            exc.close()
        # Fixed enums survive hash-only log classification without exposing the body or URL.
        raise RuntimeError(f'Cache reset rejected: HTTP {exc.code}; reason={reason}') from None
    q.wait_idle(url)
    return {'status': 'PASS_IDLE_CACHE_RESET', 'endpoint': '/flush_cache',
            'response_sha256': hashlib.sha256(text).hexdigest(), 'before_after_strict_idle': True}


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
    expected, c4_groups, full_c4_groups, by_pass = {}, {}, {}, {}
    for pass_name in PASSES:
        by_pass[pass_name] = set(); c4_groups[pass_name] = []; full_c4_groups[pass_name] = []
        for kind in KINDS:
            fixture = pass_fixture(bundle, pass_name, kind)
            for group in fixture['groups']:
                hashes = {case['expected_request_sha256'] for case in group}
                if len(group) == 4:
                    (c4_groups if kind == 'scores' else full_c4_groups)[pass_name].append(hashes)
                by_pass[pass_name].update(hashes)
                for case in group:
                    rid = case['expected_request_sha256']; prompt = len(case['body']['input_ids'])
                    for position, token in enumerate(case['expected_output_ids']):
                        check((rid, position) not in expected, 'Pass request/position collision')
                        expected[(rid, position)] = ('EXTEND' if position == 0 else 'DECODE', token, prompt + position)
    check(len(expected) == 688 and not (by_pass['A'] & by_pass['B']), 'Wrong duplicate-DECODE position budget or request collision')
    per_rank = {}
    for host, rank in q.HOST_RANKS:
        journal = collected[host]
        check(not journal['invalid_hook_sha256'], 'Invalid forced hook record')
        seen = {}; actual = []
        for row in journal['records']:
            check(all(type(row[key]) is int and row[key] >= 0 for key in
                      ('row', 'position', 'token_id', 'seq_len', 'rank', 'raw_batch_size', 'pid')),
                  'Non-numeric forced record')
            check(1 <= row['raw_batch_size'] <= 4 and row['row'] < row['raw_batch_size'], 'Invalid live row geometry')
            check(row['rank'] == rank and row['pid'] == initial['nodes'][host]['pid'], 'Forced record scheduler/rank mismatch')
            key = (row['request_sha256'], row['position'])
            check(key in expected and key not in seen, 'Unknown or duplicate forced reference position')
            check((row['forward_mode'], row['token_id'], row['seq_len']) == expected[key], 'Forced record mode/ID/sequence mismatch')
            check(row['raw_logprobs_before_forcing'] is True, 'Raw-before-forcing proof absent')
            seen[key] = row; actual.append(row)
        check(set(seen) == set(expected), 'Missing forced reference positions')
        passes = {}
        for pass_name in PASSES:
            records = [row for row in actual if row['request_sha256'] in by_pass[pass_name]]
            c4 = [sum(row['raw_batch_size'] == 4 and row['forward_mode'] == 'DECODE' and row['request_sha256'] in group
                      for row in records) for group in c4_groups[pass_name]]
            check(all(count > 0 for count in c4), 'Actual batch4 DECODE missing from a pass/C4 score group')
            full_c4 = [sum(row['raw_batch_size'] == 4 and row['forward_mode'] == 'DECODE' and row['request_sha256'] in group
                           for row in records) for group in full_c4_groups[pass_name]]
            passes[pass_name] = {'forced_positions': len(records), 'decode_positions': sum(row['position'] > 0 for row in records),
                                'c4_score_decode_records': c4, 'full_c4_decode_records': full_c4}
        per_rank[host] = {'rank': rank, 'forced_positions': len(seen), 'decode_positions': sum(key[1] > 0 for key in seen),
                         'passes': passes}
    return {'status': 'PASS_DUPLICATE_DECODE_COVERAGE', 'per_rank': per_rank,
            'full_c4_geometry': 'Reported counts; no claim if zero.', 'sampling_distribution_tested': False}


def numeric(value):
    check(type(value) in (int, float) and math.isfinite(value) and value <= .001, 'Nonfinite/invalid raw logprob')
    return value


def validate_trace(bundle, kind, pass_name, trace, quality):
    fixture = pass_fixture(bundle, pass_name, kind)
    check(trace['prospective_pass'] == pass_name and trace['status'] == 'CAPTURED_FORCED_REFERENCE', 'Wrong pass capture')
    check(trace['server']['speculative_algorithm'] is None and trace['sampling_distribution_tested'] is False,
          'Control is not plain forced reference')
    check(trace['request_fixture_sha256'] == sha(bundle / 'passes' / pass_name / (kind + '-requests.json'))
          and trace['source_trace_sha256'] == fixture['source_trace_sha256'], 'Wrong pass/input inventory')
    check([len(group) for group in trace['groups']] == [len(group) for group in fixture['groups']], 'Submission geometry changed')
    expected_warms = {case['input_ids_sha256'] for group in fixture['groups'] for case in group}
    warms = trace['warmups']
    check(len(warms) == len(expected_warms) and {row['input_ids_sha256'] for row in warms} == expected_warms
          and all(row['qualification'] is False and row['tokens'] == 1 for row in warms), 'Ordinary prefix preparation incomplete')
    labels = set()
    for group, expected_group in zip(trace['groups'], fixture['groups'], strict=True):
        for row, expected in zip(group, expected_group, strict=True):
            check(row['label'] == expected['label'] and row['label'] not in labels, 'Missing, reordered or duplicate label')
            labels.add(row['label'])
            check(row['input_ids'] == expected['body']['input_ids'] and row['output_ids'] == expected['expected_output_ids'],
                  'Conditional prompt/output prefix IDs differ')
            check(row['input_ids_sha256'] == expected['input_ids_sha256'] == hashlib.sha256(
                json.dumps(row['input_ids'], separators=(',', ':')).encode()).hexdigest(), 'Input prefix hash differs')
            check(all(type(token) is int and 0 <= token < VOCAB_SIZE for token in row['output_ids']), 'Invalid output IDs')
            check(row['sampling_params'] == quality.sampling(expected['body']['sampling_params']), 'Sampling parameters changed')
            check(row['request_sha256'] == expected['expected_request_sha256'] and row['forced_reference'] is True,
                  'Wrong request identity/reference metadata')
            check(len(row['output_logprobs']) == len(row['output_ids']) == len(row['output_top_logprobs']), 'Output/logprob positions differ')
            for value in row['output_logprobs']: numeric(value)
            for top in row['output_top_logprobs']:
                check(len(top) == 3 and len({item[1] for item in top}) == 3, 'Incomplete/duplicate top3 IDs')
                check(all(type(item[1]) is int and 0 <= item[1] < VOCAB_SIZE for item in top), 'Top3 IDs invalid')
                for item in top: numeric(item[0])
                check(all(a[0] >= b[0] for a, b in zip(top, top[1:])), 'Top3 order differs')
            if kind == 'full':
                check(trace['vocab_size'] == VOCAB_SIZE and len(row['output_vocab_logprobs']) == len(row['output_ids']), 'Incomplete full-vector positions')
                for token, value, top, vector in zip(row['output_ids'], row['output_logprobs'], row['output_top_logprobs'], row['output_vocab_logprobs'], strict=True):
                    check(len(vector) == VOCAB_SIZE, 'Full vocabulary length differs')
                    for item in vector: numeric(item)
                    check(abs(math.fsum(math.exp(item) for item in vector) - 1) < .001, 'Non-normalized raw full vector')
                    check(abs(vector[token] - value) < 2e-5, 'Chosen-ID/full-vector position differs')
                    check(all(abs(vector[token_id] - lp) < 2e-5 for lp, token_id in top), 'Top3/full-vector alignment differs')
    check(sum(len(row['output_ids']) for row in quality.load_rows(trace)) == fixture['committed_outputs'], 'Vacuous/incomplete output coverage')
    return trace


def paired(first, second, kind, quality):
    errors, prefill, points = [], [], []
    for a, b in zip(quality.load_rows(first), quality.load_rows(second), strict=True):
        check(a['label'] == b['label'] and a['input_ids'] == b['input_ids'] and a['output_ids'] == b['output_ids'], 'Paired conditional prefixes differ')
        values = [numeric(x) - numeric(y) for x, y in zip(a['output_logprobs'], b['output_logprobs'], strict=True)]
        errors.extend(values[1:]); prefill.append(values[0])
        if kind == 'full':
            for position in (1, 3):
                one, two = a['output_vocab_logprobs'][position], b['output_vocab_logprobs'][position]
                metrics = quality.vector_metrics(one, two)
                p, _ = quality.top_p(quality.normalized(one)); q, _ = quality.top_p(quality.normalized(two))
                intersection = sum(x > 0 and y > 0 for x, y in zip(p, q, strict=True))
                union = sum(x > 0 or y > 0 for x, y in zip(p, q, strict=True))
                points.append({'label': a['label'], 'position': position, 'committed_id': a['output_ids'][position],
                               **metrics, 'top_p_support_intersection': intersection, 'top_p_support_union': union,
                               'top_p_support_jaccard': intersection / union})
    check(len(errors) == (310 if kind == 'scores' else 18) and len(points) == (0 if kind == 'scores' else 12), 'Incomplete positive-position comparison')
    return {'outputs_after_prefill': len(errors), 'max_abs_delta': max(abs(x) for x in errors),
            'mean_nll_delta': -math.fsum(errors) / len(errors), 'rms_delta': math.sqrt(math.fsum(x*x for x in errors) / len(errors)),
            'prefill_max_abs_delta': max(abs(x) for x in prefill), 'full_points': points}


def assess(bundle, out):
    verify(bundle); q, _, _, _ = modules(bundle)
    quality = q.load_module(bundle / 'src/lib/bench/glm53-generated-prefix-check.py', 'duplicate_decode_assessment')
    controls, originals, input_hashes = {}, {}, {}
    passed = True
    for kind in KINDS:
        traces = {}
        for pass_name in PASSES:
            path = out / 'plain' / pass_name / (kind + '.json')
            input_hashes[str(path.relative_to(out))] = sha(path)
            traces[pass_name] = validate_trace(bundle, kind, pass_name, json.loads(path.read_bytes()), quality)
        result = paired(traces['A'], traces['B'], kind, quality)
        maximum = max(.002, 2 * result['max_abs_delta'] + 1e-5)
        mean = max(.0005, 2 * abs(result['mean_nll_delta']) + 1e-5)
        valid = maximum <= .02 and mean <= .005; passed &= valid
        controls[kind] = {'status': 'PASS_DECODE_SELF_CONTROL' if valid else 'INCONCLUSIVE_CONTROL',
                          'A_minus_B': result,
                          'calibrated_limits': {'max_abs_logprob': maximum, 'absolute_cap': .02, 'abs_mean_nll': mean, 'mean_cap': .005}}
        original_path = bundle / 'baseline' / (kind + '.json')
        original = json.loads(original_path.read_bytes()); input_hashes['baseline/' + kind + '.json'] = sha(original_path)
        originals[kind] = {pass_name: paired(original, traces[pass_name], kind, quality) for pass_name in PASSES}
    return {'status': 'PASS_DECODE_SELF_CONTROL' if passed else 'INCONCLUSIVE_CONTROL',
            'duplicate_decode_control': controls, 'original_vs_forced_diagnostic': originals,
            'input_sha256': input_hashes, 'threshold_policy': threshold_policy(),
            'candidate_quality_tested': False, 'sampling_distribution_tested': False,
            'normal_unforced_hook_preservation_assessed': False, 'extend_recollected': False,
            'limitations': ['A/B DECODE repeatability only on the prescribed traces.',
                'Original versus new forced path changes runtime/time/history and is diagnostic.',
                'Full-vector TV/support metrics are diagnostic; chosen-ID calibration does not certify a full distribution.',
                'Full C4 geometry must be read from separate per-rank coverage; no claim if zero.']}


def live(args):
    bundle, out = args.bundle.resolve(), args.out.resolve()
    manifest = verify(bundle); q, n, owner_run, owner = modules(bundle)
    require_exclusive_lease(q, args.lock_fd, Path(manifest['campaign']) / 'cluster.lock')
    check(args.url.rstrip('/') == 'http://strix-3:31041', 'Fixed restoring rank0 URL required')
    out.mkdir(parents=True, exist_ok=False); (out / 'plain').mkdir(); dest = out / 'plain-arm'; dest.mkdir()
    for pass_name in PASSES: (out / 'plain' / pass_name).mkdir()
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
        for pass_name in PASSES:
            remaining = deadline - time.monotonic(); check(remaining > 0, 'Duplicate-DECODE deadline exhausted')
            run(command('reset-cache', ['--url', args.url, '--out', str(dest / ('reset-' + pass_name + '.json'))]),
                'reset-' + pass_name, min(manifest['cache_reset_seconds'], remaining))
            for kind in KINDS:
                remaining = deadline - time.monotonic(); check(remaining > 0, 'Duplicate-DECODE deadline exhausted')
                run(command('collect', ['--kind', kind, '--pass-name', pass_name, '--url', args.url,
                    '--out', str(out / 'plain' / pass_name / (kind + '.json'))]),
                    'collect-' + pass_name + '-' + kind, min(manifest['phase_seconds'], remaining))
        q.wait_idle(args.url)
        run(command('configuration', ['--url', args.url, '--out', str(dest / 'configuration-after.json')]), 'configuration-after', 120)
        final = json.loads((dest / 'configuration-after.json').read_bytes())
        check(final['nodes'] == initial['nodes'], 'Scheduler identity or tracked configuration changed')
        run(command('journals', ['--since', str(start_epoch), '--out', str(dest)]), 'journals', 120); collected = True
        rows = {host: json.loads((dest / (host + '-forced-journal.json')).read_bytes()) for host, _ in q.HOST_RANKS}
        write(out / 'forced-coverage.json', coverage(bundle, rows, initial))
        run(command('assess', ['--run-out', str(out), '--out', str(out / 'decode-control.json')]), 'assess', manifest['assessment_seconds'])
        assessment = json.loads((out / 'decode-control.json').read_bytes())
        check(assessment['status'] in ('PASS_DECODE_SELF_CONTROL', 'INCONCLUSIVE_CONTROL'), 'Unexpected control status')
        verify(bundle); status = assessment['status']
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
    receipt.update(normal_unforced_hook_preservation_assessed=False, candidate_quality_tested=False, extend_recollected=False)
    write(out / 'duplicate-decode-receipt.json', receipt)
    print(json.dumps({'status': status, 'restored': restored, 'receipt': str(out / 'duplicate-decode-receipt.json')}))
    return 0 if restored and status == 'PASS_DECODE_SELF_CONTROL' else 1


def main():
    p = argparse.ArgumentParser(description=__doc__); subs = p.add_subparsers(dest='command', required=True)
    prep = subs.add_parser('prepare')
    for name in ('base-bundle', 'out'): prep.add_argument('--' + name, type=Path, required=True)
    prep.add_argument('--source-root', type=Path, default=Path(__file__).resolve().parents[2])
    run = subs.add_parser('run'); run.add_argument('--lock-fd', type=int, required=True)
    for name in ('configuration', 'collect', 'journals', 'reset-cache', 'assess'): subs.add_parser(name)
    for name in ('run', 'configuration', 'collect', 'journals', 'reset-cache', 'assess'):
        parser = subs.choices[name]; parser.add_argument('--bundle', type=Path, required=True); parser.add_argument('--out', type=Path, required=True)
        if name not in ('journals', 'assess'): parser.add_argument('--url', default='http://strix-3:31041')
    subs.choices['collect'].add_argument('--kind', choices=('scores', 'full'), required=True)
    subs.choices['collect'].add_argument('--timeout', type=float, default=150)
    subs.choices['collect'].add_argument('--pass-name', choices=PASSES, required=True)
    subs.choices['reset-cache'].add_argument('--timeout', type=float, default=15)
    subs.choices['assess'].add_argument('--run-out', type=Path, required=True)
    subs.choices['journals'].add_argument('--since', type=int, required=True)
    a = p.parse_args()
    if a.command == 'prepare': prepare(a)
    elif a.command == 'run': raise SystemExit(live(a))
    elif a.command == 'configuration': write(a.out, configuration(a.bundle.resolve(), a.url))
    elif a.command == 'collect': write(a.out, collect(a.bundle.resolve(), a.kind, a.pass_name, a.url, a.timeout))
    elif a.command == 'reset-cache': write(a.out, reset_cache(a.bundle.resolve(), a.url, a.timeout))
    elif a.command == 'assess': write(a.out, assess(a.bundle.resolve(), a.run_out.resolve()))
    else: journals(a.bundle.resolve(), a.since, a.out)


if __name__ == '__main__': main()
