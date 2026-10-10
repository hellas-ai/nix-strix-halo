#!/usr/bin/env python3
"""Small exact-prefix adaptive check; default is a local plan, never a live call.

The owned parent enables the existing raw forced-DECODE hook. Static NORMAL
seals IDs before static A/B and adaptive A/B. Positive chosen-ID errors use the
existing calibrated floors/caps; prefill and full-vector differences remain
diagnostic. These synthetic token contexts do not certify sampled model law.
"""
import argparse
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import sys
import time
import urllib.request

sys.dont_write_bytecode = True
G = Path('/mnt/Home/src/nixos-config/artifacts/glm53-campaign')
ORIGINAL = G / 'codex/corrected-cache-tail-frozen-v5/cache-plan-original.json'
ORIGINAL_SHA = '3a2c4d46ba3c0791dcdadbfc167d41bd24c1befeb0f169ff7aa28612c23c24a2'
PARSER = G / 'codex/forced-reference-arm-v2/src/lib/bench/glm53-generated-prefix-check.py'
PARSER_SHA = '33f2b302d9dace617df1600131e2d7e89ac7eb756a58d9b3c43426a05ecaec5a'
FORCED = G / 'codex/forced-reference-arm-v2/src/lib/bench/glm53-forced-reference-arm-v2.py'
FORCED_SHA = '77ece94d155cdd1ba53eb9566403562f07551ef54b1d9e8cc7131605cf1df951'
OFF = G / 'runs/codex-adaptive-numeric-off-v1/numeric'
URL = 'http://strix-3:31041'
VOCAB = 154880
TARGETS = ('partial-fresh-a', 'partial-cached-branch', 'long-fresh-a',
           'long-cached-branch', 'append-fresh', 'append-cached')
ALIASES = dict(zip(TARGETS[1::2], TARGETS[::2]))
COUNTS = dict(scores=32, full=4)
IDLE_KEYS = ('num_running_reqs', 'num_waiting_reqs', 'num_waiting_uncached_tokens',
             'num_used_tokens', 'num_total_tokens', 'num_active_tokens', 'num_prealloc_ready_tokens')


def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def digest(value): return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def load(name, path, pin):
    assert sha(path) == pin, 'Reused numerical source changed'
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    return module


def write(path, value):
    with Path(path).open('x') as stream:
        json.dump(value, stream, sort_keys=True, indent=2, allow_nan=False)
        stream.write('\n'); stream.flush(); os.fsync(stream.fileno())


def plan():
    assert sha(ORIGINAL) == ORIGINAL_SHA
    original = json.loads(ORIGINAL.read_bytes())
    rows = [r for r in original['requests'] if not r['label'].endswith('fresh-b')]
    for row in rows:
        assert digest(row['payload']['input_ids']) == row['sha256']
        assert len(row['payload']['input_ids']) == row['prompt_len']
    labels = {r['label'] for r in rows}
    return dict(requests=rows, groups=[[label for label in group if label in labels]
                for group in original['execution_groups'] if any(label in labels for label in group)],
                aliases=ALIASES, counts=COUNTS, parser_sha256=PARSER_SHA,
                original_sha256=ORIGINAL_SHA, threshold_policy=load('numeric_policy', FORCED, FORCED_SHA).threshold_policy(),
                max_collection_seconds=600, request_rows=dict(static=54, adaptive=36),
                generate_http_calls=dict(static=48, adaptive=32),
                positive_positions_per_pass=dict(scores=186, full=18),
                full_vector_points=(1, 3), full_vector_pass_budget=24,
                scope='Cached depth is checked; actual checkpoint tensor contents are not inspected. Positive mode requires separate per-rank hook coverage. No sampled-law or full-vector PASS.')


def idle(parser, timeout):
    deadline = time.monotonic() + min(15, timeout); samples = []
    while time.monotonic() < deadline:
        rows = parser.http_json(URL + '/v1/loads?include=core,spec', timeout=min(5, deadline-time.monotonic()))['loads']
        assert rows and all(all(type(row[k]) is int for k in IDLE_KEYS) for row in rows)
        samples.append([{k: row[k] for k in IDLE_KEYS} for row in rows])
        if all(all(row[k] == 0 for k in IDLE_KEYS) for row in rows): return samples
        time.sleep(min(.25, max(0, deadline-time.monotonic())))
    raise RuntimeError('Strict idle deadline exhausted')


def reset(parser, timeout):
    before = idle(parser, timeout)
    request = urllib.request.Request(URL + '/flush_cache', method='POST')
    with urllib.request.urlopen(request, timeout=timeout) as response:
        data = response.read()
        assert response.status == 200 and data.startswith(b'Cache flushed.\n')
    after = idle(parser, timeout)
    return dict(response_sha256=hashlib.sha256(data).hexdigest(), before=before, after=after)


def body(row, kind, phase, adaptive, seal, parser):
    target = row['label'] in TARGETS
    case = dict(label=row['label'], input_ids=row['payload']['input_ids'],
                max_new_tokens=COUNTS[kind] if target else 1, temperature=1, top_p=.95)
    value = parser.generation_body(case, VOCAB if target and kind == 'full' else 0)
    value['rid'] = f'adaptive-numeric-v1-{adaptive}-{phase}-{kind}-' + row['label']
    value['cache_salt'] = f'adaptive-numeric-v1-{adaptive}-{phase}-{kind}-' + row['payload']['cache_salt']
    if phase != 'NORMAL':
        ids = seal['ids'][kind][ALIASES.get(row['label'], row['label'])]
        assert len(ids) == case['max_new_tokens']
        value['sampling_params']['custom_params'] = {'glm53_forced_decode_ids': ids}
    return case, value


def static_report():
    report = json.loads((OFF.parent / 'session-long.json').read_bytes())
    assert report['kind'] == 'adaptive-sealed-prefix-numerical-collection' and report['adaptive'] == '0'
    assert sha(OFF / 'sealed-ids.json') == report['sealed_ids_sha256']
    assert set(report['collected_sha256']) == {p + '-' + k + '.json' for p in ('NORMAL','A','B') for k in COUNTS}
    for name, pin in report['collected_sha256'].items(): assert sha(OFF / name) == pin
    return report


def collect(args, directory, fixture):
    parser = load('adaptive_numeric_parser', PARSER, PARSER_SHA)
    deadline = time.monotonic() + 600
    def remaining():
        value = min(90, deadline - time.monotonic())
        assert value > 0, 'Numerical collection deadline exhausted'
        return value
    info = parser.http_json(URL + '/server_info', timeout=remaining())
    server = {k: info[k] for k in ('context_length', 'max_running_requests', 'chunked_prefill_size',
                                  'tp_size', 'nnodes', 'speculative_algorithm')}
    assert server == dict(context_length=131072, max_running_requests=4,
                          chunked_prefill_size=1024, tp_size=4, nnodes=4, speculative_algorithm=None)
    intervals = [s['prefill_decode_interval'] for s in info['internal_states']]
    assert intervals and all(type(v) is int and v == 4 for v in intervals)
    write(directory / 'server.json', dict(server, scheduler_prefill_decode_intervals=intervals))
    if args.adaptive == '1':
        static_report()
        seal = json.loads((OFF / 'sealed-ids.json').read_bytes())
        assert seal['plan_sha256'] == digest(fixture)
    else:
        seal = dict(plan_sha256=digest(fixture), ids={})
    expected, files = {}, {}
    by_label = {r['label']: r for r in fixture['requests']}
    for phase in (('NORMAL', 'A', 'B') if args.adaptive == '0' else ('A', 'B')):
        for kind in COUNTS:
            reset_receipt = reset(parser, remaining())
            result = []
            for labels in fixture['groups']:
                selected = [by_label[label] for label in labels]
                cases, bodies = zip(*(body(r, kind, phase, args.adaptive, seal, parser) for r in selected))
                payload = bodies[0] if len(bodies) == 1 else {
                    key: False if key == 'return_text_in_logprobs' else [v[key] for v in bodies] for key in bodies[0]}
                response = parser.http_json(URL + '/generate', payload, timeout=remaining())
                responses = [response] if len(bodies) == 1 else response
                assert isinstance(responses, list) and len(responses) == len(cases)
                for original, case, request, reply in zip(selected, cases, bodies, responses, strict=True):
                    meta = reply['meta_info']
                    assert meta['id'] == request['rid'] and meta['cached_tokens'] == original['expected_cached_tokens']
                    full = VOCAB if kind == 'full' and case['label'] in TARGETS else 0
                    row = parser.parse_generation(reply, case, full)
                    if phase != 'NORMAL':
                        ids = request['sampling_params']['custom_params']['glm53_forced_decode_ids']
                        assert row['output_ids'] == ids, 'Prescribed IDs did not commit'
                        request_sha = hashlib.sha256(request['rid'].encode()).hexdigest()
                        for position, token in enumerate(ids):
                            key = request_sha + ':' + str(position)
                            assert key not in expected
                            expected[key] = dict(token_id=token, seq_len=len(case['input_ids']) + position,
                                forward_mode='EXTEND' if position == 0 else 'DECODE')
                    if full:
                        assert all(abs(v[token] - lp) < 2e-5 for v, items in zip(row['output_vocab_logprobs'], row['output_top_logprobs'], strict=True) for lp, token in items)
                    row.update(rid=request['rid'], prompt_sha256=original['sha256'], prompt_tokens=original['prompt_len'])
                    result.append(row)
            path = directory / (phase + '-' + kind + '.json')
            write(path, dict(rows=result, cache_reset=reset_receipt))
            files[path.name] = sha(path)
            if phase == 'NORMAL':
                seal['ids'][kind] = {r['label']: r['output_ids'] for r in result}
        if phase == 'NORMAL':
            # This exclusive durable seal exists before any forced request.
            write(directory / 'sealed-ids.json', seal)
    if args.adaptive == '1': write(directory / 'sealed-ids.json', seal)
    write(directory / 'expected-hook.json', expected)
    return files


def paired(first, second, labels, kind, parser):
    a, b = ({r['label']: r for r in trace['rows']} for trace in (first, second))
    errors, prefill, points = [], [], []
    for left, right in labels:
        x, y = a[left], b[right]
        assert x['input_ids'] == y['input_ids'] and x['output_ids'] == y['output_ids']
        delta = [u-v for u,v in zip(x['output_logprobs'], y['output_logprobs'], strict=True)]
        assert delta and all(math.isfinite(v) for v in delta)
        errors.extend(delta[1:]); prefill.append(delta[0])
        if kind == 'full':
            for pos in (1, 3):
                points.append(dict(left=left, right=right, position=pos,
                    **parser.vector_metrics(x['output_vocab_logprobs'][pos], y['output_vocab_logprobs'][pos])))
    assert len(errors) == len(labels) * (COUNTS[kind] - 1)
    return dict(positive_positions=len(errors), max_abs_delta=max(map(abs, errors)),
                mean_nll_delta=-math.fsum(errors)/len(errors),
                rms_delta=math.sqrt(math.fsum(v*v for v in errors)/len(errors)),
                prefill_max_abs_delta=max(map(abs, prefill)), full_vector_diagnostics=points)


def assess(directory, adaptive):
    parser = load('adaptive_numeric_assess', PARSER, PARSER_SHA)
    if adaptive == '1': static_report()
    read = lambda d, phase, kind: json.loads((d / (phase + '-' + kind + '.json')).read_bytes())
    controls, comparisons = {}, {}
    passed, valid = True, True
    for kind in COUNTS:
        off = directory if adaptive == '0' else OFF
        control = paired(read(off, 'A', kind), read(off, 'B', kind), [(v,v) for v in TARGETS], kind, parser)
        maximum = max(.002, 2*control['max_abs_delta'] + 1e-5)
        mean = max(.0005, 2*abs(control['mean_nll_delta']) + 1e-5)
        valid &= maximum <= .02 and mean <= .005
        controls[kind] = dict(static_A_minus_B=control, max_abs_limit=maximum, abs_mean_nll_limit=mean,
                              caps=dict(max_abs=.02, abs_mean_nll=.005))
        tests = {}
        for phase in ('A', 'B'):
            trace = read(directory, phase, kind)
            tests[phase + '-cold-minus-cached'] = paired(trace, trace, list(zip(TARGETS[::2],TARGETS[1::2])), kind, parser)
            if adaptive == '1':
                tests['static-' + phase + '-minus-adaptive-' + phase] = paired(read(OFF, phase, kind), trace, [(v,v) for v in TARGETS], kind, parser)
        if adaptive == '1':
            tests['adaptive-A-minus-B'] = paired(read(directory, 'A', kind), read(directory, 'B', kind), [(v,v) for v in TARGETS], kind, parser)
        for result in tests.values():
            result['chosen_ID_within_static_limits'] = result['max_abs_delta'] <= maximum and abs(result['mean_nll_delta']) <= mean
            passed &= result['chosen_ID_within_static_limits']
        comparisons[kind] = tests
    return dict(status='INCONCLUSIVE_STATIC_CONTROL' if not valid else ('PASS_BOUNDED_CHOSEN_ID_CHECK' if passed else 'FAIL_BOUNDED_CHOSEN_ID_CHECK'),
                controls=controls, comparisons=comparisons, full_vector_pass=False,
                sampled_law_pass=False, positive_mode_coverage='REQUIRES_PARENT_JOURNALS',
                scope='Positive chosen-ID logprobs on sealed synthetic prefixes only; position0 and full distributions are diagnostic.')


def coverage(directory, journals):
    expected = json.loads((directory / 'expected-hook.json').read_bytes())
    ranks = {}
    for host, rank in (('strix-3', 0), ('strix-4', 1), ('strix-2', 2), ('strix-1', 3)):
        journal = journals[host]; seen, pids = {}, set()
        assert journal['invalid_hook_sha256'] == []
        for row in journal['records']:
            key = row['request_sha256'] + ':' + str(row['position'])
            assert key in expected and key not in seen
            assert row['rank'] == rank and row['raw_logprobs_before_forcing'] is True
            assert row['unknown_fields_count'] == 0
            assert all(row[k] == v for k,v in expected[key].items())
            seen[key] = row; pids.add(row['pid'])
        assert set(seen) == set(expected) and len(pids) == 1
        ranks[host] = dict(records=len(seen), scheduler_journal_pid=next(iter(pids)),
                           positive_DECODE=sum(v['forward_mode']=='DECODE' for v in expected.values()))
    return dict(status='PASS_EXACT_PER_RANK_FORCED_MODE_ID_COVERAGE', ranks=ranks,
                scope='Trusted unit journal PID per rank; no claim of atomic fleet capture or physical exclusivity.')


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--run', action='store_true'); ap.add_argument('--adaptive', choices=('0','1'))
    ap.add_argument('--out', type=Path)
    args = ap.parse_args(); fixture = plan()
    if not args.run:
        print(json.dumps({k:v for k,v in fixture.items() if k!='requests'}, indent=2)); return 0
    assert args.adaptive is not None and args.out is not None
    directory = args.out / 'numeric'; directory.mkdir()
    write(directory / 'plan.json', fixture)
    started = int(time.time())
    files = collect(args, directory, fixture)
    assessment = assess(directory, args.adaptive)
    write(directory / 'assessment.json', assessment)
    write(args.out / 'session-long.json', dict(errors=[], summary=dict(failed=0, protocol_errors=0),
          kind='adaptive-sealed-prefix-numerical-collection', started_epoch=started,
          adaptive=args.adaptive, numerical_status=assessment['status'], collected_sha256=files,
          sealed_ids_sha256=sha(directory / 'sealed-ids.json'), parser_sha256=PARSER_SHA))
    print(json.dumps(dict(status='COLLECTION_COMPLETE', adaptive=args.adaptive, numerical_status=assessment['status'])), flush=True)
    return 0


if __name__ == '__main__': raise SystemExit(main())
