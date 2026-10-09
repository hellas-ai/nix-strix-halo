#!/usr/bin/env python3
"""Exact-ID generation/replay comparison. Live commands require an external lease.

This client never flushes caches, changes server state, or starts/stops a service.
Fixtures: {"groups": [[{"label": "c1", "input_ids": [...],
    "max_new_tokens": 64, "temperature": 1.0, "top_p": 0.95}], [...]]}.
See docs/glm53-speculative-quality.md for coverage and geometry limitations.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import importlib.util
import hashlib
import json
import math
from pathlib import Path
import threading
import time
import urllib.request


def http_json(url, body=None, timeout=120):
    request = urllib.request.Request(url, data=None if body is None else json.dumps(body).encode(),
        headers={} if body is None else {'Content-Type': 'application/json'})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.load(response)


def snapshot(info):
    # Reuse the tested whitelist; flat server_info can contain credentials.
    path = Path(__file__).with_name('glm53-indexer-boundary-smoke.py')
    spec = importlib.util.spec_from_file_location('boundary_snapshot', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.server_snapshot(info)


def checked_ids(ids):
    assert isinstance(ids, list) and ids and all(type(x) is int and x >= 0 for x in ids)
    return ids


def sampling(case, count=None):
    result = {'max_new_tokens': case.get('max_new_tokens', 64) if count is None else count,
        'temperature': case.get('temperature', 1.0), 'top_p': case.get('top_p', .95),
        'top_k': -1, 'min_p': 0.0, 'frequency_penalty': 0.0,
        'presence_penalty': 0.0, 'repetition_penalty': 1.0, 'ignore_eos': True}
    assert type(result['max_new_tokens']) is int and 1 <= result['max_new_tokens'] <= 1024
    assert result['temperature'] in (0, 1) and result['top_p'] == .95
    if 'sampling_seed' in case:
        assert type(case['sampling_seed']) is int
        result['sampling_seed'] = case['sampling_seed']
    return result


def generation_body(case, vocab_size=0):
    result = {'input_ids': checked_ids(case['input_ids']), 'sampling_params': sampling(case),
        'return_logprob': True, 'logprob_start_len': -1, 'top_logprobs_num': 3,
        'return_text_in_logprobs': False}
    if vocab_size:
        assert max(result['input_ids']) < vocab_size
        result['token_ids_logprob'] = list(range(vocab_size))
    return result


def replay_body(row):
    prompt, output = checked_ids(row['input_ids']), checked_ids(row['output_ids'])
    # Start is a logits-row index. Response includes a null entry for prompt[-1],
    # then exactly one score for each generated ID. Prefix matching is capped here.
    return {'input_ids': prompt + output, 'return_logprob': True,
        'logprob_start_len': len(prompt) - 1, 'return_text_in_logprobs': False,
        'sampling_params': sampling({'temperature': 1.0}, count=1)}


def point_body(row, position, vocab_size):
    assert 0 <= position < len(row['output_ids']) and vocab_size > 0
    return {'input_ids': row['input_ids'] + row['output_ids'][:position],
        'return_logprob': True, 'logprob_start_len': -1, 'return_text_in_logprobs': False,
        'token_ids_logprob': list(range(vocab_size)),
        'sampling_params': sampling({'temperature': 1.0}, count=1)}


def lp_pair(item, nullable=False):
    assert isinstance(item, (list, tuple)) and len(item) >= 2 and type(item[1]) is int
    value = item[0]
    if nullable and value is None:
        return [None, item[1]]
    assert isinstance(value, (int, float)) and math.isfinite(value) and value <= .001
    return [float(value), item[1]]


def full_vector(items, vocab_size):
    assert len(items) == vocab_size, 'Missing requested vocabulary logprobs'
    values = [None] * vocab_size
    for item in items:
        value, token = lp_pair(item)
        assert 0 <= token < vocab_size and values[token] is None, 'Repeated/out-of-range token ID'
        values[token] = value
    assert all(value is not None for value in values)
    assert abs(math.fsum(math.exp(value) for value in values) - 1) < .001, 'Non-normalized raw logprobs'
    return values


def validate_spec(spec):
    assert type(spec['spec_verify_ct']) is int and spec['spec_verify_ct'] > 0, 'No target verify exercised'
    correct, proposed = spec['spec_num_correct_drafts'], spec['spec_num_proposed_drafts']
    assert type(correct) is int and type(proposed) is int and proposed > 0 and 0 <= correct <= proposed
    hist = spec['spec_cap_lens_histogram']
    assert isinstance(hist, list) and hist and all(type(count) is int and count >= 0 for count in hist)
    assert sum(hist) == spec['spec_verify_ct'], 'Verify count/histogram mismatch'
    assert all(width in (2, 4) for width, count in enumerate(hist) if count), 'Wrong NEXTN width policy'
    assert sum((width - 1) * count for width, count in enumerate(hist)) == proposed, 'No matching proposal coverage'
    assert isinstance(spec['spec_accept_rate'], (int, float)) and math.isfinite(spec['spec_accept_rate'])
    assert abs(spec['spec_accept_rate'] - correct / proposed) < 1e-6


def parse_generation(response, case, vocab_size=0, expect_spec=False):
    ids, meta = checked_ids(response['output_ids']), response['meta_info']
    assert meta['prompt_tokens'] == len(case['input_ids'])
    assert len(ids) == sampling(case)['max_new_tokens'] == meta['completion_tokens']
    logs = [lp_pair(x) for x in meta['output_token_logprobs']]
    assert [x[1] for x in logs] == ids, 'Committed IDs/logprobs do not align'
    top = [[lp_pair(x) for x in items] for items in meta['output_top_logprobs']]
    assert len(top) == len(ids) and all(len(items) == 3 for items in top)
    for items in top:
        assert all(a[0] >= b[0] for a, b in zip(items, items[1:]))
    spec_fields = ('spec_verify_ct', 'spec_num_correct_drafts', 'spec_num_proposed_drafts',
        'spec_cap_lens_histogram', 'spec_accept_rate')
    spec = {key: meta.get(key) for key in spec_fields}
    if expect_spec:
        validate_spec(spec)
    row = {'label': case['label'], 'input_ids': case['input_ids'], 'output_ids': ids,
        'sampling_params': sampling(case), 'output_logprobs': [x[0] for x in logs],
        'output_top_logprobs': top, 'spec': spec,
        'cached_tokens': meta.get('cached_tokens'), 'finish_reason': meta.get('finish_reason')}
    if vocab_size:
        vectors = meta['output_token_ids_logprobs']
        assert len(vectors) == len(ids)
        row['output_vocab_logprobs'] = [full_vector(items, vocab_size) for items in vectors]
        for token, value, vector in zip(ids, row['output_logprobs'], row['output_vocab_logprobs'], strict=True):
            assert abs(vector[token] - value) < 2e-5
    return row


def parse_replay(response, row):
    meta = response['meta_info']
    assert meta['prompt_tokens'] == len(row['input_ids']) + len(row['output_ids'])
    pairs = [lp_pair(item, nullable=True) for item in meta['input_token_logprobs']]
    assert [x[1] for x in pairs] == [row['input_ids'][-1]] + row['output_ids'], 'Suffix replay ID mismatch'
    assert pairs[0][0] is None and all(x[0] is not None for x in pairs[1:]), 'Suffix replay null alignment changed'
    return {'label': row['label'], 'input_logprobs': [x[0] for x in pairs[1:]],
        'cached_tokens': meta.get('cached_tokens'), 'prompt_tokens': meta['prompt_tokens']}


def load_rows(value):
    return [row for group in value['groups'] for row in group]


def idle(url, timeout):
    loads = http_json(url + '/v1/loads?include=core', timeout=timeout)['loads']
    assert loads and all(row['num_running_reqs'] == row['num_waiting_reqs'] == 0 for row in loads), 'Server must be idle'


def groups_run(args, groups, function):
    # These observations describe submissions and scheduler concurrency, not
    # exact target-verification minibatch geometry. Read width/timing evidence too.
    observations, stop, errors = [], threading.Event(), []
    def monitor():
        while not stop.is_set():
            try:
                loads = http_json(args.url + '/v1/loads?include=core', timeout=min(args.timeout, 10))['loads']
                observations.append({'elapsed': time.monotonic() - start,
                    'running': sum(row['num_running_reqs'] for row in loads),
                    'waiting': sum(row['num_waiting_reqs'] for row in loads)})
            except Exception as error:
                errors.append(type(error).__name__ + ': ' + str(error))
            stop.wait(.1)
    start = time.monotonic()
    thread = threading.Thread(target=monitor, daemon=True)
    thread.start()
    try:
        output = []
        for group in groups:
            with ThreadPoolExecutor(max_workers=len(group)) as executor:
                output.append(list(executor.map(function, group)))
        return output, {'elapsed': time.monotonic() - start, 'samples': observations, 'errors': errors}
    finally:
        stop.set()
        thread.join(timeout=11)


def collect(args):
    fixtures = json.loads(args.fixtures.read_text())
    groups = fixtures['groups']
    assert groups and all(1 <= len(group) <= 4 for group in groups)
    rows = load_rows(fixtures)
    assert len({row['label'] for row in rows}) == len(rows), 'Labels must be unique'
    # Explicit small budget: at 154880 tokens, 32 float vectors are ~100 MB of JSON.
    if args.vocab_size:
        assert all(sampling(row)['max_new_tokens'] <= 8 for row in rows)
        assert sum(sampling(row)['max_new_tokens'] for row in rows) <= 32
    for row in rows:
        generation_body(row, args.vocab_size)
    info = snapshot(http_json(args.url + '/server_info', timeout=args.timeout))
    assert bool(info['speculative_algorithm']) == args.expect_spec, 'Wrong plain/spec arm'
    if args.expect_spec:
        assert info['speculative_algorithm'] in ('EAGLE', 'NEXTN'), 'Native NEXTN arm required'
        assert info['speculative_use_rejection_sampling'] is True, 'Sampled-q arm required'
    idle(args.url, args.timeout)
    warmups = []
    if getattr(args, 'warm_prefixes', False):
        seen = set()
        for case in rows:
            key = hashlib.sha256(json.dumps(case['input_ids']).encode()).hexdigest()
            if key in seen:
                continue
            seen.add(key)
            # One-output prefill is deliberately unscored warmup. It never
            # satisfies the speculative qualification checks on real groups.
            warm_case = {**case, 'max_new_tokens': 1, 'temperature': 1}
            warm = parse_generation(http_json(args.url + '/generate', generation_body(warm_case), args.timeout), warm_case)
            warmups.append({'label': case['label'], 'prompt_tokens': len(case['input_ids']),
                'cached_tokens': warm['cached_tokens'], 'qualification': False})
    def generate(case):
        start = time.monotonic()
        value = parse_generation(http_json(args.url + '/generate', generation_body(case, args.vocab_size), args.timeout),
            case, args.vocab_size, args.expect_spec)
        value['elapsed'] = time.monotonic() - start
        return value
    result, observations = groups_run(args, groups, generate)
    return {'kind': 'exact-id-generated-trace-v1', 'server': info, 'vocab_size': args.vocab_size,
        'groups': result, 'observations': observations, 'warmups': warmups, 'status': 'CAPTURED'}


def replay(args):
    trace_bytes = args.trace.read_bytes()
    trace = json.loads(trace_bytes)
    info = snapshot(http_json(args.url + '/server_info', timeout=args.timeout))
    assert not info['speculative_algorithm'], 'Reference must be the plain target model'
    idle(args.url, args.timeout)
    rows = load_rows(trace)
    groups = [[row] for row in rows] if args.geometry == 'serial' else trace['groups']
    def score(row):
        return parse_replay(http_json(args.url + '/generate', replay_body(row), args.timeout), row)
    result, observations = groups_run(args, groups, score)
    points = []
    if args.point_positions:
        assert trace['vocab_size'] > 0, 'Point probes require full-vector capture'
        positions = [int(position) for position in args.point_positions.split(',')]
        assert all(position >= 0 for position in positions) and 1 <= args.point_budget <= 16
        # Position-major selection covers the C1 and C4 fixtures before later rows.
        selected = [(row, position) for position in positions for row in rows
            if position < len(row['output_ids'])][:args.point_budget]
        for row, position in selected:
            response = http_json(args.url + '/generate', point_body(row, position, trace['vocab_size']), args.timeout)
            assert response['meta_info']['prompt_tokens'] == len(row['input_ids']) + position
            vectors = response['meta_info']['output_token_ids_logprobs']
            assert len(vectors) == 1
            points.append({'label': row['label'], 'position': position,
                'logprobs': full_vector(vectors[0], trace['vocab_size']),
                'cached_tokens': response['meta_info'].get('cached_tokens')})
    return {'kind': 'exact-id-prefix-replay-v1', 'server': info, 'geometry': args.geometry,
        'trace_sha256': hashlib.sha256(trace_bytes).hexdigest(),
        'groups': result, 'points': points, 'observations': observations, 'status': 'SCORED'}


def normalized(raw_logprobs):
    weights = [math.exp(value) for value in raw_logprobs]
    total = math.fsum(weights)
    return [value / total for value in weights]


def top_p(probs, cutoff=.95):
    # Match strict (cumsum - current) > top_p mask. At equality the next
    # token remains eligible. Equal-valued cutoff ties need separate scrutiny.
    order = sorted(range(len(probs)), key=lambda token: (-probs[token], token))
    total, selected, distances = 0.0, [], []
    for token in order:
        distances.append(abs(total - cutoff))
        if total <= cutoff:
            selected.append(token)
        total += probs[token]
    mass = math.fsum(probs[token] for token in selected)
    result = [0.0] * len(probs)
    for token in selected:
        result[token] = probs[token] / mass
    boundary = len(selected)
    tie = boundary < len(order) and probs[order[boundary - 1]] == probs[order[boundary]]
    return result, {'support': len(selected), 'cutoff_margin': min(distances), 'cutoff_tie': tie}


def vector_metrics(first, second):
    assert len(first) == len(second) and first
    p, q = normalized(first), normalized(second)
    fp, bp = top_p(p)
    fq, bq = top_p(q)
    support_equal = all((a > 0) == (b > 0) for a, b in zip(fp, fq, strict=True))
    order = sorted(range(len(q)), key=lambda token: (-q[token], token))
    underflow = any(a == 0 and b > 0 for a, b in zip(p, q, strict=True))
    return {'raw_tv': .5 * math.fsum(abs(a - b) for a, b in zip(p, q, strict=True)),
        'raw_kl_plain_to_trace': None if underflow else math.fsum(
            b * (math.log(b) - math.log(a)) for a, b in zip(p, q, strict=True) if b > 0),
        'raw_kl_underflow': underflow,
        'top_p_tv': .5 * math.fsum(abs(a - b) for a, b in zip(fp, fq, strict=True)),
        'top_p_support_equal': support_equal, 'trace_boundary': bp, 'plain_boundary': bq,
        'max_abs_logprob_delta': max(abs(a - b) for a, b in zip(first, second, strict=True)),
        'plain_top1': order[0], 'trace_top1': max(range(len(p)), key=p.__getitem__),
        'plain_top1_logprob_margin': second[order[0]] - second[order[1]]}


def paired_metrics(trace, replayed):
    scores = {row['label']: row for row in load_rows(replayed)}
    deltas, first_deltas, rows = [], [], []
    for row in load_rows(trace):
        values = scores[row['label']]['input_logprobs']
        assert len(values) == len(row['output_ids']) == len(row['output_logprobs']) and len(values) > 1
        errors = [a - b for a, b in zip(row['output_logprobs'], values, strict=True)]
        first_deltas.append(errors[0])
        deltas.extend(errors[1:])  # First output is prefill, not target verify/decode.
        rows.append({'label': row['label'], 'tokens_after_prefill': len(errors) - 1,
            'max_abs_delta': max(abs(value) for value in errors[1:]),
            'mean_nll_delta': -math.fsum(errors[1:]) / (len(errors) - 1), 'prefill_token_delta': errors[0]})
    return {'rows': rows, 'tokens_after_prefill': len(deltas),
        'max_abs_delta': max(abs(value) for value in deltas),
        'mean_nll_delta': -math.fsum(deltas) / len(deltas),
        'rms_delta': math.sqrt(math.fsum(value * value for value in deltas) / len(deltas)),
        'prefill_max_abs_delta': max(abs(value) for value in first_deltas)}


def compare(args):
    candidate, reference, control, control_ref = [json.loads(path.read_text()) for path in
        (args.trace, args.replay, args.control_trace, args.control_replay)]
    assert not control['server']['speculative_algorithm'] and not reference['server']['speculative_algorithm']
    assert not control_ref['server']['speculative_algorithm']
    assert reference['trace_sha256'] == hashlib.sha256(args.trace.read_bytes()).hexdigest(), 'Wrong candidate trace replayed'
    assert control_ref['trace_sha256'] == hashlib.sha256(args.control_trace.read_bytes()).hexdigest(), 'Wrong control trace replayed'
    assert reference['geometry'] == control_ref['geometry'], 'Calibrate the same replay submission geometry'
    assert [len(group) for group in candidate['groups']] == [len(group) for group in control['groups']], 'Control submission groups differ'
    original = {row['label']: row for row in load_rows(control)}
    for row in load_rows(candidate):
        assert row['input_ids'] == original[row['label']]['input_ids'], 'Control prompt IDs differ'
        assert row['sampling_params'] == original[row['label']]['sampling_params'], 'Control sampling parameters differ'
    c, b = paired_metrics(candidate, reference), paired_metrics(control, control_ref)
    threshold = max(args.absolute_floor, 2 * b['max_abs_delta'] + 1e-5)
    mean_threshold = max(args.mean_floor, 2 * abs(b['mean_nll_delta']) + 1e-5)
    assert args.absolute_floor <= args.absolute_cap and args.mean_floor <= args.mean_cap
    status = 'INCONCLUSIVE_CONTROL' if threshold > args.absolute_cap or mean_threshold > args.mean_cap else (
        'PASS_RAW_LOGPROBS' if c['max_abs_delta'] <= threshold and abs(c['mean_nll_delta']) <= mean_threshold else 'FAIL_RAW_LOGPROBS')
    def point_metrics(trace, replay):
        trace_rows = {row['label']: row for row in load_rows(trace)}
        points = []
        for point in replay['points']:
            row = trace_rows[point['label']]
            result = vector_metrics(row['output_vocab_logprobs'][point['position']], point['logprobs'])
            result['committed_id'] = row['output_ids'][point['position']]
            if row['sampling_params']['temperature'] == 0:
                result['greedy_matches_plain'] = result['committed_id'] == result['plain_top1']
            points.append({'label': point['label'], 'position': point['position'], **result})
        return points
    points = point_metrics(candidate, reference)
    control_points = point_metrics(control, control_ref)
    return {'status': status, 'candidate': c, 'plain_self_control': b,
        'thresholds': {'max_abs_logprob': threshold, 'absolute_cap': args.absolute_cap,
            'abs_mean_nll': mean_threshold, 'mean_cap': args.mean_cap}, 'full_vocab_points': points,
        'plain_self_control_full_vocab_points': control_points,
        'sampling_distribution_tested': False,
        'limitations': ['Suffix replay and point probes are prefill, not forced plain decode.',
            'Full-vocab metrics report float64 reconstruction; GPU fp32 cutoff membership can differ near a boundary.',
            'Raw-logprob PASS does not certify top-p support, full-vocabulary equality or sampled distribution.',
            'Scheduler concurrency samples do not prove the exact verification minibatch width.']}


def categorical_check(probabilities, draws, *, alpha=.001, bins=16):
    """Fixed-prefix independent-request draw check; no token/acceptance IID claim.

    Select bins from the reference law before observing draws. Apply a
    simultaneous Hoeffding bound to each top-token bin and one tail bin.
    Bounds are deliberately conservative and give a detectable error scale.
    """
    assert draws and 0 < alpha < 1 and bins > 0
    assert abs(math.fsum(probabilities) - 1) < 1e-8 and min(probabilities) >= 0
    outside = [token for token in draws if type(token) is not int or not 0 <= token < len(probabilities)
        or probabilities[token] == 0]
    ranked = sorted(range(len(probabilities)), key=lambda token: (-probabilities[token], token))
    chosen = [token for token in ranked[:bins] if probabilities[token] > 0]
    remainder = 1 - math.fsum(probabilities[token] for token in chosen)
    counts = {token: 0 for token in chosen}
    tail = 0
    for token in draws:
        if token in counts:
            counts[token] += 1
        else:
            tail += 1
    n, m = len(draws), len(chosen) + 1
    epsilon = math.sqrt(math.log(2 * m / alpha) / (2 * n))
    rows = [{'token': token, 'expected': probabilities[token], 'observed': counts[token] / n}
        for token in chosen] + [{'token': 'tail', 'expected': remainder, 'observed': tail / n}]
    for row in rows:
        row['error'] = abs(row['expected'] - row['observed'])
    return {'status': 'FAIL_SUPPORT' if outside else ('PASS_BOUNDED_FREQUENCIES'
        if all(row['error'] <= epsilon for row in rows) else 'FAIL_FREQUENCIES'),
        'draws': n, 'family_alpha': alpha, 'simultaneous_absolute_error_bound': epsilon,
        'bins': rows, 'out_of_support': len(outside)}


def draws(args):
    """Repeated two-token requests with fixed first-token anchors, small artifact."""
    fixtures = json.loads(args.fixtures.read_text())
    cases = fixtures['cases']
    assert args.rounds > 0 and args.max_seconds > 0 and args.timeout > 0 and 0 < args.family_alpha < 1
    assert 1 <= len(cases) <= 4 and len({case['label'] for case in cases}) == len(cases)
    laws = {}
    for case in cases:
        assert type(case['anchor_id']) is int
        # Strict > top_p gives a singleton first-token support. Using >= here
        # would permit a second token at the exact .95 boundary in this runtime.
        anchor, boundary = top_p(normalized(case['anchor_raw_logprobs']))
        assert boundary['support'] == 1 and anchor[case['anchor_id']] == 1
        assert boundary['cutoff_margin'] > args.cutoff_margin
        probabilities, boundary = top_p(normalized(case['target_raw_logprobs']))
        assert boundary['cutoff_margin'] > args.cutoff_margin and not boundary['cutoff_tie'], 'Ambiguous FP32 cutoff/tie'
        assert max(probabilities) < .8, 'Choose a nontrivial second-token distribution'
        laws[case['label']] = probabilities
    info = snapshot(http_json(args.url + '/server_info', timeout=args.timeout))
    assert bool(info['speculative_algorithm']) == args.expect_spec
    if args.expect_spec:
        assert info['speculative_algorithm'] in ('EAGLE', 'NEXTN'), 'Native NEXTN arm required'
        assert info['speculative_use_rejection_sampling'] is True
    idle(args.url, args.timeout)
    samples = {case['label']: [] for case in cases}
    log_ranges = {case['label']: {} for case in cases}
    counts = {case['label']: {'verify_ct': 0, 'correct_drafts': 0, 'proposed_drafts': 0, 'widths': {}} for case in cases}
    cached = {case['label']: {'min': None, 'max': None, 'records': 0} for case in cases}
    start = time.monotonic()
    with ThreadPoolExecutor(max_workers=len(cases)) as executor:
        for _ in range(args.rounds):
            if time.monotonic() - start >= args.max_seconds:
                break
            def sample(case):
                # Exercise the production unseeded RNG. Request seeds do not
                # currently seed sampled-q proposal generation.
                request_case = {'label': case['label'], 'input_ids': case['input_ids'], 'max_new_tokens': 2}
                return parse_generation(http_json(args.url + '/generate', generation_body(request_case), args.timeout),
                    request_case, expect_spec=args.expect_spec)
            results = list(executor.map(sample, cases))
            for case, row in zip(cases, results, strict=True):
                assert row['output_ids'][0] == case['anchor_id'], 'Fixed prefix anchor changed'
                label, token = case['label'], row['output_ids'][1]
                value = row['cached_tokens']
                if type(value) is int:
                    old = cached[label]
                    old['min'] = value if old['min'] is None else min(value, old['min'])
                    old['max'] = value if old['max'] is None else max(value, old['max'])
                    old['records'] += 1
                assert math.exp(row['output_logprobs'][0]) > .95 + args.cutoff_margin, 'Anchor no longer has singleton support'
                assert abs(row['output_logprobs'][0] - case['anchor_raw_logprobs'][case['anchor_id']]) <= args.max_raw_logprob_delta
                assert abs(row['output_logprobs'][1] - case['target_raw_logprobs'][token]) <= args.max_raw_logprob_delta, 'Reference law drifted'
                samples[label].append(token)
                lp = row['output_logprobs'][1]
                previous = log_ranges[label].get(token, [lp, lp])
                log_ranges[label][token] = [min(lp, previous[0]), max(lp, previous[1])]
                if args.expect_spec:
                    for out, key in (('verify_ct', 'spec_verify_ct'), ('correct_drafts', 'spec_num_correct_drafts'),
                                     ('proposed_drafts', 'spec_num_proposed_drafts')):
                        counts[label][out] += row['spec'][key]
                    for width, count in enumerate(row['spec']['spec_cap_lens_histogram']):
                        if count:
                            key = str(width)
                            counts[label]['widths'][key] = counts[label]['widths'].get(key, 0) + count
    checks = {case['label']: categorical_check(laws[case['label']], samples[case['label']],
        alpha=args.family_alpha / len(cases)) for case in cases if samples[case['label']]}
    complete = all(len(samples[case['label']]) == args.rounds for case in cases)
    status = ('INCOMPLETE_DRAWS' if not complete else 'PASS_BOUNDED_FREQUENCIES')
    if any(result['status'].startswith('FAIL') for result in checks.values()):
        status = 'FAIL_BOUNDED_FREQUENCIES'
    return {'kind': 'fixed-anchor-verify-draws-v1', 'status': status, 'server': info,
        'fixture_sha256': hashlib.sha256(args.fixtures.read_bytes()).hexdigest(),
        'elapsed': time.monotonic() - start, 'checks': checks, 'spec_counts': counts,
        'requested_concurrency': len(cases), 'rounds_requested': args.rounds,
        'cached_tokens_ranges': cached,
        'per_token_observed_raw_logprob_ranges': log_ranges,
        'reference': 'float64 reconstruction of provided raw logprobs, strict top_p=.95',
        'limitations': ['Bound assumes fresh independent request RNG draws at the same fixed prefix.',
            'No independence assumption on speculative acceptance events.',
            'Finite sample PASS establishes only the reported detection bound; it does not prove exact distribution equality.',
            'Concurrent submissions do not prove C4 verification; qualify actual graph-width/timing evidence separately.']}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    capture = sub.add_parser('collect')
    capture.add_argument('--fixtures', type=Path, required=True)
    capture.add_argument('--expect-spec', action='store_true')
    capture.add_argument('--vocab-size', type=int, default=0)
    capture.add_argument('--warm-prefixes', action='store_true', help='Unscored serial one-output warmup for every distinct prompt')
    score = sub.add_parser('replay')
    score.add_argument('--trace', type=Path, required=True)
    score.add_argument('--geometry', choices=('serial', 'matched-submission'), default='serial')
    score.add_argument('--point-positions', default='')
    score.add_argument('--point-budget', type=int, default=8)
    for command in (capture, score):
        command.add_argument('--url', required=True)
        command.add_argument('--timeout', type=float, default=120)
        command.add_argument('--out', type=Path, required=True)
    distribution = sub.add_parser('draws')
    distribution.add_argument('--fixtures', type=Path, required=True)
    distribution.add_argument('--url', required=True)
    distribution.add_argument('--out', type=Path, required=True)
    distribution.add_argument('--expect-spec', action='store_true')
    distribution.add_argument('--rounds', type=int, default=1024)
    distribution.add_argument('--max-seconds', type=float, default=450)
    distribution.add_argument('--timeout', type=float, default=15)
    distribution.add_argument('--family-alpha', type=float, default=.001)
    distribution.add_argument('--cutoff-margin', type=float, default=1e-5)
    distribution.add_argument('--max-raw-logprob-delta', type=float, default=.002)
    comparison = sub.add_parser('compare')
    for name in ('trace', 'replay', 'control-trace', 'control-replay', 'out'):
        comparison.add_argument('--' + name, type=Path, required=True)
    comparison.add_argument('--absolute-floor', type=float, default=.002)
    comparison.add_argument('--absolute-cap', type=float, default=.02)
    comparison.add_argument('--mean-floor', type=float, default=.0005)
    comparison.add_argument('--mean-cap', type=float, default=.005)
    args = parser.parse_args()
    result = {'collect': collect, 'replay': replay, 'compare': compare, 'draws': draws}[args.command](args)
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
    print(json.dumps({key: result[key] for key in ('kind', 'status') if key in result}))
    if result['status'].startswith(('FAIL', 'INCONCLUSIVE', 'INCOMPLETE')):
        raise SystemExit(1)


if __name__ == '__main__':
    main()
