#!/usr/bin/env python3
"""Sampled plain-graph boundary smoke; caller must hold campaign cluster.lock.

Prepare/review with --plan-only (no HTTP). The real run never mutates service,
cache, scheduler or graph settings. Caller owns timeout/production chat checks.
Graph labels below are expected from the source selector, not runtime counters.
"""
import argparse
import concurrent.futures
import hashlib
import importlib.util
import json
from pathlib import Path
import threading
import time
import urllib.request

validator_path = Path(__file__).parents[2] / 'pkgs/sglang/glm53/tests/spec-graph-http-smoke.py'
spec = importlib.util.spec_from_file_location('glm53_spec_smoke', validator_path)
validator = importlib.util.module_from_spec(spec)
spec.loader.exec_module(validator)

SEED_TEXT = '''# A code review fixture. Check bounds before using each array element.
def prefix_sums(values):
    total = 0
    result = []
    for value in values:
        total += value
        result.append(total)
    return result
# Explain the invariant and continue with examples and tests.
'''


def http_json(url, body=None, timeout=15):
    request = urllib.request.Request(url, data=None if body is None else json.dumps(body).encode(),
        headers={} if body is None else {'Content-Type': 'application/json'})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.load(response)


def server_snapshot(info):
    # Keep the session harness's configuration whitelist. Never persist the
    # flat resolved argument object, launch command, credentials or headers.
    fields = ('model_path', 'context_length', 'max_running_requests', 'max_total_tokens',
              'max_total_num_tokens', 'chunked_prefill_size', 'mem_fraction_static',
              'tp_size', 'nnodes', 'speculative_algorithm', 'speculative_num_steps',
              'speculative_num_draft_tokens', 'speculative_use_rejection_sampling',
              'speculative_draft_model_path', 'disable_overlap_schedule',
              'enable_mixed_chunk', 'prefill_decode_interval', 'version', 'startup_time')
    result = {key: info.get(key) for key in fields}
    result['launch_prefill_decode_interval'] = info.get('prefill_decode_interval')
    states = info.get('internal_states')
    if not isinstance(states, list) or not states:
        raise RuntimeError('Scheduler configuration readback unavailable')
    intervals = [state.get('prefill_decode_interval') for state in states]
    if any(type(value) is not int or value < 0 for value in intervals) or len(set(intervals)) != 1:
        raise RuntimeError(f'Scheduler cadence readbacks disagree: {intervals}')
    result['prefill_decode_interval'] = intervals[0]
    result['scheduler_memory_usage'] = [state.get('memory_usage') for state in states]
    return result


def exact_ids(seed, length):
    assert seed and all(type(token) is int and token >= 0 for token in seed)
    assert type(length) is int and length > 0
    return (seed * ((length + len(seed) - 1) // len(seed)))[:length]


def case_plan(args):
    b = args.boundary
    assert args.cross_start > 2048 and args.cross_start < b
    # First output is sampled from prefill; subsequent forwards must span both sides.
    assert args.cross_start + args.cross_output - 1 > b
    assert 2048 < args.mixed_short_context and args.mixed_short_context + args.mixed_short_output < b
    assert args.mixed_long_context > b
    return [
        [{'label': 'cross-short-to-full', 'prompt_tokens': args.cross_start,
          'output_tokens': args.cross_output}],
        [{'label': 'edge-16383', 'prompt_tokens': b - 1, 'output_tokens': args.edge_output}],
        [{'label': 'edge-16385', 'prompt_tokens': b + 1, 'output_tokens': args.edge_output}],
        [{'label': 'warm-mixed-short', 'prompt_tokens': args.mixed_short_context, 'output_tokens': 1}],
        [{'label': 'warm-mixed-long', 'prompt_tokens': args.mixed_long_context, 'output_tokens': 1}],
        [{'label': 'mixed-short-stays', 'prompt_tokens': args.mixed_short_context,
          'output_tokens': args.mixed_short_output},
         {'label': 'mixed-long-finishes', 'prompt_tokens': args.mixed_long_context,
          'output_tokens': args.mixed_long_output}],
    ]


def generate(args, case, seed):
    ids = exact_ids(seed, case['prompt_tokens'])
    body = {'input_ids': ids,
        'sampling_params': {'temperature': 1.0, 'top_p': .95,
            'max_new_tokens': case['output_tokens'], 'ignore_eos': True},
        'return_logprob': True, 'logprob_start_len': -1,
        'top_logprobs_num': 3, 'return_text_in_logprobs': False}
    record = {'label': case['label'], 'requested': case['output_tokens'],
        'temperature': 1.0, 'prompt_tokens_exact': len(ids),
        'prompt_ids_sha256': hashlib.sha256(json.dumps(ids).encode()).hexdigest(),
        'start': time.time()}
    record['response'] = http_json(args.url + '/generate', body, args.timeout)
    record['end'] = time.time()
    assert record['response']['meta_info']['prompt_tokens'] == len(ids), case
    record['validated'] = validator.validate(record, False)
    record['last_decode_length_lower_bound'] = len(ids) + case['output_tokens'] - 1
    return record


def sample_loads(args, stop, output):
    while not stop.is_set():
        try:
            output.append({'at': time.time(), 'loads': http_json(args.url + '/v1/loads?include=core', timeout=5)['loads']})
        except Exception as exc:
            output.append({'at': time.time(), 'error': str(exc)})
        stop.wait(args.poll_seconds)


def run(args):
    phases = case_plan(args)
    report = {'status': 'PREPARED', 'boundary': args.boundary, 'phases': phases,
        'expected_source_dispatch': ['C1 sparse16k then full across boundary',
            'C1 lower and upper edge with fixed shape, causal pool tails',
            'C2 mixed short+long selects full; remaining short C1 selects sparse16k'],
        'dispatch_evidence_limit': 'HTTP has no per-label graph counter; lengths/concurrency exercise the source dispatch conditions. Candidate launch must have 0051 enabled.',
        'records': [], 'mixed_loads': []}
    if args.plan_only:
        print(json.dumps(report, indent=2))
        return report
    assert args.boundary == 16384, '0051 currently captures the fixed 16384 boundary'
    info = http_json(args.url + '/server_info')
    assert info.get('speculative_algorithm') is None, 'Plain model required for 0051 qualification'
    assert info['max_running_requests'] >= 2
    assert max(c['prompt_tokens'] + c['output_tokens'] for phase in phases for c in phase) <= info['context_length']
    report['server_before'] = server_snapshot(info)
    loads = http_json(args.url + '/v1/loads?include=core')['loads']
    assert loads and all(all(type(row.get(k)) is int and row[k] == 0
        for k in ('num_running_reqs', 'num_waiting_reqs', 'num_waiting_uncached_tokens', 'num_active_tokens')) for row in loads), loads
    if args.fixture_ids:
        seed = json.loads(args.fixture_ids.read_text())
        if isinstance(seed, dict):
            seed = seed['input_ids']
        report['tokenizer_fixture'] = {'path': str(args.fixture_ids), 'seed_count': len(seed)}
    else:
        text = args.prompt_file.read_text() if args.prompt_file else SEED_TEXT
        tokenized = http_json(args.url + '/v1/tokenize', {'model': args.model,
            'prompt': text, 'add_special_tokens': False})
        seed = tokenized['tokens']
        assert tokenized['count'] == len(seed)
        report['tokenizer_fixture'] = {'source': 'server /v1/tokenize',
            'seed_text': text, 'seed_ids': seed, 'seed_count': len(seed)}
    exact_ids(seed, 1)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    def save():
        args.out.write_text(json.dumps(report, indent=2) + '\n')
    save()
    try:
        for phase in phases:
            stop = threading.Event()
            monitor = None
            if len(phase) > 1:
                monitor = threading.Thread(target=sample_loads, args=(args, stop, report['mixed_loads']), daemon=True)
                monitor.start()
            try:
                with concurrent.futures.ThreadPoolExecutor(max_workers=len(phase)) as pool:
                    futures = [pool.submit(generate, args, case, seed) for case in phase]
                    for future in concurrent.futures.as_completed(futures):
                        record = future.result()
                        report['records'].append(record)
                        save()
                        print(json.dumps(record['validated']), flush=True)
            finally:
                stop.set()
                if monitor:
                    monitor.join(timeout=6)
        crossing = next(r for r in report['records'] if r['label'] == 'cross-short-to-full')
        assert crossing['prompt_tokens_exact'] < args.boundary < crossing['last_decode_length_lower_bound']
        observed = [load['num_running_reqs'] for row in report['mixed_loads'] if 'loads' in row for load in row['loads']]
        report['mixed_running_peak'] = max(observed, default=0)
        assert report['mixed_running_peak'] >= 2, 'Mixed decode overlap not observed; rerun with longer outputs'
        pair = [r for r in report['records'] if r['label'].startswith('mixed-')]
        assert max(r['start'] for r in pair) < min(r['end'] for r in pair), 'Mixed requests did not overlap'
        assert next(r for r in pair if r['label'] == 'mixed-long-finishes')['end'] < next(r for r in pair if r['label'] == 'mixed-short-stays')['end'], 'No short C1 continuation after long completion; increase short output'
        report['status'] = 'PASS'
        save()
        print('PASS: exact 16150-to->16384 sampled crossing, boundary edges, mixed long/short overlap and short continuation; complete IDs/top-logprob alignment', flush=True)
    except Exception as exc:
        report.update(status='FAIL', error=f'{type(exc).__name__}: {exc}')
        save()
        raise
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--url', default='http://strix-3:31041')
    parser.add_argument('--model', default='glm-5.3-flash')
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--plan-only', action='store_true')
    source = parser.add_mutually_exclusive_group()
    source.add_argument('--fixture-ids', type=Path, help='Already-tokenized JSON list or input_ids object; replicated/truncated to exact lengths')
    source.add_argument('--prompt-file', type=Path, help='Plaintext natural-code tokenization seed; default is built-in code fixture')
    parser.add_argument('--boundary', type=int, default=16384)
    parser.add_argument('--cross-start', type=int, default=16150)
    parser.add_argument('--cross-output', type=int, default=320)
    parser.add_argument('--edge-output', type=int, default=16)
    parser.add_argument('--mixed-short-context', type=int, default=7000)
    parser.add_argument('--mixed-long-context', type=int, default=16450)
    parser.add_argument('--mixed-short-output', type=int, default=192)
    parser.add_argument('--mixed-long-output', type=int, default=64)
    parser.add_argument('--poll-seconds', type=float, default=.05)
    parser.add_argument('--timeout', type=float, default=180)
    args = parser.parse_args()
    args.url = args.url.rstrip('/')
    assert all(value > 0 for value in (args.edge_output, args.mixed_long_output, args.timeout, args.poll_seconds))
    run(args)


if __name__ == '__main__':
    main()
