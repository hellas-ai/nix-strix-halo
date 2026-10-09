"""CPU-only boundary bookkeeping and native-output validation; no HTTP calls."""
import importlib.util
import io
import json
from pathlib import Path
import tempfile
import threading
import time
from types import SimpleNamespace
from unittest.mock import patch

path = Path(__file__).with_name('glm53-indexer-boundary-smoke.py')
spec = importlib.util.spec_from_file_location('boundary', path)
smoke = importlib.util.module_from_spec(spec)
spec.loader.exec_module(smoke)
args = SimpleNamespace(boundary=16384, cross_start=16150, cross_output=320,
    edge_output=16, mixed_short_context=7000, mixed_long_context=16450,
    mixed_short_output=192, mixed_long_output=64, plan_only=True)

for n in (1, 7000, 16150, 16383, 16384, 16385, 16450):
    ids = smoke.exact_ids([9, 13, 4], n)
    assert len(ids) == n and all(token == [9, 13, 4][i % 3] for i, token in enumerate(ids))
plan = smoke.case_plan(args)
assert plan[0][0]['prompt_tokens'] < 16384 < sum((plan[0][0]['prompt_tokens'], plan[0][0]['output_tokens'])) - 1
assert plan[1][0]['prompt_tokens'] == 16383 and plan[2][0]['prompt_tokens'] == 16385
assert len(plan[-1]) == 2 and plan[-1][0]['prompt_tokens'] < 16384 < plan[-1][1]['prompt_tokens']
for too_short in (234, 235):
    bad = SimpleNamespace(**{**args.__dict__, 'cross_output': too_short})
    try:
        smoke.case_plan(bad)
    except AssertionError:
        pass
    else:
        raise AssertionError('Crossing incorrectly counted the prefill token as a decode step')
smoke.case_plan(SimpleNamespace(**{**args.__dict__, 'cross_output': 236}))
with patch.object(smoke, 'http_json', side_effect=AssertionError('Plan-only must make no HTTP calls')):
    assert smoke.run(args)['status'] == 'PREPARED'

# Mock only the native response; execute real request construction, exact prompt
# count check and shared committed-ID/logprob validator without network access.
run_args = SimpleNamespace(url='http://unused', timeout=1)
case = {'label': 'cross', 'prompt_tokens': 16150, 'output_tokens': 4}
seen = []
def fake_native(url, body, timeout):
    assert url.endswith('/generate') and len(body['input_ids']) == 16150
    assert body['sampling_params']['temperature'] == 1.0 and body['sampling_params']['top_p'] == .95
    assert body['sampling_params']['ignore_eos'] is True
    seen.append(body)
    ids = [30, 31, 32, 33]
    return {'output_ids': ids, 'meta_info': {'prompt_tokens': 16150, 'completion_tokens': 4,
        'output_token_logprobs': [(-.2, t, None) for t in ids],
        'output_top_logprobs': [[(-.2, t, None), (-1.5, t + 5, None), (-3., t + 10, None)] for t in ids]}}
with patch.object(smoke, 'http_json', side_effect=fake_native):
    row = smoke.generate(run_args, case, [7, 4])
    assert row['validated']['tokens'] == 4 and row['last_decode_length_lower_bound'] == 16153
def wrong_count(*a, **kw):
    x = fake_native(*a, **kw)
    x['meta_info']['prompt_tokens'] -= 1
    return x
with patch.object(smoke, 'http_json', side_effect=wrong_count):
    try:
        smoke.generate(run_args, case, [7, 4])
    except AssertionError:
        pass
    else:
        raise AssertionError('Exact input-token mismatch was ignored')

# Run real startup/idle/tokenization, monitor and generation request construction;
# mock only urlopen, so a route or method regression cannot hide behind http_json.
requests = []
calls_lock = threading.Lock()
info = {'model_path': '/models/GLM-5.3-Flash-FP8', 'context_length': 131072,
    'max_running_requests': 4, 'max_total_num_tokens': 196608,
    'speculative_algorithm': None, 'prefill_decode_interval': 1,
    'launch_command': ['sglang', '--api-key', 'secret-launch-credential'],
    'api_key': 'secret-direct-credential', 'hf_token': 'secret-hf-credential',
    'internal_states': [{'prefill_decode_interval': 4, 'credential': 'secret-state-credential',
        'memory_usage': {'weight': 76.363, 'kvcache': 2.329, 'startup_available': 29.187,
                         'token_capacity': 196608, 'graph': {'decode': 1.155}}}]}
def fake_urlopen(request, timeout):
    url, method = request.full_url, request.get_method()
    payload = json.loads(request.data) if request.data is not None else None
    with calls_lock:
        requests.append((url, method, payload))
        load_calls = sum(path.endswith('/v1/loads?include=core') for path, _, _ in requests)
    if url == 'http://unused/server_info':
        assert method == 'GET' and payload is None
        value = info
    elif url == 'http://unused/v1/loads?include=core':
        assert method == 'GET' and payload is None
        value = {'loads': [{'num_running_reqs': 0 if load_calls == 1 else 2,
            'num_waiting_reqs': 0, 'num_waiting_uncached_tokens': 0, 'num_active_tokens': 0}]}
    elif url == 'http://unused/v1/tokenize':
        assert method == 'POST' and payload['model'] == 'glm-5.3-flash'
        assert payload['prompt'] == smoke.SEED_TEXT and payload['add_special_tokens'] is False
        value = {'tokens': [7, 4, 13], 'count': 3, 'max_model_len': 131072}
    elif url == 'http://unused/generate':
        assert method == 'POST'
        count = payload['sampling_params']['max_new_tokens']
        # Ensure mixed requests overlap and the long request finishes first.
        if len(payload['input_ids']) == 7000 and count == 192:
            time.sleep(.04)
        elif len(payload['input_ids']) == 16450 and count == 64:
            time.sleep(.01)
        ids = list(range(30, 30 + count))
        value = {'output_ids': ids, 'meta_info': {'prompt_tokens': len(payload['input_ids']),
            'completion_tokens': count, 'output_token_logprobs': [(-.2, t, None) for t in ids],
            'output_top_logprobs': [[(-.2, t, None), (-1.5, t + 1000, None), (-3., t + 2000, None)] for t in ids]}}
    else:
        raise AssertionError(f'Unexpected real request route: {url}')
    return io.BytesIO(json.dumps(value).encode())

with tempfile.TemporaryDirectory() as directory:
    full_args = SimpleNamespace(**{**args.__dict__, 'plan_only': False, 'url': 'http://unused',
        'fixture_ids': None, 'prompt_file': None, 'model': 'glm-5.3-flash', 'timeout': 1,
        'poll_seconds': .001, 'out': Path(directory) / 'boundary.json'})
    with patch.object(smoke.urllib.request, 'urlopen', side_effect=fake_urlopen):
        report = smoke.run(full_args)
    assert report['status'] == 'PASS' and report['mixed_running_peak'] == 2
    assert requests[0][:2] == ('http://unused/server_info', 'GET')
    assert requests[1][:2] == ('http://unused/v1/loads?include=core', 'GET')
    assert requests[2][:2] == ('http://unused/v1/tokenize', 'POST')
    assert sum(url.endswith('/v1/loads?include=core') for url, _, _ in requests) >= 2
    persisted = json.loads(full_args.out.read_text())
    snapshot = persisted['server_before']
    assert snapshot['launch_prefill_decode_interval'] == 1 and snapshot['prefill_decode_interval'] == 4
    assert snapshot['scheduler_memory_usage'][0]['token_capacity'] == 196608
    assert 'launch_command' not in snapshot and 'internal_states' not in snapshot
    assert 'secret-' not in json.dumps(persisted), 'Resolved args or credentials leaked into artifact'

print('PASS: exact lengths, decode boundary off-by-one, no-HTTP plan; real initial-idle/tokenize/monitor routes, native IDs/logprobs, credential-free server snapshot')
