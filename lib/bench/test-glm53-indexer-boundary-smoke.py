"""CPU-only boundary bookkeeping and native-output validation; no HTTP calls."""
import importlib.util
from pathlib import Path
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
print('PASS: exact token lengths, prefill/decode boundary off-by-one checks, no-HTTP plan, real native IDs/logprob validation')
