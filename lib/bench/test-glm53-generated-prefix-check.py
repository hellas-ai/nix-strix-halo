#!/usr/bin/env python3
"""Offline request/replay tests; optional real installed-source CPU tensor tests."""
import argparse
import ast
from fractions import Fraction
import importlib.util
import io
import json
import hashlib
import math
from pathlib import Path
import random
import tempfile
import threading
import time
from types import SimpleNamespace
from unittest.mock import patch

path = Path(__file__).with_name('glm53-generated-prefix-check.py')
spec = importlib.util.spec_from_file_location('quality', path)
quality = importlib.util.module_from_spec(spec)
spec.loader.exec_module(quality)


def expect_failure(function):
    try:
        function()
    except (AssertionError, ValueError):
        return
    raise AssertionError('Invalid data accepted')


def load_functions(source, names, namespace):
    tree = ast.parse(source.read_text())
    nodes = [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name in names]
    assert {node.name for node in nodes} == set(names)
    module = ast.Module(body=[ast.ImportFrom(module='__future__', names=[ast.alias(name='annotations')], level=0)] + nodes, type_ignores=[])
    exec(compile(ast.fix_missing_locations(module), str(source), 'exec'), namespace)
    return namespace


def installed_source_tests(source):
    # Importing CPU torch and AST-extracting real functions avoids importing the
    # runtime, initializing distributed groups or compiling any GPU kernel.
    import torch
    assert not torch.cuda.is_initialized()
    torch.set_num_threads(1)
    srt = source / 'srt'
    envs = SimpleNamespace(SGLANG_RETURN_ORIGINAL_LOGPROB=SimpleNamespace(get=lambda: False))
    names = ('get_top_logprobs_raw', 'get_top_logprobs', 'get_token_ids_logprobs_raw',
        'get_token_ids_logprobs', 'compute_spec_logprobs')
    namespace = load_functions(srt / 'layers/logprob_processor.py', names,
        {'torch': torch, 'envs': envs, 'LogprobStage': SimpleNamespace(DECODE=0)})
    for bs, width in ((1, 4), (4, 2), (3, 2)):
        vocab = 13
        captured_bs = 4 if bs == 3 else bs
        logits = (torch.arange(captured_bs * width * vocab, dtype=torch.float32).reshape(captured_bs * width, vocab) % 17) / 7
        predicts = torch.arange(captured_bs * width, dtype=torch.int32) % vocab
        # Includes padding -1 and a reordered gather: the actual API vectors
        # must follow accept_index, not the original draft/logits row order.
        indices = torch.arange(bs * width).reshape(bs, width).flip(1)
        indices[0, -1] = -1
        batch = SimpleNamespace(seq_lens=torch.ones(bs, dtype=torch.long),
            sampling_info=SimpleNamespace(is_all_greedy=False, temperatures=torch.ones(bs, 1)),
            top_logprobs_nums=[3] * bs, token_ids_logprobs=[list(range(vocab))] * bs)
        output = SimpleNamespace(next_token_logits=logits)
        namespace['compute_spec_logprobs'](batch, output, predicts, accept_index=indices)
        expected = torch.log_softmax(logits[indices.reshape(-1)], -1)
        vectors = torch.stack(output.next_token_token_ids_logprobs_val)
        assert torch.equal(vectors, expected)
        values = expected.gather(1, predicts[indices.reshape(-1)].long()[:, None]).reshape(bs, width)
        assert torch.equal(output.next_token_logprobs, values)
        assert output.next_token_token_ids_logprobs_idx == [list(range(vocab))] * (bs * width)
        # Identity-chain path is used separately from accept-index gathering.
        output = SimpleNamespace(next_token_logits=logits[:bs * width])
        namespace['compute_spec_logprobs'](batch, output, predicts[:bs * width], chain_stride=width)
        assert torch.equal(torch.stack(output.next_token_token_ids_logprobs_val), torch.log_softmax(logits[:bs * width], -1))
    target = load_functions(srt / 'speculative/eagle_utils.py', ['_glm53_hip_chain_target_probs'], {'torch': torch})
    for bs, width in ((1, 4), (4, 2)):
        logits = torch.log(torch.tensor([[.70, .20, .07, .03]], dtype=torch.float32)).repeat(bs * width, 1)
        info = SimpleNamespace(temperatures=torch.ones(bs, 1), top_ks=torch.full((bs,), 4),
            top_ps=torch.full((bs,), .95), min_ps=torch.zeros(bs),
            need_top_k_sampling=False, need_top_p_sampling=True, need_min_p_sampling=False)
        actual = target['_glm53_hip_chain_target_probs'](logits, info, width)
        expected = torch.tensor([[.70 / .97, .20 / .97, .07 / .97, 0]], dtype=torch.float32).repeat(bs * width, 1)
        torch.testing.assert_close(actual, expected, atol=1e-7, rtol=1e-6)
        assert (actual[:, -1] == 0).all() and (torch.log_softmax(logits, -1)[:, -1].exp() > 0).all()
    # Exercise the deployed input-result assembly and prefix-cache bound.
    tree = ast.parse((srt / 'managers/scheduler_components/logprob_result_processor.py').read_text())
    cls = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == 'SchedulerLogprobResultProcessor')
    method = next(node for node in cls.body if isinstance(node, ast.FunctionDef) and node.name == '_process_input_token_logprobs')
    method.decorator_list = []
    module = ast.Module(body=[ast.ImportFrom(module='__future__', names=[ast.alias(name='annotations')], level=0), method], type_ignores=[])
    scope = {}
    exec(compile(ast.fix_missing_locations(module), '<actual-input-logprobs>', 'exec'), scope)
    req = SimpleNamespace(origin_input_ids=[5, 9, 2, 4, 7], logprob_start_len=1, logprob=SimpleNamespace())
    processor = SimpleNamespace(_is_multi_item_scoring=lambda req: False, model_config=SimpleNamespace(vocab_size=13))
    scope['_process_input_token_logprobs'](processor, req, [-.2, -.3, -.4, -1.1])
    assert req.logprob.input_token_logprobs_idx == [9, 2, 4, 7]
    assert req.logprob.input_token_logprobs_val == [None, -.2, -.3, -.4]
    source_text = (srt / 'managers/schedule_batch.py').read_text()
    tree = ast.parse(source_text)
    cls = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == 'Req')
    method = next(node for node in cls.body if isinstance(node, ast.FunctionDef) and node.name == '_compute_max_prefix_len')
    exec(compile(ast.fix_missing_locations(ast.Module(body=[method], type_ignores=[])), '<actual-prefix-bound>', 'exec'), scope)
    assert scope['_compute_max_prefix_len'](SimpleNamespace(return_logprob=True, logprob_start_len=1), 5) == 1
    method = next(node for node in cls.body if isinstance(node, ast.FunctionDef) and node.name == 'update_spec_cap_lens_histogram')
    exec(compile(ast.fix_missing_locations(ast.Module(body=[method], type_ignores=[])), '<actual-width-histogram>', 'exec'), scope)
    req = SimpleNamespace(spec_cap_lens_histogram=[])
    scope['update_spec_cap_lens_histogram'](req, 4)
    scope['update_spec_cap_lens_histogram'](req, 2)
    assert req.spec_cap_lens_histogram == [0, 0, 1, 0, 1]
    assert not torch.cuda.is_initialized()
    print('PASS: installed compute_spec_logprobs full-vocab/accepted-index and chain layout, target top-p, actual suffix alignment/cache bound; CPU only')


def offline_tests():
    case = {'label': 'c1', 'input_ids': [1, 2], 'max_new_tokens': 2}
    row = {'input_ids': [1, 2], 'output_ids': [0, 1]}
    body = quality.replay_body(row)
    assert body['input_ids'] == [1, 2, 0, 1] and body['logprob_start_len'] == 1
    assert quality.point_body(row, 1, 4)['input_ids'] == [1, 2, 0]
    assert quality.point_body(row, 0, 4)['input_ids'] == [1, 2]
    probabilities = [.55, .3, .1, .05]
    logs = [math.log(value) for value in probabilities]
    response = {'meta_info': {'prompt_tokens': 4, 'input_token_logprobs': [(None, 2), (logs[0], 0), (logs[1], 1)]}}
    assert quality.parse_replay(response, {**row, 'label': 'c1'})['input_logprobs'] == logs[:2]
    expect_failure(lambda: quality.parse_replay({'meta_info': {**response['meta_info'],
        'input_token_logprobs': [(None, 2), (logs[1], 1), (logs[0], 0)]}}, {**row, 'label': 'c1'}))
    expect_failure(lambda: quality.full_vector([(logs[0], 0)] * 4, 4))
    filtered, boundary = quality.top_p([.75, .20, .05], .95)
    assert boundary['support'] == 3, 'Strict > equality must retain the next token'
    filtered, boundary = quality.top_p([.951, .03, .019], .95)
    assert filtered == [1, 0, 0] and boundary['support'] == 1
    metrics = quality.vector_metrics(logs, logs)
    assert metrics['raw_tv'] == metrics['top_p_tv'] == 0 and metrics['top_p_support_equal']
    assert quality.vector_metrics([-1000, 0], [-700, 0])['raw_kl_underflow']
    # Exact rejection identity at one conditional history; no independence of
    # acceptance events is used. q need not have the same top-p support as p.
    p = [Fraction(1, 2), Fraction(1, 3), Fraction(1, 6), Fraction(0)]
    for q in ([Fraction(1, 4)] * 4, [Fraction(0), Fraction(1), Fraction(0), Fraction(0)], p):
        accepted_mass = [min(a, b) for a, b in zip(p, q)]
        rejection = 1 - sum(accepted_mass)
        residual = [max(a - b, 0) for a, b in zip(p, q)]
        assert sum(residual) == rejection
        law = [a + (rejection * r / sum(residual) if rejection else 0) for a, r in zip(accepted_mass, residual)]
        assert law == p
    rng = random.Random(442)
    good = rng.choices(range(3), [.6, .3, .1], k=4096)
    assert quality.categorical_check([.6, .3, .1, 0], good)['status'] == 'PASS_BOUNDED_FREQUENCIES'
    assert quality.categorical_check([.6, .3, .1, 0], [0] * 4096)['status'] == 'FAIL_FREQUENCIES'
    assert quality.categorical_check([.6, .3, .1, 0], good + [3])['status'] == 'FAIL_SUPPORT'
    seen, guard = [], threading.Lock()
    draw_rng = random.Random(9711)
    anchor_logs = [math.log(value) for value in [.99, .005, .003, .002]]
    target_logs = [math.log(value) for value in [.55, .28, .13, .04]]
    info = {'speculative_algorithm': 'EAGLE', 'speculative_use_rejection_sampling': True,
        'model_path': '/models/GLM', 'internal_states': [{'prefill_decode_interval': 4}],
        'launch_command': ['serve', '--api-key', 'secret-launch'], 'api_key': 'secret-direct'}
    def native(request, timeout):
        url, method = request.full_url, request.get_method()
        payload = json.loads(request.data) if request.data is not None else None
        with guard:
            seen.append((url, method, payload))
        if url == 'http://unused/server_info':
            assert method == 'GET'
            value = info
        elif url == 'http://unused/v1/loads?include=core':
            assert method == 'GET'
            value = {'loads': [{'num_running_reqs': 0, 'num_waiting_reqs': 0}]}
        elif url == 'http://unused/generate':
            assert method == 'POST' and payload['sampling_params']['temperature'] == 1
            time.sleep(.005)
            if payload['input_ids'] == [3, 2]:
                assert payload['sampling_params']['max_new_tokens'] == 2
                token = draw_rng.choices([0, 1, 2], [.55, .28, .13])[0]
                value = {'output_ids': [0, token], 'meta_info': {'prompt_tokens': 2, 'completion_tokens': 2,
                    'output_token_logprobs': [[anchor_logs[0], 0], [target_logs[token], token]],
                    'output_top_logprobs': [[[lp, t] for t, lp in enumerate(vector[:3])] for vector in (anchor_logs, target_logs)],
                    'spec_verify_ct': 1, 'spec_num_correct_drafts': 0,
                    'spec_num_proposed_drafts': 3, 'spec_cap_lens_histogram': [0, 0, 0, 0, 1], 'spec_accept_rate': 0}}
                if getattr(native, 'bad_anchor', False):
                    value['output_ids'][0] = 1
                    value['meta_info']['output_token_logprobs'][0][1] = 1
            elif payload['logprob_start_len'] == 1:
                assert payload['input_ids'] == [1, 2, 0, 1] and 'token_ids_logprob' not in payload
                value = response
            else:
                pairs = [[value, token] for token, value in enumerate(logs)]
                count = payload['sampling_params']['max_new_tokens']
                value = {'output_ids': [0, 1][:count], 'meta_info': {
                    'prompt_tokens': len(payload['input_ids']), 'completion_tokens': count,
                    'output_token_logprobs': [[logs[token], token] for token in [0, 1][:count]],
                    'output_top_logprobs': [pairs[:3]] * count,
                    'output_token_ids_logprobs': [pairs] * count,
                    'spec_verify_ct': 1, 'spec_num_correct_drafts': 0,
                    'spec_num_proposed_drafts': 3, 'spec_cap_lens_histogram': [0, 0, 0, 0, 1], 'spec_accept_rate': 0}}
        else:
            raise AssertionError('Unexpected endpoint/mutation: ' + url)
        return io.BytesIO(json.dumps(value).encode())
    with tempfile.TemporaryDirectory() as directory:
        directory = Path(directory)
        fixture = directory / 'fixtures.json'
        fixture.write_text(json.dumps({'groups': [[case]]}))
        args = SimpleNamespace(fixtures=fixture, url='http://unused', timeout=1, expect_spec=True, vocab_size=4)
        with patch.object(quality.urllib.request, 'urlopen', side_effect=native):
            trace = quality.collect(args)
        assert trace['status'] == 'CAPTURED' and 'secret-' not in json.dumps(trace)
        assert trace['groups'][0][0]['output_vocab_logprobs'] == [logs, logs]
        with patch.object(quality.urllib.request, 'urlopen', side_effect=native):
            warmed = quality.collect(SimpleNamespace(**{**args.__dict__, 'warm_prefixes': True}))
        assert len(warmed['warmups']) == 1 and warmed['warmups'][0]['qualification'] is False
        assert len(warmed['groups'][0][0]['output_ids']) == 2
        valid = native(quality.urllib.request.Request('http://unused/generate',
            data=json.dumps(quality.generation_body(case)).encode()), 1)
        actual = json.load(valid)
        for changes in ({'spec_verify_ct': 0}, {'spec_num_proposed_drafts': 0},
                {'spec_cap_lens_histogram': {'4': 1}}, {'spec_cap_lens_histogram': [0, 1], 'spec_num_proposed_drafts': 0},
                {'spec_cap_lens_histogram': [0, 0, 0, 1], 'spec_num_proposed_drafts': 2}, {'spec_accept_rate': .5}):
            invalid = json.loads(json.dumps(actual))
            invalid['meta_info'].update(changes)
            expect_failure(lambda: quality.parse_generation(invalid, case, expect_spec=True))
        trace_path = directory / 'trace.json'
        trace_path.write_text(json.dumps(trace))
        info['speculative_algorithm'] = None
        args = SimpleNamespace(trace=trace_path, url='http://unused', timeout=1,
            geometry='serial', point_positions='1', point_budget=1)
        with patch.object(quality.urllib.request, 'urlopen', side_effect=native):
            replay = quality.replay(args)
        assert replay['status'] == 'SCORED' and replay['points'][0]['position'] == 1
        assert quality.paired_metrics(trace, replay)['max_abs_delta'] == 0
        replay_path = directory / 'replay.json'
        replay_path.write_text(json.dumps(replay))
        control = json.loads(json.dumps(trace))
        control['server']['speculative_algorithm'] = None
        control_path = directory / 'control.json'
        control_path.write_text(json.dumps(control))
        control_ref = json.loads(json.dumps(replay))
        control_ref['trace_sha256'] = hashlib.sha256(control_path.read_bytes()).hexdigest()
        control_ref_path = directory / 'control-replay.json'
        control_ref_path.write_text(json.dumps(control_ref))
        compare_args = SimpleNamespace(trace=trace_path, replay=replay_path,
            control_trace=control_path, control_replay=control_ref_path,
            absolute_floor=.002, absolute_cap=.02, mean_floor=.0005, mean_cap=.005)
        with patch.object(quality, 'http_json', side_effect=AssertionError('Compare is offline')):
            comparison = quality.compare(compare_args)
            assert comparison['status'] == 'PASS_RAW_LOGPROBS'
            assert comparison['full_vocab_points'][0]['raw_tv'] == 0
            assert comparison['sampling_distribution_tested'] is False
            changed = json.loads(json.dumps(trace))
            changed['groups'][0][0]['output_logprobs'][1] += .1
            trace_path.write_text(json.dumps(changed))
            expect_failure(lambda: quality.compare(compare_args))  # Trace hash binding.
            replay['trace_sha256'] = hashlib.sha256(trace_path.read_bytes()).hexdigest()
            replay_path.write_text(json.dumps(replay))
            assert quality.compare(compare_args)['status'] == 'FAIL_RAW_LOGPROBS'
            comparison = quality.compare(SimpleNamespace(**{**compare_args.__dict__,
                'absolute_cap': .002, 'absolute_floor': .002, 'mean_cap': .0005}))
            assert comparison['status'] == 'FAIL_RAW_LOGPROBS'
            control['groups'][0][0]['output_logprobs'][1] += .02
            control_path.write_text(json.dumps(control))
            control_ref['trace_sha256'] = hashlib.sha256(control_path.read_bytes()).hexdigest()
            control_ref_path.write_text(json.dumps(control_ref))
            assert quality.compare(compare_args)['status'] == 'INCONCLUSIVE_CONTROL'
        draw_fixture = directory / 'draws.json'
        draw_fixture.write_text(json.dumps({'cases': [{'label': 'anchor', 'input_ids': [3, 2],
            'anchor_id': 0, 'anchor_raw_logprobs': anchor_logs, 'target_raw_logprobs': target_logs}]}))
        draw_args = SimpleNamespace(fixtures=draw_fixture, url='http://unused', timeout=1,
            expect_spec=True, rounds=8, max_seconds=5, cutoff_margin=1e-5,
            max_raw_logprob_delta=.002, family_alpha=.001)
        info['speculative_algorithm'] = 'EAGLE'
        with patch.object(quality.urllib.request, 'urlopen', side_effect=native):
            result = quality.draws(draw_args)
            assert result['status'] == 'PASS_BOUNDED_FREQUENCIES' and result['checks']['anchor']['draws'] == 8
            assert result['spec_counts']['anchor']['verify_ct'] == 8
            assert result['spec_counts']['anchor']['widths'] == {'4': 8}
            native.bad_anchor = True
            expect_failure(lambda: quality.draws(draw_args))
            native.bad_anchor = False
            result = quality.draws(SimpleNamespace(**{**draw_args.__dict__, 'max_seconds': 1e-30}))
            assert result['status'] == 'INCOMPLETE_DRAWS'
        assert not any('/flush_cache' in url or '/set_' in url for url, _, _ in seen)
        assert all('/v1/loads' in url or url.endswith(('/server_info', '/generate')) for url, _, _ in seen)
    print('PASS: exact generated IDs, suffix null/off-by-one alignment, real request routes and whitelist, support/cutoff semantics, conditional rejection identity and bounded frequency failure controls; no network')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--source', type=Path)
    args = parser.parse_args()
    offline_tests()
    if args.source:
        installed_source_tests(args.source)
