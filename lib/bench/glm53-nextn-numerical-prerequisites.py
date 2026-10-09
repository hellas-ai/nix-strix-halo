#!/usr/bin/env python3
"""Local installed-source prerequisites for a prospective NEXTN numerical arm."""
import argparse
import ast
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace as NS
from unittest.mock import patch

import torch

sys.dont_write_bytecode = True
FILES = (
    'srt/speculative/spec_registry.py', 'srt/speculative/spec_info.py',
    'srt/configs/model_config.py', 'srt/models/glm5_next_nextn.py',
    'srt/models/deepseek_nextn.py', 'srt/speculative/eagle_worker_v2.py',
    'srt/speculative/eagle_worker_common.py', 'srt/speculative/eagle_utils.py',
    'srt/speculative/spec_utils.py', 'srt/speculative/adaptive_spec_params.py',
    'srt/speculative/eagle_draft_cuda_graph_runner.py',
    'srt/sampling/glm53_forced_decode_reference.py', 'srt/sampling/sampling_batch_info.py',
    'srt/layers/logprob_processor.py', 'srt/managers/tp_worker.py',
    'srt/managers/scheduler_components/batch_result_processor.py',
    'srt/managers/tokenizer_manager.py', 'srt/model_executor/runner/glm53_graph_timing.py',
    'srt/model_executor/runner/decode_cuda_graph_runner.py',
)


def sha(path): return hashlib.sha256(path.read_bytes()).hexdigest()


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec); sys.modules[name] = module
    spec.loader.exec_module(module); return module


def extract(path, names, namespace, owner=None):
    tree = ast.parse(path.read_text())
    scope = tree if owner is None else next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == owner)
    nodes = [node for node in ast.walk(scope) if isinstance(node, ast.FunctionDef) and node.name in names]
    assert len(nodes) == len(names)
    code = ast.Module(body=[ast.ImportFrom(module='__future__', names=[ast.alias(name='annotations')], level=0), *nodes], type_ignores=[])
    exec(compile(ast.fix_missing_locations(code), str(path), 'exec'), namespace)
    return {node.name: node.lineno for node in nodes}


def no_key_guard(source, legacy):
    with patch.dict(os.environ, {'SGLANG_GLM53_FORCE_DECODE_REFERENCE': '1'}):
        reference = load(source / 'srt/sampling/glm53_forced_decode_reference.py', 'nextn_normal_enabled_reference')
    assert reference.ENABLED is True
    cls = legacy.actual_batch_class(source, reference)
    request = legacy.req(None, rid='ordinary-native-nextn')
    info = cls.from_schedule_batch(NS(reqs=[request], device='cpu', spec_algorithm=NS(is_none=lambda: False)), 3)
    assert info.glm53_forced_decode_references is None
    # Deliberately unusable runner: proves the early return precedes every
    # plain-only/speculative/draft assertion and no GPU tensor is inspected.
    assert reference.prepare_reference(object(), NS(sampling_info=info)) is None
    assert reference.capture_raw_logprobs(object(), None) is None
    reference.commit_reference(object(), object(), None)
    forced = legacy.req([0, 1], rid='forbidden-native-forcing')
    try: cls.from_schedule_batch(NS(reqs=[forced], device='cpu', spec_algorithm=NS(is_none=lambda: False)), 3)
    except AssertionError: pass
    else: raise AssertionError('Native speculative request accepted a forced key')

    events = []
    ns = {'GenerationBatchResult': NS, 'capture_pre_sample_logits': lambda *args: events.append('existing-pre-sample-diagnostic')}
    path = source / 'srt/managers/tp_worker.py'
    extract(path, ('forward_batch_generation',), ns, owner='TpModelWorker')
    logits = NS(next_token_logits=torch.tensor([[1., 2., 3.]]))
    runner = NS(forward=lambda *a, **k: (events.append('target-forward') or NS(logits_output=logits, can_run_graph=True,
        expert_distribution_metrics=None, routed_experts_output=None, indexer_topk_output=None)),
        sample=lambda *a, **k: (_ for _ in ()).throw(AssertionError('Target VERIFY sampled through plain worker')))
    worker = NS(model_runner=runner, is_dllm=lambda: False, pp_group=NS(is_last_rank=True))
    fb = NS(apply_deprecated_skip_attn_backend_init=lambda value: None)
    result = ns['forward_batch_generation'](worker, batch=None, forward_batch=fb, is_verify=True)
    assert result.logits_output is logits and events == ['target-forward', 'existing-pre-sample-diagnostic']
    return {'global_flag': '1', 'ordinary_custom_params': None,
        'actual_native_sampling_info_constructed_without_refs': True,
        'absent_refs_return_before_speculative_draft_checks': True,
        'actual_verify_worker_returns_before_plain_sample': True,
        'forced_key_on_native_request_rejected': True,
        'flag_off_equivalence_assessed': False, 'old_package_equivalence_assessed': False}


def logprob_positions(source):
    stage = NS(DECODE='decode')
    ns = {'torch': torch, 'LogprobStage': stage,
        'envs': NS(SGLANG_RETURN_ORIGINAL_LOGPROB=NS(get=lambda: False))}
    producer_path = source / 'srt/layers/logprob_processor.py'
    extract(producer_path, ('compute_spec_logprobs', 'get_top_logprobs', 'get_top_logprobs_raw',
                           'get_token_ids_logprobs', 'get_token_ids_logprobs_raw'), ns)
    consumer_path = source / 'srt/managers/scheduler_components/batch_result_processor.py'
    extract(consumer_path, ('_apply_decode_logprobs',), ns)
    cases = []
    for bs, width, accept_lengths in ((1, 4, [3]), (4, 2, [1, 2, 1, 2])):
        vocab = 11
        logits = torch.tensor([[((row + 2) * (token + 1) % 17) / 7 for token in range(vocab)]
                              for row in range(bs * width)], dtype=torch.float32)
        predict = torch.tensor([(row * 3 + 2) % vocab for row in range(bs * width)])
        index = torch.full((bs, width), -1, dtype=torch.int32)
        for b, length in enumerate(accept_lengths):
            index[b, :length] = torch.tensor([b * width + j for j in reversed(range(length))])
        batch = NS(seq_lens=list(range(bs)), sampling_info=NS(is_all_greedy=False, temperatures=torch.ones(bs, 1)),
            top_logprobs_nums=[3] * bs, token_ids_logprobs=[list(range(vocab))] * bs,
            spec_algorithm=NS(is_none=lambda: False))
        output = NS(next_token_logits=logits.clone())
        ns['compute_spec_logprobs'](batch, output, predict, accept_index=index)
        expected = torch.log_softmax(logits, dim=-1)
        for b, length in enumerate(accept_lengths):
            ids = predict[index[b, :length].long()].tolist()
            req = NS(logprob=NS(output_token_logprobs_val=[], output_token_logprobs_idx=[],
                output_top_logprobs_val=[], output_top_logprobs_idx=[],
                output_token_ids_logprobs_val=[], output_token_ids_logprobs_idx=[],
                top_logprobs_num=3, token_ids_logprob=list(range(vocab))))
            ns['_apply_decode_logprobs'](None, req=req, i=b, batch=batch, next_token_id=ids,
                next_token_logprobs=output.next_token_logprobs.tolist(), logits_output=output)
            assert req.logprob.output_token_logprobs_idx == ids
            assert len(req.logprob.output_token_ids_logprobs_val) == length
            for position in range(length):
                vector = req.logprob.output_token_ids_logprobs_val[position]
                row = int(index[b, position]); token = ids[position]
                assert torch.equal(vector, expected[row])
                assert abs(req.logprob.output_token_logprobs_val[position] - float(expected[row, token])) < 1e-6
                assert req.logprob.output_token_ids_logprobs_idx[position] == list(range(vocab))
                for value, top_id in zip(req.logprob.output_top_logprobs_val[position], req.logprob.output_top_logprobs_idx[position]):
                    assert value == expected[row, top_id]
        cases.append({'batch_size': bs, 'width': width, 'accept_lengths': accept_lengths,
            'nonidentity_selected_rows': True, 'padded_rows_consumed': False,
            'chosen_id_top3_full_vector_positions_equal': True})
    timing_path = source / 'srt/model_executor/runner/glm53_graph_timing.py'
    extract(timing_path, ('batch_metadata',), ns)
    fb = NS(batch_size=4, seq_lens_cpu=torch.tensor([10, 11, 12, 13]), forward_mode=NS(name='TARGET_VERIFY'))
    key = NS(size=4, attention_variant='full', variant_label='default', stream_idx=0)
    row = ns['batch_metadata'](fb, key, raw_num_tokens=8, captured_width=2, ragged=False)
    assert row['raw_batch_size'] == 4 and row['raw_num_tokens'] == 8 and row['captured_tokens_per_request'] == 2
    assert row['captured_num_tokens'] == 8 and row['forward_mode'] == 'TARGET_VERIFY'
    return {'cpu_cases': cases, 'raw_logprob_scope': 'At T1, unfiltered target logsoftmax (after enabled sanitation), not q/residual/top-p logprob.',
        'ordinary_position_reconstruction': 'HTTP output indexj means the distribution at input_ids+output_ids[:j]. Index0 is EXTEND; later emitted indices are VERIFY in this source path.',
        'timing_metadata_case': row, 'sampling_law_pass': False,
        'limits': 'CPU row mapping only; no actual graph, per-position C4 attribution or state-tensor equality.'}


def checkpoint(config_archive):
    value = json.loads(subprocess.check_output(['zstd', '-dc', str(config_archive)]))
    config = value['config']['text_config']
    assert config['num_hidden_layers'] == 45 and config['num_nextn_predict_layers'] == 1 and config['vocab_size'] == 154880
    selected = {name: config[name] for name in ('model_type', 'num_hidden_layers', 'num_nextn_predict_layers', 'vocab_size', 'hidden_size')}
    return {'archive': str(config_archive), 'archive_sha256': sha(config_archive), 'text_config': selected,
        'scope': 'Archived official target checkpoint metadata, one native MTP head; no external drafter.'}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--legacy-test', type=Path, required=True)
    parser.add_argument('--checkpoint-archive', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args(); torch.set_num_threads(1)
    legacy = load(args.legacy_test, 'nextn_prerequisite_0061_helpers')
    result = {'status': 'PASS_SOURCE_CPU_PREREQUISITES_ONLY', 'source': str(args.source),
        'source_sha256': {name: sha(args.source / name) for name in FILES}, 'script_sha256': sha(Path(__file__)),
        'legacy_test_sha256': sha(args.legacy_test), 'reference_no_key_guard': no_key_guard(args.source, legacy),
        'committed_logprob_feasibility': logprob_positions(args.source), 'native_checkpoint': checkpoint(args.checkpoint_archive),
        'sampled_law_pass': False, 'model_numerical_pass': False, 'live_calls': False}
    with args.out.open('x') as stream: json.dump(result, stream, sort_keys=True, indent=2, allow_nan=False); stream.write('\n')
    print(json.dumps({'status': result['status'], 'receipt_sha256': sha(args.out)}))


if __name__ == '__main__': main()
