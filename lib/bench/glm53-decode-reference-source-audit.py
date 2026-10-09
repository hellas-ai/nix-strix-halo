#!/usr/bin/env python3
"""CPU-only accepted-row/full-vector audit of installed NEXTN source.

Extract the actual logprob producer and scheduler consumer without importing
the GPU service. This checks reporting positions, not model numerics or a law.
"""
import argparse
import ast
from enum import Enum, auto
import hashlib
import json
import math
from pathlib import Path
from types import SimpleNamespace as NS

import torch


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def extract(path, names, namespace):
    tree = ast.parse(path.read_text())
    selected = []
    for name in names:
        matches = [node for node in ast.walk(tree)
                   if isinstance(node, ast.FunctionDef) and node.name == name]
        assert len(matches) == 1, name
        selected.append(matches[0])
    body = [ast.ImportFrom(module='__future__',
                          names=[ast.alias(name='annotations')], level=0), *selected]
    exec(compile(ast.fix_missing_locations(ast.Module(body=body, type_ignores=[])),
                 str(path), 'exec'), namespace)


def checks(source):
    producer = source / 'srt/layers/logprob_processor.py'
    consumer = source / 'srt/managers/scheduler_components/batch_result_processor.py'

    class Stage(Enum):
        PREFILL = auto()
        DECODE = auto()

    namespace = {'torch': torch, 'LogprobStage': Stage,
                 'envs': NS(SGLANG_RETURN_ORIGINAL_LOGPROB=NS(get=lambda: False))}
    extract(producer, ('get_top_logprobs_raw', 'get_top_logprobs',
                      'get_token_ids_logprobs_raw', 'get_token_ids_logprobs',
                      'compute_spec_logprobs'), namespace)
    extract(consumer, ('_apply_decode_logprobs',), namespace)
    cases = []
    for bs, width, lengths in ((1, 4, [3]), (4, 2, [2, 1, 2, 1])):
        vocab = 7
        logits = torch.tensor([[((r + 2) * (v + 3) % 17) / 3.0 - v / 7.0
                                for v in range(vocab)] for r in range(bs * width)])
        predict = torch.tensor([(r * 3 + 1) % vocab for r in range(bs * width)])
        indices = []
        for b, length in enumerate(lengths):
            # Nonidentity row order exposes a producer/consumer indexing error.
            order = [b * width + j for j in reversed(range(width))]
            indices.append(order[:length] + [-1] * (width - length))
        indices = torch.tensor(indices)
        batch = NS(seq_lens=torch.arange(bs), spec_algorithm=NS(is_none=lambda: False),
                   sampling_info=NS(is_all_greedy=False, temperatures=torch.ones(bs, 1)),
                   top_logprobs_nums=[3] * bs,
                   token_ids_logprobs=[list(range(vocab)) for _ in range(bs)])
        output = NS(next_token_logits=logits)
        namespace['compute_spec_logprobs'](batch, output, predict, accept_index=indices)
        emitted = 0
        for b, length in enumerate(lengths):
            logprob = NS(output_token_logprobs_val=[], output_token_logprobs_idx=[],
                         output_top_logprobs_val=[], output_top_logprobs_idx=[],
                         output_token_ids_logprobs_val=[], output_token_ids_logprobs_idx=[],
                         top_logprobs_num=3, token_ids_logprob=list(range(vocab)))
            ids = [int(predict[row]) for row in indices[b, :length]]
            namespace['_apply_decode_logprobs'](None, req=NS(logprob=logprob), i=b,
                batch=batch, next_token_id=ids,
                next_token_logprobs=output.next_token_logprobs.tolist(), logits_output=output)
            assert logprob.output_token_logprobs_idx == ids
            assert len(logprob.output_token_ids_logprobs_val) == length
            assert len(logprob.output_top_logprobs_val) == length
            for j, row in enumerate(indices[b, :length].tolist()):
                values = logits[row].tolist()
                normalizer = math.log(sum(math.exp(x) for x in values))
                expected = [x - normalizer for x in values]
                full = logprob.output_token_ids_logprobs_val[j].tolist()
                assert logprob.output_token_ids_logprobs_idx[j] == list(range(vocab))
                assert all(math.isfinite(x) for x in full)
                assert abs(sum(math.exp(x) for x in full) - 1.0) < 1e-6
                assert max(abs(x - y) for x, y in zip(full, expected)) < 1e-6
                assert abs(logprob.output_token_logprobs_val[j] - expected[ids[j]]) < 1e-6
                assert logprob.output_top_logprobs_idx[j].tolist() == sorted(
                    range(vocab), key=lambda v: values[v], reverse=True)[:3]
                emitted += 1
        assert emitted == sum(lengths)
        cases.append({'batch_size': bs, 'verify_width': width, 'accept_lengths': lengths,
                      'emitted_tokens': emitted, 'padding_emitted': False,
                      'nonidentity_accept_index': True})
    return cases


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--out', type=Path)
    args = parser.parse_args()
    files = ('srt/sampling/glm53_forced_decode_reference.py', 'srt/layers/sampler.py',
             'srt/layers/logprob_processor.py',
             'srt/managers/scheduler_components/batch_result_processor.py',
             'srt/speculative/eagle_worker_common.py', 'srt/speculative/eagle_utils.py',
             'srt/layers/attention/linear/kda_backend.py',
             'srt/layers/attention/linear/kernels/kda_triton.py')
    receipt = {'status': 'PASS_CPU_REPORTING_MAPPING_ONLY', 'source': str(args.source),
               'source_sha256': {name: sha(args.source / name) for name in files},
               'script_sha256': sha(Path(__file__)), 'cases': checks(args.source),
               'scope': 'Actual accepted-row logprob producer and scheduler consumer; CPU tensors only.',
               'model_numerical_pass': False, 'sampled_law_pass': False,
               'live_calls': False}
    data = json.dumps(receipt, indent=2, sort_keys=True) + '\n'
    if args.out:
        with args.out.open('x') as stream:
            stream.write(data)
    else:
        print(data, end='')


if __name__ == '__main__':
    main()
