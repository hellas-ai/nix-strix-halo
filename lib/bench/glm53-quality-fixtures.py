#!/usr/bin/env python3
"""Freeze local-tokenizer fixtures; select/finalize draw laws from live artifacts.

All commands are offline and perform no HTTP, GPU, network, or service operations.
The prepare command requires the installed runtime's tokenizers/transformers.
"""
import argparse
from collections.abc import Mapping
import hashlib
import importlib.util
import json
from pathlib import Path


def digest(value):
    return hashlib.sha256(value).hexdigest()


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), ensure_ascii=False, allow_nan=False).encode() + b'\n'


def save(path, value):
    data = canonical(value)
    path.write_bytes(data)
    return {'sha256': digest(data), 'bytes': len(data)}


def quality_module():
    path = Path(__file__).with_name('glm53-generated-prefix-check.py')
    spec = importlib.util.spec_from_file_location('quality', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def prepare(args):
    from tokenizers import Tokenizer
    from transformers import AutoTokenizer
    import tokenizers
    import transformers
    assert args.out.is_dir() and not (args.out / 'plan.json').exists(), 'Use a fresh output directory'
    corpus_path = args.campaign_root / 'codex/nll-expanded-passages.json'
    manifest_path = args.campaign_root / 'codex/nll-expanded-manifest.json'
    corpus, metadata = json.loads(corpus_path.read_bytes()), json.loads(manifest_path.read_bytes())
    assert all(digest(text.encode()) == metadata[name]['sha256'] for name, text in corpus.items())
    tok = Tokenizer.from_file(str(args.model_dir / 'tokenizer.json'))
    hf = AutoTokenizer.from_pretrained(str(args.model_dir), local_files_only=True, trust_remote_code=False)
    assert hf.__class__.__name__ == 'TokenizersBackend'
    probes = ['def f(x):\n    return x + 1\n', '[gMASK]<sop><|assistant|>\n<think>']
    assert all(tok.encode(text, add_special_tokens=False).ids == hf.encode(text, add_special_tokens=False) for text in probes)
    vocab = json.loads((args.model_dir / 'config.json').read_bytes())['text_config']['vocab_size']
    keys = [('scheduler-88000', 'scheduler-150000', 'glm-15000'),
        ('glm-15000', 'glm-30000', 'scheduler-38000'),
        ('moe-6000', 'moe-25000', 'scheduler-8000'),
        ('serving-prose-8000', 'serving-prose-20000', 'roce-5000')]
    instructions = [
        'Explain a concrete regression test for partial speculative acceptance followed by request-slot reuse. Include Python test code.',
        'Explain how mixed short and long requests must preserve sparse attention and causal metadata during graph replay. Give concrete invariants.',
        'Explain how to test routing padding and preserve active MoE outputs when empty routes skip expert weights. Include Python checks.',
        'Explain a bounded serving qualification that checks cache reuse, concurrent arrivals, and exact scheduler capacity. State measurable pass criteria.']
    prompts, details = [], []
    for index, (names, instruction) in enumerate(zip(keys, instructions, strict=True)):
        content = 'Repository excerpts:\n\n' + '\n\n'.join(f'File fragment {name}:\n{corpus[name]}' for name in names)
        content += '\n\nTask: ' + instruction
        messages = [{'role': 'system', 'content': 'You are a coding agent reviewing a distributed inference service. Use the supplied repository evidence.'},
            {'role': 'user', 'content': content}]
        text = hf.apply_chat_template(messages, tokenize=False, add_generation_prompt=True,
            clear_thinking=True, reasoning_effort='low')
        ids = tok.encode(text, add_special_tokens=False).ids
        chat_ids = hf.apply_chat_template(messages, tokenize=True, add_generation_prompt=True,
            clear_thinking=True, reasoning_effort='low')
        if isinstance(chat_ids, Mapping):
            chat_ids = chat_ids['input_ids']
        if chat_ids and isinstance(chat_ids[0], list):
            assert len(chat_ids) == 1
            chat_ids = chat_ids[0]
        assert ids == chat_ids, (type(chat_ids).__name__, len(ids), len(chat_ids))
        assert 2048 < len(ids) < 16384 and max(ids) < vocab
        assert '<｜System｜>' not in text and '<|assistant|>' in text
        prompts.append(ids)
        details.append({'index': index, 'corpus_keys': list(names), 'tokens': len(ids),
            'rendered_sha256': digest(text.encode()), 'input_ids_sha256': digest(canonical(ids))})
    def case(label, ids, temperature, count):
        return {'label': label, 'input_ids': ids, 'temperature': temperature, 'top_p': .95, 'max_new_tokens': count}
    scores = {'groups': [[case('c1-greedy-code', prompts[0], 0, 32)],
        [case('c1-sampled-code', prompts[0], 1, 32)],
        [case(f'c4-sampled-{i}', ids, 1, 32) for i, ids in enumerate(prompts)],
        [case(f'c4-greedy-{i}', ids, 0, 32) for i, ids in enumerate(prompts)]]}
    full = {'groups': [[case('c1-greedy-code', prompts[0], 0, 4)],
        [case('c1-sampled-code', prompts[0], 1, 4)],
        [case(f'c4-sampled-{i}', ids, 1, 4) for i, ids in enumerate(prompts)]]}
    # Natural repository-code continuations, each 1025 IDs. The 1024+1 layout
    # permits a reusable checkpoint before the final input token when configured
    # checkpoint/track grids divide 1024. Actual cache hits remain a live check.
    source_names = ('scheduler-88000', 'scheduler-150000', 'glm-15000', 'glm-30000',
        'moe-6000', 'moe-25000', 'scheduler-38000', 'scheduler-8000')
    candidates, candidate_details = [], []
    for source_name in source_names:
        encoded = tok.encode(corpus[source_name], add_special_tokens=False)
        text = corpus[source_name]
        possibilities = []
        for end in range(1025, len(encoded.ids) - 2):
            char_end = encoded.offsets[end - 1][1]
            prefix = text[:char_end]
            if prefix.endswith(('):', '):\n', '= ', 'return ', 'self.', 'torch.', ',\n', ':\n')):
                possibilities.append(end)
        chosen = []
        for end in possibilities:
            if not chosen or end - chosen[-1] >= 32:
                chosen.append(end)
            if len(chosen) == 4:
                break
        # If a fragment has few syntax endings, fill predetermined separated
        # positions; eligibility is measured later, never inferred from syntax.
        for end in range(1025, len(encoded.ids) - 2):
            if len(chosen) == 4:
                break
            if all(abs(end - previous) >= 32 for previous in chosen):
                chosen.append(end)
        assert len(chosen) == 4, (source_name, len(encoded.ids))
        for end in chosen:
            label = f'anchor-{len(candidates):02d}'
            ids = encoded.ids[end - 1025:end]
            candidates.append(case(label, ids, 1, 2))
            candidate_details.append({'label': label, 'source_key': source_name, 'end_token_index': end,
                'tokens': len(ids), 'source_slice_ids_sha256': digest(canonical(ids)),
                'known_next_source_ids': encoded.ids[end:end + 2]})
    screen = {'groups': [[item] for item in candidates]}
    files = {name: save(args.out / name, value) for name, value in (
        ('score-ids.json', scores), ('full-ids.json', full), ('anchor-screen-ids.json', screen))}
    plan = {'status': 'PREPARED_OFFLINE', 'vocab_size': vocab, 'files': files,
        'corpus': {'path': str(corpus_path), 'sha256': digest(corpus_path.read_bytes()),
            'manifest_sha256': digest(manifest_path.read_bytes())},
        'tokenizer': {name: {'sha256': digest((args.model_dir / name).read_bytes()),
            'bytes': (args.model_dir / name).stat().st_size} for name in
            ('tokenizer.json', 'tokenizer_config.json', 'chat_template.jinja', 'config.json')},
        'cpu_environment': {'tokenizers_version': tokenizers.__version__, 'transformers_version': transformers.__version__,
            'class': hf.__class__.__name__, 'local_files_only': True, 'trust_remote_code': False,
            'HF_HUB_OFFLINE': '1', 'TRANSFORMERS_OFFLINE': '1', 'TOKENIZERS_PARALLELISM': 'false'},
        'chat': {'add_generation_prompt': True, 'clear_thinking': True, 'reasoning_effort': 'low',
            'add_special_tokens_after_render': False}, 'score_prompts': details, 'anchor_candidates': candidate_details,
        'eligibility': {'anchor_raw_probability_min': .9505, 'second_raw_top1_max': .75,
            'selected': 'first four eligible labels in frozen order; C1 reuses the first, C4 uses all four',
            'confirmation': 'full vocabulary, fixed anchor, max filtered target probability < .8, cutoff margin > 1e-5, no cutoff tie'},
        'draw_budget': {'c1_rounds': 1024, 'c4_rounds': 1024, 'c1_seconds': 180, 'c4_seconds': 270,
            'total_seconds_per_arm': 450, 'c1_family_alpha': .0002, 'c4_family_alpha': .0008,
            'total_family_alpha_per_arm': .001, 'incomplete_is_failure': True},
        'required_arm': {'pool': 196608, 'context_length': 131072, 'max_running_requests': 4,
            'chunked_prefill_size': 1024, 'mem_fraction_static': .83, 'prefill_decode_interval': 1,
            'SGLANG_GLM53_ADAPTIVE_PREFILL': '0', 'SGLANG_GLM53_INDEXER_16K_GRAPH': '0',
            'SGLANG_GLM53_HIP_SPEC_SAMPLING': '1', 'SGLANG_GLM53_HIP_PARALLEL_SPEC_SAMPLING': '0',
            'SGLANG_GLM53_MTP_VERIFY_WIDTHS': '4,4,2,2'},
        'coverage': {'scores': '320 outputs, 310 after prefill; code/prose, greedy/sampled, C1/C4 submissions',
            'full_vocab': '24 output rows; exact generated-prefix plain probes and self controls',
            'screen': '32 natural code prefixes, 2 outputs each; plaintext completion, not chat response quality',
            'draws': '5120 second-output draws per arm; every NEXTN draw requires actual width2/4 proposals',
            'c4': 'HTTP concurrency is insufficient; require actual graph/timing evidence from the parent'},
        'limits': ['No anchor or target law can be certified without the plain live screen and full-vocabulary confirmation.',
            'Selection must be frozen before any candidate results. Fewer than four eligible cases is INCONCLUSIVE, never pass.',
            'Short-context sampled-law checks do not qualify long-context or functional coding reliability.']}
    result = save(args.out / 'plan.json', plan)
    print(json.dumps({'plan': str(args.out / 'plan.json'), **result}))


def select(args):
    quality = quality_module()
    plan = json.loads((args.plan / 'plan.json').read_bytes())
    frozen = args.plan / 'anchor-screen-ids.json'
    assert digest(frozen.read_bytes()) == plan['files']['anchor-screen-ids.json']['sha256']
    fixture_rows = quality.load_rows(json.loads(frozen.read_bytes()))
    trace = json.loads(args.trace.read_bytes())
    assert not trace['server']['speculative_algorithm'], 'Screen selection must use plain only'
    rows = {row['label']: row for row in quality.load_rows(trace)}
    eligible = []
    import math
    for fixture in fixture_rows:
        row = rows[fixture['label']]
        assert fixture['input_ids'] == row['input_ids'] and len(row['output_ids']) == 2
        assert row['sampling_params']['temperature'] == 1 and row['sampling_params']['top_p'] == .95
        if math.exp(row['output_logprobs'][0]) > plan['eligibility']['anchor_raw_probability_min'] and (
                math.exp(row['output_top_logprobs'][1][0][0]) < plan['eligibility']['second_raw_top1_max']):
            eligible.append(row)
    assert len(eligible) >= 4, f'INCONCLUSIVE: only {len(eligible)} eligible natural anchors; frozen search exhausted'
    chosen = eligible[:4]
    def request(row, prefix):
        return {'label': prefix + row['label'], 'input_ids': row['input_ids'], 'temperature': 1,
            'top_p': .95, 'max_new_tokens': 2}
    confirmation = {'groups': [[request(chosen[0], 'c1-')], [request(row, 'c4-') for row in chosen]]}
    assert args.out.is_dir() and not (args.out / 'selection.json').exists()
    selected = {'status': 'FROZEN_BEFORE_CANDIDATE', 'plan_sha256': digest((args.plan / 'plan.json').read_bytes()),
        'plain_screen_sha256': digest(args.trace.read_bytes()),
        'confirmation': save(args.out / 'confirm-ids.json', confirmation),
        'anchors': [{'label': row['label'], 'anchor_id': row['output_ids'][0],
            'input_ids_sha256': digest(canonical(row['input_ids']))} for row in chosen]}
    print(json.dumps(save(args.out / 'selection.json', selected)))


def laws(args):
    quality = quality_module()
    selection = json.loads((args.selection / 'selection.json').read_bytes())
    confirm = args.selection / 'confirm-ids.json'
    assert digest(confirm.read_bytes()) == selection['confirmation']['sha256']
    expected = {row['label']: row for row in quality.load_rows(json.loads(confirm.read_bytes()))}
    anchors = {row['label']: row['anchor_id'] for row in selection['anchors']}
    trace = json.loads(args.trace.read_bytes())
    assert trace['vocab_size'] == 154880
    groups = trace['groups']
    assert [len(group) for group in groups] == [1, 4]
    assert len({row['label'] for row in quality.load_rows(trace)}) == 5
    assert {row['label'] for row in quality.load_rows(trace)} == set(expected)
    speculative = bool(trace['server']['speculative_algorithm'])
    if speculative:
        assert trace['server']['speculative_algorithm'] in ('EAGLE', 'NEXTN') and trace['server']['speculative_use_rejection_sampling'] is True
    assert args.out.is_dir() and not (args.out / 'law-manifest.json').exists()
    files = {}
    for geometry, group in zip(('c1', 'c4'), groups, strict=True):
        cases = []
        for row in group:
            assert row['input_ids'] == expected[row['label']]['input_ids']
            assert row['sampling_params'] == quality.sampling(expected[row['label']])
            if speculative:
                quality.validate_spec(row['spec'])
            anchor = anchors[row['label'].split('-', 1)[1]]
            assert row['output_ids'][0] == anchor and len(row['output_ids']) == 2
            first, second = row['output_vocab_logprobs']
            assert len(first) == len(second) == trace['vocab_size']
            p0, b0 = quality.top_p(quality.normalized(first))
            p1, b1 = quality.top_p(quality.normalized(second))
            assert b0['support'] == 1 and p0[anchor] == 1 and b0['cutoff_margin'] > .0005
            assert max(p1) < .8 and b1['cutoff_margin'] > 1e-5 and not b1['cutoff_tie']
            cases.append({'label': row['label'], 'input_ids': row['input_ids'], 'anchor_id': anchor,
                'anchor_raw_logprobs': first, 'target_raw_logprobs': second})
        files[geometry + '-laws.json'] = save(args.out / (geometry + '-laws.json'), {'cases': cases})
    report = {'status': 'FROZEN_REFERENCE_LAWS', 'selection_sha256': digest((args.selection / 'selection.json').read_bytes()),
        'confirmation_trace_sha256': digest(args.trace.read_bytes()), 'files': files,
        'speculative_algorithm': trace['server']['speculative_algorithm']}
    print(json.dumps(save(args.out / 'law-manifest.json', report)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    prepare_cmd = sub.add_parser('prepare')
    prepare_cmd.add_argument('--campaign-root', type=Path, required=True)
    prepare_cmd.add_argument('--model-dir', type=Path, required=True)
    prepare_cmd.add_argument('--out', type=Path, required=True)
    selection_cmd = sub.add_parser('select')
    selection_cmd.add_argument('--plan', type=Path, required=True)
    selection_cmd.add_argument('--trace', type=Path, required=True)
    selection_cmd.add_argument('--out', type=Path, required=True)
    laws_cmd = sub.add_parser('laws')
    laws_cmd.add_argument('--selection', type=Path, required=True)
    laws_cmd.add_argument('--trace', type=Path, required=True)
    laws_cmd.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    {'prepare': prepare, 'select': select, 'laws': laws}[args.command](args)


if __name__ == '__main__':
    main()
