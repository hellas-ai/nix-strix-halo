#!/usr/bin/env python3
"""Actual-source CPU qualification of the exact nsr20061 rebase. No model law claim."""
import argparse
from array import array
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys
import tempfile
from unittest.mock import patch

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
FIXTURES = Path('/mnt/Home/src/nixos-config/artifacts/glm53-campaign/codex/forced-decode-reference-v4')
FIXTURE_SHA = 'dcff3266df023376e21904e548bc2533e2080c02adc30c60174617a415ee00e4'


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def forbidden(*args, **kwargs):
    raise AssertionError('GPU_INITIALIZATION_SELECTION_OR_SYNC_FORBIDDEN')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    p = load(HERE / 'prepare.py', 'nsr2_forced_source_contract_CPU')
    pins = p.contract()
    assert p.sha(FIXTURES / 'manifest.json') == FIXTURE_SHA
    # Only this explicit CPU qualification imports Torch; prepare.py never does.
    os.environ.update(ROCR_VISIBLE_DEVICES='', HIP_VISIBLE_DEVICES='', CUDA_VISIBLE_DEVICES='')
    import torch
    assert not torch.cuda.is_initialized()
    with tempfile.TemporaryDirectory(prefix='glm53-nsr2-forced-CPU-') as tmp:
        source, installed = p.rebase(p.SOURCE, Path(tmp))
        base = load(HERE / 'assets/reviewed-test.py', 'reviewed0061_actual_methods_CPU')
        with patch.object(torch.cuda, '_lazy_init', forbidden), \
             patch.object(torch.cuda, 'init', forbidden), \
             patch.object(torch.cuda, 'set_device', forbidden), \
             patch.object(torch.cuda, 'synchronize', forbidden), \
             patch.object(torch._C, '_cuda_init', forbidden):
            # Historical actual constructor/filter/merge/copy, sampler and
            # ModelRunner bodies, plus all320/24 real frozen native requests.
            base.qualify(source, FIXTURES, p.SOURCE)
            with patch.dict(os.environ, {'SGLANG_GLM53_FORCE_DECODE_REFERENCE': '1'}):
                reference = base.load(source / p.ADDED, 'nsr2_reference_C3_CPU')
            cls = base.actual_batch_class(source, reference)
            requests = [base.req([2, 1, 0, 2], prompt=n, rid='C3-' + str(i))
                        for i, n in enumerate((14500, 7586, 7586))]
            for req in requests:
                req.origin_input_ids = array('i', req.origin_input_ids)
                assert req.output_ids == []
            info = base.batch(cls, requests)
            view = info.copy_for_forward()
            forward = base.forward(view, 'DECODE', [14501, 7587, 7587])
            selected = reference.prepare_reference(base.runner(), forward)
            assert selected['raw_batch_size'] == 3
            assert [(r['row'], r['position'], r['seq_len'], r['token_id']) for r in selected['rows']] \
                == [(0, 1, 14501, 1), (1, 1, 7587, 1), (2, 1, 7587, 1)]
            raw = reference.capture_raw_logprobs(torch.tensor([[.1, .3, .5]] * 3), selected)
            ordinary = torch.zeros(3, dtype=torch.long)
            with patch.object(reference.logger, 'info'):
                reference.commit_reference(ordinary, raw, selected)
            assert ordinary.tolist() == [1, 1, 1] and raw.shape == (3, 3)
            wrong = dict(selected, raw_batch_size=4)
            base.fails(lambda: reference.capture_raw_logprobs(torch.ones(3, 3), wrong))
            # Active metadata cannot demand a nonexistent padded fourth logits row.
            for mode in ('TARGET_VERIFY', 'DRAFT_EXTEND'):
                base.fails(lambda mode=mode: reference.prepare_reference(base.runner(),
                    base.forward(view, mode, [14501, 7587, 7587])))
            assert not torch.cuda.is_initialized()
        whole = p.plan()
        assert all(v is None for v in whole['bindings'].values())
        altered = Path(tmp) / 'wrong-source'
        import shutil
        for name in {**p.BASE, **p.CONTEXT}:
            dest = altered / name
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(p.SOURCE / name, dest)
        with (altered / 'srt/layers/sampler.py').open('a') as stream:
            stream.write('\n# changed CPU negative\n')
        base.fails(lambda: p.contract(altered))
        base.fails(lambda: p.contract(source))  # Already-patched baseline refused.
    value = dict(schema='GLM53_NSR2_FORCED_REFERENCE_CPU_SOURCE_V1',
        status='PASS_ACTUAL_METHOD_CPU_ONLY_MODEL_UNQUALIFIED',
        baseline_source_pins=pins, patched_source_sha256=installed,
        patch_sha256=p.PATCH_SHA, reviewed_test_sha256=p.TEST_SHA,
        fixture_manifest_sha256=FIXTURE_SHA, groups=[
            'exact zero-fuzz zero-offset application and whole-byte reverse to nsr2',
            'actual SamplingBatchInfo construction/filter/merge/forward-copy',
            'actual raw capture -> ordinary sampling -> fixed IDs -> gather -> TP sync ordering',
            'actual ModelRunner CPU-prefix positions and inactive legacy call',
            'all320/24 sealed requests with actual nsr2 SamplingParams normalization',
            'array origin3 real-row DECODE metadata, output gather and padded-logits refusal',
            'source drift/already-patched baseline/speculative forward refusals'],
        added_files=1, changed_files=3, original_numeric_sampling_caps_unchanged=True,
        GPU_init_selection_sync_forbidden=True, GPU_calls=0,
        no_model_numerical_sampling_law_or_graph_padding_qualification=True,
        source_sha256={name:p.sha(HERE / name) for name in
            ('prepare.py', 'test.py', 'assets/0061.patch', 'assets/reviewed-test.py')})
    with args.out.open('x') as stream:
        json.dump(value, stream, sort_keys=True, indent=2, allow_nan=False)
        stream.write('\n')
    print(json.dumps(dict(status=value['status'], out=str(args.out), sha256=p.sha(args.out))))


if __name__ == '__main__':
    main()
