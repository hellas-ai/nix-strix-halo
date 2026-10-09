#!/usr/bin/env python3
"""Freeze local source feasibility and prospective serial-prefix control policy."""
import argparse
import ast
import hashlib
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace as NS

import torch

SOURCE_FILES = ('srt/model_executor/forward_batch_info.py', 'srt/model_executor/model_runner.py',
    'srt/model_executor/runner/decode_cuda_graph_runner.py', 'srt/model_executor/runner/glm53_graph_timing.py',
    'srt/managers/schedule_batch.py', 'srt/managers/scheduler.py', 'srt/managers/tp_worker.py',
    'srt/managers/scheduler_components/batch_result_processor.py',
    'srt/mem_cache/memory_pool.py', 'srt/mem_cache/allocator/mamba.py', 'srt/mem_cache/mamba_radix_cache.py',
    'srt/sampling/glm53_forced_decode_reference.py', 'srt/layers/sampler.py',
    'srt/layers/quantization/fp8_utils.py')


def sha(path): return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path): return json.loads(path.read_bytes())


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    import sys
    sys.modules[name] = module; spec.loader.exec_module(module)
    return module


def fields(path, class_name):
    tree = ast.parse(path.read_text())
    cls = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == class_name)
    return {node.target.id: node.lineno for node in cls.body if isinstance(node, ast.AnnAssign)}


def existing_hook_gap(source):
    ref = load(source / 'srt/sampling/glm53_forced_decode_reference.py', 'serial_proposal_actual_reference')
    info = NS(glm53_forced_decode_references=[ref.ForcedDecodeReference((3, 4), 10, 'a' * 64)],
        has_custom_logit_processor=False, grammars=None, sampling_mask_batch_indices=None,
        logit_bias=None, acc_additive_penalties=None, acc_scaling_penalties=None, penalizer_orchestrator=None)
    runner = NS(is_draft_worker=False, spec_algorithm=NS(is_none=lambda: True),
        model_config=NS(hf_text_config=NS(model_type='glm5_next_text')),
        supports_sampling_observer=lambda: True, sampling_observer=None, ps=NS(tp_rank=0))
    batch = NS(sampling_info=info, forward_mode=NS(name='EXTEND'), return_logprob=True, batch_size=1,
        seq_lens_cpu=torch.tensor([8]))
    assert ref.prepare_reference(runner, batch, enabled=True) is None
    batch.seq_lens_cpu = torch.tensor([10])
    final = ref.prepare_reference(runner, batch, enabled=True)
    assert final['rows'][0]['position'] == 0 and final['rows'][0]['seq_len'] == 10
    assert set(final['rows'][0]) == {'row', 'position', 'token_id', 'seq_len', 'request_sha256'}
    batch.forward_mode = NS(name='DECODE'); batch.seq_lens_cpu = torch.tensor([11])
    assert ref.prepare_reference(runner, batch, enabled=True)['rows'][0]['position'] == 1
    batch.seq_lens_cpu = torch.tensor([12])
    assert ref.prepare_reference(runner, batch, enabled=True) is None
    return {'actual_cpu_cases': ['intermediate EXTEND omitted', 'prompt-end EXTEND position0 recorded',
        'positive DECODE position1 recorded', 'overlap lookahead omitted'],
        'all_prefill_chunks_attested': False, 'peer_input_hashes_attested': False,
        'token_M_attested': False, 'checkpoint_depth_attested': False, 'state_slots_attested': False}


def source_fields(source):
    fb = fields(source / 'srt/model_executor/forward_batch_info.py', 'ForwardBatch')
    kv = fields(source / 'srt/managers/schedule_batch.py', 'ReqKvInfo')
    selected_fb = ('seq_lens_cpu', 'extend_prefix_lens_cpu', 'extend_seq_lens_cpu', 'extend_num_tokens',
        'req_pool_indices', 'mamba_cow_src_indices', 'mamba_cow_dst_indices', 'mamba_clear_indices',
        'mamba_track_indices', 'mamba_track_seqlens')
    selected_kv = ('req_pool_idx', 'cache_protected_len', 'mamba_pool_idx', 'mamba_ping_pong_track_buffer',
        'mamba_last_track_seqlen', 'mamba_cow_src_index', 'mamba_needs_clear')
    assert all(name in fb for name in selected_fb) and all(name in kv for name in selected_kv)
    allocation = (source / 'srt/mem_cache/allocator/mamba.py').read_text()
    assert 'self.free_slots = torch.arange(' in allocation and 'dtype=torch.int64, device=self.device' in allocation
    schedule = (source / 'srt/managers/schedule_batch.py').read_text()
    assert 'input_ids = [r.get_fill_ids()[len(r.prefix_indices) :] for r in reqs]' in schedule
    assert 'extend_num_tokens = sum(len(ids) for ids in input_ids)' in schedule
    assert 'mamba_track_indices_cpu.append(track_entry.track_index)' in schedule
    model = (source / 'srt/model_executor/model_runner.py').read_text()
    fn = next(node for node in ast.walk(ast.parse(model)) if isinstance(node, ast.FunctionDef) and node.name == '_forward_raw')
    raw = ast.get_source_segment(model, fn)
    assert raw.index('self._prepare_eager_forward_batch(forward_batch)') < raw.index('self._maybe_execute_deferred_mamba_cow_and_clear(forward_batch)')
    assert raw.index('self._maybe_execute_deferred_mamba_cow_and_clear(forward_batch)') < raw.index('self.prefill_cuda_graph_runner.can_run_graph(forward_batch)')
    return {'forward_batch_fields_and_lines': {name: fb[name] for name in selected_fb},
        'req_kv_fields_and_lines': {name: kv[name] for name in selected_kv},
        'slot_allocator_storage': 'torch.arange on allocator.device; deployed GPU allocator has no authoritative CPU slot list.',
        'cpu_geometry_capture_point': 'ScheduleBatch.prepare_for_extend, after allocation, before deferred COW/clear metadata is consumed.',
        'executed_shape_capture_point': 'ModelRunner._forward_raw, after eager padding and before deferred COW/clear and prefill dispatch.',
        'mapping_transport': 'Readonly small device metadata through the existing result D2H/copy_done path; no synchronous device item/tolist or state copy.'}


def proposal(args):
    archive = load(Path(__file__).with_name('glm53-bridge-first-divergence-audit.py'), 'serial_proposal_archive_gate')
    archive.verify_archive(args.run, args.checks, args.bundle)
    trace = read(args.run / 'plain/NORMAL/scores.json'); full = read(args.run / 'plain/NORMAL/full.json')
    cases = {row['label']: row for group in trace['groups'] for row in group}
    full_cases = {row['label']: row for group in full['groups'] for row in group}
    selected = []
    for index, length, cache in ((1, 3788, 3072), (2, 4708, 4096), (3, 4168, 4096)):
        label = 'c4-sampled-' + str(index); row = cases[label]
        assert row['input_ids'] == full_cases[label]['input_ids'] and len(row['input_ids']) == length
        assert row['cached_tokens'] == cache and row['sampling_params']['temperature'] == 1 and row['sampling_params']['top_p'] == .95
        selected.append({'label': label, 'input_ids_sha256': archive.digest_ids(row['input_ids']),
            'prompt_tokens': length, 'historical_cached_tokens': cache,
            'sampling': {key: row['sampling_params'][key] for key in row['sampling_params'] if key != 'max_new_tokens'},
            'budgets': {'scores': 32, 'full': 4}})
    warm_order = [cases['c4-sampled-' + str(i)] for i in range(4)]
    limits = read(args.bundle / 'bridge-dependency.json')['calibrated_limits']
    assert all(value['max_abs_logprob'] == .002 and value['abs_mean_nll'] == .0005
               and value['absolute_cap'] == .02 and value['mean_cap'] == .005 for value in limits.values())
    return {'status': 'SOURCE_ONLY_PROSPECTIVE_SERIAL_PREFIX_CONTROL', 'script_sha256': sha(Path(__file__)),
        'failed_bridge_inner_sha256': archive.INNER_SHA, 'failed_bridge_outer_sha256': archive.OUTER_SHA,
        'failed_bridge_bundle_sha256': archive.BUNDLE_SHA, 'source': str(args.source),
        'source_sha256': {name: sha(args.source / name) for name in SOURCE_FILES},
        'normal_input_trace_sha256': {'scores': sha(args.run / 'plain/NORMAL/scores.json'), 'full': sha(args.run / 'plain/NORMAL/full.json')},
        'prefixes': selected, 'unchanged_limits': limits,
        'normal_outputs_per_corpus': {'scores': 96, 'full': 12},
        'positive_numeric_positions_per_comparison': {'scores': 93, 'full': 9},
        'full_vector_positions': [1, 3], 'full_vector_points_per_comparison': 6,
        'position0_scope': 'Diagnostic and prefill geometry, not positive DECODE gate.',
        'reference_flag': '1 throughout; ordinary NORMAL bodies have no forced key/prescribed IDs.',
        'warm_inputs': [{'label': row['label'], 'input_ids_sha256': archive.digest_ids(row['input_ids']),
                         'prompt_tokens': len(row['input_ids'])} for row in warm_order],
        'warm_policy': 'For each corpus, NORMAL collects four ordinary one-output warms and seals every warm ID. After independent idle resets, A/B replay these exact warm IDs using0061 before measured prefixes. Warm logs/IDs/cache/chunks remain separate prep evidence.',
        'phase_order': ['reset-scores-NORMAL', 'scores-NORMAL-warms', 'scores-NORMAL-serial', 'seal-scores-IDs',
            'reset-scores-A', 'scores-A-prescribed-warms', 'scores-A-serial', 'reset-scores-B', 'scores-B-prescribed-warms', 'scores-B-serial',
            'reset-full-NORMAL', 'full-NORMAL-warms', 'full-NORMAL-serial', 'seal-full-IDs',
            'reset-full-A', 'full-A-prescribed-warms', 'full-A-serial', 'reset-full-B', 'full-B-prescribed-warms', 'full-B-serial'],
        'geometry_gate': 'Every warm/measured EXTEND chunk must have one peer, identical origin/chunk hashes, prefix/extend/seq lengths, live and executed M, padding/dispatch and checkpoint plan across NORMAL/A/B. Snapshot actual state mapping and match lifecycle roles, not identical numeric slot labels.',
        'current_hook_feasibility': existing_hook_gap(args.source), 'minimal_trace_source_points': source_fields(args.source),
        'trace_proposal': {'default_off_flag': 'SGLANG_GLM53_PREFILL_GEOMETRY_TRACE=0',
            'scope': 'Plain GLM only, predetermined RID namespace, all peer rows for a marked forward; sampling and forced hook unchanged.',
            'state_bytes_equal_attested': False, 'new_runtime_required_for_geometry_claim': True,
            'implemented': False, 'runtime_build_or_deployment_authorized': False},
        'measurement_deadline_seconds': 600, 'phase_caps_seconds': {'reset': 30, 'four_warms': 60, 'serial_corpus': 180},
        'other_caps_seconds': {'startup': 720, 'configuration_each': 120, 'journals': 120, 'assessment': 180, 'removal': 360, 'production_chat': 600},
        'sampling_law_pass': False, 'model_numerical_pass': False, 'c4_qualified': False, 'thresholds_widened': False,
        'historical_controls_reclassified': False, 'live_calls': False, 'root_owns_live_execution': True}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('run', 'checks', 'bundle', 'source', 'out'): parser.add_argument('--' + name, type=Path, required=True)
    args = parser.parse_args()
    assert not args.out.exists() and not args.out.is_symlink()
    assert all(not args.out.resolve().is_relative_to(p.resolve()) for p in (args.run, args.checks, args.bundle, args.source))
    value = proposal(args)
    with args.out.open('x') as stream: json.dump(value, stream, sort_keys=True, indent=2, allow_nan=False); stream.write('\n')
    print(json.dumps({'status': value['status'], 'receipt_sha256': sha(args.out)}))


if __name__ == '__main__': main()
