#!/usr/bin/env python3
"""CPU receipt refusal checks. No Torch, fleet access, lock or child creation."""
import copy
import importlib.util
import json
from pathlib import Path

path = Path(__file__).with_name('glm53-bf16-layout-prefill-supervisor.py')
spec = importlib.util.spec_from_file_location('layout_supervisor', path)
m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
h = m.helper()
bits = {'accepted': False, 'bits_differing': 7, 'original_bits_sha256': 'a' * 64, 'candidate_bits_sha256': 'b' * 64}
identity = {'accepted': True, 'bits_differing': 0, 'original_bits_sha256': 'a' * 64, 'candidate_bits_sha256': 'a' * 64}
triples = [(n, k, rows) for n, k in ((6416, 4096),) for rows in (32, 128, 512, 1024)]
report = {
    'status': 'BF16_LAYOUT_PREFILL_COMPLETE',
    'native_status': 'COMPLETE12_RAW_IDENTITIES_CANARIES_NUMERICAL_DIFFERENCES_REPORTED',
    'timing_status': 'TORCH_MM_LAYOUT_CONTROL_CAPTURED_EVENTS_SUPPORTED',
    'model_numerical_quality': 'UNASSESSED', 'arithmetic_identity': 'REPORTED_NOT_ASSERTED',
    'correctness': [], 'graph_controls': [], 'timings': [],
    'memory': {p: {k: 1024 for k in ('allocated_bytes', 'reserved_bytes', 'max_allocated_bytes', 'max_reserved_bytes')}
               for p in ('startup', 'current', 'final')},
}
for n, k, rows in triples:
    for pattern in ('random', 'cancellation', 'signedzero_nonfinite'):
        error = {'elements': n * rows, 'common_finite_elements': n * rows, 'finite_only_metrics': True,
                 'reference_scope': 'FP32 Torch mm of identical BF16 input/weight values, not FP64 or independent arithmetic',
                 'nan_positions_exact': True, 'positive_inf_positions_exact': True, 'negative_inf_positions_exact': True,
                 'max_abs_finite_error': 0.01, 'finite_relative_L2': 0.001, 'finite_reference_L2': 2.0}
        report['correctness'].append({
            'n': n, 'k': k, 'rows': rows, 'pattern': pattern, 'canaries_exact': True,
            'input_weight_bits_unchanged_after_calls': True,
            'numerical_policy': 'OUTPUT_DIFFERENCES_REPORTED_NO_TOLERANCE_PASS',
            'raw_weight_bits': identity, 'raw_input_bits': identity,
            'output_comparisons': {'F_linear_cross_layout': bits, 'mm_out_cross_layout': bits, 'mm_out_vs_F_linear': [identity, identity]},
            'FP32_reference_errors': {'F_linear': [error, error], 'mm_out': [error, error]},
        })
    report['graph_controls'].append({
        'n': n, 'k': k, 'rows': rows, 'call_counts': [1, 1, 0, 4, 4],
        'node_receipts': [{'kernel_nodes': v, 'retained_event_handles_match': True, 'linear_event_kernel_event_chain': True}
                          for v in (2, 3, 0, 8, 12)],
        'fixed_output_pointers_canaries_exact': True, 'output_snapshots_cloned_before_following_calls': True,
        'output_freshness': [{'output_sentinel_overwritten': True, 'output_bits_exact': True} for _ in range(4)],
        'changed_input_replay_checks': [identity for _ in range(4)],
    })
    for mode in ('warm', 'flushed256MiB'):
        for calls in (1, 4):
            report['timings'].append({
                'n': n, 'k': k, 'rows': rows, 'cache_mode': mode, 'call_count': calls,
                'baseline_candidate_pairs_us': [[4.0, 3.0] for _ in range(16)],
                'baseline_duplicate_pairs_us': [[4.0, 4.0] for _ in range(4)],
                'empty_event_control_us': [0.0] * 4, 'empty_control_subtracted': False,
                'per_replay_read_before_reuse': True, 'numerical_identity_is_not_asserted': True,
            })
m.validate_report(h, report)  # Differing cross-layout arithmetic is reported, not promoted to quality PASS.
mutations = [
    ('incomplete_native', lambda r: r['correctness'].pop()),
    ('duplicate_native', lambda r: r['correctness'].__setitem__(0, copy.deepcopy(r['correctness'][1]))),
    ('missing_output_comparisons', lambda r: r['correctness'][0].pop('output_comparisons')),
    ('empty_reference_metrics', lambda r: r['correctness'][0]['FP32_reference_errors']['F_linear'].__setitem__(0, {})),
    ('missing_changed_input', lambda r: r['graph_controls'][0]['changed_input_replay_checks'].pop()),
    ('partial_call_capture', lambda r: r['graph_controls'][0]['node_receipts'][3].update(kernel_nodes=1)),
    ('missing_timing_group', lambda r: r['timings'].pop()),
    ('nonfinite_timing', lambda r: r['timings'][0]['baseline_candidate_pairs_us'][0].__setitem__(0, float('nan'))),
    ('boolean_timing', lambda r: r['timings'][0]['baseline_candidate_pairs_us'][0].__setitem__(0, True)),
    ('memory_at_limit', lambda r: r['memory']['final'].update(max_reserved_bytes=1 << 30)),
    ('quality_claim', lambda r: r.update(model_numerical_quality='PASS')),
    ('unsupported_capture', lambda r: r.update(status='CAPTURED_EVENTS_UNSUPPORTED')),
]
for name, mutate in mutations:
    value = copy.deepcopy(report); mutate(value)
    try: m.validate_report(h, value)
    except (ValueError, KeyError): pass
    else: raise AssertionError('Invalid receipt accepted: ' + name)
print(json.dumps({'status': 'PASS_CPU_RECEIPT_REFUSALS', 'refused': [n for n, _ in mutations],
                  'cross_layout_output_differences_allowed_without_quality_claim': True,
                  'GPU_run': False, 'lease_or_child_opened': False}))
