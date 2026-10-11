#!/usr/bin/env python3
"""Compact descriptive pooling of a completed saved fixed BN1 pair analysis."""
import argparse
from collections import defaultdict
import hashlib
import json
import math
import os
from pathlib import Path
import statistics
import sys

sys.dont_write_bytecode = True


def need(value, code):
    if not value:
        raise ValueError(code)


def mean(values):
    return math.fsum(values) / len(values)


def span_stats(values):
    return dict(mean_us=mean(values), median_us=statistics.median(values),
                min_us=min(values), max_us=max(values))


def parse(raw):
    def pairs(items):
        out = {}
        for key, value in items:
            need(key not in out, 'DUPLICATE_KEY'); out[key] = value
        return out
    def reject(_):
        raise ValueError('NONFINITE_JSON')
    return json.loads(raw, object_pairs_hook=pairs, parse_constant=reject)


def summary(path, digest):
    need(path.is_absolute() and path.is_file()
         and not any(p.is_symlink() for p in (path, *path.parents)), 'REGULAR_ANALYSIS_REQUIRED')
    raw = path.read_bytes()
    need(hashlib.sha256(raw).hexdigest() == digest, 'ANALYSIS_HASH')
    report = parse(raw)
    need(report['schema'] == 'GLM53_MOE_EXPERT_PAIR_BN1_SAVED_ABBA_ANALYSIS_V1'
         and report['status'] == 'COMPLETED_EXPERT_PAIR_BN1_COMPONENT_SAVED_ANALYSIS'
         and type(report['actual_tool_session']) is int and report['actual_tool_session'] > 0
         and type(report['actual_tool_exit']) is int and report['actual_tool_exit'] == 0
         and type(report['repeat_count']) is int and report['repeat_count'] == 16,
         'COMPLETED_REPEAT16_ANALYSIS_REQUIRED')
    buckets = defaultdict(list)
    for case in report['cases']:
        buckets[(case['rank'], case['cohort'], case['condition'])].append(case)
    need(len(report['cases']) == 384 and len(buckets) == 32, 'ALL_384_GROUPS_REQUIRED')
    rows = []
    for (rank, cohort, condition), cases in sorted(buckets.items()):
        need(len(cases) == 12 and {(c['step'], c['layer']) for c in cases}
             == {(s, l) for s in range(4) for l in (3, 24, 44)}, 'COMPLETE_STEP_LAYER_DOMAIN')
        m = cases[0]['actual_M']
        need(type(m) is int and m in (1, 4) and all(type(c['actual_M']) is int and c['actual_M'] == m
             and c['A_kernel_nodes'] == 16 and c['B_kernel_nodes'] == (16 if m == 1 else 32)
             for c in cases), 'LOGICAL_CALL_TOPOLOGY')
        quartets = [q for c in cases for q in c['quartets']]
        aa = [a for c in cases for a in c['AA_controls']]
        empty = [e['raw_graph_microseconds'] for c in cases for e in c['empty_controls']]
        need(len(quartets) == 96 and len(aa) == len(empty) == 48, 'ALL_RAW_CONTROLS_REQUIRED')
        A = [q['raw_graph_microseconds'][i] for q in quartets for i in (0, 3)]
        B = [q['raw_graph_microseconds'][i] for q in quartets for i in (1, 2)]
        differences = [q['B_minus_A_span_us'] for q in quartets]
        drift = [a['second_minus_first_span_us'] for a in aa]
        ratio = mean(B) / mean(A)
        row = dict(rank=rank, host={0:'strix-3', 1:'strix-4', 2:'strix-2', 3:'strix-1'}[rank],
            cohort=cohort, condition=condition, actual_M=m, cases=12,
            A_kernel_nodes=16, B_kernel_nodes=16 if m == 1 else 32,
            A_divisor_meaning='One original baseline kernel per logical call',
            B_divisor_meaning='One original baseline kernel per logical call' if m == 1 else 'GPU metadata plus paired projection per logical call',
            A_raw_samples=len(A), B_raw_samples=len(B), quartets=96, AA_pairs=48, empty_samples=48,
            A_span_us=span_stats(A), B_span_us=span_stats(B), B_over_A_pooled_means=ratio,
            pooled_mean_decrease_percent=(1-ratio)*100,
            A_diagnostic_span_div16_us=span_stats([v/16 for v in A]),
            B_diagnostic_span_div16_us=span_stats([v/16 for v in B]),
            paired_quartet_B_minus_A_span_us=span_stats(differences),
            paired_quartet_B_minus_A_div16_us=span_stats([v/16 for v in differences]),
            faster_quartets=sum(v < 0 for v in differences),
            slower_quartets=sum(v > 0 for v in differences), tied_quartets=sum(v == 0 for v in differences),
            faster_case_paired_means=sum(c['quartet_span_difference_mean_us'] < 0 for c in cases),
            slower_case_paired_means=sum(c['quartet_span_difference_mean_us'] > 0 for c in cases),
            tied_case_paired_means=sum(c['quartet_span_difference_mean_us'] == 0 for c in cases),
            AA_second_minus_first_span_us=span_stats(drift), AA_max_absolute_span_drift_us=max(map(abs, drift)),
            AA_second_minus_first_div16_us=span_stats([v/16 for v in drift]),
            AA_max_absolute_div16_drift_us=max(map(abs, drift))/16,
            empty_raw_span_us=span_stats(empty),
            per_case_B_over_A_mean_range=[min(c['B_over_A_means'] for c in cases), max(c['B_over_A_means'] for c in cases)])
        rows.append(row)
    return dict(schema='GLM53_MOE_EXPERT_PAIR_BN1_SAVED_ABBA_COMPACT_V1',
        status='DESCRIPTIVE_COMPLETED_REPEAT16_COMPONENT_ANALYSIS',
        analysis=dict(path=str(path), sha256=digest), actual_tool_session=report['actual_tool_session'], actual_tool_exit=0,
        original_plan_sha256=report['original_plan_sha256'], terminal_receipt_sha256=report['terminal_receipt_sha256'],
        counts=report['counts'], health=report['health'], configuration=report['configuration'], repeat_count=16, rank_cohort_condition_summaries=rows,
        grouping='Diagnostic raw-sample pooling of12 layer/step cases per row; individual384 case effects and every raw control retained in analysis reference',
        policy='All8 ABBA quartets,4 AA pairs,4 empty controls per case retained; no subtraction, outlier removal or performance threshold',
        scope=report['scope'], intermediate_16_outputs=report['intermediate_16_outputs'],
        synthetic_baseline_reference_controls=report['synthetic_baseline_reference_controls'],
        compiler_specialization_table=report['compiler_specialization_table'],
        compiler_scope='Ordinary compiled host attributes/artifact refs only; unavailable fields remain explicit. Occupancy is UNASSESSED.',
        exclusive_HIP_provider_attestation=report['exclusive_HIP_provider_attestation'],
        source_scope_unattested=report['source_scope_unattested'])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--analysis', type=Path, required=True)
    parser.add_argument('--analysis-sha256', required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    need(args.out.is_absolute() and not args.out.exists()
         and not any(p.is_symlink() for p in (args.out, *args.out.parents)), 'FRESH_OUTPUT_REQUIRED')
    need(not args.out.is_relative_to(Path(__file__).parent), 'OUTPUT_INSIDE_SOURCE')
    report = summary(args.analysis, args.analysis_sha256)
    with args.out.open('x') as stream:
        json.dump(report, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write('\n'); stream.flush(); os.fsync(stream.fileno())
    print(json.dumps(dict(out=str(args.out), sha256=hashlib.sha256(args.out.read_bytes()).hexdigest(),
                         rows=len(report['rank_cohort_condition_summaries']))))


if __name__ == '__main__':
    main()
