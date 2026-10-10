#!/usr/bin/env python3
"""Prospective serial collection core; no live CLI, launcher or runtime binding.

Root must bind reviewed immutable bridge transport/parser/ownership/restoration
and the finalized all-rank trace validator before a live parent exists.
"""
from copy import deepcopy
import hashlib
import json
import math
import os
from pathlib import Path
import time

VOCAB_SIZE = 154880
KINDS = ('scores', 'full')
PHASES = (('scores', 'NORMAL'), ('full', 'NORMAL'), ('scores', 'A'),
          ('scores', 'B'), ('full', 'A'), ('full', 'B'))
COUNTS = {'scores': 32, 'full': 4}
LIMITS = {'max_abs_logprob': .002, 'abs_mean_nll': .0005, 'absolute_cap': .02, 'mean_cap': .005}
ORIGIN_TRACE_SHA = {'scores': 'bc8cb5f756d5a777d6a2af6c4bea32f9e04548bd447957c0260d036fdf957854',
                    'full': '4d137eafdb7efb8d0a85367a83235bbe96131a8882fdf18ac2e0195d4fdabb7f'}
ORIGIN_PREFIXES = ((3869, 'a991cd465ac04385da0000c9a1f335af36b9bd7fd5895d0cab5869ac591c162c'),
                   (3788, '567a6c2a7cebe17beddda3d6edb7a23b08c57694fd4646727e57ab98b3665130'),
                   (4708, 'e34517b2b8fa6b02c86d645cb286c3a2e49bc2088edc62c7fe54a590fe028be7'),
                   (4168, '2969d0765a7a3af9151875d9082a671f7a5d172d76afa812ab0f45ffda9d0a05'))


def check(value, code):
    if not value:
        raise ValueError(code)


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(path):
    return json.loads(Path(path).read_bytes(), parse_constant=lambda _: (_ for _ in ()).throw(ValueError('NONFINITE_JSON')))


def fresh(path, value):
    path = Path(path).absolute()
    check(not any(p.is_symlink() for p in (path, *path.parents)), 'OUTPUT_LINK')
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x') as f:
        json.dump(value, f, sort_keys=True, indent=2, allow_nan=False)
        f.write('\n'); f.flush(); os.fsync(f.fileno())


def rid(kind, phase, role):
    check(kind in KINDS and phase in ('NORMAL', 'A', 'B')
          and role in [*(f'warm-{i}' for i in range(4)), *(f'measure-{i}' for i in range(1, 4))], 'RID_ENUM')
    return f'glm53-serial-prefix-control-v1-{kind}-{phase}-{role}'


def expected_rids():
    return [rid(kind, phase, role) for kind, phase in PHASES
            for role in [*(f'warm-{i}' for i in range(4)), *(f'measure-{i}' for i in range(1, 4))]]


def source_plan(origin):
    """Read sealed historical inputs only; no old outputs become new forced IDs."""
    cases = {}
    for kind in KINDS:
        path = Path(origin) / (kind + '.json')
        check(sha(path) == ORIGIN_TRACE_SHA[kind], 'ORIGIN_TRACE_PIN')
        trace = read(path)
        rows = {r['label']: r for group in trace['groups'] for r in group}
        cases[kind] = [deepcopy(rows['c4-sampled-' + str(i)]['input_ids']) for i in range(4)]
    check(cases['scores'] == cases['full'], 'CORPUS_INPUTS')
    for ids, (length, wanted) in zip(cases['scores'], ORIGIN_PREFIXES, strict=True):
        # Historical proposal uses default json.dumps spacing. New seal and
        # prospective trace digests are separately specified, never conflated.
        check(len(ids) == length and hashlib.sha256(json.dumps(ids).encode()).hexdigest() == wanted,
              'ORIGIN_PREFIX_PIN')
        check(all(type(t) is int and 0 <= t < VOCAB_SIZE for t in ids), 'ORIGIN_IDS')
    return {'schema': 'GLM53_SERIAL_PREFIX_COLLECTION_SOURCE_V1',
        'status': 'SOURCE_ONLY_NO_RUNTIME_OR_TRACE_BINDING', 'runtime': None, 'trace_schema_binding': None,
        'origin_trace_sha256': ORIGIN_TRACE_SHA, 'inputs': cases['scores'],
        'phases': [list(p) for p in PHASES], 'all_ordinary_IDs_sealed_before_any_forced_replay': True,
        'expected_rids': expected_rids(), 'outputs': COUNTS, 'positive_positions': {'scores': 93, 'full': 9},
        'full_points': {'positions': [1, 3], 'per_comparison': 6}, 'limits': LIMITS,
        'collection_seconds': 600, 'phase_caps': {'reset': 30, 'four_warms': 60, 'serial': 180},
        'other_caps': {'startup': 720, 'configuration_each': 120, 'journals': 120,
                       'assessment': 180, 'removal': 360, 'production_chat': 600},
        'requested_settings': {'capacity': 196608, 'memory_fraction': .83, 'context': 131072,
            'chunk': 1024, 'cadence': 1, 'max_running': 4, 'max_mamba_cache_slots': 128,
            'PM4_requested': 1, 'shadow_minimum_M': 16, 'adaptive': 0, 'indexer': 0,
            'cache_depth_diagnostic': 0, 'disable_overlap_schedule': False,
            'prefill_geometry_trace': 1, 'normal_backends': True},
        'required_source_readbacks': {'SGLANG_ENABLE_WAR_BARRIER': {'present': False, 'explicit': None,
            'pinned_default': False, 'effective': False}, 'SGLANG_SANITIZE_NAN_LOGITS': {'present': False,
            'explicit': None, 'pinned_default': False, 'effective': False},
            'SGLANG_RETURN_ORIGINAL_LOGPROB': {'present': False, 'explicit': None,
            'pinned_default': False, 'effective': False}},
        'reference_flag': '1 throughout', 'warm_order': [0, 1, 2, 3], 'measured_order': [1, 2, 3],
        'trace_closing_reset_required': True, 'state_contents_attested': False,
        'model_quality': 'UNASSESSED', 'sampling_law': 'UNASSESSED', 'C4_qualification': 'UNASSESSED'}


class Budget:
    def __init__(self, clock=time.monotonic):
        self.clock = clock
        self.end = clock() + 600

    def phase(self, seconds):
        return min(self.end, self.clock() + seconds)

    def remaining(self, phase):
        seconds = min(self.end, phase) - self.clock()
        check(seconds > 0, 'FIXED_COLLECTION_DEADLINE')
        return seconds


def request(plan, kind, phase, role, forced=None):
    index = int(role.split('-')[1])
    count = 1 if role.startswith('warm-') else COUNTS[kind]
    params = {'max_new_tokens': count, 'temperature': 1, 'top_p': .95, 'top_k': -1, 'min_p': 0.0,
        'frequency_penalty': 0.0, 'presence_penalty': 0.0, 'repetition_penalty': 1.0, 'ignore_eos': True}
    if phase != 'NORMAL':
        check(type(forced) is list and len(forced) == count
              and all(type(t) is int and 0 <= t < VOCAB_SIZE for t in forced), 'PRESCRIBED_IDS')
        params['custom_params'] = {'glm53_forced_decode_ids': deepcopy(forced)}
    else:
        check(forced is None, 'NORMAL_FORCED_KEY')
    body = {'input_ids': deepcopy(plan['inputs'][index]), 'rid': rid(kind, phase, role),
        'sampling_params': params, 'return_logprob': True, 'logprob_start_len': -1,
        'top_logprobs_num': 3, 'return_text_in_logprobs': False}
    if kind == 'full' and role.startswith('measure-'):
        body['token_ids_logprob'] = list(range(VOCAB_SIZE))
    return body


def validate_row(row, body, kind, role, forced=None):
    count = body['sampling_params']['max_new_tokens']
    check(row['input_ids'] == body['input_ids'] and len(row['output_ids']) == count,
          'RESPONSE_PREFIX_OR_COUNT')
    check(all(type(t) is int and 0 <= t < VOCAB_SIZE for t in row['output_ids']), 'RESPONSE_IDS')
    if forced is not None:
        check(row['output_ids'] == forced, 'PRESCRIBED_IDS_DIFFER')
    check(type(row['cached_tokens']) is int and 0 <= row['cached_tokens'] <= len(row['input_ids']), 'CACHE_COUNT')
    check(len(row['output_logprobs']) == len(row['output_top_logprobs']) == count, 'LOGPROB_COVERAGE')
    for value in row['output_logprobs']:
        check(type(value) in (int, float) and math.isfinite(value) and value <= .001, 'LOGPROB_VALUE')
    for top in row['output_top_logprobs']:
        check(len(top) == 3 and len({t for _, t in top}) == 3, 'TOP3_COVERAGE')
        check(all(type(t) is int and 0 <= t < VOCAB_SIZE and type(lp) in (int, float)
                  and math.isfinite(lp) and lp <= .001 for lp, t in top), 'TOP3_VALUE')
        check(all(a[0] >= b[0] for a, b in zip(top, top[1:])), 'TOP3_ORDER')
    if kind == 'full' and role.startswith('measure-'):
        vectors = row['output_vocab_logprobs']
        check(len(vectors) == count, 'FULL_COUNT')
        for token, lp, top, vector in zip(row['output_ids'], row['output_logprobs'], row['output_top_logprobs'], vectors, strict=True):
            check(len(vector) == VOCAB_SIZE and all(type(v) in (int, float) and math.isfinite(v)
                  and v <= .001 for v in vector), 'FULL_VOCABULARY')
            check(abs(math.fsum(math.exp(v) for v in vector) - 1) < .001, 'FULL_NORMALIZATION')
            check(abs(vector[token] - lp) < 2e-5 and all(abs(vector[t] - v) < 2e-5 for v, t in top), 'FULL_ALIGNMENT')
    # Whitelist the parsed response; never persist raw response/meta, finish
    # reason, server arguments, unknown values, exception messages or text.
    keys = ('input_ids', 'output_ids', 'output_logprobs', 'output_top_logprobs', 'cached_tokens')
    value = {k: deepcopy(row[k]) for k in keys}
    if kind == 'full' and role.startswith('measure-'):
        value['output_vocab_logprobs'] = deepcopy(row['output_vocab_logprobs'])
    value.update(role=role, request_sha256=hashlib.sha256(body['rid'].encode()).hexdigest(),
                 input_ids_sha256=digest(body['input_ids']), sampling_params=deepcopy(body['sampling_params']),
                 forced_reference=forced is not None)
    return value


def sealed_normal(out, normal):
    path = Path(out) / 'ordinary-ID-seal.json'
    receipt = {'status': 'SEALED_ALL_ORDINARY_MEASURED_AND_WARM_IDS', 'selection_performed': False,
        'files': {kind + '-NORMAL.json': sha(Path(out) / (kind + '-NORMAL.json')) for kind in KINDS},
        'ordinary_ids': {kind: {r['role']: r['output_ids'] for r in normal[kind]['warmups'] + normal[kind]['measured']}
                        for kind in KINDS}}
    fresh(path, receipt)
    return receipt


def verify_seal(out, seal):
    check(read(Path(out) / 'ordinary-ID-seal.json') == seal and seal['selection_performed'] is False,
          'ID_SEAL_CHANGED')
    check(all(sha(Path(out) / name) == wanted for name, wanted in seal['files'].items()), 'NORMAL_TRACE_CHANGED')


def collect(plan, adapter, out, clock=time.monotonic):
    """Adapter must assert EX lease, immutable bindings and typed plain config.

    idle(timeout) checks every authoritative seven-key load integer;
    reset(timeout) acknowledges existing flush_cache; generate(body,timeout)
    returns the immutable bridge parser's whitelisted row, after exact RID,
    prompt/completion metadata and plain-mode validation. The outer reviewed
    parent owns the hard600s child bound and independent restoration on error.
    """
    adapter.assert_reviewed_exclusive_binding(digest(plan))
    check(plan['phases'] == [list(p) for p in PHASES] and plan['limits'] == LIMITS
          and plan['collection_seconds'] == 600, 'PROSPECTIVE_POLICY_CHANGED')
    out = Path(out)
    check(not out.exists() and not out.is_symlink() and not any(p.is_symlink() for p in out.parents), 'OUTPUT_NOT_FRESH')
    out.mkdir(parents=True, exist_ok=False)
    fresh(out / 'source-plan.json', plan)
    budget, normal, seal = Budget(clock), {}, None
    try:
        for kind, phase in PHASES:
            if phase != 'NORMAL':
                check(seal is not None and set(normal) == set(KINDS), 'FORCED_BEFORE_ALL_IDS_SEALED')
                verify_seal(out, seal)
            end = budget.phase(30)
            adapter.idle(budget.remaining(end))
            reset = reset_receipt(adapter.reset(budget.remaining(end)))
            adapter.idle(budget.remaining(end))
            fresh(out / (kind + '-' + phase + '-reset.json'), reset)
            trace = {'kind': kind, 'phase': phase, 'warmups': [], 'measured': [],
                     'serial_submission': True, 'numeric_counts_fixed': True}
            for group, roles, cap in (('warmups', [f'warm-{i}' for i in range(4)], 60),
                                      ('measured', [f'measure-{i}' for i in range(1, 4)], 180)):
                end = budget.phase(cap)
                for role in roles:
                    forced = None if phase == 'NORMAL' else seal['ordinary_ids'][kind][role]
                    body = request(plan, kind, phase, role, forced)
                    adapter.idle(budget.remaining(end))
                    row = validate_row(adapter.generate(body, budget.remaining(end)), body, kind, role, forced)
                    adapter.idle(budget.remaining(end))
                    if phase != 'NORMAL':
                        original = next(r for r in normal[kind][group] if r['role'] == role)
                        check(row['cached_tokens'] == original['cached_tokens'], 'PREPARATION_CACHE_COUNT_CHANGED')
                        if group == 'warmups':
                            check(abs(row['output_logprobs'][0] - original['output_logprobs'][0]) <= LIMITS['max_abs_logprob'],
                                  'WARM_LOGPROB_PREPARATION_FAILED')
                    trace[group].append(row)
                    fresh(out / (kind + '-' + phase + '-' + role + '.json'), row)
                    budget.remaining(end)
            fresh(out / (kind + '-' + phase + '.json'), trace)
            budget.remaining(budget.end)
            if phase == 'NORMAL':
                normal[kind] = trace
                if set(normal) == set(KINDS):
                    seal = sealed_normal(out, normal)
                    budget.remaining(budget.end)
        verify_seal(out, seal)
        end = budget.phase(30)
        adapter.idle(budget.remaining(end))
        reset = reset_receipt(adapter.reset(budget.remaining(end)))
        adapter.idle(budget.remaining(end))
        fresh(out / 'closing-reset.json', reset)
        budget.remaining(end)
        result = {'status': 'COLLECTED_ALL_42_REQUESTS_SEALED', 'phases': [list(p) for p in PHASES],
            'shared_collection_deadline_seconds': 600, 'ordinary_ID_seal_sha256': sha(out / 'ordinary-ID-seal.json'),
            'sampling_law': 'UNASSESSED', 'geometry_and_numeric_assessment': 'PENDING',
            'requests': 42, 'reset_acknowledgements': 7}
        fresh(out / 'collection.json', result)
        return result
    except Exception as error:
        fresh(out / 'collection-failure.json', {'status': 'FAILED_NO_REPLACEMENT_OR_EXTENSION',
            'error_type': type(error).__name__, 'error_sha256': hashlib.sha256(str(error).encode()).hexdigest()})
        raise ValueError('SERIAL_COLLECTION_FAILED') from None


def reset_receipt(value):
    check(value['acknowledged'] is True and type(value['response_sha256']) is str
          and len(value['response_sha256']) == 64
          and all(c in '0123456789abcdef' for c in value['response_sha256']), 'RESET_NOT_ACKNOWLEDGED')
    return {'acknowledged': True, 'response_sha256': value['response_sha256'],
            'strict_idle_before_and_after_required': True}


def validate_saved_traces(out):
    plan = read(Path(out) / 'source-plan.json')
    seal = read(Path(out) / 'ordinary-ID-seal.json')
    verify_seal(out, seal)
    normal = {}
    for kind, phase in PHASES:
        trace = read(Path(out) / (kind + '-' + phase + '.json'))
        check(trace['kind'] == kind and trace['phase'] == phase and trace['serial_submission'] is True
              and trace['numeric_counts_fixed'] is True, 'TRACE_PHASE')
        for group, roles in (('warmups', [f'warm-{i}' for i in range(4)]),
                             ('measured', [f'measure-{i}' for i in range(1, 4)])):
            check([r['role'] for r in trace[group]] == roles, 'TRACE_ROLES')
            for row in trace[group]:
                forced = None if phase == 'NORMAL' else seal['ordinary_ids'][kind][row['role']]
                body = request(plan, kind, phase, row['role'], forced)
                check(validate_row(row, body, kind, row['role'], forced) == row, 'TRACE_RESPONSE_FIELDS')
                if phase != 'NORMAL':
                    original = next(r for r in normal[kind][group] if r['role'] == row['role'])
                    check(row['cached_tokens'] == original['cached_tokens'], 'TRACE_CACHE_CHANGED')
                    if group == 'warmups':
                        check(abs(row['output_logprobs'][0] - original['output_logprobs'][0]) <= LIMITS['max_abs_logprob'],
                              'TRACE_WARM_CHANGED')
        if phase == 'NORMAL':
            normal[kind] = trace
            check({r['role']: r['output_ids'] for r in trace['warmups'] + trace['measured']}
                  == seal['ordinary_ids'][kind], 'NORMAL_IDS_NOT_SEALED')
    return plan, seal


def paired(first, second, kind, vector_metrics):
    errors, prefill, points = [], [], []
    check(len(first['measured']) == len(second['measured']) == 3, 'PAIRED_COHORT')
    for a, b in zip(first['measured'], second['measured'], strict=True):
        check(a['role'] == b['role'] and a['input_ids'] == b['input_ids'] and a['output_ids'] == b['output_ids'],
              'PAIRED_CONDITIONAL_IDS')
        deltas = [x - y for x, y in zip(a['output_logprobs'], b['output_logprobs'], strict=True)]
        check(len(deltas) == COUNTS[kind], 'PAIRED_OUTPUT_COUNT')
        errors.extend(deltas[1:]); prefill.append(deltas[0])
        if kind == 'full':
            for position in (1, 3):
                points.append({'role': a['role'], 'position': position,
                    'committed_id': a['output_ids'][position],
                    **vector_metrics(a['output_vocab_logprobs'][position], b['output_vocab_logprobs'][position])})
    check(len(errors) == (93 if kind == 'scores' else 9) and len(points) == (0 if kind == 'scores' else 6), 'PAIRED_COVERAGE')
    result = {'outputs_after_prefill': len(errors), 'max_abs_delta': max(abs(x) for x in errors),
        'mean_nll_delta': -math.fsum(errors) / len(errors),
        'rms_delta': math.sqrt(math.fsum(x * x for x in errors) / len(errors)),
        'position0_diagnostic_deltas': prefill, 'full_points': points}
    result['within_unchanged_limits'] = (result['max_abs_delta'] <= LIMITS['max_abs_logprob']
                                        and abs(result['mean_nll_delta']) <= LIMITS['abs_mean_nll'])
    return result


def assess_numeric(out, vector_metrics):
    validate_saved_traces(out)
    comparisons, passed, reference = {}, True, True
    for kind in KINDS:
        traces = {phase: read(Path(out) / (kind + '-' + phase + '.json')) for phase in ('NORMAL', 'A', 'B')}
        rows = {name: paired(traces[a], traces[b], kind, vector_metrics) for name, a, b in
                (('NORMAL_minus_A', 'NORMAL', 'A'), ('NORMAL_minus_B', 'NORMAL', 'B'), ('A_minus_B', 'A', 'B'))}
        reference &= rows['A_minus_B']['within_unchanged_limits']
        passed &= all(r['within_unchanged_limits'] for r in rows.values())
        comparisons[kind] = rows
    return {'status': 'PASS_SERIAL_NUMERIC_COHORT' if passed else 'FAIL_SERIAL_NUMERIC_COHORT',
        'forced_reference_repeatable_on_this_cohort': reference,
        'reference_conclusion': 'COHORT_REPEATABLE' if reference else 'INCONCLUSIVE_A_B_REFERENCE',
        'unchanged_limits': LIMITS, 'comparisons': comparisons, 'thresholds_recalibrated': False,
        'full_vector_distribution_threshold_added': False, 'position0_scope': 'DIAGNOSTIC',
        'fixed_geometry_qualified': False, 'sampling_law_pass': False, 'C4_qualified': False,
        'NEXTN_qualified': False, 'model_quality_qualified': False}
