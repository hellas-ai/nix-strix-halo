#!/usr/bin/env python3
"""Saved-only captured KDA replay analysis; no native imports or execution."""
import argparse
from array import array
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import re
import struct
import sys

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
OWNED = HERE.parent / 'glm53-kda-boundary-replay-owned-v1' / 'owned.py'
OWNED_SHA = '579d98b25e519e1933a07a5b31db6f315f0122d16ae61d97dd5fb754b966fb26'
SCHEMA = 'GLM53_KDA_BOUNDARY_REPLAY_SAVED_ANALYSIS_V1'
PACKED_SCHEMA = 'GLM53_KDA_PACKED_REPLAY_SAVED_ANALYSIS_V1'
PACKED_CAPTURE_SCHEMA = 'GLM53_KDA_CACHE_BOUNDARY_PLAN_V2'
SIZES = {'torch.bfloat16': 2, 'torch.float32': 4, 'torch.float64': 8}
OUTPUT_LIMIT = 128 * 1024**2
_bf16 = None


def need(value, code):
    if not value:
        raise ValueError(code)


def plain(path):
    p = Path(path)
    need('..' not in p.parts and not any(a.is_symlink() for a in (p, *p.parents)), 'PLAIN_PATH_REQUIRED')
    return p.resolve()


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def file_sha(path):
    h = hashlib.sha256()
    with plain(path).open('rb') as f:
        for chunk in iter(lambda: f.read(1024**2), b''):
            h.update(chunk)
    return h.hexdigest()


def pinned_json(ref, limit=32 * 1024**2):
    need(isinstance(ref, dict) and set(ref) == {'path', 'sha256'}
         and isinstance(ref['path'], str) and Path(ref['path']).is_absolute()
         and isinstance(ref['sha256'], str) and re.fullmatch('[0-9a-f]{64}', ref['sha256']), 'PINNED_REFERENCE')
    p = plain(ref['path'])
    need(0 < p.stat().st_size <= limit and file_sha(p) == ref['sha256'], 'REFERENCE_HASH_BOUND')
    return json.loads(p.read_bytes())


def load(path, name, pin):
    need(file_sha(path) == pin, 'VALIDATOR_SOURCE_PIN')
    spec = importlib.util.spec_from_file_location(name, plain(path))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def actual_terminal(packet, terminal, chunks, outer):
    """Existing root tool shape; collection files alone never imply completion."""
    session = packet['actual_tool_session']
    need(type(session) is int and session > 0 and type(packet['actual_tool_exit']) is int
         and packet['actual_tool_exit'] == 0, 'ACTUAL_ROOT_TERMINAL_REQUIRED')
    need(type(terminal['actual_tool_session']) is int and terminal['actual_tool_session'] == session,
         'TOOL_SESSION_MATCH')
    observed = terminal.get('actual_exit_observation', terminal)
    need(type(observed['exit_code']) is int and observed['exit_code'] == 0
         and isinstance(observed['output'], str) and isinstance(observed['chunk_id'], str), 'ACTUAL_EXIT_OBSERVATION')
    need(isinstance(chunks, list) and chunks and all(isinstance(c, dict) for c in chunks), 'ACTUAL_CHUNKS')
    need(all(isinstance(c.get('output'), str) and isinstance(c.get('chunk_id'), str) for c in chunks)
         and len({c['chunk_id'] for c in chunks}) == len(chunks), 'ACTUAL_CHUNK_INVENTORY')
    need(all('exit_code' not in c and ('session_id' not in c or type(c['session_id']) is int
         and c['session_id'] == session) for c in chunks[:-1]), 'NO_EARLIER_TERMINAL')
    last = chunks[-1]
    need(type(last.get('exit_code')) is int and last['exit_code'] == 0
         and all(last[k] == observed[k] for k in ('chunk_id', 'exit_code', 'output')), 'TERMINAL_EQUALS_FINAL_CHUNK')
    full = ''.join(c['output'] for c in chunks)
    need('full_actual_tool_output' not in packet or packet['full_actual_tool_output'] == full,
         'ROOT_FULL_OUTPUT_MATCH')
    need(json.loads(full) == outer, 'ACTUAL_OUTPUT_EQUALS_SAVED_OUTER')
    return dict(session=session, exit_code=0, chunk_ids=[c['chunk_id'] for c in chunks],
                full_output_sha256=sha(full.encode()))


def complete(packet_ref, fixture, run, manifest_pin):
    packet = pinned_json(packet_ref)
    need(packet['schema'] == 'GLM53_KDA_BOUNDARY_REPLAY_ROOT_ACTUAL_V1'
         and isinstance(packet['checks'], dict) and packet['checks']
         and all(v is True for v in packet['checks'].values()), 'ROOT_COMPLETED_REPLAY_AUDIT')
    need(('run' not in packet or packet['run'] == str(run))
         and ('fixture' not in packet or packet['fixture'] == str(fixture)), 'ROOT_RUN_FIXTURE_BINDING')
    manifest_ref = packet['bound_manifest']
    need(manifest_ref == dict(path=str(fixture / 'manifest.json'), sha256=manifest_pin), 'ROOT_MANIFEST_BINDING')
    pinned_json(manifest_ref)
    parent_ref = packet['parent_result']
    outer_ref = packet['outer_result']
    closure_ref = packet['independent_closure']
    terminal_ref = packet['actual_tool_terminal']
    parent, outer, closure, terminal = map(pinned_json, (parent_ref, outer_ref, closure_ref, terminal_ref))
    chunks_ref = packet['actual_tool_chunks']
    chunks = pinned_json(chunks_ref)
    need(parent_ref['path'] == str(run / 'parent-result.json'), 'PARENT_PATH_BINDING')
    need(type(parent['exit']) is int and parent['exit'] == 0 and parent['failures'] == []
         and set(parent['checks']) == {'unchanged_four_pid_birth_boots', 'exact_chat42', 'owned_cleanup_zero',
                                     'complete_raw_collection_without_numerical_pass'}
         and all(v is True for v in parent['checks'].values()) and parent['service_changed'] is False
         and parent['caller_lock_required_until_return'] is True, 'PARENT_COMPLETE_HEALTH_RAW_COLLECTION')
    zero = lambda row: row['status'] == 'PASS' and row['remaining_owned_descendants'] == []
    need(outer['status'] == 'COMPLETE_INDEPENDENT_COMPONENTS' and outer['failures'] == []
         and outer['fd_closed_after_cleanup'] is True and zero(outer['cleanup']['aggregate'])
         and outer['cleanup']['aggregate']['anchor_reservation_claim'] == 'NOT_ASSERTED'
         and outer['cleanup']['lease']['same_open_description_EX'] is True
         and outer['cleanup']['lease']['separate_shared_and_exclusive_opens_blocked'] is True,
         'OUTER_COMPLETE_OWNED_ZERO_EX_CLOSED')
    need(isinstance(closure['checks'], dict) and closure['checks'] and all(v is True for v in closure['checks'].values())
         and type(closure['actual_tool_session']) is int and closure['actual_tool_session'] == packet['actual_tool_session']
         and type(closure.get('actual_exit_code', closure.get('actual_tool_exit'))) is int
         and closure.get('actual_exit_code', closure.get('actual_tool_exit')) == 0, 'INDEPENDENT_CLOSURE_COMPLETE')
    observation = actual_terminal(packet, terminal, chunks, outer)
    evidence = closure['evidence_file_sha256']
    need(isinstance(evidence, dict) and evidence and all(isinstance(p, str) and Path(p).is_absolute()
         and isinstance(h, str) and re.fullmatch('[0-9a-f]{64}', h) for p, h in evidence.items()), 'INDEPENDENT_EVIDENCE_INVENTORY')
    for p, h in evidence.items():
        need(file_sha(p) == h, 'COMPLETED_EVIDENCE_CHANGED')
    if 'evidence_file_sha256' in packet:
        need(packet['evidence_file_sha256'] == evidence, 'ROOT_CLOSURE_INVENTORY_MATCH')
    # The root's independently audited certificates are hash-bound and retained,
    # not replaced by a new absence assertion or a new controller receipt.
    data = run / 'remote-evidence'
    needed = [fixture / 'manifest.json', run / 'parent-result.json', run / 'remote-result.json',
              run / 'before.json', run / 'after.json', run / 'after-chat.json', run / 'production-chat.json',
              run / 'idle-after-chat.json', data / 'fetch-manifest.json', data / 'gpu.json']
    needed.extend(data / f'rank-{r}' / n for r in range(4) for n in ('report.json', 'replay.bin'))
    need(all(evidence.get(str(p)) == file_sha(p) for p in needed), 'FULL_SOURCE_RAW_HEALTH_INVENTORY_COVERAGE')
    remote = json.loads((run / 'remote-result.json').read_bytes())
    need(type(remote['fixture_exit']) is int and remote['fixture_exit'] == 0
         and remote['execution_status'] == 'COMPLETED' and zero(remote['cleanup']), 'REMOTE_COMPLETED_ZERO')
    before = json.loads((run / 'before.json').read_bytes())
    need(set(before) == {'strix-1', 'strix-2', 'strix-3', 'strix-4'}, 'FOUR_PRODUCTION_IDENTITIES')
    for row in before.values():
        need(type(row['pid']) is int and row['pid'] > 1 and type(row['birth']) is int and row['birth'] > 0
             and isinstance(row['boot'], str) and re.fullmatch('[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12}', row['boot'])
             and not any(Path(d['path']).name == '99-glm53.conf' for d in row['dropins']), 'PRODUCTION_BOOT_BIRTH_DROPINS')
    need(all(json.loads((run / n).read_bytes()) == before for n in ('after.json', 'after-chat.json')), 'PRODUCTION_IDENTITIES_UNCHANGED')
    choices = json.loads((run / 'production-chat.json').read_bytes())['choices']
    need(len(choices) == 1 and choices[0]['message']['content'] == '42' and choices[0]['finish_reason'] == 'stop', 'EXACT42_STOP')
    # The historical parent itself attests four idle keys. The root closure must
    # preserve its separately saved seven-key gate; do not relabel the parent.
    rows = json.loads((run / 'idle-after-chat.json').read_bytes())['loads']
    keys = ('num_running_reqs', 'num_waiting_reqs', 'num_waiting_uncached_tokens', 'num_used_tokens',
            'num_total_tokens', 'num_active_tokens', 'num_prealloc_ready_tokens')
    need(isinstance(rows, list) and rows and all(type(r.get(k)) is int and r[k] == 0 for r in rows for k in keys), 'SEVEN_INTEGER_ZERO_IDLE')
    need(len(outer['results']) == 1 and outer['results'][0]['out'] == str(run)
         and type(outer['results'][0]['component_exit']) is int and outer['results'][0]['component_exit'] == 0
         and outer['results'][0]['parent_result_sha256'] == file_sha(run / 'parent-result.json')
         and outer['results'][0]['remote_result_sha256'] == file_sha(run / 'remote-result.json')
         and outer['results'][0]['gpu_result_sha256'] == file_sha(data / 'gpu.json'), 'OUTER_COMPONENT_RESULT_BINDING')
    refs = dict(packet=packet_ref, manifest=manifest_ref, parent=parent_ref, outer=outer_ref, closure=closure_ref,
                terminal=terminal_ref, chunks=chunks_ref)
    return dict(actual_observation=observation, refs=refs, original_checks=packet['checks'],
                original_parent_checks=parent['checks'], original_outer_cleanup=outer['cleanup'],
                evidence_file_sha256=evidence, claims='Completed collection/restoration, not numerical PASS')


def blob(raw, dtype, shape):
    need(dtype in SIZES and isinstance(shape, list) and shape and all(type(v) is int and v > 0 for v in shape)
         and len(raw) == math.prod(shape) * SIZES[dtype], 'NUMERIC_DTYPE_SHAPE_BYTES')
    return dict(raw=raw, dtype=dtype, shape=shape, sha256=sha(raw))


def captured(field):
    return blob(field['raw'], field['meta']['dtype'], field['meta']['shape'])


def words(value):
    need(sys.byteorder == 'little', 'LITTLE_ENDIAN_ANALYSIS_REQUIRED')
    result = array({2: 'H', 4: 'I', 8: 'Q'}[SIZES[value['dtype']]])
    result.frombytes(value['raw'])
    return result


def decoded(value, w):
    global _bf16
    if value['dtype'] == 'torch.bfloat16':
        if _bf16 is None:
            _bf16 = [struct.unpack('<f', struct.pack('<I', i << 16))[0] for i in range(65536)]
        return [_bf16[i] for i in w]
    result = array('f' if value['dtype'] == 'torch.float32' else 'd')
    result.frombytes(value['raw'])
    return result


def number(value):
    return value if value is None or math.isfinite(value) else ('NaN' if math.isnan(value) else '+Infinity' if value > 0 else '-Infinity')


def compare(a, b, *, positions=False):
    """Independent serial FP64 error sums; no tolerance or numerical PASS."""
    need(a['shape'] == b['shape'], 'COMPARISON_SHAPE')
    aw, bw = words(a), words(b)
    av, bv = decoded(a, aw), decoded(b, bw)
    same = a['dtype'] == b['dtype']
    temporal = 253 if positions else 1
    need(not positions or math.prod(a['shape']) % 253 == 0, '253_POSITION_EXTENT')
    width = len(aw) // temporal
    fields = ('reference_nan', 'candidate_nan', 'reference_positive_infinity', 'candidate_positive_infinity',
              'reference_negative_infinity', 'candidate_negative_infinity', 'reference_positive_zero',
              'candidate_positive_zero', 'reference_negative_zero', 'candidate_negative_zero',
              'nan_position_differences', 'nonfinite_class_differences', 'signed_zero_differences', 'numeric_differing', 'finite_pairs')
    totals = {k: 0 for k in fields}
    totals.update(bits_differing=0 if same else None, nan_payload_or_sign_differing=0 if same else None,
                  nonfinite_bits_differing=0 if same else None,
                  finite_max_abs_delta=None, squared=0., reference_norm=0., first_bits_difference=None,
                  first_numeric_difference=None, finite_steps_max=None)
    rows = []
    for row in range(temporal):
        counts = {k: 0 for k in fields}
        bits = npayload = nonfinite_bits = 0
        peak = squared = norm = 0.
        first_bits = first_numeric = steps_max = None
        for i in range(row * width, (row + 1) * width):
            x, y, u, v = av[i], bv[i], aw[i], bw[i]
            xn, yn = math.isnan(x), math.isnan(y)
            xf, yf = math.isfinite(x), math.isfinite(y)
            xs, ys = bool(u >> (SIZES[a['dtype']] * 8 - 1)), bool(v >> (SIZES[b['dtype']] * 8 - 1))
            counts['reference_nan'] += xn; counts['candidate_nan'] += yn
            counts['reference_positive_infinity'] += x == math.inf; counts['candidate_positive_infinity'] += y == math.inf
            counts['reference_negative_infinity'] += x == -math.inf; counts['candidate_negative_infinity'] += y == -math.inf
            counts['reference_positive_zero'] += x == 0 and not xs; counts['candidate_positive_zero'] += y == 0 and not ys
            counts['reference_negative_zero'] += x == 0 and xs; counts['candidate_negative_zero'] += y == 0 and ys
            counts['nan_position_differences'] += xn != yn
            counts['nonfinite_class_differences'] += xf != yf or not xf and not yf and not (xn and yn) and x != y
            counts['signed_zero_differences'] += x == 0 and y == 0 and xs != ys
            differing = (x != y) and not (xn and yn)
            counts['numeric_differing'] += differing
            if differing and first_numeric is None: first_numeric = i
            if same and u != v:
                bits += 1
                if first_bits is None: first_bits = i
                npayload += xn and yn
                nonfinite_bits += not xf or not yf
            if xf and yf:
                counts['finite_pairs'] += 1
                d = y - x; peak = max(peak, abs(d)); squared += d * d; norm += x * x
                if same:
                    mask = 1 << (SIZES[a['dtype']] * 8 - 1)
                    ordered = lambda z: mask - (z & (mask - 1)) if z & mask else mask + z
                    steps = abs(ordered(u) - ordered(v))
                    steps_max = steps if steps_max is None else max(steps_max, steps)
        for k in fields: totals[k] += counts[k]
        if same:
            totals['bits_differing'] += bits; totals['nan_payload_or_sign_differing'] += npayload
            totals['nonfinite_bits_differing'] += nonfinite_bits
            if totals['first_bits_difference'] is None: totals['first_bits_difference'] = first_bits
        if totals['first_numeric_difference'] is None: totals['first_numeric_difference'] = first_numeric
        if counts['finite_pairs']:
            totals['finite_max_abs_delta'] = peak if totals['finite_max_abs_delta'] is None else max(totals['finite_max_abs_delta'], peak)
        totals['squared'] += squared; totals['reference_norm'] += norm
        if steps_max is not None: totals['finite_steps_max'] = steps_max if totals['finite_steps_max'] is None else max(totals['finite_steps_max'], steps_max)
        if positions:
            rows.append(dict(position=1024 + row, bits_differing=bits if same else None,
                numeric_differing=counts['numeric_differing'], finite_pairs=counts['finite_pairs'],
                nonfinite_pairs=width-counts['finite_pairs'], nan_position_differences=counts['nan_position_differences'],
                nan_payload_or_sign_differing=npayload if same else None, signed_zero_differences=counts['signed_zero_differences'],
                first_bits_difference_in_row=None if first_bits is None else first_bits-row*width,
                first_numeric_difference_in_row=None if first_numeric is None else first_numeric-row*width,
                finite_max_abs_delta=number(peak) if counts['finite_pairs'] else None,
                finite_rms_delta=number(math.sqrt(squared/counts['finite_pairs'])) if counts['finite_pairs'] else None,
                finite_relative_l2_delta=number(math.sqrt(squared/norm)) if norm else (0. if not squared and counts['finite_pairs'] else None)))
    squared = totals.pop('squared'); norm = totals.pop('reference_norm'); n = totals['finite_pairs']
    for key in ('first_bits_difference', 'first_numeric_difference'):
        index = totals[key]
        totals[key] = None if index is None else dict(flat_index=index,
            suffix_row=index//width if positions else None, position=1024+index//width if positions else None,
            element_in_row=index%width if positions else None)
    totals.update(elements=len(aw), shape=a['shape'], reference_dtype=a['dtype'], candidate_dtype=b['dtype'],
        reference_sha256=a['sha256'], candidate_sha256=b['sha256'], bits_exact=(a['raw']==b['raw']) if same else None,
        numeric_equal_ignoring_both_nan_payloads_and_zero_sign=totals['numeric_differing']==0 and totals['nan_position_differences']==0,
        finite_max_abs_delta=number(totals['finite_max_abs_delta']),
        finite_rms_delta=number(math.sqrt(squared/n)) if n else None,
        finite_relative_l2_delta=number(math.sqrt(squared/norm)) if norm else (0. if n and not squared else None),
        assessment='RAW_DIFFERENCES_WITHOUT_NUMERICAL_PASS', summation='Independent CPU serial FP64 finite-pair sums; not bit-identical to GPU reductions')
    return dict(full=totals, positions=rows) if positions else totals


def snapshot(raw, record):
    start, n = record['offset'], record['bytes']
    need(type(start) is int and start >= 0 and type(n) is int and n > 0 and start+n <= len(raw), 'SNAPSHOT_RAW_EXTENT')
    value = raw[start:start+n]
    need(sha(value) == record['sha256'], 'SNAPSHOT_HASH')
    return blob(value, record['dtype'], record['shape'])


def reshape(value, shape):
    return blob(value['raw'], value['dtype'], shape)


def packed_compare(reference, candidate, peers, *, axis):
    """Use the same numerical math, with actual semantic peer/row labels."""
    need(reference['shape'] == candidate['shape'] and axis in (0, 1), 'PACKED_COMPARISON_SHAPE')
    shape = reference['shape']
    need(axis < len(shape) and math.prod(shape[:axis]) == 1, 'PACKED_TEMPORAL_AXIS')
    tokens = shape[axis]
    cursor = 0
    labels = []
    for peer in peers:
        start, end = peer['range']
        need(type(start) is int and type(end) is int and 0 <= start < end
             and peer['row_start'] == cursor and peer['extend'] == end-start,
             'PACKED_CONTIGUOUS_PEER_ROWS')
        labels.extend(dict(peer=peer['peer'], rid_sha256=peer['rid_sha256'], position=p) for p in range(start, end))
        cursor += end-start
    need(cursor == tokens, 'PACKED_COMPLETE_PEER_ROW_LABELS')
    result = compare(reference, candidate)
    width = math.prod(shape[axis+1:])
    row_shape = list(shape)
    row_shape[axis] = 1
    rows = []
    retained = ('bits_differing', 'numeric_differing', 'finite_pairs', 'nan_position_differences',
                'nan_payload_or_sign_differing', 'nonfinite_bits_differing', 'nonfinite_class_differences',
                'signed_zero_differences', 'finite_max_abs_delta', 'finite_rms_delta',
                'finite_relative_l2_delta', 'finite_steps_max', 'first_bits_difference', 'first_numeric_difference')
    for row, label in enumerate(labels):
        values = []
        for value in (reference, candidate):
            size = width*SIZES[value['dtype']]
            values.append(blob(value['raw'][row*size:(row+1)*size], value['dtype'], row_shape))
        metrics = compare(*values)
        rows.append(dict(**label, packed_row=row, **{k:metrics[k] for k in retained}))
    return dict(full=result, positions=rows)


def packed_rank_analysis(raw, report, data, component, capture_plan, *, reader=None):
    """Optional packed frontend; the caller must first qualify capture/closure."""
    need(capture_plan.get('schema') == PACKED_CAPTURE_SCHEMA, 'PACKED_CAPTURE_PLAN_REQUIRED')
    inputs = component.packed_replay_inputs(data, capture_plan, reader=reader)
    specs = component.packed_snapshot_spec(capture_plan, data, reader=reader)
    need(report['schema'] == component.PACKED_REPLAY_SCHEMA
         and report['status'] == component.PACKED_COMPLETE_STATUS
         and type(report['rank']) is int and report['rank'] == data['rank']
         and report['capture_identity'] == data['identity'] and report['capture_summary'] == data['summary'],
         'PACKED_COMPLETE_BOUND_RANK_REPORT')
    receipt = report['snapshots']
    need(receipt['file'] == 'replay.bin' and type(receipt['bytes']) is int and receipt['bytes'] == len(raw)
         and receipt['maximum_bytes'] == component.RAW_LIMIT and 0 < len(raw) <= component.RAW_LIMIT
         and receipt['sha256'] == sha(raw) and len(receipt['inventory']) == len(specs),
         'PACKED_COMPLETE_RAW_SNAPSHOT_INVENTORY')
    values = {}; offset = 0
    for record, expected in zip(receipt['inventory'], specs, strict=True):
        need(set(record) == set(expected)|{'rank','offset','sha256'}
             and {k:record[k] for k in expected} == expected
             and type(record['rank']) is int and record['rank'] == data['rank']
             and type(record['offset']) is int and record['offset'] == offset
             and type(expected['bytes']) is int and expected['bytes'] > 0,
             'PACKED_DYNAMIC_SNAPSHOT_SPEC_AND_ORDER')
        need(expected['key'] not in values, 'PACKED_UNIQUE_SNAPSHOT_KEYS')
        values[expected['key']] = snapshot(raw, record)
        offset += expected['bytes']
    need(offset == len(raw), 'PACKED_NO_UNREFERENCED_RAW_BYTES')

    def get(**selector):
        found = [s for s in specs if all(s[k] == v for k,v in selector.items())]
        need(len(found) == 1, 'PACKED_UNIQUE_SEMANTIC_SNAPSHOT_REFERENCE')
        return values[found[0]['key']]

    packets = data['packets']; captured_rows = []; prior = {}
    for (case, range_), entry in inputs.items():
        context = entry['context']; peers = context['peers']; initial = packets[case,range_,'initial']
        final = packets[case,range_,'final']; originals = {
            'conv':captured(packets[case,range_,'conv_output']['fields']['conv_output']),
            'core':captured(packets[case,range_,'core']['fields']['core'])}
        for repetition in range(2):
            selector = dict(scope='captured_invocation', case=case, range=list(range_),
                            invocation=context['invocation'], repetition=repetition)
            current = {lane:get(**selector,lane=lane,field='output') for lane in ('conv','core')}
            row = dict(case=case,range=list(range_),invocation=context['invocation'],repetition=repetition,
                context=context,own_initial={name:dict(sha256=sha(f['raw']),metadata=f['meta']) for name,f in initial['fields'].items()},
                conv_vs_captured=packed_compare(originals['conv'],current['conv'],peers,axis=0),
                core_vs_captured=packed_compare(originals['core'],current['core'],peers,axis=1),all_peer_final=[])
            for peer in peers:
                index = peer['peer']; state = get(**selector,lane='core',field='state_'+str(index))
                history = get(**selector,lane='conv',field='history_'+str(index))
                current['state_'+str(index)] = state; current['history_'+str(index)] = history
                row['all_peer_final'].append(dict(peer=peer,
                    state_vs_captured=compare(captured(final['fields']['state_'+str(index)]),state),
                    history_vs_captured=compare(captured(final['fields']['history_'+str(index)]),history)))
            if repetition:
                row['repeats'] = {name:(packed_compare(prior[case,range_][name],value,peers,axis=0 if name=='conv' else 1)
                    if name in ('conv','core') else compare(prior[case,range_][name],value)) for name,value in current.items()}
            captured_rows.append(row); prior[case,range_] = current

    phase = {c['phase']:c for c in capture_plan['cases']}; controlled = []; previous = {}
    for label in ('A-concat-own-initial','B-whole-own-initial'):
        case = phase[label[0]]; selected = [packets[case['label'],tuple(r),'projection']['peer'] for r in case['ranges']]
        peer = dict(selected[0],row_start=0,extend=797,range=[3072,3869])
        for repetition in range(2):
            selector = dict(scope='identical_target',cohort=label,repetition=repetition)
            current = {lane:{field:get(**selector,lane=lane,field=field) for field in
                        ('conv_output','core_output','final_state','final_history')} for lane in ('whole','split')}
            carry = {field:get(**selector,lane='split',field='carry_'+field) for field in ('state','history')}
            current['split'].update({'carry_'+field:value for field,value in carry.items()})
            compare_field = lambda left,right,field: (packed_compare(left,right,[peer],axis=0 if field=='conv_output' else 1)
                if field in ('conv_output','core_output') else compare(left,right))
            initial = packets[case['label'],tuple(case['ranges'][0]),'initial']['fields']
            selected_index = selected[0]['peer']
            row = dict(cohort=label,repetition=repetition,semantic_range=[3072,3869],split_ranges=[[3072,3328],[3328,3869]],
                declared_initial_source={field:dict(sha256=sha(initial[field+'_'+str(selected_index)]['raw']),
                    metadata=initial[field+'_'+str(selected_index)]['meta']) for field in ('state','history')},
                whole_vs_split={field:compare_field(current['whole'][field],current['split'][field],field) for field in current['whole']},
                carried_target={field:dict(dtype=value['dtype'],shape=value['shape'],bytes=len(value['raw']),sha256=value['sha256'])
                    for field,value in carry.items()},
                carried_target_scope='Raw split-boundary snapshots; continuity requires pinned native argument/seed receipts, not a self-equality assertion.')
            if case['phase']=='A':
                boundary = packets[case['label'],tuple(case['ranges'][0]),'final']['fields']
                row['isolated_carry_vs_captured_packed_A1_final']={field:compare(
                    captured(boundary[field+'_'+str(selected_index)]),get(**selector,lane='split',field='carry_'+field))
                    for field in ('state','history')}
            if repetition:
                row['repeats']={lane:{field:compare_field(previous[label][lane][field],value,field)
                    for field,value in fields.items()} for lane,fields in current.items()}
            controlled.append(row); previous[label]=current
    return dict(rank=data['rank'],capture_identity=data['identity'],capture_summary=data['summary'],snapshots=receipt,
        captured_invocations=captured_rows,identical_target_controls=controlled,
        scope='Every captured packed invocation uses its own initial state/history; identical target controls are separate declared isolated797 whole/split lanes.',
        numerical_pass=False,model_quality='UNASSESSED',causal_attribution='UNASSIGNED',timing='NOT_COLLECTED')


def rank_analysis(raw, report, data, component):
    get = lambda ref: snapshot(raw, ref)
    packets = data['packets']
    original = {}
    for case in component.TARGETS:
        original[case] = dict(
            conv=captured(packets[case,'conv_output']['fields']['conv_output']),
            core=reshape(captured(packets[case,'core']['fields']['core']),[1,253,16,128]),
            history=captured(packets[case,'initial']['fields']['history']),
            state=captured(packets[case,'initial']['fields']['state']))
        field = packets[case,'projection']['fields']['qkv']
        original[case]['exact_final_history_window'] = blob(field['raw'][-3*6144*2:],'torch.bfloat16',[1,3,6144])
    conv=[]
    previous={}
    for row in report['matched_conv']:
        case,rep=row['case'],row['repetition']
        values={lane:{f:get(ref) for f,ref in refs.items()} for lane,refs in row['snapshots'].items()}
        out=dict(case=case,repetition=rep,
            whole_vs_captured=compare(original[case]['conv'],values['whole']['output'],positions=True),
            update_vs_captured=compare(original[case]['conv'],values['update']['output'],positions=True),
            whole_vs_update={f:compare(values['whole'][f],values['update'][f],positions=f=='output') for f in ('output','history')},
            final_history_vs_exact_raw_window={lane:compare(original[case]['exact_final_history_window'],v['history']) for lane,v in values.items()},
            producer_metrics={k:v for k,v in row.items() if k not in ('snapshots','case','repetition')})
        if rep:
            out['repeats']={lane:{f:compare(previous[case][lane][f],v[f],positions=f=='output') for f in ('output','history')} for lane,v in values.items()}
        conv.append(out);previous[case]=values
    reference={r['cohort']:{f:get(ref) for f,ref in r['snapshots'].items()} for r in report['reference_snapshots']}
    recurrent=[];first={};previous={}
    for row in report['recurrence']:
        cohort=row['cohort'];name,rep=cohort['label'],row['repetition']
        values={lane:{f:get(ref) for f,ref in refs.items()} for lane,refs in row['snapshots'].items()}
        out=dict(cohort=cohort,repetition=rep,order=row['order'],
            extend_vs_generic={f:compare(values['extend'][f],values['generic'][f],positions=f=='output') for f in ('output','state')},
            outputs_vs_FP64={lane:compare(reference[name]['output'],v['output'],positions=True) for lane,v in values.items()},
            states_vs_FP64={lane:compare(reference[name]['state'],v['state']) for lane,v in values.items()},
            generic_prefix_states_vs_FP64=dict(scope='PRODUCER_METRICS_ONLY; raw prefix64/128/192 arrays not archived',
                observations=row['generic_prefix_states_vs_FP64'],
                independently_recomputed_final253=compare(reference[name]['state'],values['generic']['state'])),
            arguments=row['arguments'],producer_metrics={k:v for k,v in row.items() if k not in ('snapshots','arguments','cohort','repetition','order')})
        need(set(row['generic_prefix_states_vs_FP64'])=={'64','128','192','253'}, 'FOUR_PRODUCER_PREFIX_METRICS')
        if cohort['operands']==cohort['state']:
            out['output_vs_captured_core']={lane:compare(original[cohort['operands']]['core'],v['output'],positions=True) for lane,v in values.items()}
        if rep:
            out['repeats']={lane:{f:compare(previous[name][lane][f],v[f],positions=f=='output') for f in ('output','state')} for lane,v in values.items()}
        else:
            first[name]=dict(**values,CPU_FP64=reference[name])
        recurrent.append(out);previous[name]=values
    contrasts=[]
    for left,right in component.contrasts():
        contrasts.append(dict(reference_cohort=left,candidate_cohort=right,first_repetition_only=True,
            fields={lane:{f:compare(first[left][lane][f],first[right][lane][f],positions=f=='output') for f in ('output','state')}
                    for lane in ('extend','generic','CPU_FP64')}))
    cold,packed=component.TARGETS[0],component.TARGETS[-1]
    return dict(rank=report['rank'],capture_identity=report['capture_identity'],snapshots=report['snapshots'],
        original_input_differences={f:compare(original[cold][f],original[packed][f],positions=f in ('conv','core'))
                                    for f in ('conv','core','state','history')},
        matched_conv=conv,recurrence=recurrent,cross_cohort_effects=contrasts,
        producer_cross_cohort_effects=report['cross_cohort_effects'],fusion_dispatch=report['fusion_dispatch'],memory=report['memory'],
        swap_interpretation=dict(
            state_change=[['matched-'+cold,'cold-operands-packed-state'],['packed-operands-cold-state','matched-'+packed]],
            operand_change=[['matched-'+cold,'packed-operands-cold-state'],['cold-operands-packed-state','matched-'+packed]],
            scope='Recurrence uses captured post-convolution QKV/gates/beta and cloned FP32 state. Conv/history effects are separate; this is not a recreation of other packed peers.'),
        original_final_state='NOT_CAPTURED; native final-state comparisons have no original-model final-state reference',
        numerical_pass=False,model_quality='UNASSESSED',causal_attribution='UNASSIGNED',timing='NOT_COLLECTED')


def assess(fixture, manifest_sha, run, completion_ref, *, packed_owned_sha256=None):
    fixture,run=plain(fixture),plain(run)
    need(isinstance(manifest_sha,str) and re.fullmatch('[0-9a-f]{64}',manifest_sha)
         and completion_ref is not None, 'UNBOUND_SAVED_ANALYSIS')
    need(packed_owned_sha256 is None or isinstance(packed_owned_sha256,str)
         and re.fullmatch('[0-9a-f]{64}',packed_owned_sha256),'PACKED_EXPLICIT_OWNED_SOURCE_PIN')
    need(file_sha(fixture/'manifest.json')==manifest_sha,'PRIVATE_MANIFEST_PIN')
    completed=complete(completion_ref,fixture,run,manifest_sha)
    manifest=json.loads((fixture/'manifest.json').read_bytes())
    packed = packed_owned_sha256 is not None
    owned_pin = packed_owned_sha256 if packed else OWNED_SHA
    need(isinstance(owned_pin,str) and re.fullmatch('[0-9a-f]{64}',owned_pin)
         and manifest['files']['owned.py']==owned_pin,'EXACT_REVIEWED_OWNED_VALIDATOR')
    owned=load(fixture/'owned.py','kda_saved_owned_analysis',owned_pin)
    plan=json.loads((fixture/'plan.json').read_bytes())
    component,reader,values,parameters,provider=owned.verify(fixture,plan)
    data_root=run/'remote-evidence'
    fetch_pin=manifest['files']['fetch.py'];fetch=load(fixture/'fetch.py','kda_saved_fetch_validator',fetch_pin)
    fetch_kwargs={'raw_max':fetch.PACKED_RAW_MAX} if packed else {}
    fetch.checked_local(data_root,json.loads((data_root/'fetch-manifest.json').read_bytes()),**fetch_kwargs)
    raw_validation=owned.validate_output(data_root,component,plan,provider=provider,reader_report=values['reader_report'])
    ids=values['identities'];capture_plan=values['capture_plan'];reports=[]
    if packed:
        need(capture_plan.get('schema')==PACKED_CAPTURE_SCHEMA
             and values['reader_report']['schema']=='GLM53_KDA_PACKED_RANGE_SAVED_ANALYSIS_V1'
             and values['reader_report']['status']=='COMPLETE_PACKED_RANGE_COLLECTION_AND_EXACT_STATE_CHAIN'
             and values['reader_report']['collection_complete'] is True
             and values['reader_report']['required_state_chain_joins_exact'] is True
             and values['reader_report']['common_tp_cpu_packing_geometry'] is True,
             'PACKED_COMPLETE_CAPTURE_AND_STATE_CHAIN_REQUIRED')
    for rank in range(4):
        directory=data_root/f'rank-{rank}';report=json.loads((directory/'report.json').read_bytes())
        data=reader.read_rank(fixture/'capture'/owned.HOSTS[rank],capture_plan,rank,ids['ranks'][str(rank)])
        joined=reader.analyze_rank(data,capture_plan)
        need(joined['required_state_chain_joins_exact' if packed else 'lifecycle_joins_exact'] is True,'ORIGINAL_CAPTURE_JOIN_DRIFT')
        if packed:
            reports.append(packed_rank_analysis((directory/'replay.bin').read_bytes(),report,data,component,capture_plan,reader=reader))
        else:
            reports.append(rank_analysis((directory/'replay.bin').read_bytes(),report,data,component))
    if packed:
        return dict(schema=PACKED_SCHEMA,status='COMPLETE_PACKED_SAVED_NUMERICAL_DIAGNOSTIC_WITHOUT_NUMERICAL_PASS',
            completed=completed,fixture=str(fixture),manifest_sha256=manifest_sha,run=str(run),owned_source_sha256=owned_pin,
            runtime=plan['runtime'],expected_provider=provider,original_capture_refs=plan['bindings']['completed_capture'],
            parameter_source=component.source_plan()['parameter_source'],arithmetic_source_sha256=component.source_plan()['arithmetic_source_sha256'],
            input_validation='Independent producer identities and original strict packed reader rechecked before analysis; captured state-chain closure is separate from recurrence equivalence.',
            captured_range_analysis=values['reader_report'],raw_validation=raw_validation,ranks=reports,
            raw_snapshots=sum(len(r['snapshots']['inventory']) for r in reports),raw_bytes=sum(r['snapshots']['bytes'] for r in reports),
            numerical_pass=False,model_quality='UNASSESSED',causal_attribution='UNASSIGNED',timing='NOT_COLLECTED',
            model_loaded_parameter_identity='UNOBSERVED',model_BLAS_identity='UNOBSERVED',
            limits=['Full-peer replays reset from each invocation\'s own captured initial state/history.',
                    'Only the selected target has the required captured A1-final to A2-initial chain.',
                    'Whole797 versus carried256+541 is a separately declared identical-input isolated-target control.',
                    'Actual replay argument/parameter/provider qualification belongs to the pinned owned validator; original model dispatch remains separately scoped.',
                    'Every numeric/bit/nonfinite loss is retained; collection completion is not model quality, timing or causality PASS.'])
    return dict(schema=SCHEMA,status='COMPLETE_SAVED_NUMERICAL_DIAGNOSTIC_WITHOUT_NUMERICAL_PASS',
        completed=completed,fixture=str(fixture),manifest_sha256=manifest_sha,run=str(run),
        runtime=plan['runtime'],expected_provider=provider,original_capture_refs=plan['bindings']['completed_capture'],
        parameter_source=component.source_plan()['parameter_source'],arithmetic_source_sha256=component.source_plan()['arithmetic_source_sha256'],
        input_validation='Original strict reader re-executed; all104 lifecycle joins exact; joins alone are not recurrence equivalence',
        raw_validation=raw_validation,ranks=reports,
        raw_snapshots=368,raw_bytes=owned.RAW_TOTAL,numerical_pass=False,model_quality='UNASSESSED',causal_attribution='UNASSIGNED',
        model_loaded_parameter_identity='UNOBSERVED',model_BLAS_identity='UNOBSERVED',timing='NOT_COLLECTED',
        limits=['Raw prefix states64/128/192 absent; only producer metrics are retained for those prefixes',
                'Original suffix final state absent; original core outputs are available',
                'Other packed peer operands/states absent; isolated replay cannot prove full original packed execution equivalence',
                'Loaded helper provider is validated by existing reports; model loaded parameters/BLAS remain unobserved',
                'No tolerance, sampled law, adaptive-prefill quality or causality PASS follows from this diagnostic'])


def fresh_output(path, protected):
    p=plain(path)
    need(not p.exists() and all(not p.is_relative_to(plain(tree)) for tree in protected),'FRESH_OUTPUT_OUTSIDE_INPUTS')
    need(p.parent.is_dir(),'OUTPUT_PARENT_EXISTS')
    return p


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--fixture',type=Path);parser.add_argument('--manifest-sha256')
    parser.add_argument('--run',type=Path);parser.add_argument('--root-receipt',type=Path)
    parser.add_argument('--root-receipt-sha256');parser.add_argument('--out',type=Path)
    parser.add_argument('--packed-owned-sha256',help='Explicit pinned packed-capable owned validator; default remains historical V1')
    args=parser.parse_args()
    if not any((args.fixture,args.run,args.root_receipt,args.out,args.manifest_sha256,args.root_receipt_sha256,args.packed_owned_sha256)):
        print(json.dumps(dict(schema=SCHEMA,status='LOCAL_SOURCE_ONLY_UNBOUND',root_receipt=None,
            native_network_lease_actions=False,numerical_pass=False)));return 0
    need(all((args.fixture,args.manifest_sha256,args.run,args.root_receipt,args.root_receipt_sha256,args.out)), 'UNBOUND_SAVED_ANALYSIS')
    out=fresh_output(args.out,[args.fixture,args.run,HERE,HERE.parent/'glm53-kda-cache-boundary-reader-v1'])
    kwargs={} if args.packed_owned_sha256 is None else dict(packed_owned_sha256=args.packed_owned_sha256)
    value=assess(args.fixture,args.manifest_sha256,args.run,dict(path=str(plain(args.root_receipt)),sha256=args.root_receipt_sha256),**kwargs)
    raw=(json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False)+'\n').encode()
    need(len(raw)<=OUTPUT_LIMIT,'ANALYSIS_OUTPUT_BOUND')
    with out.open('xb') as f:f.write(raw);f.flush();os.fsync(f.fileno())
    print(json.dumps(dict(status=value['status'],output=dict(path=str(out),sha256=sha(raw)),numerical_pass=False)))
    return 0


if __name__=='__main__':raise SystemExit(main())
