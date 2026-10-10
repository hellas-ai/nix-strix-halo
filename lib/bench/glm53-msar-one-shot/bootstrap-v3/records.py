"""Exact native bench stdout schema. Unknown text is persisted only as hashes."""
import math

CASES = {'eager-variable-alias': 16, 'graph-7calls-3replays': 21, 'graph-8calls-4replays': 32}
SIZES = {8192, 16384, 32768, 65536}

def validate(row, rank, delayed):
    assert type(row) is dict and type(row.get('rank')) is int and row['rank'] == rank
    phase = row.get('phase')
    if phase == 'native_bits':
        assert set(row) == {'phase', 'rank', 'dtype', 'case', 'calls', 'bad_bytes'}
        assert row['dtype'] in ('bf16', 'f32') and row['case'] in CASES
        assert type(row['calls']) is int and row['calls'] == CASES[row['case']]
        assert type(row['bad_bytes']) is int and row['bad_bytes'] >= 0
    elif phase == 'timing':
        assert not delayed and set(row) == {'phase', 'rank', 'algorithm', 'dtype', 'bytes', 'iters',
            'event_p50_us', 'event_p99_us', 'eager_p50_us', 'graph_p50_us', 'graph_max_us'}
        assert row['algorithm'] in ('two-shot', 'one-shot') and row['dtype'] in ('bf16', 'f32')
        assert type(row['bytes']) is int and row['bytes'] in SIZES
        assert type(row['iters']) is int and row['iters'] == 1000
        for key in ('event_p50_us', 'event_p99_us', 'eager_p50_us', 'graph_p50_us', 'graph_max_us'):
            assert type(row[key]) in (int, float) and math.isfinite(row[key]) and row[key] >= 0
    else:
        assert phase == 'completed' and set(row) == {'phase', 'rank', 'native_bits_pass', 'timing'}
        assert row['native_bits_pass'] is True and row['timing'] is (not delayed)
    return row

def complete(rows, rank, delayed):
    for row in rows: validate(row, rank, delayed)
    bits = [r for r in rows if r['phase'] == 'native_bits']
    timings = [r for r in rows if r['phase'] == 'timing']
    finishes = [r for r in rows if r['phase'] == 'completed']
    assert len(bits) == 6 and {(r['dtype'], r['case']) for r in bits} == {
        (dtype, case) for dtype in ('bf16', 'f32') for case in CASES}
    assert all(r['bad_bytes'] == 0 for r in bits)
    assert len(finishes) == 1 and rows[-1] == finishes[0]
    expected = set() if delayed else {
        (alg, dtype, size) for alg in ('two-shot', 'one-shot') for dtype in ('bf16', 'f32') for size in SIZES}
    assert len(timings) == len(expected)
    assert {(r['algorithm'], r['dtype'], r['bytes']) for r in timings} == expected
    return {'native_calls': sum(r['calls'] for r in bits), 'timing_rows': len(timings), 'complete': True}
