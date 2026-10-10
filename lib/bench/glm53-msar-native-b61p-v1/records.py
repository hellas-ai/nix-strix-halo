"""Exact paired native stdout schema; unknown output remains hash-only."""
import math
LIBRARY_SHA = '1766e76e9ceed8d7a2df97d8c1f8b5edd4d738b05951fe9d860dab25e8d49b30'

CASES = {'eager-variable-alias': 16, 'graph-7calls-3replays': 21, 'graph-8calls-4replays': 32,
         'eager-hidden6144-both-alias': 8, 'graph-hidden6144-7calls-3replays': 21,
         'graph-hidden6144-8calls-4replays': 32}
SIZES = {dtype: {8192,16384,32768,65536} | {6144*rows*width for rows in range(1,5)}
         for dtype,width in (('bf16',2),('f32',4))}
AFFINITY = {'phase','rank','pid','point','sample','bytes','assignment','baseline_tid','candidate_tid',
            'baseline_birth','candidate_birth','baseline_cpu','candidate_cpu','package0','package1',
            'core0','core1','other_threads_checked','allowed_cpus','reserved_cpus','main_cpus'}

def validate(row, rank, delayed):
    assert type(row) is dict and type(row.get('rank')) is int and row['rank'] == rank
    phase = row.get('phase')
    if phase == 'environment':
        assert set(row) == {'phase','rank','requested_ib_tc','baseline_ib_tc','candidate_ib_tc',
                           'baseline_library_path_match','candidate_library_path_match','expected_library_sha256'}
        assert all(type(row[k]) is int and row[k] == 106 for k in ('requested_ib_tc','baseline_ib_tc','candidate_ib_tc'))
        assert row['baseline_library_path_match'] is True and row['candidate_library_path_match'] is True
        assert row['expected_library_sha256'] == LIBRARY_SHA
    elif phase == 'native_bits':
        assert set(row) == {'phase','rank','dtype','case','calls','bad_bytes'}
        assert row['dtype'] in SIZES and row['case'] in CASES
        assert type(row['calls']) is int and row['calls'] == CASES[row['case']]
        assert type(row['bad_bytes']) is int and row['bad_bytes'] >= 0
    elif phase == 'timing':
        assert not delayed and set(row) == {'phase','rank','algorithm','dtype','bytes','iters','sample','core_assignment',
            'event_p50_us','event_p99_us','eager_p50_us','graph_p50_us','graph_max_us'}
        assert row['algorithm'] in ('two-shot','one-shot') and row['dtype'] in SIZES
        assert type(row['bytes']) is int and row['bytes'] in SIZES[row['dtype']]
        assert type(row['iters']) is int and row['iters'] == 1000
        assert type(row['sample']) is int and row['sample'] in (0,1)
        assert type(row['core_assignment']) is int and row['core_assignment'] == row['sample']
        for k in ('event_p50_us','event_p99_us','eager_p50_us','graph_p50_us','graph_max_us'):
            assert type(row[k]) in (int,float) and math.isfinite(row[k]) and row[k] >= 0
    elif phase == 'affinity':
        assert set(row) == AFFINITY and row['point'] in ('setup','timing','final')
        for k in ('pid','baseline_tid','candidate_tid','baseline_birth','candidate_birth','other_threads_checked'):
            assert type(row[k]) is int and row[k] > 0
        assert len({row['pid'],row['baseline_tid'],row['candidate_tid']}) == 3
        for k in ('baseline_cpu','candidate_cpu','package0','package1','core0','core1'):
            assert type(row[k]) is int and row[k] >= 0
        assert (row['package0'],row['core0']) != (row['package1'],row['core1'])
        assert row['baseline_cpu'] != row['candidate_cpu']
        for k in ('allowed_cpus','reserved_cpus','main_cpus'):
            assert type(row[k]) is list and row[k] and all(type(v) is int and v >= 0 for v in row[k])
            assert row[k] == sorted(set(row[k]))
        assert {row['baseline_cpu'],row['candidate_cpu']} <= set(row['reserved_cpus']) & set(row['allowed_cpus'])
        assert set(row['main_cpus']) <= set(row['allowed_cpus']) - set(row['reserved_cpus'])
        assert type(row['assignment']) is int and row['assignment'] in (0,1)
        assert type(row['sample']) is int and type(row['bytes']) is int
        if row['point'] == 'timing':
            assert not delayed and row['sample'] in range(4) and row['bytes'] in SIZES['bf16'] | SIZES['f32']
            assert row['assignment'] == row['sample']//2
        else: assert row['sample'] == -1 and row['bytes'] == 0
    else:
        assert phase == 'completed' and set(row) == {'phase','rank','native_bits_pass','timing'}
        assert row['native_bits_pass'] is True and row['timing'] is (not delayed)
    return row

def complete(rows, rank, delayed):
    for row in rows: validate(row,rank,delayed)
    bits = [r for r in rows if r['phase']=='native_bits']
    timings = [r for r in rows if r['phase']=='timing']
    places = [r for r in rows if r['phase']=='affinity']
    assert len(bits)==12 and {(r['dtype'],r['case']) for r in bits} == {(d,c) for d in SIZES for c in CASES}
    assert all(r['bad_bytes']==0 for r in bits)
    assert rows[0]['phase']=='environment' and sum(r['phase']=='environment' for r in rows)==1
    assert rows[1]['phase']=='affinity' and rows[1]['point']=='setup'
    assert rows[-2]['phase']=='affinity' and rows[-2]['point']=='final'
    assert rows[-1]['phase']=='completed' and sum(r['phase']=='completed' for r in rows)==1
    first=places[0]
    stable=('pid','baseline_tid','candidate_tid','baseline_birth','candidate_birth','package0','package1','core0','core1',
            'allowed_cpus','reserved_cpus','main_cpus')
    for p in places:
        assert all(p[k]==first[k] for k in stable)
        expected_cpus=(first['baseline_cpu'],first['candidate_cpu'])
        if p['assignment']: expected_cpus=expected_cpus[::-1]
        assert (p['baseline_cpu'],p['candidate_cpu'])==expected_cpus
    expected=[]
    if not delayed:
        for dtype in ('bf16','f32'):
            for size in sorted(SIZES[dtype]):
                expected.extend((algorithm,dtype,size,sample) for algorithm,sample in
                    (('two-shot',0),('one-shot',0),('one-shot',1),('two-shot',1)))
    assert [(r['algorithm'],r['dtype'],r['bytes'],r['sample']) for r in timings]==expected
    assert len(places)==len(expected)+2
    position=0
    for i,row in enumerate(rows):
        if row['phase']!='timing': continue
        prior=rows[i-1];assert prior['phase']=='affinity' and prior['point']=='timing'
        assert prior['sample']==position%4 and prior['bytes']==row['bytes']
        assert prior['assignment']==row['core_assignment'];position+=1
    assert len(timings)==(0 if delayed else 64)
    return {'native_calls':sum(r['calls'] for r in bits),'timing_rows':len(timings),
            'affinity_attestations':len(places),'ABBA_core_swap_attested':not delayed,
            'complete':True,'ib_traffic_class':106,'loaded_env_library_path_attested':True,
            'on_wire_traffic_class':'UNASSESSED','model_equivalence':'UNASSESSED'}
