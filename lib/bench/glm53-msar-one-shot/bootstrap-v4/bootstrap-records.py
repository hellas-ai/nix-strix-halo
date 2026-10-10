"""Strict typed CPU-bootstrap rows; this establishes no GPU/RDMA correctness."""
def integer(v, low, high): return type(v) is int and low <= v <= high

def validate(r, rank, delayed=False):
    assert not delayed and type(r) is dict and r.get('rank') == rank and type(r['rank']) is int
    assert integer(r['seq'], 0, 4095) and integer(r['instance'], -1, 1)
    assert integer(r['phase'], 1, 9) and integer(r['peer'], -1, 3)
    if r['event'] == 'step':
        assert set(r) == {'event','rank','seq','instance','phase','peer','edge','error_class','error_code','literal'}
        assert integer(r['edge'], 0, 4) and integer(r['error_class'], 0, 5)
        assert integer(r['error_code'], 0, 4096) and type(r['literal']) is int and r['literal'] in (0,1,2,3,4,90)
        if r['edge'] != 2: assert r['error_class'] == r['error_code'] == r['literal'] == 0
    elif r['event'] == 'poll':
        assert set(r) == {'event','rank','seq','instance','phase','peer','fd','rc','events','revents','errno'}
        assert integer(r['fd'], 0, 2**31-1) and integer(r['rc'], -1, 1) and r['rc'] != 0
        assert integer(r['events'], 0, 65535) and integer(r['revents'], 0, 65535)
        assert r['events'] & 4 and (r['rc'] < 0 or not r['revents'] & 4)
        assert integer(r['errno'], 0, 4096) and (r['rc'] < 0 or r['errno'] == 0)
    elif r['event'] == 'so_error':
        assert set(r) == {'event','rank','seq','instance','phase','peer','fd','rc','errno','valid','so_error'}
        assert integer(r['fd'],0,2**31-1) and integer(r['rc'],-1,0)
        assert integer(r['errno'],0,4096) and (r['rc']<0 or r['errno']==0)
        assert type(r['valid']) is bool and type(r['so_error']) is int
        assert (r['valid'] and r['rc']==0 and integer(r['so_error'],0,4096)) or (
            not r['valid'] and r['so_error']==-1)
    else:
        assert r['event'] == 'retry'
        assert set(r) == {'event','rank','seq','instance','phase','peer','stage','fd','rc','errno','domain','type','protocol'}
        assert type(r['stage']) is int and r['stage'] in (1,2)
        assert integer(r['errno'],0,4096) and (r['rc']<0 or r['errno']==0)
        if r['stage']==1:
            assert integer(r['fd'],0,2**31-1) and integer(r['rc'],-1,0)
            assert r['domain']==r['type']==r['protocol']==0
            assert all(type(r[k]) is int for k in ('domain','type','protocol'))
        else:
            assert type(r['fd']) is int and r['fd']==-1 and integer(r['rc'],-1,2**31-1)
            assert integer(r['domain'],0,65535) and integer(r['type'],0,2**31-1) and integer(r['protocol'],0,65535)
    return r

def complete(rows, rank, delayed=False):
    for row in rows: validate(row, rank, delayed)
    assert 35 <= len(rows) <= 4096 and {r['seq'] for r in rows} == set(range(len(rows)))
    main = sorted((r for r in rows if r['event']=='step'),key=lambda r:r['seq'])
    assert len(main)==35 and all(r['edge']!=2 for r in main)
    assert all(r['rc']==0 and r['valid'] for r in rows if r['event']=='so_error')
    assert all(r['rc']>=0 for r in rows if r['event']=='retry')
    expected = []
    for instance in (0,1): expected += [(instance,1,edge,-1) for edge in (0,1)]
    for instance in (0,1):
        for phase in (2,3): expected += [(instance,phase,edge,-1) for edge in (0,1)]
        expected += [(instance,4,0,-1)]
        for src in range(4):
            for dst in range(4):
                if src != dst:
                    if rank == src: expected += [(instance,4,3,dst)]
                    if rank == dst: expected += [(instance,4,4,src)]
        expected += [(instance,4,1,-1)]
        expected += [(instance,6,edge,-1) for edge in (0,1)]
    expected += [(-1,7,edge,-1) for edge in (0,1)] + [(-1,8,1,-1)]
    assert [(r['instance'],r['phase'],r['edge'],r['peer']) for r in main] == expected
    return {'two_bootstrap_instances': True, 'diagnostic_counts': {n:sum(r['event']==n for r in rows) for n in ('poll','so_error','retry')}, 'allgather_payloads_exact': True,
        'directed_send_receive_pairs_per_instance': 12, 'gpu_rdma_correctness': 'UNASSESSED'}
