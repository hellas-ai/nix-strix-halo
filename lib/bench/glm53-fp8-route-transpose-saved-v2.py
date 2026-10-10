#!/usr/bin/env python3
"""Local saved-only completion audit; never invokes a fixture, lease or device."""
import argparse, hashlib, importlib.util, json, math, re, statistics, sys
from pathlib import Path
from unittest.mock import patch
sys.dont_write_bytecode=True
G=Path('/mnt/Home/src/nixos-config/artifacts/glm53-campaign')
A=G/'runs/codex-fp8-route-transpose-restored-v2'
F=G/'prefill/codex/fp8-route-transpose-graph-fixture-v1'
PINS={'gpu.json':'da85815b8848955bc027e87c5f1aa560cd5ab8f03144db6c797aba08025d73ee',
      'parent-result.json':'630de994e82fc278bb158598ceba25f19c0e52a6d83677bfd226e8ba2565b2f7',
      'remote-result.json':'655355a6e042d5c1850dc2b482a75e08f7a2a43665ecc7da53d9094c6f1053ca'}
MANIFEST='b954155bd0d77764614c968b5d1a0c8ffc1206544d39a10baf0a09370da61e3f'
IDLE=('num_running_reqs','num_waiting_reqs','num_waiting_uncached_tokens','num_used_tokens',
      'num_total_tokens','num_active_tokens','num_prealloc_ready_tokens')
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(Path(p).read_bytes())
def digest(v):return hashlib.sha256(json.dumps(v,sort_keys=True,separators=(',',':')).encode()).hexdigest()
def tree(root):
    assert not any(p.is_symlink() for p in (root,*root.parents))
    values={}
    for p in sorted(root.rglob('*')):
        assert not p.is_symlink()
        if p.is_file():values[str(p.relative_to(root))]=sha(p)
    return values
def load(name,p):
    s=importlib.util.spec_from_file_location(name,p);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m
def finite(values):assert all(type(v) in (int,float) and math.isfinite(v) and v>=0 for v in values)
def identity(v):
    assert all(type(v[k]) is int and v[k]>0 for k in ('pid','birth','pgid','session'))
    assert v['pid']==v['pgid']==v['session'];return {k:v[k] for k in ('pid','birth','pgid','session')}
def zero(v):assert v['status']=='PASS' and v['remaining_owned_descendants']==[] and v['leader_reserved_until_cleanup'] is True
def audit():
    before_tree=tree(A);assert all(sha(A/n)==h for n,h in PINS.items())
    assert sha(F/'manifest.json')==MANIFEST;m=read(F/'manifest.json');assert len(m['files'])==23
    for root in (F,A/'fixture',A/'remote-evidence/fixture'):
        assert tree(root)==m['files']|{'manifest.json':MANIFEST}
    assert all(sha(A/n)==h for n,h in read(A/'frozen-sha256.json').items())
    assert sha(A/'parent-arm.py')==m['files']['parent-arm.py'] and sha(A/'remote-guardian.py')==m['files']['remote-guardian.py']
    plan=read(F/'plan.json');assert all(sha(v['path'])==v['sha256'] for v in plan['API_sources'])
    with (patch('subprocess.Popen',side_effect=AssertionError('NO_CHILD')),patch('os.open',side_effect=AssertionError('NO_LEASE')),
          patch('urllib.request.urlopen',side_effect=AssertionError('NO_HTTP')),patch('ctypes.CDLL',side_effect=AssertionError('NO_LIBRARY_INIT'))):
        h=load('saved_transpose_gate',F/'remote-helper.py');c=load('saved_transpose_source',F/'transpose-contract.py')
        source=c.source_contract((F/'baseline.py').read_text(),(F/'transposed.py').read_text())
        gpu=read(A/'gpu.json');h.require_exactness(gpu)
    assert gpu['status']=='ROUTE_TRANSPOSE_CAPTURED_EVENT_COMPONENT_COMPLETE'
    assert gpu['native_exactness_status']=='PASS_ALL95_DIRECT_COMPARISONS' and gpu['timing_status']=='CAPTURED_EXTERNAL_EVENTS_SUPPORTED'
    assert gpu['gather_OFF_both_lanes'] is True and gpu['KG']==[16,16] and gpu['BLOCK_N']==[2,2]
    assert gpu['program_ID_axes']==plan['program_ID_axes']=={'route':[1,0],'N':[0,1]}
    assert gpu['model_requests'] is False and gpu['hardware_counters'] is False and gpu['model_numerical_quality']=='UNASSESSED'
    assert gpu['HIP_runtime_library_sha256']==next(v['sha256'] for v in plan['API_sources'] if v['path'].endswith('libamdhip64.so.7'))
    for lane,dispatches in enumerate(gpu['actual_dispatches']):
        for row in dispatches:
            assert row['BLOCK_N']==2 and row['route_axis']==1-lane and row['N_axis']==lane
            expected=[row['n']//2,row['routes']];assert row['caller_grid']==expected
            assert row['dispatched_grid']==(expected if lane==0 else expected[::-1])
            assert row['num_warps']==4 and row['num_stages']==1 and type(row['calls']) is int and row['calls']>0
            if row['k']==4096:assert row['KG']==16 and row['compiled_shared_bytes']==128
    timings={};assert len(gpu['timings'])==16
    for row in gpu['timings']:
        key=(row['rows'],row['routing'],row['cache_mode']);assert key not in timings
        pairs=row['baseline_candidate_pairs_us'];duplicate=row['baseline_duplicate_pairs_us'];empty=row['empty_event_control_us']
        assert len(pairs)==16 and len(duplicate)==len(empty)==4 and all(len(p)==2 for p in pairs+duplicate)
        finite([v for p in pairs+duplicate for v in p]+empty)
        assert row['empty_control_subtracted'] is False and row['per_replay_read_before_reuse'] is True
        assert row['unique_experts']==(row['rows']*8 if row['routing']=='uniform64' else 8)
        delta=statistics.median(b-a for a,b in pairs);assert delta==row['median_paired_delta_us']
        timings[key]={'rows':key[0],'routing':key[1],'cache_mode':key[2],'unique_experts':row['unique_experts'],
            'baseline_median_us':statistics.median(a for a,b in pairs),'candidate_median_us':statistics.median(b for a,b in pairs),
            'median_candidate_minus_baseline_us':delta,'AA_median_delta_us':statistics.median(b-a for a,b in duplicate),
            'empty_median_us':statistics.median(empty),'raw_pairs_sha256':digest(pairs)}
    assert set(timings)=={(r,p,m) for r in (1,2,4,8) for p in ('uniform64','shared8') for m in ('warm','flushed256MiB')}
    assert len(gpu['graph_controls'])==8
    assert {(r['rows'],r['routing']) for r in gpu['graph_controls']}=={(r,p) for r in (1,2,4,8) for p in ('uniform64','shared8')}
    for row in gpu['graph_controls']:
        assert row['output_bits_exact'] is True and len(row['node_receipts'])==4
        for nodes,kernels in zip(row['node_receipts'],(1,1,0,4)):
            assert nodes['kernel_nodes']==kernels and nodes['event_record_nodes']==2
            assert nodes['node_count']==kernels+2 and nodes['edges']==kernels+1
            assert nodes['retained_event_handles_match'] is True and nodes['linear_event_kernel_event_chain'] is True
        controls=row['zero_one_four_control_us'];assert set(controls)=={'single','empty','four'}
        assert all(len(v)==3 for v in controls.values());finite([v for vals in controls.values() for v in vals])
        assert statistics.median(controls['four'])>statistics.median(controls['single'])>statistics.median(controls['empty'])
        assert len(row['output_freshness'])==3 and all(v['output_sentinel_overwritten'] is True and v['output_bits_exact'] is True for v in row['output_freshness'])
    p=read(A/'parent-result.json');remote=read(A/'remote-result.json');assert p['exit']==0 and p['failures']==[] and all(v is True for v in p['checks'].values())
    assert p['service_changed'] is False and p['caller_lock_required_until_return'] is True and (A/'exit-status.txt').read_text()=='0\n'
    assert remote['fixture_exit']==0 and remote['execution_status']=='COMPLETED' and remote['subreaper'] is True;zero(remote['cleanup'])
    assert all(sha(A/n)==sha(A/'remote-evidence'/n) for n in ('gpu.json','remote-result.json','progress.json','progress.jsonl','fixture-owner.json','guardian-owner.json'))
    owners={p.name.removesuffix('.owner.json') for p in A.glob('*.log.owner.json')}
    assert owners=={p.name.removesuffix('.cleanup.json') for p in A.glob('*.log.cleanup.json')} and len(owners)==19
    for name in owners:
        v=read(A/(name+'.owner.json'));identity(v);assert re.fullmatch('[0-9a-f]{64}',v['argv_sha256']) and v['exec_gate']=='Owned command blocked until this receipt was fsynced';zero(read(A/(name+'.cleanup.json')))
    guardian=identity(read(A/'guardian-owner.json'));fixture=read(A/'fixture-owner.json');identity(fixture)
    assert guardian==identity(fixture['guardian'])==identity(remote['guardian_session'])
    assert fixture['gate']=='GPU exec blocked until this receipt was fsynced' and fixture['deadline_seconds']==600 and fixture['guardian_total_bound_seconds']==630
    before=read(A/'before.json');assert before==read(A/'after.json')==read(A/'after-chat.json') and set(before)=={'strix-1','strix-2','strix-3','strix-4'}
    for row in before.values():
        assert type(row['pid']) is int and row['pid']>0 and type(row['birth']) is int and row['birth']>0
        assert re.fullmatch('[0-9a-f-]{36}',row['boot']) and all(not v['path'].endswith('/99-glm53.conf') for v in row['dropins'])
    for name in ('idle-before','idle-immediately-before','idle-after','idle-after-chat'):
        rows=read(A/(name+'.json'))['loads'];assert rows and all(type(v[k]) is int and v[k]==0 for v in rows for k in IDLE)
    choices=read(A/'production-chat.json')['choices'];assert len(choices)==1 and choices[0]['message']['content']=='42' and choices[0]['finish_reason']=='stop'
    progress=[json.loads(v) for v in (A/'progress.jsonl').read_text().splitlines()]
    assert [v['sequence'] for v in progress]==list(range(1,125)) and progress[-1]==p['last_progress']==read(A/'progress.json') and progress[-1]['event']=='COMPLETE'
    old=A.with_name('codex-fp8-route-transpose-restored-v1')/'parent-result.json';assert read(old)['exit']==126
    startup=read(A/'lock-attestation.json')
    assert all(startup[k] is True for k in ('separate_open_blocked','separate_shared_open_blocked','same_open_description_exclusive'))
    assert all(type(startup[k]) is int and startup[k]>0 for k in ('inherited_fd','device','inode'))
    assert tree(A)==before_tree
    return {'schema':'GLM53_FP8_ROUTE_TRANSPOSE_SAVED_COMPLETION_V2','status':'SAVED_COMPONENT_CONSISTENCY_VERIFIED',
        'auditor_sha256':sha(__file__),'manifest_sha256':MANIFEST,'result_pins':PINS,'archive_file_count':len(before_tree),'archive_inventory_sha256':digest(before_tree),
        'exact_two_axis_source_contract':source,'reported_native_comparisons':95,'arrays_saved':False,'graph_control_groups':8,
        'timing_groups':list(timings.values()),'parent_owned_commands':19,'remote_guardian_and_fixture_identities':{'guardian':guardian,'fixture':identity(fixture)},
        'production_checks':p['checks'],'strict_idle_seven_fields':True,'exact42_stop':True,
        'parent_reported_lock_startup':startup,'parent_lock_startup_report_sha256':sha(A/'lock-attestation.json'),
        'continuous_caller_lease_and_outer_closure_attestation':'UNASSESSED_WITHOUT_WRAPPER_PROOF','prior_exit126_preserved_sha256':sha(old),
        'model_quality':'UNASSESSED','physical_roofline':'UNASSESSED','general_promotion':'NOT_SUPPORTED_BY_MIXED_ROUTE_RESULTS','new_GPU_fleet_lease_actions':False}
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',type=Path);args=p.parse_args();value=audit()
    if args.out:
        dest=args.out.absolute();assert not dest.exists() and not any(v.is_symlink() for v in (dest,*dest.parents))
        assert not any(dest.is_relative_to(v) for v in (A,F,Path('/nix/store')))
        with dest.open('x') as f:f.write(json.dumps(value,sort_keys=True,indent=2)+'\n')
        print(json.dumps({'status':value['status'],'receipt_sha256':sha(dest)}))
    else:print(json.dumps(value,sort_keys=True,indent=2))
if __name__=='__main__':main()
