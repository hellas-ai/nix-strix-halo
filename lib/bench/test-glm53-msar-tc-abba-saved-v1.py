#!/usr/bin/env python3
"""CPU-only saved timing alignment and matched-contrast negative controls."""
import argparse, copy, hashlib, importlib.util, json, sys
from pathlib import Path
from unittest.mock import patch
sys.dont_write_bytecode=True
SOURCE=Path(__file__).with_name('glm53-msar-tc-abba-saved-v1.py')
def refused(fn):
    try:fn()
    except (AssertionError,KeyError):return
    raise AssertionError('INVALID_SAVED_COMPARISON_ACCEPTED')
def run():
    with (patch('subprocess.Popen',side_effect=AssertionError('NO_CHILD')),
          patch('os.open',side_effect=AssertionError('NO_LEASE')),
          patch('urllib.request.urlopen',side_effect=AssertionError('NO_HTTP')),
          patch('ctypes.CDLL',side_effect=AssertionError('NO_DLOPEN'))):
        s=importlib.util.spec_from_file_location('saved_tc_cpu',SOURCE)
        m=importlib.util.module_from_spec(s);s.loader.exec_module(m)
        inputs={};data={}
        for lane in m.PHASES:
            for host in m.HOSTS:
                p=m.A/(lane+'-'+host+'-evidence')/'remote-result.json'
                inputs[str(p)]=m.sha(p);data[(lane,host)]=m.timings(m.read(p)['records'])
        original=m.read(m.A/'tc0-a-strix-3-evidence/remote-result.json')['records']
        rows=copy.deepcopy(original)
        index=next(i for i,row in enumerate(rows) if row['phase']=='timing')
        rows[index-1]['bytes']+=1;refused(lambda:m.timings(rows))
        rows=copy.deepcopy(original);rows.extend(copy.deepcopy(rows[index-1:index+1]))
        refused(lambda:m.timings(rows))
        for bad in (float('nan'),float('inf'),True,-1):
            rows=copy.deepcopy(original);rows[index]['event_p50_us']=bad
            refused(lambda:m.timings(rows))
        result=m.describe(data)
        assert len(result)==8
        for row in result:
            assert len(row['per_rank_core'])==8
            for value in row['summary'].values():
                assert value['same_core_groups']==8 and value['dependent_window_contrasts']==32
            for group in row['per_rank_core']:
                assert all(v['observations_per_class']==4 for v in group['metrics'].values())
        missing=copy.deepcopy(data);missing[(m.PHASES[1],m.HOSTS[0])].pop(next(iter(missing[(m.PHASES[1],m.HOSTS[0])])) )
        refused(lambda:m.describe(missing))
        drift=copy.deepcopy(data);part=drift[(m.PHASES[1],m.HOSTS[0])]
        key=next(iter(part));part[(key[0],key[1],100000,key[3])]=part.pop(key)
        refused(lambda:m.describe(drift))
    return {'schema':'GLM53_MSAR_TC_SAVED_CPU_CONTROLS_V1','status':'PASS',
        'source_sha256':hashlib.sha256(SOURCE.read_bytes()).hexdigest(),
        'test_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'saved_rank_inputs':inputs,'checks':['actual_16_report_timing_alignment',
          'preceding_affinity_mismatch_refused','duplicate_route_metric_refused',
          'NaN_infinity_bool_negative_refused','same_core_four_observations_per_class',
          'missing_comparison_refused','changed_logical_core_refused'],
        'child_HTTP_lease_dlopen_forbidden':True,'GPU_or_fleet_actions':False}
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',type=Path);args=p.parse_args()
    result=run()
    if args.out:
        assert not args.out.exists()
        with args.out.open('x') as f:f.write(json.dumps(result,sort_keys=True,indent=2)+'\n')
        print(json.dumps({'status':'PASS','receipt_sha256':hashlib.sha256(args.out.read_bytes()).hexdigest()}))
    else:print(json.dumps(result,sort_keys=True,indent=2))
if __name__=='__main__':main()
