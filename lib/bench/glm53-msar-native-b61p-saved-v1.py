#!/usr/bin/env python3
"""Read completed saved native artifacts only; no fleet, process or GPU calls."""
import argparse
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import re
import statistics
import sys

sys.dont_write_bytecode = True

G = Path('/mnt/Home/src/nixos-config/artifacts/glm53-campaign')
F = G / 'codex/msar-native-b61p-arm-v1'
R = G / 'runs/codex-msar-native-b61p-v1'
O = G / 'runs/codex-msar-native-b61p-v1-supervisor'
MANIFEST = '82885346dea4d3a6e35976abce668a3ae01ed3d951568f0b24a4cfa1d0de0d98'
HOSTS = ('strix-3','strix-4','strix-2','strix-1')
METRICS = ('event_p50_us','event_p99_us','eager_p50_us','graph_p50_us','graph_max_us')
IDLE = ('num_running_reqs','num_waiting_reqs','num_waiting_uncached_tokens','num_used_tokens',
        'num_total_tokens','num_active_tokens','num_prealloc_ready_tokens')
HEX = re.compile('[0-9a-f]{64}')

def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def read(path):
    return json.loads(Path(path).read_bytes())

def inventory(path):
    assert path.is_dir() and not any(p.is_symlink() for p in (path,*path.parents))
    rows={}
    for p in sorted(path.rglob('*')):
        assert not p.is_symlink()
        if p.is_file(): rows[str(p.relative_to(path))]={'bytes':p.stat().st_size,'sha256':sha(p)}
    return {'path':str(path),'count':len(rows),'files':rows}

def identity(row):
    assert all(type(row[k]) is int and row[k]>0 for k in ('pid','birth','pgid','session'))
    assert row['pid']==row['pgid']==row['session']
    assert type(row['boot']) is str and re.fullmatch('[0-9a-f-]{36}',row['boot'])
    return {k:row[k] for k in ('pid','birth','pgid','session','boot')}

def zero(row):
    assert row['status']=='PASS' and row['remaining_owned_descendants']==[]
    return row

def ledger(path, expected=None, boot=None):
    owners={p.name.removesuffix('-owner.json') for p in path.glob('*-owner.json')}
    certs={p.name.removesuffix('-cleanup.json') for p in path.glob('*-cleanup.json')}
    assert owners and owners==certs
    if expected is not None: assert owners==set(expected)
    result={}
    for name in sorted(owners):
        row=read(path/(name+'-owner.json'));ident=identity(row)
        assert boot is None or ident['boot']==boot
        assert HEX.fullmatch(row['argv_sha256']) and row['exec_gate']=='Command cannot execute before fsynced ownership receipt'
        cleanup=zero(read(path/(name+'-cleanup.json')))
        assert cleanup['leader_reserved_until_cleanup'] is True
        births=read(path/(name+'-descendants.json'))['births']
        assert births.get(str(row['pid']))==row['birth']
        assert all(re.fullmatch('[1-9][0-9]*',k) and type(v) is int and v>0 for k,v in births.items())
        result[name]={'identity':ident,'argv_sha256':row['argv_sha256'],
            'owner_sha256':sha(path/(name+'-owner.json')),'cleanup_sha256':sha(path/(name+'-cleanup.json')),
            'descendants_sha256':sha(path/(name+'-descendants.json')),'cleanup':cleanup}
    return result

def lease(row):
    assert row['same_open_description_EX'] is True and row['separate_shared_and_exclusive_opens_blocked'] is True
    assert all(type(row[k]) is int and row[k]>0 for k in ('inherited_fd','device','inode'))
    return row

def snapshot(row):
    assert set(row)=={'pid','birth','boot','dropins'}
    assert all(type(row[k]) is int and row[k]>0 for k in ('pid','birth'))
    assert re.fullmatch('[0-9a-f-]{36}',row['boot'])
    for v in row['dropins']:
        assert set(v)=={'path','sha256'} and HEX.fullmatch(v['sha256'])
        assert v['path'].startswith('/run/systemd/system/glm53-serve.service.d/')
        assert v['path'].endswith('.conf') and '/99-glm53.conf' not in v['path']

def core_pairs(rows):
    """Match actual logical CPU within each rank/shape, not equal sample labels."""
    setup=next(r for r in rows if r['phase']=='affinity' and r['point']=='setup')
    topology={setup['baseline_cpu']:(setup['package0'],setup['core0']),
              setup['candidate_cpu']:(setup['package1'],setup['core1'])}
    groups={}
    for i,row in enumerate(rows):
        if row['phase']!='timing': continue
        placement=rows[i-1]
        assert placement['phase']=='affinity' and placement['point']=='timing'
        assert placement['bytes']==row['bytes'] and placement['assignment']==row['core_assignment']
        assert placement['sample']//2==row['sample']
        cpu=placement['baseline_cpu'] if row['algorithm']=='two-shot' else placement['candidate_cpu']
        key=(row['dtype'],row['bytes'],cpu)
        lane=groups.setdefault(key,{})
        assert row['algorithm'] not in lane
        lane[row['algorithm']]=row
    result=[]
    for (dtype,size,cpu),values in sorted(groups.items()):
        assert set(values)=={'two-shot','one-shot'} and cpu in topology
        baseline,candidate=values['two-shot'],values['one-shot']
        assert baseline['sample']!=candidate['sample']
        metrics={}
        for name in METRICS:
            a,b=baseline[name],candidate[name]
            assert all(type(v) in (int,float) and math.isfinite(v) and v>=0 for v in (a,b))
            metrics[name]={'two_shot':a,'one_shot':b,'gain_us':a-b,
                           'relative_gain':None if a==0 else 1-b/a}
        result.append({'dtype':dtype,'bytes':size,'logical_cpu':cpu,'physical_package':topology[cpu][0],
            'physical_core':topology[cpu][1],'baseline_sample':baseline['sample'],
            'candidate_sample':candidate['sample'],'metrics':metrics})
    return result

def summaries(reports):
    shapes=[]
    for dtype,width in (('bf16',2),('f32',4)):
        for rows in range(1,5):
            size=6144*rows*width; ranks=[];all_pairs=[]
            for rank,host in enumerate(HOSTS):
                pairs=[p for p in reports['normal-'+host]['same_core_pairs'] if p['dtype']==dtype and p['bytes']==size]
                assert len(pairs)==2
                metrics={}
                for name in METRICS:
                    values=[p['metrics'][name] for p in pairs]
                    metrics[name]={'two_shot_median_us':statistics.median(v['two_shot'] for v in values),
                        'one_shot_median_us':statistics.median(v['one_shot'] for v in values),
                        'same_core_gain_median_us':statistics.median(v['gain_us'] for v in values),
                        'same_core_gain_range_us':[min(v['gain_us'] for v in values),max(v['gain_us'] for v in values)]}
                ranks.append({'rank':rank,'host':host,'metrics':metrics,'same_core_pairs':pairs});all_pairs+=pairs
            pooled={}
            for name in METRICS:
                gains=[p['metrics'][name]['gain_us'] for p in all_pairs]
                pooled[name]={'paired_observations':len(gains),'positive':sum(v>0 for v in gains),
                    'zero':sum(v==0 for v in gains),'negative':sum(v<0 for v in gains),
                    'gain_median_us':statistics.median(gains),'gain_range_us':[min(gains),max(gains)]}
            shapes.append({'dtype':dtype,'rows':rows,'hidden':6144,'bytes':size,'per_rank':ranks,
                'descriptive_across_rank_core_pairs':pooled})
    return shapes

def run():
    # Terminal receipts are mandatory before any outcome can be qualified.
    outer=read(O/'result.json');parent=read(R/'parent-result.json')
    assert outer['status']=='COMPLETE_NATIVE_COMPONENT_SUPERVISED' and outer['failures']==[]
    assert parent['status']=='PASS_NATIVE_COMPONENT' and parent['failures']==[]
    assert sha(F/'manifest.json')==MANIFEST
    manifest=read(F/'manifest.json');frozen=inventory(F)
    assert manifest['schema']=='GLM53_MSAR_NATIVE_B61P_FROZEN_V1'
    assert set(frozen['files'])==set(manifest['files'])|{'manifest.json'} and len(manifest['files'])==10
    assert all(sha(F/n)==value for n,value in manifest['files'].items())
    assert all(sha(path)==value for path,value in manifest['external_pins'].items())
    compile_path=G/'codex/msar-native-b61p-offline-build-v2/compile-receipt.json'
    assert sha(compile_path)==manifest['compile_receipt_sha256']
    compiled=read(compile_path)
    assert compiled['status']=='PASS_CPU_COMPILE_ONLY' and compiled['generated_outputs_executed'] is False
    assert all(manifest['files'][n]==value for n,value in compiled['sources'].items())
    library=compiled['library_build_profile'];assert read(F/'library-profile.json')==library
    plan=read(R/'source-plan.json');source=read(O/'source-plan.json')
    assert source['parent_plan']==plan and source['manifest_sha256']==MANIFEST
    assert source['source_sha256']==manifest['files']['outer.py'] and source['external_pins']==manifest['external_pins']
    assert plan['out']==str(R) and plan['phases']==['normal','delayed'] and plan['rank_hosts']==list(HOSTS)
    assert set(plan['sources'])=={'parent.py','remote-guardian.py','records.py','library-profile.json','proxy-affinity.h'}
    assert all(plan['sources'][n]==manifest['files'][n] for n in plan['sources'])
    assert plan['build_receipt_sha256']==manifest['compile_receipt_sha256'] and plan['binary_pins']==compiled['outputs']
    assert plan['native_library']=={'path':str(Path(library['library'])/'lib/libmscclpp.so.0'),
                                    'sha256':library['library_sha256']}
    assert plan['native_shapes']=={'hidden':6144,'rows':[1,2,3,4],'dtypes':['bf16','f32'],'max_payload_bytes':131072}
    assert plan['cpu_bootstrap_only'] is False and plan['traffic_class']['requested']==106
    assert parent['fd_closed_after_cleanup_attempts'] is True and parent['production_service_changed'] is False
    assert outer['manifest_sha256']==MANIFEST and outer['source_sha256']==manifest['files']['outer.py']
    assert outer['parent_actual_EX_attested'] is True and outer['lease_owner_policy']=='PINNED_PARENT'
    assert outer['remote_closure_scope']=='EIGHT_COMPLETE_REMOTE_REPORTS' and outer['native_component_bits']=='PASS'
    checks={'unchanged_four_pid_birth_boot_dropins','exact42_stop','strict_seven_idle','local_owned_zero',
            'remote_owned_zero','normal_native_bits_and_timing','delayed_native_bits'}
    assert set(parent['checks'])==checks and all(v is True for v in parent['checks'].values())
    assert parent['model_quality']==parent['physical_roofline']==outer['model_quality']==outer['physical_roofline']=='UNASSESSED'
    before=read(R/'before.json');assert set(before)==set(HOSTS)
    for row in before.values(): snapshot(row)
    for name in ('normal-before-launch','delayed-before-launch','after','after-chat'):
        assert read(R/(name+'.json'))==before
    idle={}
    for name in ('idle-before','normal-idle-before','delayed-idle-before','idle-after','idle-after-chat'):
        loads=read(R/(name+'.json'))['loads'];assert loads
        values=[{k:row[k] for k in IDLE} for row in loads]
        assert all(type(v) is int and v==0 for row in values for v in row.values())
        idle[name]=values
    choices=read(R/'production-chat.json')['choices']
    assert len(choices)==1 and choices[0]['message']['content']=='42' and choices[0]['finish_reason']=='stop'
    acquired=lease(read(R/'lease-acquired.json'));retained=read(R/'owned-zero-and-retained-lease.json')
    lease(retained['lease']);assert all(acquired[k]==retained['lease'][k] for k in ('inherited_fd','device','inode'))
    zero(retained['aggregate']);assert retained['aggregate']['anchor_reservation_claim']=='NOT_ASSERTED'
    local=ledger(R/'owned');assert set(local)==set(retained['individual_children'])
    controller=read(R/'controller-owner.json');identity(controller)
    assert controller['source_sha256']==manifest['files']['parent.py']
    outer_local=ledger(O/'owned',{'001-native-parent'})
    assert outer_local['001-native-parent']['identity']==identity(controller)
    outer_zero=read(O/'owned-zero.json');zero(outer_zero['cleanup']);assert outer_zero['lease'] is None
    identity(read(O/'controller-owner.json'))
    assert outer['local_owned_closure']['aggregate_sha256']==sha(O/'owned-zero.json')
    assert outer['local_owned_closure']['owner_identities']=={
        name:{k:row['identity'][k] for k in ('pid','birth','boot')} for name,row in outer_local.items()}
    output=read(O/'001-native-parent-output.json');assert output['exit']==0 and output['records']==[] and HEX.fullmatch(output['sha256'])
    spec=importlib.util.spec_from_file_location('saved_b61p_exact_schema',F/'records.py')
    parser=importlib.util.module_from_spec(spec);spec.loader.exec_module(parser)
    expected_files={**plan['binary_pins'],'remote-guardian.py':manifest['files']['remote-guardian.py'],
        'records.py':manifest['files']['records.py'],
        'owned.py':'da659f581e66a7646e03cb014e5328d0544cb66dc5d1ec359245d74a256cd9a7',
        'ownership.py':'8ce2e63d83d0681d2214a6c2ead9f10c3ecfb9ef72dfa029beeb9b75c9257da4'}
    assert len(parent['results'])==8 and {(v['lane'],v['host']) for v in parent['results']}=={
        (lane,host) for lane in ('normal','delayed') for host in HOSTS}
    reports={}
    for lane in ('normal','delayed'):
        for rank,host in enumerate(HOSTS):
            key=lane+'-'+host;e=R/(key+'-evidence');p=read(e/'plan.json')
            assert p==read(R/key/'plan.json') and p['files']==expected_files
            assert (p['rank'],p['lane'],p['boot'],p['seconds'])==(rank,lane,before[host]['boot'],300)
            assert p['bootstraps']==plan['bootstraps'][lane]
            assert all(sha(e/n)==value for n,value in p['files'].items())
            remote,launcher=read(e/'remote-result.json'),read(e/'launcher-result.json')
            assert remote['status']=='COMPLETE_NATIVE_RANK' and remote['exit']==0 and remote['failure'] is None
            assert (remote['rank'],remote['lane'],remote['boot'])==(rank,lane,p['boot'])
            assert remote['plan_sha256']==sha(e/'plan.json')
            assert launcher['status']=='CLOSED_NATIVE_GUARDIAN' and launcher['exit']==0 and launcher['failure'] is None
            assert HEX.fullmatch(launcher['unknown_output_sha256']);zero(remote['cleanup']);zero(launcher['cleanup'])
            owned=ledger(e,{'guardian','native'},p['boot'])
            assert identity(read(e/'guardian-controller.json'))==owned['guardian']['identity']
            identity(read(e/'launcher-controller.json'))
            saved=[json.loads(line) for line in (e/'numeric.jsonl').read_text().splitlines()]
            numeric=[];unknown=[]
            for row in saved:
                if row.get('phase') in ('environment','native_bits','timing','affinity','completed'):
                    numeric.append(parser.validate(row,rank,lane=='delayed'))
                else:
                    assert set(row)=={'kind','bytes','sha256'} and row['kind']=='filtered_unknown'
                    assert type(row['bytes']) is int and row['bytes']>=0 and HEX.fullmatch(row['sha256']);unknown.append(row)
            assert numeric==remote['records']
            summary=parser.complete(numeric,rank,lane=='delayed')
            assert len(numeric)==(144 if lane=='normal' else 16) and summary['native_calls']==260
            assert summary['timing_rows']==(64 if lane=='normal' else 0)
            entry=next(v for v in parent['results'] if v['lane']==lane and v['host']==host)
            assert entry['summary']==summary and entry['remote_result_sha256']==sha(e/'remote-result.json')
            reports[key]={'rank':rank,'host':host,'lane':lane,'boot':p['boot'],'summary':summary,
                'environment':numeric[0],'typed_records':numeric,'unknown_records':unknown,
                'remote_result_sha256':sha(e/'remote-result.json'),'launcher_result_sha256':sha(e/'launcher-result.json'),
                'numeric_sha256':sha(e/'numeric.jsonl'),'owned':owned,'same_core_pairs':core_pairs(numeric)}
    assert outer['parent_reports']['parent_result_sha256']==sha(R/'parent-result.json')
    assert outer['parent_reports']['local_children']==len(local)
    for key,report in reports.items():
        receipt=outer['parent_reports']['eight_remote_reports'][key]
        assert receipt['summary']==report['summary'] and receipt['remote_result_sha256']==report['remote_result_sha256']
    return {'schema':'glm53-msar-native-b61p-saved-independent-v1',
        'status':'SAVED_NATIVE_BITS_TIMING_AND_SUPERVISION_CONSISTENCY_VERIFIED',
        'extractor_sha256':sha(__file__),'manifest_sha256':MANIFEST,'frozen_source_inventory':frozen,
        'saved_inventories':{'component':inventory(R),'supervisor':inventory(O)},
        'source_plan':plan,'outer_source_plan':source,'parent':parent,'outer':outer,
        'compiled_source_and_library':{'receipt_sha256':sha(compile_path),'sources':compiled['sources'],
            'library_build_profile':library,'header_pins':compiled['header_pins'],
            'producer_sources':compiled['producer_sources'],'output_ELF_pins':compiled['outputs']},
        'supervision':{'local_children':local,'outer_children':outer_local,'parent_controller':controller,
            'outer_controller':read(O/'controller-owner.json'),'acquired_EX':acquired,'retained_EX':retained,
            'outer_owned_zero':outer_zero},
        'health':{'before_after_after_chat':before,'strict_seven_idle':idle,'untrimmed42_stop':True},
        'reports':reports,'hidden6144_latency':summaries(reports),
        'limits':['Only saved summary fields and exact-source coverage are checked; no GPU output arrays or native rerun.',
            'Two observations per algorithm/shape/rank, one on each reserved core; descriptive ABBA gains, no statistical confidence claim.',
            'Ranks participate in the same collective and are not independent trials; their durations are never summed.',
            'HIP event, host eager and synchronized captured-batch timings retain distinct instrumentation/host costs.',
            'TC106 parsed configuration and loaded env-library realpath match are attested; no TC0 comparison or on-wire classification.',
            'No model equivalence, model quality, host-wide CPU exclusivity, physical DRAM or roofline qualification.']}

if __name__=='__main__':
    args=argparse.ArgumentParser(description=__doc__)
    args.add_argument('--out',type=Path);args=args.parse_args()
    value=run()
    if args.out:
        path=args.out.absolute()
        assert '..' not in path.parts
        assert not path.exists() and not any(p.is_symlink() for p in (path,*path.parents))
        assert not any(path.resolve().is_relative_to(p.resolve()) for p in (F,R,O,Path('/nix/store')))
        with path.open('x') as stream:json.dump(value,stream,indent=2,sort_keys=True);stream.write('\n')
        print(json.dumps({'status':value['status'],'sha256':sha(path),'out':str(path)}))
    else: print(json.dumps(value,indent=2,sort_keys=True))
