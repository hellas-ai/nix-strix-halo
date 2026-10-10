#!/usr/bin/env python3
"""Audit terminal TC ABBA archives on CPU only; default prints the source plan."""
import argparse, ast, hashlib, importlib.util, json, math, re, shlex, statistics, sys
from pathlib import Path
from unittest.mock import patch
sys.dont_write_bytecode=True
G=Path('/mnt/Home/src/nixos-config/artifacts/glm53-campaign')
F=G/'codex/msar-tc-abba-arm-v1'
A=G/'runs/codex-msar-tc-abba-v1'
O=G/'runs/codex-msar-tc-abba-v1-supervisor'
MANIFEST='d25e153365963bc1c7539fb463354953a107f279e64f56624ff3c42786d21ecd'
PARENT='9bbd2a496a6b031920c50c652bc5c11ed70d3b0b03100969401997ef0994682d'
PHASES=('tc0-a','tc106-a','tc106-b','tc0-b')
HOSTS=('strix-3','strix-4','strix-2','strix-1')
METRICS=('event_p50_us','event_p99_us','eager_p50_us','graph_p50_us','graph_max_us')
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(Path(p).read_bytes())
def digest(v):return hashlib.sha256(json.dumps(v,sort_keys=True,separators=(',',':')).encode()).hexdigest()
def load(name,p):
    s=importlib.util.spec_from_file_location(name,p);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m
def inventory(root):
    assert root.is_dir() and not any(p.is_symlink() for p in (root,*root.parents))
    values={}
    for p in sorted(root.rglob('*')):
        assert not p.is_symlink()
        if p.is_file():values[str(p.relative_to(root))]={'bytes':p.stat().st_size,'sha256':sha(p)}
    return {'file_count':len(values),'sha256':digest(values),'files':values}
def timings(rows):
    values={}
    for i,row in enumerate(rows):
        if row['phase']!='timing':continue
        place=rows[i-1];assert place['phase']=='affinity' and place['point']=='timing'
        assert place['bytes']==row['bytes'] and place['assignment']==row['core_assignment']
        assert row['algorithm'] in ('baseline-A','baseline-B')
        cpu=place['baseline_cpu'] if row['algorithm']=='baseline-A' else place['candidate_cpu']
        key=(row['dtype'],row['bytes'],cpu,row['algorithm']);assert key not in values
        assert all(type(row[k]) in (int,float) and math.isfinite(row[k]) and row[k]>=0 for k in METRICS)
        values[key]=row
    assert len(values)==32
    return values
def describe(data):
    result=[]
    for dtype,width in (('bf16',2),('f32',4)):
        for c in range(1,5):
            size=4096*c*width;groups=[];contrasts={k:[] for k in METRICS}
            for rank,host in enumerate(HOSTS):
                cpus=sorted({k[2] for k in data[(PHASES[0],host)] if k[:2]==(dtype,size)})
                assert len(cpus)==2
                for cpu in cpus:
                    metrics={}
                    for metric in METRICS:
                        classes={tc:[data[(lane,host)][(dtype,size,cpu,handle)][metric]
                            for lane in lanes for handle in ('baseline-A','baseline-B')]
                            for tc,lanes in ((0,(PHASES[0],PHASES[3])),(106,(PHASES[1],PHASES[2])))}
                        zero,tc=statistics.median(classes[0]),statistics.median(classes[106])
                        window=[]
                        for handle in ('baseline-A','baseline-B'):
                            for first,second in ((PHASES[0],PHASES[1]),(PHASES[3],PHASES[2])):
                                window.append(data[(first,host)][(dtype,size,cpu,handle)][metric]-
                                    data[(second,host)][(dtype,size,cpu,handle)][metric])
                        contrasts[metric]+=window
                        metrics[metric]={'tc0_median_us':zero,'tc106_median_us':tc,
                            'tc106_minus_tc0_us':tc-zero,'observations_per_class':4,
                            'same_handle_window_gains_us':window}
                    groups.append({'rank':rank,'host':host,'logical_cpu':cpu,'metrics':metrics})
            summary={}
            for metric in METRICS:
                effects=[g['metrics'][metric]['tc106_minus_tc0_us'] for g in groups]
                window=contrasts[metric]
                summary[metric]={'same_core_groups':8,'median_tc0_us':statistics.median(g['metrics'][metric]['tc0_median_us'] for g in groups),
                    'median_tc106_us':statistics.median(g['metrics'][metric]['tc106_median_us'] for g in groups),
                    'median_tc106_minus_tc0_us':statistics.median(effects),'core_effect_range_us':[min(effects),max(effects)],
                    'same_handle_window_gain_median_us':statistics.median(window),
                    'dependent_window_contrasts':len(window),'positive_window_gains':sum(v>0 for v in window)}
            result.append({'dtype':dtype,'C':c,'hidden':4096,'bytes':size,'per_rank_core':groups,'summary':summary})
    return result
def audit():
    # Root confirmed terminal completion. Missing/failed receipts never become a
    # partial positive comparison and no live completion route is invoked.
    assert sha(A/'parent-result.json')==PARENT
    parent=read(A/'parent-result.json');outer=read(O/'result.json')
    assert parent['status']=='PASS_TC_NATIVE_COMPONENT' and outer['status']=='COMPLETE_NATIVE_COMPONENT_SUPERVISED'
    assert parent['failures']==outer['failures']==[]
    assert sha(F/'manifest.json')==MANIFEST
    manifest=read(F/'manifest.json');frozen=inventory(F)
    assert manifest['schema']=='GLM53_MSAR_TC_FROZEN_V1' and len(manifest['files'])==11
    assert set(frozen['files'])==set(manifest['files'])|{'manifest.json'}
    assert all(sha(F/n)==v for n,v in manifest['files'].items())
    assert all(sha(p)==v for p,v in manifest['external_pins'].items())
    original=manifest['proven_native_manifest'];assert sha(original['path'])==original['sha256']
    old=read(original['path'])
    assert all(manifest['files'][n]==old['files'][n] for n in ('baseline.hip.cpp','proxy-affinity.h','library-profile.json'))
    archived={'parent':inventory(A),'outer':inventory(O)}
    plan=read(A/'source-plan.json');source=read(O/'source-plan.json')
    assert source['parent_plan']==plan and source['manifest_sha256']==MANIFEST
    assert source['source_sha256']==manifest['files']['outer.py'] and source['external_pins']==manifest['external_pins']
    assert plan['out']==str(A) and plan['phases']==list(PHASES) and plan['rank_hosts']==list(HOSTS)
    assert plan['native_shapes']=={'hidden':4096,'rows':[1,2,3,4],'dtypes':['bf16','f32'],'max_payload_bytes':131072}
    assert plan['nic_counter_readonly'] is True and plan['qos_policy_changed'] is False
    assert all(plan['sources'][n]==manifest['files'][n] for n in plan['sources'])
    with (patch('subprocess.Popen',side_effect=AssertionError('NO_CHILD')),
        patch('os.open',side_effect=AssertionError('NO_LEASE')),
        patch('urllib.request.urlopen',side_effect=AssertionError('NO_HTTP')),
        patch('ctypes.CDLL',side_effect=AssertionError('NO_DLOPEN'))):
        S=load('tc_saved_outer',F/'outer.py');P=load('tc_saved_parent',F/'parent.py')
        R=load('tc_saved_rows',F/'records.py');N=load('tc_saved_nic',F/'nic-counters.py')
        reports=S.parent_reports(P,plan)
    assert outer['parent_reports']==reports and reports['local_children']==188
    assert outer['manifest_sha256']==MANIFEST and outer['source_sha256']==manifest['files']['outer.py']
    assert outer['parent_actual_EX_attested'] is True and outer['remote_closure_scope']=='SIXTEEN_COMPLETE_REMOTE_REPORTS'
    assert outer['native_component_bits']=='PASS' and outer['lease_owner_policy']=='PINNED_PARENT'
    compiled=read(S.COMPILE);assert sha(S.COMPILE)==manifest['compile_receipt_sha256']==plan['build_receipt_sha256']
    assert compiled['GPU_initialized'] is False and compiled['generated_outputs_executed'] is False
    assert all(manifest['files'][n]==v for n,v in compiled['sources'].items())
    assert sha(compiled['baseline_proven_compile_path'])==compiled['baseline_proven_compile_sha256']
    previous=read(compiled['baseline_proven_compile_path'])
    assert compiled['outputs']['baseline.so']==previous['outputs']['baseline.so']
    assert compiled['outputs']==plan['binary_pins'] and compiled['library_build_profile']==read(F/'library-profile.json')
    profile=compiled['library_build_profile']
    assert all(sha(Path(profile['library'])/n)==v for n,v in compiled['header_pins'].items())
    assert all(sha(p)==v for p,v in compiled['producer_sources'].items())
    assert all(sha(p)==v for p,v in profile['patches'].items())
    shape=read(F/'shape-profile.json');assert shape['hidden_size']==4096
    assert sha(shape['checkpoint_archive'])==shape['checkpoint_archive_sha256']
    assert all(sha(p)==v for p,v in shape['runtime_source_pins'].items())
    outer_owned=S.ledger(O/'owned',expected={'001-native-parent'})
    assert outer_owned==outer['local_owned_closure']['owner_identities']
    assert outer_owned['001-native-parent']==S.identity(read(A/'controller-owner.json'))
    S.identity(read(O/'controller-owner.json'));S.zero(read(O/'owned-zero.json')['cleanup'])
    assert read(O/'owned-zero.json')['lease'] is None
    assert sha(O/'owned-zero.json')==outer['local_owned_closure']['aggregate_sha256']
    child=read(O/'001-native-parent-output.json');assert child['exit']==0 and child['records']==[]
    expected=[P.PYTHON,'-B',str(F/'parent.py'),'--label',S.LABEL,'--manifest-sha256',MANIFEST,'--run','--nic-counters']
    assert read(O/'owned/001-native-parent-owner.json')['argv_sha256']==hashlib.sha256(json.dumps(expected,separators=(',',':')).encode()).hexdigest()
    # Bind actual read-only query output to its exact Owned argv, independently
    # of snapshot filenames. Each host has eight policy brackets.
    owners={p.name.removesuffix('-owner.json'):read(p) for p in (A/'owned').glob('*-owner.json')}
    dependencies={P.PYTHON}
    for path in plan['binary_paths'].values():
        dependencies.update(s.decode() for s in re.findall(rb'/nix/store/[a-z0-9]{32}-[^/\x00\s:]+',Path(path).read_bytes()))
    expressions=[n.value for n in ast.walk(ast.parse((F/'parent.py').read_text())) if isinstance(n,ast.Assign)
        and len(n.targets)==1 and isinstance(n.targets[0],ast.Name) and n.targets[0].id=='preflight']
    assert len(expressions)==2
    assert all(isinstance(n.func,ast.Name) and n.func.id in ('repr','sorted')
        for expr in expressions for n in ast.walk(expr) if isinstance(n,ast.Call))
    prerequisites={};ack=b'PINNED_DEPENDENCIES_AND_IB1_GID3_PRESENT\n'
    for host in HOSTS:
        ns={'__builtins__':{},'repr':repr,'sorted':sorted,'dependencies':dependencies,
            'IP':P.IP,'host':host,'native':plan['native_library']}
        # Construct only the two immutable string expressions; never run their
        # resulting remote Python source or open a library/device.
        for expr in expressions:ns['preflight']=eval(compile(ast.Expression(expr),'pinned_string','eval'),ns)
        argv=[*P.SSH,host,shlex.join([P.PYTHON,'-B','-c',ns['preflight']])]
        hashed=hashlib.sha256(json.dumps(argv,separators=(',',':')).encode()).hexdigest()
        matches=sorted(n for n,v in owners.items() if v['argv_sha256']==hashed);assert len(matches)==4
        expected={'kind':'filtered_unknown','bytes':len(ack),'sha256':hashlib.sha256(ack).hexdigest()}
        assert all([json.loads(v) for v in (A/(name+'.jsonl')).read_text().splitlines()]==[expected] for name in matches)
        prerequisites[host]={'exact_query_argv_sha256':hashed,'commands':matches,'known_success_ack':expected}
    query_receipts={}
    for host in HOSTS:
        argv=[*P.SSH,host,shlex.join(['sudo','-n',P.PYTHON,'-B','-c',(F/'nic-counters.py').read_text()])]
        hashed=hashlib.sha256(json.dumps(argv,separators=(',',':')).encode()).hexdigest()
        matches=sorted(n for n,v in owners.items() if v['argv_sha256']==hashed);assert len(matches)==8
        expected=[read(A/(lane+'-nic-'+point+'.json'))[host] for lane in PHASES for point in ('before','after')]
        for name,row in zip(matches,expected):
            assert [json.loads(v) for v in (A/(name+'.jsonl')).read_text().splitlines()]==[N.validate(row)]
        query_receipts[host]={'exact_query_argv_sha256':hashed,'commands':matches,'count':8}
    native={};data={};policies={};counters={}
    for lane in PHASES:
        first,last=read(A/(lane+'-nic-before.json')),read(A/(lane+'-nic-after.json'))
        counters[lane]={}
        for host in HOSTS:
            N.validate(first[host]);N.validate(last[host]);d=read(A/(lane+'-nic-delta.json'))['deltas'][host]
            counters[lane][host]={'deltas':d,'missing_before':first[host]['missing_keys'],'missing_after':last[host]['missing_keys'],
                'before_snapshot_sha256':sha(A/(lane+'-nic-before.json')),
                'after_snapshot_sha256':sha(A/(lane+'-nic-after.json')),
                'before_raw_command_hashes_sha256':digest(first[host]['commands']),
                'after_raw_command_hashes_sha256':digest(last[host]['commands'])}
            policies[host]={'tools':first[host]['tools'],'policy':first[host]['policy']}
        for rank,host in enumerate(HOSTS):
            key=lane+'-'+host;e=A/(key+'-evidence');remote=read(e/'remote-result.json');rows=remote['records']
            saved=[json.loads(v) for v in (e/'numeric.jsonl').read_text().splitlines()]
            typed=[v for v in saved if v.get('phase') in ('environment','native_bits','timing','affinity','completed')]
            assert typed==rows and len(rows)==80
            summary=R.complete(rows,rank,P.PHASE_TC[lane]);assert summary['native_calls']==260
            data[(lane,host)]=timings(rows)
            native[key]={'rank':rank,'TC':P.PHASE_TC[lane],'strict_summary':summary,'environment':rows[0],
                'unknown_records':len(saved)-len(typed),'remote_result_sha256':sha(e/'remote-result.json'),
                'numeric_sha256':sha(e/'numeric.jsonl'),'owners':reports['sixteen_remote_reports'][key]['owner_identities']}
    assert all(parent[k]==outer[k]=='UNASSESSED' for k in ('model_quality','physical_roofline'))
    assert all(inventory(root)==archived[key] for key,root in (('parent',A),('outer',O)))
    comparisons=describe(data)
    latency=[{k:v for k,v in row.items() if k!='per_rank_core'}|
        {'all_rank_core_metrics_sha256':digest(row['per_rank_core']),
         'event_core_effects_us':[{'host':g['host'],'logical_cpu':g['logical_cpu'],
             'tc106_minus_tc0_us':g['metrics']['event_p50_us']['tc106_minus_tc0_us']}
             for g in row['per_rank_core']]} for row in comparisons]
    return {'schema':'GLM53_MSAR_TC_ABBA_INDEPENDENT_SAVED_AUDIT_V1','status':'SAVED_NATIVE_TC_CONTROL_CONSISTENCY_VERIFIED',
        'auditor_sha256':sha(__file__),'manifest_sha256':MANIFEST,'parent_result_sha256':PARENT,'outer_result_sha256':sha(O/'result.json'),
        'frozen_inventory':{'files':11,'sha256':frozen['sha256']},
        'saved_inventory':{k:{n:v[n] for n in ('file_count','sha256')} for k,v in archived.items()},
        'compiled_library':{'receipt_sha256':sha(S.COMPILE),'output_ELF_pins':compiled['outputs'],'profile':profile,
            'header_count':len(compiled['header_pins']),'header_pins_sha256':digest(compiled['header_pins']),
            'actual_env_library_realpath_readback':True,'16_saved_preexec_library_hash_and_IB_prerequisites':prerequisites,
            'whole_past_process_memory_maps':'UNASSESSED'},
        'rank_reports':native,'latency_hidden4096':latency,'QoS_endpoint_tools_and_policy':policies,
        'NIC_phase_counters_and_raw_hashes':counters,'32_exact_owned_policy_queries':query_receipts,
        'production_health_and_cleanup_checks':parent['checks'],'parent_owned_children':188,'outer_owned_children':1,
        'actual_EX_attested_and_closed':True,'fleet_or_GPU_actions':False,'new_lease_or_child_opened':False,
        'model_quality':'UNASSESSED','physical_roofline':'UNASSESSED','whole_model_gain':'UNASSESSED',
        'limits':['Four sequential fresh TC0/106/106/0 phases; correlated ranks/core groups are not independent trials.',
            'Two identical baseline handles, including inactive second-proxy overhead; not the production one-proxy configuration.',
            'Per-core class medians and same-handle paired-window contrasts are different descriptive estimators.',
            'Eager/event/graph metrics retain distinct costs; no sampling-law, congestion or physical-bandwidth qualification.',
            'All policy endpoints match; no proof excluding transient policy changes between endpoints.',
            'Priority counters are shared-port/background evidence, not exclusive packet attribution; hosts are not summed.',
            'Saved native reports are checked; output arrays are not re-read and no native executable is rerun.']}
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--audit',action='store_true');p.add_argument('--out',type=Path);args=p.parse_args()
    if not args.audit:
        print(json.dumps({'status':'LOCAL_SOURCE_PLAN_ONLY','manifest_sha256':MANIFEST,'terminal_parent_sha256':PARENT,'new_child_or_lease':False}));return
    value=audit()
    if args.out:
        dest=args.out.absolute();assert not dest.exists() and not any(p.is_symlink() for p in (dest,*dest.parents))
        assert not any(dest.is_relative_to(root) for root in (F,A,O,Path('/nix/store')))
        with dest.open('x') as f:f.write(json.dumps(value,sort_keys=True,indent=2)+'\n')
        print(json.dumps({'status':value['status'],'receipt_sha256':sha(dest),'out':str(dest)}))
    else:print(json.dumps(value,sort_keys=True,indent=2))
if __name__=='__main__':main()
