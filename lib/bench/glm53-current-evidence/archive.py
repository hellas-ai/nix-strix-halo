#!/usr/bin/env python3
"""Archive already saved fixed-label typed evidence; no subprocess/network calls."""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
META='codex-current-service-watchdog-inspection-v1'
DUP='codex-duplicate-decode-control-v2-repeat1'
INNER_SHA='76829364aff43119e58e05890923a29ab418c96b48d08756b332e61e034cb28e'
PARENT_SHA='16243b72f4e90c0cc441be3e4da05a7b91153b509d7e432c02820dc5f5faf541'
DRIVER_SHA='aafd88434015ab17d9d640f21abdb83f62c6a14eecb305330ef24e0c09dcc1f8'
SAFE_SHA='436ab874c9bb2bb7f436fd51d0d3e372759bc3396357fc21e30e2bfcad5b2fb0'
HOSTS=tuple('strix-'+str(i) for i in range(1,5))
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def read(path):return json.loads(path.read_text())
def inventory(root):return {str(p.relative_to(root)):sha(p) for p in sorted(root.rglob('*')) if p.is_file() and '__pycache__' not in p.parts}
def verify(root,name,expected):
    p=root/name;assert sha(p)==expected
    files=read(p)['files']
    for rel,wanted in files.items():
        r=Path(rel);assert not r.is_absolute() and '..' not in r.parts
        assert sha(root/r)==wanted,rel
    return dict(manifest=str(p),manifest_sha256=expected,files_verified=len(files),files=files)
def cleanups(root):
    result={}
    for p in sorted(root.rglob('*cleanup.json')):
        v=read(p);assert v['status']=='PASS' and v['remaining_owned_descendants']==[],str(p)
        result[str(p.relative_to(root))]={'status':'PASS','remaining':0,'sha256':sha(p),
          'leader_reserved_until_cleanup':v.get('leader_reserved_until_cleanup',False)}
    return result
def owners(root):
    result={}
    for p in sorted(root.rglob('*owner.json')):
        v=read(p);assert type(v['pid']) is int and v['pid']>1 and type(v['birth']) is int
        result[str(p.relative_to(root))]={k:v[k] for k in ('pid','birth','pgid','session')}
    return result

def metadata(G):
    frozen=G/'codex/metadata-inspection-parent-frozen-v2'
    sources={'parent':verify(frozen,'manifest.json',PARENT_SHA)}
    plan=read(frozen/'plan.json')
    spec=importlib.util.spec_from_file_location('saved_metadata_schema',frozen/'src/schema.py')
    schema=importlib.util.module_from_spec(spec);spec.loader.exec_module(schema)
    for mode,entry in plan['helpers'].items():sources[mode]=verify(Path(entry['bundle']),'manifest.json',entry['manifest_sha256'])
    run=G/'runs'/META;r=read(run/'result.json');assert r['status']=='PASS' and len(r['cases'])==6
    controller=read(run/'controller-owner.json')
    assert controller['manifest_sha256']==PARENT_SHA and controller['parent_source_sha256']==sha(frozen/'src/parent.py')
    assert controller['python_sha256']==plan['python_sha256']
    values={};pins={}
    expected={(h,'service') for h in HOSTS}|{('strix-1','watchdog'),('strix-4','watchdog')}
    seen=set()
    for case in r['cases']:
        host,mode=case['hostname'],case['mode'];assert (host,mode) in expected and (host,mode) not in seen;seen.add((host,mode))
        assert case['status']=='PASS';schema.validate(case['data']);schema.validate(case['cleanup'])
        assert case['cleanup']['remaining_owned_descendants']==[] and case['cleanup']['previous_boot_receipts_ignored'] is False
        data=case['data']['data'];node=run/'nodes'/host/mode;context=read(node/'bootstrap-context.json')
        assert context['manifest_sha256']==PARENT_SHA
        helper=plan['helpers'][mode];assert context['helper_manifest_sha256']==helper['manifest_sha256']
        assert context['helper_entry_sha256']==sha(Path(helper['bundle'])/helper['entry'])
        assert context['node_guardian_source_sha256']==sha(frozen/'src/node-parent.py')
        for tool,pin in plan['tools'].items():assert context['tools'][tool]['sha256']==pin['sha256']
        guardian=read(node/'controller-owner.json');observer=read(node/'helper/controller-owner.json')
        assert guardian['helper_sha256']==sha(frozen/'src/node-parent.py') and guardian['manifest_sha256']==PARENT_SHA
        assert guardian['boot']==context['boot']==observer['boot_before']
        source_key='source_sha256' if mode=='service' else 'helper_sha256'
        tool='systemctl' if mode=='service' else 'busctl'
        assert observer[source_key]==context['helper_entry_sha256'] and observer[tool+'_sha256']==plan['tools'][tool]['sha256']
        for ordinal in (1,2):
            if mode=='service':
                argv=[context['tools'][tool]['resolved'],'--no-pager','--all','show','glm53-serve.service']
                argv+=['--property='+k for k in sorted(('ActiveState','SubState','MainPID','NRestarts','DropInPaths'))]
                name='show-'+str(ordinal)
            else:
                prop=('RuntimeWatchdogUSec','RebootWatchdogUSec')[ordinal-1]
                argv=[context['tools'][tool]['resolved'],'--system','--no-pager','--json=short','--auto-start=no','--allow-interactive-authorization=no','--timeout=2',
                  'get-property','org.freedesktop.systemd1','/org/freedesktop/systemd1','org.freedesktop.systemd1.Manager',prop]
                name='query-'+str(ordinal)
            assert read(node/'helper'/(name+'-owner.json'))['argv_sha256']==hashlib.sha256(json.dumps(argv,separators=(',',':')).encode()).hexdigest()
        pins[host+'/'+mode]={'boot':context['boot'],'helper_manifest_sha256':context['helper_manifest_sha256'],
            'helper_entry_sha256':context['helper_entry_sha256'],'guardian_sha256':context['node_guardian_source_sha256'],
            'tool_sha256':{k:v['sha256'] for k,v in context['tools'].items()}}
        if mode=='service':
            s=data['snapshot'];assert s['same_boot'] and s['service_properties_unchanged']
            assert s['before']['ActiveState']=='active' and s['before']['SubState']=='running' and s['before']['NRestarts']==0
            assert s['main_identity']['status']=='STABLE_DURING_INSPECTION'
            assert s['boot_before']==context['boot']==s['boot_after']
            assert len(s['dropins']['files'])==1
            assert s['dropins']['files'][0]['path']=='/run/systemd/system/glm53-serve.service.d/50-path.conf'
            assert s['dropins']['runtime_50_99']==[{'path':'/run/systemd/system/glm53-serve.service.d/50-path.conf','exists':True},{'path':'/run/systemd/system/glm53-serve.service.d/99-glm53.conf','exists':False}]
            values[host]={'boot':s['boot_before'],'service':s['before'],'main_identity':s['main_identity'],'dropins':s['dropins']}
        else:
            v=data['inspection'];assert v['same_boot'] and not v['errors'] and v['current_setting_only']
            assert v['hardware_programmed_timeout_or_old_reboot_value_proven'] is False
            assert v['values_usec']=={'RuntimeWatchdogUSec':60000000,'RebootWatchdogUSec':30000000}
            values[host]['watchdog_current_values_usec']=v['values_usec']
    assert seen==expected
    cls=cleanups(run);ows=owners(run)
    return dict(status='PASS_TYPED_SAVED_METADATA',run=str(run),values=values,sources=sources,node_source_binary_pins=pins,
        all_cleanup_status='PASS_ZERO_OWNED_DESCENDANTS',cleanup_receipts=cls,owner_receipts=ows,inventory=inventory(run),
        production_API_health_proven_by_metadata=False,hardware_timeout_or_historical_value_proven=False,
        controller_source_and_tool_pins_verified=True,query_argv_hashes_verified=12,
        source_binary_derivation_correspondence='UNASSESSED',independent_live_operations=False)

def duplicate(G):
    run=G/'runs'/DUP;checks=G/'runs'/(DUP+'-root-checks');inner=run/'duplicate-decode-receipt.json'
    assert sha(inner)==INNER_SHA;r=read(inner);assert r['status']=='PASS_DECODE_SELF_CONTROL' and r['restored'] and r['failure'] is None
    assert len(r['files'])==55
    for rel,wanted in r['files'].items():
        p=Path(rel);assert not p.is_absolute() and '..' not in p.parts;assert sha(run/p)==wanted
    source=read(checks/'source.json');assert source['duplicate_bundle_sha256']==DRIVER_SHA and source['safe_manifest_sha256']==SAFE_SHA
    frozen=G/'codex/forced-reference-arm-v2';src=verify(frozen,'bundle.json',DRIVER_SHA)
    safe=verify(G/'prefill/codex/safe-gate-fixture-v3','manifest.json',SAFE_SHA)
    outer=read(checks/'result.json')
    booleans=('same_four_boots_and_benign_dropins','final_active_99_absent','strict_idle','extra_owned_cleanup_zero','outer_qualified')
    assert all(outer[k] is True for k in booleans);assert outer['wrapper_exit']==0 and outer['inner_driver_exit']==0
    before=read(checks/'before.json');after=read(checks/'after.json');assert not before['failures'] and not after['failures']
    assert set(before['nodes'])==set(after['nodes'])==set(HOSTS)
    for host in HOSTS:
        assert before['nodes'][host]['boot']==after['nodes'][host]['boot']
        assert before['nodes'][host]['dropins']==after['nodes'][host]['dropins']
    idle=read(checks/'idle-after.json')['loads'];assert idle
    keys=('num_running_reqs','num_waiting_reqs','num_active_tokens','num_prealloc_ready_tokens')
    assert all(row[k]==0 for row in idle for k in keys)
    c=read(run/'forced-coverage.json');assert c['status']=='PASS_DUPLICATE_DECODE_COVERAGE'
    assert set(c['per_rank'])==set(HOSTS);assert sorted(x['rank'] for x in c['per_rank'].values())==[0,1,2,3]
    for row in c['per_rank'].values():
        assert row['forced_positions']==688 and row['decode_positions']==656
        assert all(x['forced_positions']==344 and x['decode_positions']==328 for x in row['passes'].values())
    report=read(run/'decode-control.json');assert report['status']=='PASS_DECODE_SELF_CONTROL'
    control=report['duplicate_decode_control'];chosen=0;vectors=0;metric={}
    direct_chosen=0;direct_vectors=0
    for mode in ('scores','full'):
        d=control[mode]['A_minus_B'];assert d['max_abs_delta']==0 and d['mean_nll_delta']==0 and d['rms_delta']==0 and d['prefill_max_abs_delta']==0
        assert control[mode]['calibrated_limits']['max_abs_logprob']==.002 and control[mode]['calibrated_limits']['abs_mean_nll']==.0005
        chosen+=d['outputs_after_prefill'];vectors+=len(d['full_points'])
        for p in d['full_points']:
            assert p['max_abs_logprob_delta']==p['raw_tv']==p['raw_kl_plain_to_trace']==p['top_p_tv']==0 and p['top_p_support_equal'] is True
        metric[mode]={k:d[k] for k in ('max_abs_delta','mean_nll_delta','rms_delta','prefill_max_abs_delta','outputs_after_prefill')}
        a=read(run/'plain/A'/(mode+'.json'));b=read(run/'plain/B'/(mode+'.json'))
        # Phase-specific fixture/RID metadata differs. Compare actual inputs and
        # sampling settings for each paired request, never those phase labels.
        assert a['vocab_size']==b['vocab_size']
        if mode=='full':assert a['vocab_size']==154880
        assert len(a['groups'])==len(b['groups'])
        for ag,bg in zip(a['groups'],b['groups']):
            assert len(ag)==len(bg)
            for av,bv in zip(ag,bg):
                assert av['input_ids_sha256']==bv['input_ids_sha256'] and av['input_ids']==bv['input_ids']
                assert av['sampling_params']==bv['sampling_params'] and av['output_ids']==bv['output_ids']
                assert av['output_logprobs']==bv['output_logprobs'];direct_chosen+=len(av['output_ids'])-1
                if mode=='full':
                    assert av['output_vocab_logprobs']==bv['output_vocab_logprobs']
                    direct_vectors+=len(av['output_vocab_logprobs'])-1
        for phase in ('A','B'):assert sha(run/'plain'/phase/(mode+'.json'))==report['input_sha256']['plain/'+phase+'/'+mode+'.json']
        assert sha(frozen/'baseline'/(mode+'.json'))==report['input_sha256']['baseline/'+mode+'.json']
    assert chosen==direct_chosen==328 and vectors==12 and direct_vectors==18
    flags=('candidate_quality_tested','sampling_distribution_tested','normal_unforced_hook_preservation_assessed','extend_recollected')
    assert all(report[k] is False and r[k] is False for k in flags)
    return dict(status='QUALIFIED_DUPLICATE_DECODE_SELF_CONTROL_ONLY',run=str(run),root_checks=str(checks),inner_receipt_sha256=INNER_SHA,
        sealed_files_verified=55,sealed_inventory=r['files'],frozen_driver=src,safe_fixture=safe,
        outer_checks={k:outer[k] for k in booleans},exit_codes={'inner':0,'outer':0},all_rank_coverage=c['per_rank'],
        chosen_positive_positions_exact=chosen,reported_full_vector_points_exact=vectors,
        independently_compared_postprefill_full_vector_arrays=direct_vectors,metrics=metric,
        calibrated_limits={'max_abs_logprob':.002,'abs_mean_nll':.0005},
        root_checks_inventory=inventory(checks),inner_inventory=inventory(run),
        owned_cleanup_receipts={'inner':cleanups(run),'outer':cleanups(checks)},
        qualification_limits={k:False for k in flags}|{'model_quality_pass':False,'sampled_law_pass':False,'roofline_pass':False,'fleet_exclusivity_proven':False},
        independent_live_operations=False)
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--campaign',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=True)
    for name,fn in (('service-watchdog',metadata),('duplicate-control',duplicate)):
        value=fn(a.campaign);path=a.out/(name+'.json');path.write_text(json.dumps(value,sort_keys=True,separators=(',',':'))+'\n')
        print(json.dumps({'archive':name,'sha256':sha(path),'status':value['status']},sort_keys=True))
if __name__=='__main__':main()
