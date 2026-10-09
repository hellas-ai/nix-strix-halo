#!/usr/bin/env python3
"""Archive a sealed failed-arm refusal locally; never relax comparator policy."""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace
import sys

sys.dont_write_bytecode=True


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run',type=Path,required=True);p.add_argument('--root-checks',type=Path,required=True)
    p.add_argument('--baseline-run',type=Path,default=Path('/mnt/Home/src/nixos-config/artifacts/glm53-campaign/runs/codex-nextn-quality-v1'))
    p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    for directory in (a.run,a.root_checks,a.baseline_run):
        assert not a.out.resolve().is_relative_to(directory.resolve()),'Output must stay outside run archives'
    assert not a.out.exists(),'Refuse to overwrite invalidation receipt'
    inventory={}
    def read(path,expected=None):
        raw=path.read_bytes();digest=hashlib.sha256(raw).hexdigest()
        assert expected is None or digest==expected,'Sealed input fingerprint mismatch'
        inventory[str(path.resolve())]=digest;return json.loads(raw)
    module_path=Path(__file__).with_name('glm53-numeric-control-compare.py')
    spec=importlib.util.spec_from_file_location('unchanged_numeric_comparator',module_path)
    tool=importlib.util.module_from_spec(spec);spec.loader.exec_module(tool)
    numeric=read(a.run/'numeric-control-receipt.json')
    assert numeric['variant']=='pm4-off' and numeric['bundle_sha256']==tool.BUNDLE_HASHES['pm4-off']
    assert numeric['status']=='FAIL_RESTORATION' and numeric['restored'] is False
    outer=read(a.root_checks/'result.json');source=read(a.root_checks/'source.json')
    before=read(a.root_checks/'before.json');after=read(a.root_checks/'after.json')
    assert outer['numeric_driver_exit']==1 and outer['same_four_boots_and_benign_dropins'] is False
    assert outer['strict_idle'] is False and outer['final_active_99_absent'] is False
    assert source['numeric_bundle_sha256']==numeric['bundle_sha256']
    assert source['parent_sha256']=='f75f8cf81c270f2f4207815e23b2d701dab09216b94b2edde0063182fa8acaa4'
    assert source['safe_manifest_sha256']=='436ab874c9bb2bb7f436fd51d0d3e372759bc3396357fc21e30e2bfcad5b2fb0'
    assert set(before['nodes'])=={'strix-1','strix-2','strix-3','strix-4'} and not before['failures']
    data_files=('plain/scores.json','plain/full.json','plain/score-self-replay.json','plain/full-self-replay.json',
        'plain/baseline-scores-replay.json','plain/baseline-full-replay.json')
    for name in data_files:
        path=a.run/name;assert sha(path)==numeric['files'][name];inventory[str(path.resolve())]=sha(path)
    configurations=[read(a.run/'plain-arm'/name,numeric['files']['plain-arm/'+name])
        for name in ('configuration.json','configuration-after.json')]
    assert configurations[0]['nodes']==configurations[1]['nodes']
    path=a.run/'plain-arm/phases.jsonl';assert sha(path)==numeric['files']['plain-arm/phases.jsonl']
    inventory[str(path.resolve())]=sha(path)
    events=[json.loads(line) for line in path.read_text().splitlines()]
    completed=[row['index'] for row in events if row.get('event')=='phase-complete' and 'index' in row]
    assert completed==[1,2,3,4,'4-baseline-scores','4-baseline-full']
    failure=read(a.run/'plain-arm/restore-failure.json',numeric['files']['plain-arm/restore-failure.json'])
    try:
        tool.compare(SimpleNamespace(baseline_run=a.baseline_run,pm4_off_run=a.run,shadow_off_run=None))
    except ValueError as error:
        assert str(error)=='Completed numeric evidence not valid/restored'
        refusal={'status':'REFUSED_UNQUALIFIED_ARM','exception_type':'ValueError','reason':str(error)}
    else:raise AssertionError('Comparator accepted invalidated arm')
    for name,digest in tool.BASE_HASHES.items():
        path=a.baseline_run/'plain'/name;assert sha(path)==digest;inventory[str(path.resolve())]=digest
    diagnostic={}
    for kind in ('scores','full'):
        name=kind+'-numeric-control.json';stored=read(a.run/name,numeric['files'][name])
        assert stored['status']=='INCONCLUSIVE_CONTROL' and stored['sampling_distribution_tested'] is False
        points=stored['full_vocab_points']
        diagnostic[kind]={'scope':'UNQUALIFIED_OWN_TRACE_DIAGNOSTIC_ONLY',
            'numeric':{key:stored['candidate'][key] for key in ('tokens_after_prefill','max_abs_delta','mean_nll_delta','rms_delta','prefill_max_abs_delta')},
            'calibration_status':stored['status'],'thresholds':stored['thresholds'],'full_point_count':len(points),
            'raw_tv_max':max((row['raw_tv'] for row in points),default=None),
            'raw_tv_mean':sum(row['raw_tv'] for row in points)/len(points) if points else None,
            'top_p_tv_max':max((row['top_p_tv'] for row in points),default=None),
            'top1_equal_points':sum(row['plain_top1']==row['trace_top1'] for row in points),
            'support_equal_points':sum(row['top_p_support_equal'] for row in points)}
    result={'status':'INVALIDATED_UNQUALIFIED_ARM','refusal':refusal,'script_sha256':sha(Path(__file__)),
        'comparator_sha256':sha(module_path),'inputs_sha256':inventory,
        'numeric_receipt':{'status':numeric['status'],'restored':numeric['restored'],'bundle_sha256':numeric['bundle_sha256']},
        'outer_parent':{'source_binding':source,'checks':{key:outer[key] for key in
            ('same_four_boots_and_benign_dropins','final_active_99_absent','strict_idle','extra_owned_cleanup_zero','numeric_driver_exit')},
            'missing_final_snapshots':sorted(set(before['nodes'])-set(after['nodes'])),'failure_types':outer['failures']},
        'numeric_phases_completed':completed,'before_after_scheduler_identity_matched':True,
        'restore_failure':failure,'own_trace_diagnostics':diagnostic,
        'policy':'Entire arm remains unqualified despite completed numerical phases. No common-original accepted-arm comparison, causal inference, numerical qualification or sampled-law PASS.',
        'restored_acceptance_relaxed':False,'sampling_distribution_tested':False,'causality_inferred':False,
        'http_gpu_ssh_services_used':False}
    for path,digest in inventory.items():assert sha(path)==digest,'Input changed during refusal audit'
    with a.out.open('x') as stream:stream.write(json.dumps(result,sort_keys=True,indent=2,allow_nan=False)+'\n')
    print(json.dumps({'status':result['status'],'receipt_sha256':sha(a.out),'comparator_refused':True}))


if __name__=='__main__':main()
