#!/usr/bin/env python3
"""CPU-only adversarial archive/alignment checks for the local comparator."""
from copy import deepcopy
import importlib.util
import json
import math
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
from unittest.mock import patch
import urllib.request

sys.dont_write_bytecode = True
spec=importlib.util.spec_from_file_location('numeric_compare_test',Path(__file__).with_name('glm53-numeric-control-compare.py'))
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
P=[.6,.3,.08,.02];Q=[.5,.3,.18,.02]
LP,LQ=[math.log(x) for x in P],[math.log(x) for x in Q]


def write(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(value,sort_keys=True,allow_nan=False)+'\n')


def fails(function):
    try:function()
    except (ValueError,KeyError):return
    raise AssertionError('Invalid local numeric evidence accepted')


def trace(kind,own=False):
    widths,count=([1,1,4,4],32) if kind=='scores' else ([1,1,4],4)
    groups=[];index=0
    for width in widths:
        group=[]
        for _ in range(width):
            token=1 if own else 0
            row={'label':'row-'+str(index),'input_ids':[0,1,2],'output_ids':[token]*count,
                'output_logprobs':[LP[token]]*count,'sampling_params':{'temperature':0 if index==0 else 1,'top_p':.95}}
            if kind=='full':row['output_vocab_logprobs']=[list(LP) for _ in range(count)]
            group.append(row);index+=1
        groups.append(group)
    return {'groups':groups,'server':{'speculative_algorithm':None},'vocab_size':4 if kind=='full' else 0}


def replay(t,path,kind,delta=0.,probabilities=LP):
    groups=[[{'label':row['label'],'input_logprobs':[lp+delta for lp in row['output_logprobs']],
        'prompt_tokens':len(row['input_ids'])+len(row['output_ids'])}] for row in m.rows(t).values()]
    points=[{'label':row['label'],'position':pos,'logprobs':list(probabilities)}
        for row in m.rows(t).values() for pos in (1,3)] if kind=='full' else []
    return {'trace_sha256':m.sha(path),'geometry':'serial','groups':groups,'points':points,'server':{'speculative_algorithm':None}}


def baseline(directory):
    base=directory/'original';plain=base/'plain';hashes={}
    for kind,name in [('scores','score-self-replay'),('full','full-self-replay')]:
        t=trace(kind);p=plain/(kind+'.json');write(p,t)
        r=replay(t,p,kind);write(plain/(name+'.json'),r)
        hashes[kind+'.json']=m.sha(p);hashes[name+'.json']=m.sha(plain/(name+'.json'))
    return base,hashes


def arm(directory,variant,base):
    path=directory/variant
    for kind,name in [('scores','score-self-replay'),('full','full-self-replay')]:
        own=trace(kind,own=True);p=path/'plain'/(kind+'.json');write(p,own)
        write(path/'plain'/(name+'.json'),replay(own,p,kind,delta=.01))
        original=json.loads((base/'plain'/(kind+'.json')).read_bytes())
        write(path/'plain'/('baseline-'+kind+'-replay.json'),replay(original,base/'plain'/(kind+'.json'),kind,delta=.02,probabilities=LQ))
    for name in ('configuration','configuration-after'):
        write(path/'plain-arm'/(name+'.json'),{'nodes':{'rank0':{'pid':123,'birth':456}}})
    write(path/'numeric-control-receipt.json',{'variant':variant,'bundle_sha256':m.BUNDLE_HASHES[variant],
        'restored':True,'status':'INCONCLUSIVE_CONTROL','files':{str(p.relative_to(path)):m.sha(p) for p in path.rglob('*') if p.is_file()}})
    return path


def direct_checks(directory):
    t=trace('full');p=directory/'direct-trace.json';write(p,t)
    r=replay(t,p,'full');m.validate_trace(t,'full');m.validate_replay(r,t,m.sha(p),'full')
    for mutation in ('sha','labels','length','prefix-count','point-position','point-duplicate','nan','mass','explicit-prefix'):
        wrong=deepcopy(r)
        if mutation=='sha':wrong['trace_sha256']='0'*64
        elif mutation=='labels':wrong['groups'][0][0]['label']='unknown'
        elif mutation=='length':wrong['groups'][0][0]['input_logprobs'].pop()
        elif mutation=='prefix-count':wrong['groups'][0][0]['prompt_tokens']+=1
        elif mutation=='point-position':wrong['points'][0]['position']=0
        elif mutation=='point-duplicate':wrong['points'][-1]=deepcopy(wrong['points'][0])
        elif mutation=='nan':wrong['points'][0]['logprobs'][0]=float('nan')
        elif mutation=='mass':wrong['points'][0]['logprobs']=[-1.]*4
        else:wrong['groups'][0][0]['input_ids']=[3,3,3]
        fails(lambda:m.validate_replay(wrong,t,m.sha(p),'full'))
    wrong=deepcopy(t);wrong['groups'][0][0]['output_logprobs'][0]-=.1
    fails(lambda:m.validate_trace(wrong,'full'))
    for value in (float('inf'),float('-inf'),float('nan')):fails(lambda:m.vector([value,*LP[1:]]))
    result=m.compare_vectors(LP,LQ)
    assert abs(result['raw_tv']-.1)<1e-12 and result['top1_equal'] and result['support_overlap']['jaccard']==1
    assert abs(result['top_p_tv']-(.1/.98))<1e-12
    changed=m.compare_vectors(LP,[math.log(x) for x in (.51,.46,.02,.01)])
    assert changed['support_overlap']['removed']==1 and changed['support_overlap']['jaccard']==2/3


def main():
    with tempfile.TemporaryDirectory() as tmp,patch.object(m,'VOCAB',4):
        directory=Path(tmp);base,hashes=baseline(directory)
        with patch.object(m,'BASE_HASHES',hashes):
            args=SimpleNamespace(baseline_run=base,pm4_off_run=None,shadow_off_run=None)
            missing=m.compare(args);assert all(row['status']=='UNAVAILABLE' for row in missing['arms'].values())
            pm4=arm(directory,'pm4-off',base);args.pm4_off_run=pm4
            before={str(p):m.sha(p) for p in directory.rglob('*') if p.is_file()}
            one=m.compare(args)
            assert one['arms']['shadow-off']['status']=='UNAVAILABLE'
            assert one['arms']['pm4-off']['recorded_driver_status']=='INCONCLUSIVE_CONTROL'
            common=one['arms']['pm4-off']['common_original_vs_baseline_prefill']
            assert abs(common['scores']['chosen_id_suffix_prefill']['after_prefill']['mean_logprob_delta']-.02)<1e-12
            assert abs(common['full']['point_vectors']['raw_tv_max']-.1)<1e-12
            own=one['arms']['pm4-off']['own_trace_control']['scores']
            assert abs(own['after_prefill']['mean_nll_delta']-.01)<1e-12
            assert own['status']=='INCONCLUSIVE_CONTROL' and own['thresholds']['absolute_cap']==.02 and own['thresholds']['mean_cap']==.005
            assert before=={str(p):m.sha(p) for p in directory.rglob('*') if p.is_file()}
            shadow=arm(directory,'shadow-off',base);args.shadow_off_run=shadow
            both=m.compare(args)
            assert both['pm4_off_vs_shadow_off_common_original']['full']['point_vectors']['raw_tv_max']==0
            assert both['sampling_distribution_tested'] is False and both['causality_inferred'] is False
            direct_checks(directory)
            # Completion fingerprints catch edits before they can change a result.
            p=pm4/'plain/baseline-scores-replay.json';original=p.read_bytes();p.write_bytes(original+b' ')
            fails(lambda:m.compare(args));p.write_bytes(original)
            # No overwriting run archives or an existing report, even with valid inputs.
            with patch.object(sys,'argv',['tool','--baseline-run',str(base),'--out',str(base/'report.json')]):fails(m.main)
            out=directory/'existing.json';out.write_text('{}')
            with patch.object(sys,'argv',['tool','--baseline-run',str(base),'--out',str(out)]):fails(m.main)
    print('PASS: one/both unavailable states; fixed common prefixes versus changed own generated IDs; receipt/input hashes; exact point/prefix/count alignment; nonfinite/unnormalized/selected-ID mismatch rejection; TV/support arithmetic; independent own INCONCLUSIVE caps; archive preservation. CPU only, no sampled-law or causal PASS.')


if __name__=='__main__':
    with patch.object(urllib.request,'urlopen',side_effect=AssertionError('Local CPU checks prohibit network')):main()
