#!/usr/bin/env python3
"""Installed-source feasibility checks; never a model or sampled-law PASS."""
import argparse
import ast
import hashlib
import json
import math
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import patch

import torch


FILES = (
    'srt/speculative/spec_registry.py', 'srt/speculative/spec_info.py',
    'srt/configs/model_config.py', 'srt/models/glm5_next_nextn.py',
    'srt/models/glm5_next.py', 'srt/speculative/eagle_worker_v2.py',
    'srt/speculative/eagle_worker_common.py', 'srt/speculative/eagle_utils.py',
    'srt/speculative/spec_utils.py', 'srt/speculative/adaptive_spec_params.py',
    'kernels/ops/speculative/reject_sampling.py',
    'srt/sampling/glm53_forced_decode_reference.py', 'srt/layers/sampler.py',
    'srt/layers/logprob_processor.py',
    'srt/managers/scheduler_components/batch_result_processor.py',
    'srt/managers/tokenizer_manager.py',
    'srt/model_executor/runner/glm53_graph_timing.py',
    'srt/speculative/eagle_draft_cuda_graph_runner.py',
    'srt/layers/attention/linear/kda_backend.py',
)


def sha(path): return hashlib.sha256(path.read_bytes()).hexdigest()


def extract(path, name, namespace):
    nodes = [n for n in ast.walk(ast.parse(path.read_text()))
             if isinstance(n, ast.FunctionDef) and n.name == name]
    assert len(nodes) == 1, name
    tree = ast.Module(body=[ast.ImportFrom(module='__future__',
        names=[ast.alias(name='annotations')], level=0), nodes[0]], type_ignores=[])
    exec(compile(ast.fix_missing_locations(tree), str(path), 'exec'), namespace)
    return nodes[0]


def installed_checks(source):
    namespace = {'torch': torch}
    eagle = source/'srt/speculative/eagle_utils.py'
    sampler = source/'srt/layers/sampler.py'
    specs = source/'srt/speculative/spec_utils.py'
    extract(eagle, '_glm53_hip_chain_target_probs', namespace)
    extract(sampler, 'top_k_top_p_min_p_sampling_from_probs_torch', namespace)
    extract(specs, '_verify_commit_step_indices', namespace)
    cases = []
    for bs, width, lengths in ((1, 4, [1]), (1, 4, [4]), (4, 2, [1, 2, 1, 2])):
        logits = torch.tensor([[((row+3)*(v+2)%23)/5-v/6 for v in range(13)]
                               for row in range(bs*width)], dtype=torch.float32)
        info = NS(temperatures=torch.ones(bs,1), top_ps=torch.full((bs,),.95),
                  top_ks=torch.full((bs,),1<<30), min_ps=torch.zeros(bs),
                  need_top_k_sampling=False, need_top_p_sampling=True, need_min_p_sampling=False)
        target = namespace['_glm53_hip_chain_target_probs'](logits,info,width)
        plain = torch.softmax(logits,dim=-1)
        # Only the actual filter is under test. Replace the draw to avoid RNG.
        with patch.object(torch,'multinomial',side_effect=lambda p,num_samples:p.argmax(-1,keepdim=True)):
            _,weights,ids,_ = namespace['top_k_top_p_min_p_sampling_from_probs_torch'](
                plain,torch.full((bs*width,),1<<30),torch.full((bs*width,),.95),
                torch.zeros(bs*width),False,None,torch.zeros(bs*width,dtype=torch.long),
                return_filtered_probs=True)
        # Normalize while still sorted, matching the target's reduction order.
        # The plain multinomial receives these unnormalized sorted weights.
        weights /= weights.sum(-1,keepdim=True)
        reconstructed = torch.zeros_like(weights).scatter_(-1,ids.long(),weights)
        assert torch.equal(target,reconstructed)
        assert torch.isfinite(target).all() and torch.allclose(target.sum(-1),torch.ones(bs*width))
        accepted = torch.tensor([[b*width+j if j<length else -1 for j in range(width)]
                                 for b,length in enumerate(lengths)],dtype=torch.int32)
        batch = NS(mamba_track_indices=None)
        steps,tracking = namespace['_verify_commit_step_indices'](batch=batch,
            accept_index=accepted,accept_lens=torch.tensor(lengths,dtype=torch.int32),draft_token_num=width)
        assert steps.tolist() == [length-1 for length in lengths] and tracking is None
        cases.append({'batch_size':bs,'width':width,'accept_lengths':lengths,
                      'cpu_target_plain_filter_equal':True,'commit_step_indices':steps.tolist()})
    tree = ast.parse((source/'srt/speculative/eagle_worker_common.py').read_text())
    verify = next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='run_eagle_verify')
    calls = sorted((n.lineno,ast.unparse(n.func)) for n in ast.walk(verify) if isinstance(n,ast.Call))
    ordered = ('target_worker.forward_batch_generation','eagle_sample',
               'commit_mamba_states_after_verify','compute_spec_logprobs','GenerationBatchResult')
    positions = [next(line for line,name in calls if name==want) for want in ordered]
    assert positions == sorted(positions)
    assert '_RESERVED_ALIASES = frozenset({"NEXTN"})' in (source/FILES[0]).read_text()
    assert 'return EAGLEWorkerV2' in (source/FILES[1]).read_text()
    assert 'Glm5NextForConditionalGenerationNextN' in (source/FILES[2]).read_text()
    hook = (source/'srt/sampling/glm53_forced_decode_reference.py').read_text()
    assert 'runner.spec_algorithm.is_none()' in hook and 'params.max_new_tokens == len(ids)' in hook
    assert 'sampling_mask_batch_indices is None' in hook
    assert 'GLM53_GRAPH_TIMING' not in (source/'srt/speculative/eagle_draft_cuda_graph_runner.py').read_text()
    return {'cpu_cases':cases, 'verify_source_order':dict(zip(ordered,positions)),
            'native_nextn_eagle_v2_alias':True, 'existing_hook_plain_only_all_outputs_forced':True,
            'draft_graph_timing_not_instrumented':True}


def analytic_checks():
    # At each prefix separately: accepted q mass plus residual mass equals p.
    # There is no independence assumption about acceptance at different prefixes.
    pairs = (([.55,.45],[.8,.2]),([.2,.8],[.7,.3]),([.75,.25],[.1,.9]))
    laws=[]
    for p,q in pairs:
        accepted=[min(a,b) for a,b in zip(p,q)]
        residual=[max(a-b,0) for a,b in zip(p,q)]
        rejection=1-sum(accepted)
        assert abs(sum(residual)-rejection)<1e-12
        law=[a+r for a,r in zip(accepted,residual)]
        assert max(abs(a-b) for a,b in zip(law,p))<1e-12
        laws.append(law)
    p0,p1a,p1b=laws
    joint=[p0[0]*p1a[0],p0[0]*p1a[1],p0[1]*p1b[0],p0[1]*p1b[1]]
    assert abs(sum(joint)-1)<1e-12
    # Two selected branches, each conditional top1 in the diagnostic category.
    expected=p0[0]*max(p1a)+p0[1]*max(p1b)
    assert abs(expected-.7775)<1e-12
    # Bound round means, so C4's four rows are not counted as independent samples.
    # 17 disjoint bins plus the selected-branch conditional-top1 aggregate.
    rounds,categories,family,alpha=1024,18,4,.001
    radius=math.sqrt(math.log(2*categories*family/alpha)/(2*rounds))
    assert 1-expected>radius+.002
    return {'conditional_mass_identity_cases':3,'two_output_joint_mass':joint,
            'toy_expected_selected_conditional_top1_mass':expected,
            'toy_greedy_second_mass':1.0,'rounds':rounds,'max_categories':categories,
            'family_arms_geometries':family,'family_alpha':alpha,'hoeffding_radius':radius,
            'acceptance_independence_assumed':False,'within_c4_rows_independent_assumed':False,
            'scope':'Exact finite arithmetic/prospective test power, not installed GPU RNG or model law.'}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source',type=Path,required=True)
    parser.add_argument('--out',type=Path)
    args=parser.parse_args()
    result={'status':'PASS_CPU_SOURCE_FEASIBILITY_ONLY','source':str(args.source),
        'source_sha256':{name:sha(args.source/name) for name in FILES},
        'script_sha256':sha(Path(__file__)), 'installed_checks':installed_checks(args.source),
        'analytic_checks':analytic_checks(), 'model_numerical_pass':False,
        'sampled_law_pass':False,'live_actions':False,
        'unresolved_live_dependencies':['restored duplicate DECODE calibration',
            'same-runtime normal unforced to forced bridge',
            'normal NEXTN target/commit numerical comparison',
            'prospective finite-partition plain and NEXTN draws'],
        'unresolved_source_coverage':'No per-request round commit/accept_index log or every-draw actual C4 proof in this package.'}
    data=json.dumps(result,sort_keys=True,indent=2,allow_nan=False)+'\n'
    if args.out:
        with args.out.open('x') as stream:stream.write(data)
    else:print(data,end='')


if __name__=='__main__':main()
