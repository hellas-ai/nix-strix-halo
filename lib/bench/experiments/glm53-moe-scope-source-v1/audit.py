#!/usr/bin/env python3
"""Saved/source-only scope evidence. Never loads Torch, native libraries or devices."""
import argparse
import ast
import copy
import hashlib
import json
from pathlib import Path
import sys
import types
sys.dont_write_bytecode = True
G = Path('/mnt/Home/src/nixos-config/artifacts/glm53-campaign')
RUN = G/'runs/codex-moe-operand-capture-v2'
RUNTIME = '/nix/store/0wm0d9hfnj9fz6kkr3l18a6hir5h5z47-sglang-rocm-gfx1151-moe-operands-0.5.20'
ROOT = Path(RUNTIME)/'lib/python3.13/site-packages/sglang'
SERVE = Path('/nix/store/fwd550rb4369f244b4dlkv445zky3cz6-glm53-serve/bin/glm53-serve')
NODE = Path('/nix/store/sv4cy8imw63axx9s0kw7rkghyfmd3fqp-glm53-node.sh')
HERE = Path(__file__).resolve().parent

def sha(data):
    return hashlib.sha256(data).hexdigest()

def read(path, pins):
    raw = path.read_bytes(); pins[str(path)] = sha(raw)
    return json.loads(raw)

def body(name, function, cls=None):
    tree = ast.parse((ROOT/name).read_text())
    parent = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == cls) if cls else tree
    return copy.deepcopy(next(n for n in parent.body if isinstance(n, ast.FunctionDef) and n.name == function))

def method(name, function, ns, cls=None):
    node = body(name, function, cls); node.decorator_list = []; node.returns = None
    for arg in (*node.args.args, *node.args.posonlyargs, *node.args.kwonlyargs): arg.annotation = None
    exec(compile(ast.fix_missing_locations(ast.Module(body=[node], type_ignores=[])), name, 'exec'), ns)
    return ns[function]

def source_controls():
    # Execute the actual nondraft initialization and trivial-dispatch methods.
    metadata = object(); published = []; recorded = []
    ns = {'get_exec': lambda: types.SimpleNamespace(moe=types.SimpleNamespace(init_expert_location='trivial',is_ep_scale_joiner=False)),
          'ExpertLocationMetadata': types.SimpleNamespace(init_trivial=lambda config,rank: metadata)}
    compute = method('srt/eplb/expert_location.py','compute_initial_expert_location_metadata',ns)
    assert compute(object(),0) is metadata
    ns.update(compute_initial_expert_location_metadata=compute,set_global_expert_location_metadata=published.append,
      get_global_expert_location_metadata=lambda:published[-1],set_global_expert_distribution_recorder=recorded.append,
      ExpertDistributionRecorder=types.SimpleNamespace(init_new=lambda m,rank:(m,rank)),
      envs=types.SimpleNamespace(SGLANG_LOG_EXPERT_LOCATION_METADATA=types.SimpleNamespace(get=lambda:False)))
    init = method('srt/model_executor/model_runner.py','maybe_init_expert_location_metadata',ns,'ModelRunner')
    init(types.SimpleNamespace(is_draft_worker=False,ps=types.SimpleNamespace(moe_ep_rank=0,tp_rank=0),model_config=object()))
    assert published == [metadata] and recorded == [(metadata,0)]
    # Global presence differs from whether TopK actually remaps routed IDs.
    cfg = types.SimpleNamespace(enable_eplb=False,init_expert_location='trivial',ep_num_redundant_experts=0)
    ns = {'get_server_args':lambda:object(),'get_exec':lambda:types.SimpleNamespace(moe=cfg)}
    remap = method('srt/layers/moe/topk.py','_eplb_remap_enabled',ns)
    assert remap() is False
    for key,value in (('enable_eplb',True),('init_expert_location','nontrivial'),('ep_num_redundant_experts',1)):
        old=getattr(cfg,key);setattr(cfg,key,value);assert remap() is True;setattr(cfg,key,old)
    # CPU=0 alone does not exclude group offload. Actual factory executes both paths.
    cfg = types.SimpleNamespace(cpu_offload_gb=0,offload_group_size=-1,offload_num_in_group=1,offload_prefetch_step=1,offload_mode='cpu')
    ns={'get_exec':lambda:types.SimpleNamespace(offload=cfg),'get_parallel':lambda:types.SimpleNamespace(dp_size=1),
        'NoopOffloader':lambda:'noop','OffloaderV1':lambda **kw:('v1',kw),'OffloaderV2':lambda **kw:('v2',kw)}
    offload=method('srt/utils/offloader.py','create_offloader',ns)
    assert offload(0)=='noop';cfg.offload_group_size=1;assert offload(0)[0]=='v2'
    return {'actual_nondraft_trivial_metadata_publication':True,'actual_topk_identity_remap_skip_and_three_negatives':True,
            'actual_offloader_cpu_zero_group_positive_counterexample':True,
            'scope':'AST-extracted methods, CPU dependency surrogates; no live object/tensor attestation'}

def audit():
    pins={}
    selected=read(G/'codex/moe-observer-build-v2/candidate-selected-server-info-v2.json',pins)
    fields=selected['fields']
    observed={key:value['value'] for key,value in fields.items() if value['present']}
    assert observed['tp_size']==4 and observed['ep_size']==observed['dp_size']==observed['pp_size']==1
    assert observed['moe_runner_backend']=='triton' and observed['enable_eplb'] is False
    assert observed['cpu_offload_gb']==0 and observed['enable_memory_saver'] is False
    env=read(RUN/'expected-env.json',pins)
    assert env['GLM_EXTRA_ARGS']=='--prefill-decode-interval 4' and env['GLM_RUNTIME']==RUNTIME
    assert env['GLM_SERVE_BIN']==str(SERVE)
    source=read(RUN/'source-sha256.json',pins)
    for name in ('parent-arm.py','src/glm_arm.sh','src/glm_rank.sh','expected-env.json'):
        assert sha((RUN/name).read_bytes())==source[name]
        pins[str(RUN/name)]=source[name]
    # Reproduce EXACT shell command-substitution / printf body (including trailing newline).
    dropin='[Service]\nExecStart=\nExecStart=/run/current-system/sw/bin/bash '+str(RUN/'src')+'/glm_rank.sh\nEnvironment=GLM_RUNTIME='+RUNTIME
    keep=''
    for key,value in sorted(env.items()):
        if key=='GLM_RUNTIME':continue
        assert type(value) is str and '\n' not in value and '"' not in value
        dropin+='\nEnvironment="'+key+'='+value+'"';keep+=key+' '
    dropin+='\nEnvironment="GLM_KEEP_ENV='+keep+'"\n'
    identity=read(RUN/'producer-identities.json',pins)
    for host,rank in (('strix-3',0),('strix-4',1),('strix-2',2),('strix-1',3)):
        before=read(RUN/('candidate-before-'+host+'.json'),pins)
        after=read(RUN/('candidate-after-'+host+'.json'),pins)
        assert before==after and before['rank']==rank
        assert before['dropins']==[{'path':'/run/systemd/system/glm53-serve.service.d/99-glm53.conf','sha256':sha(dropin.encode())}]
        assert identity['ranks'][str(rank)]==dict(boot=before['boot'],**before['scheduler'])
        for key,val in (('SGLANG_USE_AITER','0'),('GLM_RUNTIME',RUNTIME)):
            actual=before['scheduler_configuration'][key]
            assert actual==dict(matches_expected=True,present=True,value_bytes=len(val.encode()),value_sha256=sha(val.encode()))
    structure=read(RUN/'operand-structure-checked.json',pins)
    assert structure['status']=='PASS_SAVED_OPERAND_STRUCTURE'
    assert [r['records'] for r in structure['ranks']]==[2818]*4
    assert [r['transfers'] for r in structure['ranks']]==[784]*4
    for row in structure['ranks']:
        assert row['producer_identity']==identity['ranks'][str(row['rank'])]
        for name,pin in row['file_sha256'].items():
            path=Path(structure['archive_root'])/('rank-'+str(row['rank']))/name
            assert sha(path.read_bytes())==pin;pins[str(path)]=pin
    source_names=('srt/model_executor/model_runner.py','srt/eplb/expert_location.py','srt/arg_groups/fields/exec_.py',
      'srt/arg_groups/parallel_hook.py','srt/utils/offloader.py','srt/models/glm5_next.py','srt/models/deepseek_v2.py',
      'srt/layers/moe/fused_moe_triton/layer.py','srt/layers/moe/topk.py','srt/layers/moe/utils.py',
      'srt/layers/quantization/fp8.py','srt/layers/quantization/base_config.py','srt/runtime_context.py',
      'srt/managers/glm53_moe_decode_operands.py','srt/model_executor/model_runner_components/weight_updater.py',
      'srt/managers/tokenizer_manager.py','srt/entrypoints/http_server.py')
    for name in source_names:pins[str(ROOT/name)]=sha((ROOT/name).read_bytes())
    for path in (SERVE,NODE):pins[str(path)]=sha(path.read_bytes())
    node=NODE.read_text()
    assert '--disable-shared-experts-fusion' in node
    assert all(x not in node for x in ('--offload-group-size','--init-expert-location','--elastic-ep','--ep-num-redundant-experts'))
    fields_tree=ast.parse((ROOT/'srt/arg_groups/fields/exec_.py').read_text())
    required={'offload_group_size':-1,'init_expert_location':'trivial','elastic_ep_backend':None,
              'ep_join_mode':None,'elastic_ep_rejoin':False,'ep_num_redundant_experts':0}
    defaults={n.target.id:ast.literal_eval(n.value) for n in ast.walk(fields_tree)
              if isinstance(n,ast.AnnAssign) and isinstance(n.target,ast.Name) and n.target.id in required}
    assert {k:defaults[k] for k in required}==required
    traits={}
    for names,kind,basis in (
      (('architecture','tp_size','moe_ep_size','moe_dp_size'),'CAPTURED',
       'Complete producer semantic/dispatch records under pinned prepare/before_kernel assertions; architecture scope follows gfx1151 dispatch'),
      (('runner_backend',),'OBSERVED_CONFIG','Selected /server_info moe_runner_backend=triton'),
      (('aiter',),'OBSERVED_ENV','All four scheduler before/after SGLANG_USE_AITER hashes equal literal0'),
      (('moe_tp_size','deepgemm','triton_kernels','presharded','is_transposed','padded_loading','load_up_first',
        'expert_location_mapping','expert_storage_rank','num_local_routed','fused_shared_experts','parameter_offload'),
       'SOURCE_CONFIG_DERIVED','Pinned GLM/Fp8/FusedMoE caller and loader, selected topology/backend, and exact observed dropin/launch source; not object readback'),
      (('hip_int4','fp4','mxfp8'),'SOURCE_CONFIG_DERIVED',
       'FP8 checkpoint/config selection plus captured FN/F32 block128 storage and pinned actual transform/dispatch branch'),
      (('online_reload','loaded_object_state'),'UNATTESTED',
       'No completed historical mutation ledger or loaded-object readback; direct192-output reconstruction test remains required')):
        for name in names:traits[name]={'kind':kind,'basis':basis}
    return dict(schema='GLM53_MOE_SCOPE_SOURCE_PROOF_AND_GAPS_V1',status='PARTIAL_SCOPE_PROOF_NOT_LIVE_OBJECT_READBACK',
      runtime=RUNTIME,pins=pins,source_controls=source_controls(),traits=traits,
      directly_observed={'selected_server_info':observed,'all_four_scheduler_aiter_env':'0',
                         'identities_before_after_equal':True,'exact_source_generated_dropin_sha256':sha(dropin.encode()),
                         'complete_saved_structure':[dict(rank=r['rank'],records=r['records'],transfers=r['transfers']) for r in structure['ranks']]},
      launch_source_derived={'defaults':required,'extra_args':'--prefill-decode-interval 4',
        'offloader':'NoopOffloader','expert_mapping':'TRIVIAL_IDENTITY','global_metadata':'NON_NONE',
        'basis':'Pinned launchers plus fixed source-generated dropin hash observed before/after; not direct runtime-object readback'},
      contract_correction={'old_metadata_none':'Incorrect for GLM nondraft even with EPLB false',
        'replace_with':'Trivial identity transform hypothesis, source/config-derived',
        'reload_absence':'UNATTESTED; successful weight update may omit weight_version',
        'loaded_object_state':'UNATTESTED; require all192 captured baseline C bitwise matches before candidates'},
      limits=['Observed endpoint/config and source launch correspondence do not prove absence of transient external mutation',
              'Reader structure proves saved layout/branch/producer identity; it does not compare checkpoint reconstruction numerically',
              'No GPU/library/lease/network actions; no model, graph, performance or loaded-weight identity claim'])

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--out',type=Path);args=parser.parse_args()
    result=audit();result['script_sha256']=sha(Path(__file__).read_bytes())
    text=json.dumps(result,sort_keys=True,indent=2,allow_nan=False)+'\n'
    if args.out:
        with args.out.open('x') as f:f.write(text)
    print(json.dumps({'status':result['status'],'receipt_sha256':sha(text.encode()),'source_controls':result['source_controls']},sort_keys=True))
