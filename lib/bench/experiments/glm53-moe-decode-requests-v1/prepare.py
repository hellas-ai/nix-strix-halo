#!/usr/bin/env python3
"""Local exact-ID OMP-derived prompts; never submit requests or bind a runtime."""
import argparse
import ast
from collections import Counter
import copy
import dataclasses
import hashlib
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace
import typing
import uuid

sys.dont_write_bytecode=True
HERE=Path(__file__).resolve().parent
OMP=Path('/mnt/Home/src/nixos-config/artifacts/glm53-campaign/codex/omp-static-graph-fixture-v2')
OMP_SHA='77cd6ce3844f517f40953a18511c93edf85dbcdade140d757f534df8afed14c3'
MODEL=Path('/models/GLM-5.3-Flash-FP8')
SITE=Path('/nix/store/ixij0z28hx9j656rk2vw6l71aj4hi94d-sglang-rocm-gfx1151-0.5.20/lib/python3.13/site-packages/sglang')
SOURCE_PINS={
    'srt/managers/io_struct.py':'cc4e6a88ddfeaa78fc4518990013859168d5bc141905cd66252f9d020aa86cd5',
    'srt/managers/schedule_batch.py':'4fea828f701a98c90817b567064a5722f9c6833c6e920bcdf27610da7b2f42aa',
    'srt/entrypoints/openai/serving_chat.py':'047e4391dc87816a62da34392eea9379fcb1f93025e70c3b327de8b596f59b09',
    'srt/entrypoints/openai/protocol.py':'9125d49034cc3c5650bed2bb046b1bfaee2591478d689a7b35724dff92335971',
}
TOKENIZER_PINS={
    'tokenizer.json':'19e773648cb4e65de8660ea6365e10acca112d42a854923df93db4a6f333a82d',
    'tokenizer_config.json':'98b1271574f41abf89427ae2dda030d94dc9478f0edc5a8bd240db213c6fd5fc',
    'chat_template.jinja':'0c4099f3382d6c92700dfb99725025360966fd73032f0ecf32377c0d9e6309c5',
    'config.json':'bb8f01c42cb92a52ca72e65afb4d5bd8d11aef083cd210e8de25dfb904f23e9f',
}
LABELS=('14k-c1','14k-c4','long-c1','long-c4')
MAX_NEW=64
MAX_BYTES=12*1024**2


def sha(raw):return hashlib.sha256(raw).hexdigest()
def encoded(value):return json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False).encode()
def digest(value):return sha(encoded(value))


def source_contract():
    assert sha((OMP/'manifest.json').read_bytes())==OMP_SHA
    manifest=json.loads((OMP/'manifest.json').read_bytes())
    for name in ('glm53-session-check.py','code115k.txt'):
        assert sha((OMP/name).read_bytes())==manifest['files'][name]
    assert {n:sha((SITE/n).read_bytes()) for n in SOURCE_PINS}==SOURCE_PINS
    assert {n:sha((MODEL/n).read_bytes()) for n in TOKENIZER_PINS}==TOKENIZER_PINS
    return manifest


def actual_node(path,name,kind=ast.FunctionDef):
    nodes=[n for n in ast.walk(ast.parse(Path(path).read_text())) if isinstance(n,kind) and n.name==name]
    assert len(nodes)==1
    return copy.deepcopy(nodes[0])


def compile_nodes(nodes,path,scope):
    future=ast.ImportFrom(module='__future__',names=[ast.alias(name='annotations')],level=0)
    exec(compile(ast.fix_missing_locations(ast.Module(body=[future,*nodes],type_ignores=[])),str(path),'exec'),scope)


def omp_messages(context,nonce,agent=None):
    """Execute only the actual pinned OMP message-assignment AST, no harness IO."""
    path=OMP/'glm53-session-check.py'
    wanted='messages' if agent is None else 'agent_messages'
    nodes=[n for n in ast.walk(ast.parse(path.read_text())) if isinstance(n,ast.Assign)
           and any(isinstance(t,ast.Name) and t.id==wanted for t in n.targets)]
    assert len(nodes)==1
    scope=dict(context=context,nonce=nonce,agent=agent,args=SimpleNamespace(agent_context_chars=32000))
    exec(compile(ast.Module(body=nodes,type_ignores=[]),str(path),'exec'),scope)
    return scope[wanted]


def serializer(tokenizer):
    """Actual pure SGLang renderer, actual tool models and reasoning validator."""
    from pydantic import BaseModel,Field,model_serializer,model_validator
    protocol=SITE/'srt/entrypoints/openai/protocol.py'
    scope=dict(vars(typing),BaseModel=BaseModel,Field=Field,model_serializer=model_serializer,
               model_validator=model_validator,__name__=__name__)
    compile_nodes([actual_node(protocol,n,ast.ClassDef) for n in ('Function','Tool')],protocol,scope)
    scope['Tool'].model_rebuild(_types_namespace=scope)
    tree=ast.parse((OMP/'glm53-session-check.py').read_text())
    tools=ast.literal_eval(next(n.value for n in tree.body if isinstance(n,ast.Assign)
       and any(isinstance(t,ast.Name) and t.id=='TOOLS' for t in n.targets)))
    tool_models=[scope['Tool'].model_validate(t).model_dump() for t in tools]
    request=actual_node(protocol,'ChatCompletionRequest',ast.ClassDef)
    candidates=[n for n in request.body if isinstance(n,ast.FunctionDef)
                and "ctk.setdefault('enable_thinking', thinking)" in ast.unparse(n)]
    assert len(candidates)==1
    validator=candidates[0];validator.decorator_list=[]
    compile_nodes([validator],protocol,scope)
    params=scope[validator.name](None,{'reasoning_effort':'low'})
    kwargs={'reasoning_effort':'low',**params['chat_template_kwargs']}
    assert kwargs=={'reasoning_effort':'low','thinking':True,'enable_thinking':True}
    path=SITE/'srt/entrypoints/openai/serving_chat.py'
    node=actual_node(path,'_render_and_encode_chat_template')
    compile_nodes([node],path,scope)
    owner=SimpleNamespace(tokenizer_manager=SimpleNamespace(tokenizer=tokenizer))
    def render(messages):
        text,ids,decoded=scope[node.name](owner,messages,tools=tool_models,
            template_kwargs=kwargs,encode_kwargs={'add_special_tokens':False},use_cache=False)
        assert decoded is None and all(type(i)is int and 0<=i<len(tokenizer) for i in ids)
        assert tokenizer.encode(text)==ids, 'This tokenizer must not add extra special tokens'
        return text,ids
    return render,dict(tools=tools,normalized_tools=tool_models,tool_choice='auto',reasoning_effort='low',
       chat_template_kwargs=params['chat_template_kwargs'],add_generation_prompt=True,
       encode_add_special_tokens=False,render_method_sha256=sha(ast.get_source_segment(path.read_text(),node).encode()),
       reasoning_validator=validator.name)


def peer_binding(peer):
    return {k:peer[k] for k in ('rid_sha256','origin_sha256','origin_tokens','cache_salt_sha256','seq_len_range')}


def validate_fixture(value):
    assert value['schema']=='GLM53_MOE_DECODE_REQUEST_FIXTURE_V1'
    assert [c['label'] for c in value['cohorts']]==list(LABELS)
    assert [c['actual_M'] for c in value['cohorts']]==[1,4,1,4]
    measured=[];warm=[]
    for cohort in value['cohorts']:
        peers=cohort['peers'];batch=cohort['native_batch'];warmups=cohort['warmups']
        assert len(peers)==len(warmups)==cohort['actual_M'] and cohort['steps']==4
        assert batch['sampling_params']=={'temperature':1.0,'top_p':0.95,'max_new_tokens':MAX_NEW}
        assert set(batch)=={'input_ids','rid','cache_salt','sampling_params','stream'} and batch['stream'] is True
        assert batch['rid']==[p['rid'] for p in peers] and batch['cache_salt']==[p['cache_salt'] for p in peers]
        for i,(peer,warmup) in enumerate(zip(peers,warmups,strict=True)):
            ids=batch['input_ids'][i]
            assert ids and all(type(v)is int and 0<=v<154880 for v in ids)
            assert len(ids)==peer['origin_tokens'] and digest(ids)==peer['origin_sha256']
            assert sha(peer['rid'].encode())==peer['rid_sha256']
            assert sha(peer['cache_salt'].encode())==peer['cache_salt_sha256']
            assert peer['seq_len_range']==[len(ids)+1,len(ids)+MAX_NEW]
            assert len(ids)+MAX_NEW<=131072
            assert warmup['input_ids']==ids and warmup['cache_salt']==peer['cache_salt']
            assert warmup['sampling_params']=={'temperature':1.0,'top_p':0.95,'max_new_tokens':1}
            assert warmup['rid']!=peer['rid'] and warmup['stream'] is False
            assert set(warmup)==set(batch)
            measured.append(peer['rid']);warm.append(warmup['rid'])
        bound=sum((p['origin_tokens']+MAX_NEW+63)//64*64 for p in peers)
        assert cohort['active_tokens_64_page_bound']==bound and bound<=196608
    assert len(measured)==len(set(measured))==10 and len(warm)==len(set(warm))==10
    assert not set(warm)&set(measured)
    assert value['collector_cohorts']==[dict(label=c['label'],actual_M=c['actual_M'],steps=4,
        peers=[peer_binding(p) for p in c['peers']]) for c in value['cohorts']]
    for one,four in ((0,1),(2,3)):
        assert value['cohorts'][one]['native_batch']['input_ids'][0]==value['cohorts'][four]['native_batch']['input_ids'][0]
    assert value['runtime_namespace_bound'] is False and value['GPU_or_network_actions'] is False
    return value


def build():
    manifest=source_contract()
    assert os.environ.get('USE_TORCH')=='0' and os.environ.get('HF_HUB_OFFLINE')=='1'
    from transformers import AutoTokenizer
    import transformers,tokenizers
    # This installed Transformers imports Torch/Triton despite USE_TORCH=0.
    # Importing those packages is not device initialization; explicitly forbid
    # the allocator/lazy CUDA entry point before any tokenizer work.
    torch=sys.modules.get('torch')
    assert torch is None or not torch.cuda.is_initialized()
    if torch is not None:
        def forbid_device_init(*_args,**_kwargs):raise RuntimeError('CPU_TOKENIZATION_GPU_INIT_FORBIDDEN')
        torch.cuda._lazy_init=forbid_device_init
        torch.cuda.init=forbid_device_init
    tokenizer=AutoTokenizer.from_pretrained(str(MODEL),local_files_only=True)
    assert torch is None or not torch.cuda.is_initialized()
    render,serialization=serializer(tokenizer)
    context=(OMP/'code115k.txt').read_text()
    nonce0=sha(b'glm53-moe-decode-requests-v1-14k')[:32]
    lo,hi=0,len(context)
    while lo<hi:
        mid=(lo+hi)//2
        if len(render(omp_messages(context[:mid],nonce0))[1])<14500:lo=mid+1
        else:hi=mid
    short_chars=lo
    cohorts=[];prompts=[]
    for label,M in zip(LABELS,(1,4,1,4),strict=True):
        # Preserve the exact main input across C1/C4; only RID/salt differ.
        nonce=sha(('glm53-moe-decode-requests-v1-'+label.split('-c')[0]).encode())[:32]
        peers=[];inputs=[];warmups=[]
        for i in range(M):
            messages=omp_messages(context if label.startswith('long') else context[:short_chars],nonce) if i==0 else omp_messages(context,nonce,i-1)
            rendered,ids=render(messages)
            rid='glm53-moe-v1-'+label+'-peer'+str(i)
            salt='glm53-moe-v1-'+label+'-cache'+str(i)
            peers.append(dict(role='main' if i==0 else 'review'+str(i-1),rid=rid,rid_sha256=sha(rid.encode()),
                origin_tokens=len(ids),origin_sha256=digest(ids),cache_salt=salt,cache_salt_sha256=sha(salt.encode()),
                seq_len_range=[len(ids)+1,len(ids)+MAX_NEW],rendered_sha256=sha(rendered.encode()),
                messages_sha256=digest(messages),context_chars=len(context if label.startswith('long') else context[:short_chars]) if i==0 else 32000))
            prompts.append(dict(cohort=label,peer=i,messages=messages,**serialization))
            inputs.append(ids)
            warmups.append(dict(input_ids=ids,rid=rid+'-warm',cache_salt=salt,
                sampling_params=dict(temperature=1.0,top_p=0.95,max_new_tokens=1),stream=False))
        cohorts.append(dict(label=label,actual_M=M,steps=4,peers=peers,warmups=warmups,
            native_batch=dict(input_ids=inputs,rid=[p['rid'] for p in peers],cache_salt=[p['cache_salt'] for p in peers],
                sampling_params=dict(temperature=1.0,top_p=0.95,max_new_tokens=MAX_NEW),stream=True),
            active_tokens_64_page_bound=sum((len(ids)+MAX_NEW+63)//64*64 for ids in inputs)))
    value=dict(schema='GLM53_MOE_DECODE_REQUEST_FIXTURE_V1',cohorts=cohorts,runtime_namespace_bound=False,
        GPU_or_network_actions=False,collector_cohorts=[dict(label=c['label'],actual_M=c['actual_M'],steps=4,
            peers=[peer_binding(p) for p in c['peers']]) for c in cohorts],
        provenance=dict(OMP_manifest_path=str(OMP/'manifest.json'),OMP_manifest_sha256=OMP_SHA,
            OMP_files={n:manifest['files'][n] for n in ('code115k.txt','glm53-session-check.py')},
            installed_source_root=str(SITE),installed_source_pins=SOURCE_PINS,model_path=str(MODEL),
            tokenizer_pins=TOKENIZER_PINS,tokenizer_class=type(tokenizer).__name__,
            transformers_version=transformers.__version__,tokenizers_version=tokenizers.__version__,
            generator_sha256=sha(Path(__file__).read_bytes()),torch_imported=torch is not None,
            triton_imported='triton' in sys.modules,GPU_initialized=False),
        serialization=serialization,short_context_chars=short_chars,
        scope='Actual OMP initial-main and independent-review message assignments with actual SGLang HF render/encode. Fixed diagnostic nonces; no generated multi-turn history or frontend output grammar. Native ordinary sampling; no exact full-session equivalence.',
        memory=dict(per_request_sequence_limit=131072,aggregate_token_pool_budget=196608,
            page_size_assumption=64,max_generated_tokens_each=MAX_NEW,minimum_running_request_slots=4,
            capture_max_total_file_bytes_per_rank=5*1024**2,max_local_fixture_files_bytes=MAX_BYTES,
            resident_model_or_draft_loads=0,
            caveat='Token bounds are not measured device memory. Cached and active state/KV availability and actual four-peer admission require runtime evidence; no new GPU allocation or ceiling is qualified.'),
        prospective_execution=dict(warmup='Sequentially complete each unselected -warm RID with the identical input IDs and salt, max_new_tokens1. Retain prefix-cache usage evidence; no outputs appended to sealed origins.',
            measurement='After all warmups finish, one native /generate batch with explicit measured RID list and peer salt list. No request submission exists in this helper.',
            criterion='All four matching RIDs must coexist in four actual eager DECODE forwards within each sealed per-peer sequence window. Early EOS, cache eviction, row reordering or admission delay cannot be treated as completed coverage.',
            cache='Same-salt reissue can reuse donated aligned prefixes, but restored depth/residual prefill and geometry must be recorded; batching does not guarantee simultaneous decode.',
            limits='One warm pass and one measured batch per cohort, no service/flag/reboot/automatic request retries; ordinary EOS remains enabled. Release prior cohorts before the next; earlier cached entries are evictable rather than additive reserved live KV.'))
    assert torch is None or not torch.cuda.is_initialized()
    return validate_fixture(value),prompts


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--out',type=Path);args=ap.parse_args()
    if args.out is None:
        print(json.dumps(dict(status='LOCAL_SOURCE_PLAN_ONLY',cohorts=list(LABELS),runtime_namespace_bound=False,
            tokenize_requested=False,GPU_or_network_actions=False,prepare='--out FRESH_DIRECTORY'),sort_keys=True));return
    out=args.out.absolute()
    assert not any(p.is_symlink() for p in (out,*out.parents)) and not out.exists()
    value,prompts=build();payloads={'requests.json':encoded(value)+b'\n','prompts.json':encoded(prompts)+b'\n'}
    assert sum(len(raw) for raw in payloads.values())<MAX_BYTES
    out.mkdir(mode=0o700)
    for name,raw in payloads.items():
        with (out/name).open('xb') as stream:stream.write(raw)
    inventory=dict(schema='GLM53_MOE_DECODE_REQUEST_LOCAL_INVENTORY_V1',files={n:dict(bytes=len(raw),sha256=sha(raw)) for n,raw in payloads.items()},
        cohorts=[dict(label=c['label'],tokens=[p['origin_tokens'] for p in c['peers']],active_tokens_64_page_bound=c['active_tokens_64_page_bound']) for c in value['cohorts']],
        torch_imported=value['provenance']['torch_imported'],GPU_initialized=False,GPU_or_network_actions=False)
    with (out/'inventory.json').open('x') as stream:json.dump(inventory,stream,sort_keys=True,indent=2);stream.write('\n')
    print(json.dumps(inventory,sort_keys=True))


if __name__=='__main__':main()
