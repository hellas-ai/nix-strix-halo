"""CPU/source-only generator; legacy h6 or explicit packed-range baseline."""
import ast
import argparse
import difflib
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys

sys.dont_write_bytecode=True
HERE=Path(__file__).resolve().parent
ROOT=Path('/mnt/Home/src/nix-strix-halo-glm53-roofline')
PACKAGE=Path('/nix/store/h6wrps3l5p3syz9jikv7v4wa6mykldcv-sglang-rocm-gfx1151-0.5.20/lib/python3.13/site-packages/sglang')
OLD_PLAN=ROOT/'lib/bench/experiments/glm53-layer-input-capture-plan-v4.json'
OLD_PLAN_SHA='7cd1d844cd4f9f58146f9077a279b1fb2db62b717444f376c7034e264acda2d7'
DOC=ROOT/'docs/glm53-layer-capture-projection-diagnosis-v4.md'
NEW='srt/managers/glm53_kda_cache_boundary.py'
PATHS=('srt/model_executor/forward_batch_info.py','srt/models/glm5_next.py',
       'srt/layers/attention/linear/kda_backend.py','srt/model_executor/model_runner.py',
       'srt/mem_cache/unified_cache/components/mamba.py')


def sha(raw):return hashlib.sha256(raw).hexdigest()
def once(text,old,new):
    assert text.count(old)==1,old[:100]
    return text.replace(old,new)


class Strip(ast.NodeTransformer):
    def visit_ImportFrom(self,node):
        if node.module=='sglang.srt.managers' and any(n.name=='glm53_kda_cache_boundary' for n in node.names):return None
        return self.generic_visit(node)
    def visit_If(self,node):
        if ast.dump(node.test,include_attributes=False)==ast.dump(ast.parse('_glm53_boundary.ENABLED',mode='eval').body,include_attributes=False):return None
        return self.generic_visit(node)
    def visit_AnnAssign(self,node):
        if isinstance(node.target,ast.Name) and node.target.id=='glm53_kda_cache_boundary':return None
        return self.generic_visit(node)


def sources(package=PACKAGE):
    package=Path(package)
    original={n:(package/n).read_text() for n in PATHS};patched={}
    for name,text in original.items():
        tree=ast.parse(text); nodes=tree.body
        before=[n for n in nodes if isinstance(n,ast.ImportFrom) and n.module=='__future__']
        line=max(n.end_lineno for n in before) if before else (nodes[0].end_lineno if isinstance(nodes[0],ast.Expr) and isinstance(nodes[0].value,ast.Constant) else 0)
        lines=text.splitlines(True); lines.insert(line,'from sglang.srt.managers import glm53_kda_cache_boundary as _glm53_boundary\n')
        text=''.join(lines)
        if name.endswith('forward_batch_info.py'):
            anchor=('    glm53_layer_input_capture: Optional[object] = None\n' if
                    '    glm53_layer_input_capture: Optional[object] = None\n' in text else
                    '    mamba_clear_indices: Optional[torch.Tensor] = None\n')
            text=once(text,anchor,anchor+'    glm53_kda_cache_boundary: Optional[dict] = None\n')
            text=once(text,'        return ret\n\n    def _maybe_init_non_generation_fields',
                      '        if _glm53_boundary.ENABLED:\n            ret.glm53_kda_cache_boundary = _glm53_boundary.prepare(batch, ret, model_runner)\n\n        return ret\n\n    def _maybe_init_non_generation_fields')
        elif name.endswith('glm5_next.py'):
            anchor=("        if _glm53_capture.ENABLED:\n            _glm53_capture.record(self.layer_idx, 'kda_projection_rows'" if
                    "        if _glm53_capture.ENABLED:\n            _glm53_capture.record(self.layer_idx, 'kda_projection_rows'" in text else
                    '        if not forward_batch.forward_mode.is_decode():\n            forget_gate = forget_gate.unsqueeze(0)')
            text=once(text,anchor,"        if _glm53_boundary.ENABLED:\n            _glm53_boundary.projection(self.layer_idx, forward_batch, mixed_qkv, beta, forget_gate, g_proj_states)\n\n"+anchor)
        elif name.endswith('kda_backend.py'):
            tree=ast.parse(text);fn=next(n for n in ast.walk(tree) if isinstance(n,ast.FunctionDef) and n.name=='forward_extend')
            lines=text.splitlines(True);piece=''.join(lines[fn.lineno-1:fn.end_lineno])
            piece=once(piece,'        if self.forward_metadata.has_mamba_track_mask:\n',
                       '        if _glm53_boundary.ENABLED:\n            _glm53_boundary.initial(layer.layer_id, forward_batch, self.forward_metadata, self.req_to_token_pool)\n\n        if self.forward_metadata.has_mamba_track_mask:\n')
            piece=once(piece,'        q, k, v = qkv.split([layer.q_dim, layer.k_dim, layer.v_dim], dim=-1)',
                       "        if _glm53_boundary.ENABLED:\n            _glm53_boundary.outputs(layer.layer_id, forward_batch, 'conv_output', qkv)\n\n        q, k, v = qkv.split([layer.q_dim, layer.k_dim, layer.v_dim], dim=-1)")
            piece=once(piece,'        if logical_num_tokens < physical_num_tokens:\n            pad',
                       "        if _glm53_boundary.ENABLED:\n            _glm53_boundary.tracked(layer.layer_id, forward_batch, self.req_to_token_pool)\n            _glm53_boundary.outputs(layer.layer_id, forward_batch, 'core', core_attn_out)\n            _glm53_boundary.final(layer.layer_id, forward_batch, self.forward_metadata, self.req_to_token_pool)\n\n        if logical_num_tokens < physical_num_tokens:\n            pad")
            text=''.join(lines[:fn.lineno-1])+piece+'\n'+''.join(lines[fn.end_lineno:])
        elif name.endswith('model_runner.py'):
            text=once(text,'        forward_batch.mamba_clear_indices = None\n',
                       '        if _glm53_boundary.ENABLED:\n            _glm53_boundary.restored(forward_batch, pool)\n\n        forward_batch.mamba_clear_indices = None\n')
        else:
            text=once(text,'        if is_finished:\n            if cache_len is None:\n',
                       '        if _glm53_boundary.ENABLED:\n            _glm53_boundary.donor(self, req, token_ids_len, is_finished, cache_len)\n\n        if is_finished:\n            if cache_len is None:\n')
        compile(text,name,'exec')
        assert ast.dump(Strip().visit(ast.parse(text)),include_attributes=False)==ast.dump(ast.parse(original[name]),include_attributes=False)
        patched[name]=text
    patched[NEW]=(HERE/'producer.py').read_text();compile(patched[NEW],NEW,'exec')
    return original,patched


def generate(package=PACKAGE, packed_plan=None):
    package=Path(package)
    assert sha(OLD_PLAN.read_bytes())==OLD_PLAN_SHA
    old=json.loads(OLD_PLAN.read_bytes());original,patched=sources(package)
    context_names=set(old['context_source_sha256'])|set(old['topology_guard_sources_sha256'])|set(old['request_metadata_source_sha256'])
    context_names|={'srt/model_executor/runner/eager_runner.py','srt/model_executor/cuda_graph_buffer_registry.py',
                    'srt/mem_cache/memory_pool.py','srt/layers/attention/mamba/mamba2_metadata.py',
                    'srt/layers/attention/mamba/causal_conv1d.py',
                    'kernels/ops/attention/fla/kda.py','kernels/ops/attention/fla/chunk_delta_h.py'}
    context_names-=set(original)
    context={n:sha((package/n).read_bytes()) for n in sorted(context_names)}
    diff=''.join(''.join(difflib.unified_diff(original.get(n,'').splitlines(True),t.splitlines(True),
                 fromfile='a/sglang/'+n if n in original else '/dev/null',tofile='b/sglang/'+n)) for n,t in patched.items())
    source_contract=dict(source_package=str(package),
              original_source_sha256={n:sha(t.encode()) for n,t in original.items()},
              original_source_ast_sha256={n:sha(ast.dump(ast.parse(t),include_attributes=False).encode()) for n,t in original.items()},
              applied_source_sha256={n:sha(t.encode()) for n,t in patched.items()},context_source_sha256=context,
              patch_sha256=sha(diff.encode()))
    if packed_plan is not None:
        # The caller supplies sealed request/config identities. Never derive a
        # new request fixture from the unrelated legacy h6 request helper.
        plan=json.loads(json.dumps(packed_plan))
        spec=importlib.util.spec_from_file_location('packed_plan_validator',HERE/'producer.py')
        validator=importlib.util.module_from_spec(spec);spec.loader.exec_module(validator)
        validator.validate_packed_plan(plan)
        plan.update(source_contract)
        projection=3*1024*(6144*2+16*2+2048*2+2*8)
        state_history=16*128*128*4+3*6144*2
        payload=projection+3*4*2*state_history+3*1024*(6144+2048)*2
        assert payload==126861312 and payload+65536<128*1024**2
        plan['budgets']=dict(fixed_positive_payload_upper_bytes=payload,index_metadata_upper_bytes=65536,
            total_payload_upper_bytes=payload+65536,required_positive_packets=15,
            expected_total_blocking_packets=18,max_forward_tokens=1024,max_peers=4,
            note='Immediate D2H bytes only; allocator peak/stream perturbation unmeasured. Missing ranges have no completion record and must fail the reader.')
        plan['scope']='Layer0 packed-range operand/state collection only. Selector inference, timing, causality, model quality and whole-prefix equivalence unassessed.'
        return plan,diff
    cases=[]
    for case in old['cases']:
        case={k:v for k,v in case.items() if k not in ('positions','sample_input_ids')}
        case['role']='target' if case['origin_tokens']==1277 else 'seed'
        case['donor']=case['role']=='seed' or case['label']=='partial-fresh-a'
        cases.append(case)
    request=Path('/mnt/Home/src/nixos-config/artifacts/glm53-campaign/codex/packed1024-construction-check-v1.py')
    assert sha(request.read_bytes())==old['request_helper_sha256']
    spec=importlib.util.spec_from_file_location('kda_boundary_request_source',request)
    helper=importlib.util.module_from_spec(spec);spec.loader.exec_module(helper)
    cold=next(r for r in helper.plan()['requests'] if r['label']=='partial-fresh-a')['payload']['input_ids']
    assert len(cold)==1277
    suffix_sha=sha(json.dumps(cold[1024:1277],sort_keys=True,separators=(',',':')).encode())
    projection=4*253*(10256*2+2*8)
    state_history=16*128*128*4+3*6144*2
    payload=projection+(4+4+4+6)*state_history+4*253*(6144+2048)*2
    assert payload==56892864 and payload+65536<64*1024**2
    plan=dict(schema='GLM53_KDA_CACHE_BOUNDARY_PLAN_V1',capture_root=None,runtime=None,launcher=None,build=None,stage=None,
              source_package=str(package),source_doc=dict(path=str(DOC),sha256=sha(DOC.read_bytes())),
              old_plan=dict(path=str(OLD_PLAN),sha256=OLD_PLAN_SHA),cases=cases,
              semantic_prefix1024_sha256=old['semantic_prefix1024_sha256'],
              suffix_semantic_range=[1024,1277],sealed_output_ids_sha256=old['sealed_output_ids_sha256'],
              suffix_input_ids_sha256=suffix_sha,
              request_helper_sha256=old['request_helper_sha256'],phase='A',kind='scores',
              original_source_sha256={n:sha(t.encode()) for n,t in original.items()},
              original_source_ast_sha256={n:sha(ast.dump(ast.parse(t),include_attributes=False).encode()) for n,t in original.items()},
              applied_source_sha256={n:sha(t.encode()) for n,t in patched.items()},context_source_sha256=context,
              patch_sha256=sha(diff.encode()),model_config_path=old['model_config_path'],model_config_sha256=old['model_config_sha256'],
              max_payload_bytes=64*1024**2,max_packet_bytes=8*1024**2,max_blocking_D2H=64,
              budgets=dict(fixed_positive_payload_bytes=payload,index_metadata_upper_bytes=65536,
                           total_payload_upper_bytes=payload+65536,required_positive_packets=27,
                           expected_total_blocking_packets=42,extra_device_scratch_upper_estimate=32*1024**2,
                           note='Scratch bound is source-derived incremental tensor bytes; actual allocator peak and stream behavior remain unmeasured.'),
              run_readiness=dict(runtime_build_and_installed_cpu_gate=False,stage=False,owned_parent_rebinding=False,
                                 four_independent_expected_producer_identities=False,actual_capture=False,
                                 old_all_layer_capture_must_be_off=True,old_moe_capture_must_be_off=True,
                                 capture_memory_peak_unmeasured=True),
              scope='Layer0 exact operand/state collection only. No causal, model-quality, timing or full-prefix-replay pass.')
    plan.update(source_contract)
    return plan,diff


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--package',type=Path);ap.add_argument('--packed-plan',type=Path)
    ap.add_argument('--out-plan',type=Path);ap.add_argument('--out-patch',type=Path)
    args=ap.parse_args()
    emit=args.out_plan is not None or args.out_patch is not None
    if emit:
        assert all(v is not None for v in (args.package,args.packed_plan,args.out_plan,args.out_patch)), 'EXPLICIT_PACKED_EMISSION_REQUIRED'
        assert args.out_plan != args.out_patch
        for output in (args.out_plan,args.out_patch):
            assert output.is_absolute() and output.parent.is_dir() and not os.path.lexists(output), 'FRESH_OUTPUT_REQUIRED'
            assert not any(p.is_symlink() for p in output.parents), 'SYMLINK_OUTPUT_PARENT'
    value,diff=generate(package=args.package or PACKAGE,
                        packed_plan=json.loads(args.packed_plan.read_bytes()) if args.packed_plan else None)
    encoded=json.dumps(value,sort_keys=True,indent=2)+'\n'
    if emit:
        with args.out_plan.open('x') as out:out.write(encoded)
        with args.out_patch.open('x') as out:out.write(diff)
    print(json.dumps(dict(mode='FRESH_PACKED_ASSETS_EMITTED' if emit else 'READ_ONLY_METADATA',
          schema=value['schema'],source_package=value['source_package'],plan_sha256=sha(encoded.encode()),
          patch_sha256=sha(diff.encode()),budget=value['budgets']),sort_keys=True))
