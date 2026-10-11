#!/usr/bin/env python3
"""Generate the explicit experimental patch from pinned installed CPU bytes."""
import ast
import difflib
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).parent
PROTOTYPE = HERE.with_name('glm53-moe-expert-pair-v1')
BASE = Path('/nix/store/0wm0d9hfnj9fz6kkr3l18a6hir5h5z47-sglang-rocm-gfx1151-moe-operands-0.5.20/lib/python3.13/site-packages/sglang')
REL = 'kernels/ops/moe/fused_moe_triton_kernels.py'
BASE_SHA = 'dacd4b8492a6b7625a72d9f642eb0961c984f8d4259512ef63e16f49c5fe3d1f'
PROTOTYPE_SHA = {'pair-kernel.py':'620705b6bb6711e47b148671560593cac49a63c36b641d69f4ab536c9826af02',
                 'launch.py':'8b24da6f4d42601bcc0cef3be5cf8df5a3a326537ba14c1b094d86fa7dc8ea91'}


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def patched(text):
    anchor = 'from sglang.kernels.ops.moe import glm53_moe_grouped as _glm53_moe_grouped\n'
    assert text.count(anchor) == 1
    text = text.replace(anchor, anchor + 'from sglang.kernels.ops.moe import glm53_moe_expert_pair_dispatch as _glm53_moe_expert_pair\n')
    tree = ast.parse(text)
    call = next(n for n in ast.walk(tree) if isinstance(n, ast.Expr) and isinstance(n.value, ast.Call)
        and isinstance(n.value.func, ast.Subscript) and isinstance(n.value.func.value, ast.Name)
        and n.value.func.value.id == '_gfx1151_fp8_moe_gemv')
    lines = text.splitlines(keepends=True)
    old = ''.join(lines[call.lineno-1:call.end_lineno])
    addition = ('        if not (_glm53_moe_expert_pair.ENABLED and _glm53_moe_expert_pair.try_launch(\n'
                '            _gfx1151_fp8_moe_gemv, A, B, C, A_scale, B_scale, topk_ids, topk_weights,\n'
                '            n, k, kg, top_k, mul_routed_weight, _GLM53_MOE_SKIP_ZERO_ROUTES,\n'
                '            _glm53_moe_operands.ENABLED,\n'
                '        )):\n')
    lines[call.lineno-1:call.end_lineno] = [addition + ''.join('    '+s if s.strip() else s for s in old.splitlines(keepends=True))]
    return ''.join(lines)


def assets():
    raw = (BASE/REL).read_bytes()
    assert sha(raw) == BASE_SHA
    for name, pin in PROTOTYPE_SHA.items():
        assert sha((PROTOTYPE/name).read_bytes()) == pin
    readback = Path('/mnt/Home/src/nixos-config/artifacts/glm53-campaign/codex/moe-observer-build-v2/restored-production-config-readback-root-v1.json')
    assert sha(readback.read_bytes())=='439b3bc29e6f550d650c1566cc67162b3a26e2f455e89aec3376719162415692'
    observed = json.loads(readback.read_bytes())
    assert observed['status']=='ACTUAL_READ_ONLY_FLAT_SERVER_ARGS'
    selected = observed['selected_server_args']
    assert selected['speculative_algorithm'] is None and selected['status']=='ready'
    assert (selected['max_total_tokens'],selected['mem_fraction_static'],selected['prefill_decode_interval'])==(131072,0.75,0)
    assert selected['cuda_graph_config']['decode']['bs']==[1,2,4]
    changes = {'sglang/'+REL: (raw.decode(), patched(raw.decode()))}
    original = ast.parse(raw.decode())
    fn = next(n for n in original.body if isinstance(n,ast.FunctionDef) and n.name=='invoke_fused_moe_kernel')
    route = next(n for n in fn.body if isinstance(n,ast.If) and any(
        isinstance(c,ast.Call) and isinstance(c.func,ast.Subscript) and isinstance(c.func.value,ast.Name)
        and c.func.value.id=='_gfx1151_fp8_moe_gemv' for c in ast.walk(n)))
    # Retain the actual original branch as a small CPU asset. Installed checks
    # must not depend on an undeclared historical store path in the sandbox.
    snippet = ast.unparse(ast.fix_missing_locations(ast.Module(body=[ast.FunctionDef(
        name=fn.name,args=ast.arguments(posonlyargs=[],args=[],kwonlyargs=[],kw_defaults=[],defaults=[]),
        body=[route],decorator_list=[])],type_ignores=[])))+'\n'
    for filename, raw in [('glm53_moe_expert_pair_dispatch.py',(HERE/'dispatch.py').read_bytes()),
                          ('glm53_moe_expert_pair_kernels.py',(PROTOTYPE/'pair-kernel.py').read_bytes()),
                          ('glm53_moe_expert_pair_launch.py',(PROTOTYPE/'launch.py').read_bytes())]:
        changes['sglang/kernels/ops/moe/'+filename] = ('', raw.decode())
    patch = ''.join(''.join(difflib.unified_diff(before.splitlines(keepends=True),after.splitlines(keepends=True),
        fromfile='a/'+name, tofile='b/'+name, n=3)) for name,(before,after) in changes.items())
    plan = dict(schema='GLM53_MOE_EXPERT_PAIR_RUNTIME_SOURCE_V1', status='UNPROMOTED_NATIVE_AND_MODEL_UNTESTED',
        flag='SGLANG_GLM53_MOE_EXPERT_PAIR', flag_default='0', flag_allowed=['0','1'],
        baseline_installed_source={REL:BASE_SHA}, prototype_source_sha256=PROTOTYPE_SHA,
        baseline_module_AST_sha256=sha(ast.dump(original,include_attributes=False).encode()),
        baseline_route_source_sha256=sha(snippet.encode()),
        patched_source_sha256={name.removeprefix('sglang/'):sha(after.encode()) for name,(_,after) in changes.items()},
        scope=dict(M=4,N=1024,K=4096,KG=16,BLOCK_N=2,TOP_K=8,MUL_ROUTE=False,SKIP_ZERO_ROUTE=True,
                   observer_enabled=False,workspace_bytes=256,workspace_shape=[32,2],workspace_dtype='int32',
                   num_warps=4,num_stages=1,metadata_grid=[1],paired_grid=[512,32]),
        original_C1_down_other_shapes_preserved=True, current_stream_both_launches=True,
        CPU_route_discovery=False, CPU_tensor_readback_or_sync=False,
        patch_sha256=sha(patch.encode()), native_qualification=None, model_qualification=None,
        restored_API_metadata=dict(path='/mnt/Home/src/nixos-config/artifacts/glm53-campaign/codex/moe-observer-build-v2/restored-production-config-readback-root-v1.json',
            sha256='439b3bc29e6f550d650c1566cc67162b3a26e2f455e89aec3376719162415692',
            scope='Root-observed selected API metadata, not retained kernels/handles or process identity.',
            spec_algorithm=None,graph_buckets=[1,2,4],pool=131072,memory_fraction=0.75,context=131072,
            chunk=1024,max_requests=4,prefill_decode_interval=0),
        pool_limit='longC4 sealed prompts137747 exceed restored131072 pool before outputs; both A/B need jointly declared/qualified196608/.83 or smaller matched workload',
        original_nsr2_skip_false_compatibility='UNQUALIFIED; same0wm-derived A/B skiptrue is independent from production compatibility')
    return patch, plan, snippet


if __name__ == '__main__':
    patch, plan, snippet = assets()
    (HERE/'pair.patch').write_text(patch)
    (HERE/'plan.json').write_text(json.dumps(plan,indent=2,sort_keys=True)+'\n')
    (HERE/'baseline-route.py').write_text(snippet)
    print(json.dumps({'patch_sha256':sha(patch.encode()),'plan_sha256':sha((HERE/'plan.json').read_bytes()),
                      'GPU_or_native_imports':False}))
