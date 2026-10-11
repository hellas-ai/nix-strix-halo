#!/usr/bin/env python3
"""Installed CPU/source gate; explicit dependencies work as standalone Nix files."""
import argparse
import ast
from array import array
import copy
import hashlib
import importlib.machinery
import importlib.util
from contextlib import redirect_stdout
import io
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
from types import SimpleNamespace
from unittest.mock import patch

sys.dont_write_bytecode = True


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def forbidden(*args, **kwargs):
    raise AssertionError('GPU_INITIALIZATION_SELECTION_OR_SYNC_FORBIDDEN')


def qualify_moe_wmma(runtime, profile):
    """Actual installed Python dispatch bodies; tensor/native calls are CPU stubs."""
    site = Path(runtime) / 'lib/python3.13/site-packages'
    pins = profile['moe_wmma']['patched_sources_sha256']
    trees = {}
    for name, pin in pins.items():
        raw = (site / name).read_bytes()
        assert hashlib.sha256(raw).hexdigest() == pin
        trees[name] = ast.parse(raw)
    environment = {}
    namespace = {'os': SimpleNamespace(environ=environment)}
    pure = []
    for node in trees['sglang/kernels/ops/moe/glm53_moe_wmma.py'].body:
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id in
                ('NUM_EXPERTS', 'SHAPES', 'AUTO_BLOCK_M', 'AUTO_TILES') for t in node.targets):
            pure.append(node)
        if isinstance(node, ast.FunctionDef) and node.name in ('enabled', 'applies', 'block_m', '_tiles'):
            pure.append(node)
    exec(compile(ast.Module(pure, type_ignores=[]), '<installed0016-pure-methods>', 'exec'), namespace)
    calls = []
    module = SimpleNamespace(**{k: namespace[k] for k in ('enabled', 'applies', 'block_m', '_tiles')},
        quant_widen=lambda a: ('quantized16', 'scales32'), widen=lambda a: 'widened16',
        moe_gemm=lambda *a, **k: calls.append((a, k)))
    class Tensor:
        def __init__(self, shape, dtype='bf16'):
            self.shape, self.dtype, self.ndim = tuple(shape), dtype, len(shape)
        def stride(self, dim): return 1
        def numel(self):
            value = 1
            for n in self.shape: value *= n
            return value
        def contiguous(self): return self
    def method(tree, name, scope, stop=None):
        node = copy.deepcopy(next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == name))
        node.decorator_list = []; node.returns = None
        for arg in (*node.args.posonlyargs, *node.args.args, *node.args.kwonlyargs): arg.annotation = None
        if stop is not None:
            boundary = next(i for i, n in enumerate(node.body) if stop(n))
            node.body = node.body[:boundary + 1] + [ast.Return(ast.Constant('GENERIC_FALLBACK'))]
        exec(compile(ast.fix_missing_locations(ast.Module([node], type_ignores=[])), name, 'exec'), scope)
        return scope[name]
    scope = dict(_glm53_moe_wmma=module, _gfx1151_fp8_widen=SimpleNamespace(value=True),
        _GLM53_MOE_GEMV_MAX_ROWS=16, torch=SimpleNamespace(bfloat16='bf16', float8_e4m3fn='fp8', float32='fp32'),
        tl=SimpleNamespace(bfloat16='bf16'))
    lower = method(trees['sglang/kernels/ops/moe/fused_moe_triton_kernels.py'],
        'invoke_fused_moe_kernel', scope,
        lambda n: isinstance(n, ast.If) and '_glm53_moe_wmma.moe_gemm' in ast.unparse(n))
    align_calls = []
    scope.update(_is_hip=True, _use_aiter=False, padding_size=0,
        get_config_dtype_str=lambda **k: 'fp8',
        try_get_optimal_moe_config=lambda *a, **k: ({'BLOCK_SIZE_M': 64}, ({'BLOCK_SIZE_M': 64}, None)),
        _moe_support_tma=lambda: False,
        moe_align_block_size=lambda ids, bm, experts: align_calls.append((bm, experts)) or ('sorted', 'experts', 'padded'))
    upper = method(trees['sglang/srt/layers/moe/moe_runner/triton_utils/fused_moe.py'],
                   '_prepare_fused_moe_run', scope)
    def alignment():
        return upper(Tensor([1024,4096]), Tensor([288,1024,4096]), Tensor([288,4096,512]), Tensor([1024,8]),
            use_fp8_w8a8=True, use_int8_w8a8=False, use_int8_w8a16=False, use_int4_w4a16=False,
            per_channel_quant=False, block_shape=[128,128])
    def invoke(n, k, mul, **changes):
        arguments = dict(A=Tensor([1024 if not mul else 8192,k]), B=Tensor([288,n,k],'fp8'), bias=None,
            C=Tensor([8192,n]), A_scale=None, B_scale=Tensor([288,n//128,k//128],'fp32'), B_zp=None,
            topk_weights=Tensor([1024,8]), topk_ids=Tensor([1024,8]), sorted_token_ids=Tensor([8192],'int32'),
            expert_ids=Tensor([288],'int32'), num_tokens_post_padded=Tensor([1],'int32'),
            mul_routed_weight=mul, top_k=1 if mul else 8, config={'BLOCK_SIZE_M':32,'GLM53_MOE_WMMA':True},
            compute_type='bf16', use_fp8_w8a8=True, use_int8_w8a8=False, use_int8_w8a16=False,
            use_int4_w4a16=False, per_channel_quant=False, block_shape=[128,128])
        arguments.update(changes)
        return lower(**arguments)
    assert module.enabled() is False and not module.applies([288,1024,4096],[128,128])
    assert alignment()[0] == {'BLOCK_SIZE_M':64} and align_calls[-1] == (64,288)
    assert invoke(1024,4096,False) == 'GENERIC_FALLBACK' and calls == []
    environment['SGLANG_GLM53_MOE_WMMA'] = '1'
    assert alignment()[0] == {'BLOCK_SIZE_M':32,'GLM53_MOE_WMMA':True} and align_calls[-1] == (32,288)
    for n, k, mul in ((1024,4096,False),(4096,512,True)):
        assert invoke(n,k,mul) is None
        args, kwargs = calls[-1]
        assert args[0:2] == ('quantized16','scales32') and args[9:13] == (mul,1 if mul else 8,8192,32)
        assert kwargs == {'num_tokens':1024}
    assert invoke(1024,4096,False,A=Tensor([1024,4096],'fp8'),A_scale='existing_scale') is None
    assert calls[-1][0][0:2] == ('widened16','existing_scale')
    count = len(calls)
    for change in ({'topk_ids':Tensor([16,8])},{'B':Tensor([287,1024,4096],'fp8')},
                   {'B':Tensor([288,1024,4096],'bf16')},{'block_shape':[64,128]},
                   {'B_scale':None},{'B_scale':Tensor([288,8,32],'bf16')},{'bias':object()},
                   {'config':{'BLOCK_SIZE_M':64}},{'a_use_tma':True},{'c_sorted':True}):
        assert invoke(1024,4096,False,**change) == 'GENERIC_FALLBACK' and len(calls) == count
    environment['SGLANG_GLM53_MOE_WMMA'] = 'true'
    assert not module.enabled()
    return dict(status='PASS_ACTUAL_SOURCE_DISPATCH_CPU_STUBS_ONLY', default_disabled=True,
        both_projections=True, prequantized_API=True, negative_dispatch_controls=10,
        no_Torch_Triton_or_native_module_import=True, native_or_numerical_qualification=False)


def qualify_mhc_prefill(runtime, profile):
    """Actual0017 dispatch body only; tensor operations are CPU shape stubs."""
    selected = profile['mhc_prefill']
    raw = (Path(runtime) / 'lib/python3.13/site-packages' / selected['source']).read_bytes()
    assert hashlib.sha256(raw).hexdigest() == selected['patched_source_sha256']
    tree = ast.parse(raw)
    calls = []
    class Tensor:
        def __init__(self, shape, dtype='bf16', contiguous=True):
            self.shape, self.dtype, self.contiguous = tuple(shape), dtype, contiguous
        def is_contiguous(self): return self.contiguous
        def reshape(self, *shape): return Tensor(shape, self.dtype)
        view = reshape
        def float(self): return Tensor(self.shape, 'fp32')
        def to(self, dtype): return Tensor(self.shape, dtype)
        def square(self): return self
        def unsqueeze(self, dim): return Tensor(self.shape[:dim] + (1,) + self.shape[dim:], self.dtype)
        def mean(self, dim, keepdim=False):
            dim %= len(self.shape)
            return Tensor(self.shape[:dim] + ((1,) if keepdim else ()) + self.shape[dim+1:], self.dtype)
        def sum(self, dim): return self.mean(dim)
        def __add__(self, other): return self
        def __mul__(self, other):
            return Tensor(tuple(max(a,b) for a,b in zip(self.shape, other.shape)), self.dtype)
    def projection(label):
        def apply(residual, fn, eps):
            calls.append(label); return Tensor((residual.shape[0], fn.shape[0]), 'fp32')
        return apply
    def linear(x, fn):
        calls.append('baseline_linear'); return Tensor((x.shape[0], fn.shape[0]), 'fp32')
    def sinkhorn(mixes, scale, base, n, repeat, eps):
        calls.append('sinkhorn')
        rows = mixes.shape[1]
        return Tensor((1,rows,n),'fp32'), Tensor((1,rows,n),'fp32'), Tensor((1,rows,n,n),'fp32')
    def combine(residual, pre, n, dtype):
        calls.append('prefill_combine')
        assert residual.shape[1] == 16384 and pre.shape == (residual.shape[0],4) and n == 4
        return Tensor((residual.shape[0],4096),dtype)
    scope = dict(torch=SimpleNamespace(bfloat16='bf16',float32='fp32',rsqrt=lambda x:x,
        nn=SimpleNamespace(functional=SimpleNamespace(linear=linear))),
        _mhc_project_hip=projection('existing_small'), _mhc_project_prefill_hip=projection('prefill_project'),
        _hc_split_sinkhorn_triton=sinkhorn, hc_combine=combine)
    def actual_method(source_tree, name):
        node = copy.deepcopy(next(n for n in source_tree.body if isinstance(n,ast.FunctionDef) and n.name == name))
        node.decorator_list = []; node.returns = None
        for arg in (*node.args.posonlyargs,*node.args.args,*node.args.kwonlyargs): arg.annotation = None
        exec(compile(ast.fix_missing_locations(ast.Module([node],type_ignores=[])),name,'exec'),scope)
        return scope[name]
    actual_method(tree,'_glm53_mhc_prefill_enabled')
    invoke = actual_method(tree,'_mhc_pre_hip')
    def run(rows=1024, residual=None, fn=None):
        calls.clear()
        output = invoke(residual if residual is not None else Tensor((rows,4,4096)),
            fn if fn is not None else Tensor((24,16384),'fp32'),None,None,1e-6,1e-6,1e-6,2.0,20)
        return [(t.shape,t.dtype) for t in output], list(calls)
    # Run the exact pre0017 dispatcher under the same stubs to attest OFF
    # behavior, including the existing <=32-row optimization and fallback.
    baseline_raw = (Path(profile['baseline_runtime']) / 'lib/python3.13/site-packages' / selected['source']).read_bytes()
    assert hashlib.sha256(baseline_raw).hexdigest() == selected['baseline_source_sha256']
    baseline_invoke = actual_method(ast.parse(baseline_raw),'_mhc_pre_hip')
    scope['_mhc_pre_hip'] = invoke
    with patch.dict(os.environ, {}, clear=True):
        assert not scope['_glm53_mhc_prefill_enabled']()
        for rows in (0,1,3,16,32,33,1024):
            candidate = run(rows)
            active = invoke; invoke = baseline_invoke
            baseline = run(rows); invoke = active
            assert candidate == baseline
        os.environ['SGLANG_GLM53_MHC_PREFILL'] = '0'
        assert run()[1] == ['baseline_linear','sinkhorn']
        os.environ['SGLANG_GLM53_MHC_PREFILL'] = '1'
        for rows in (33,128,1024):
            output, events = run(rows)
            assert events == ['prefill_project','sinkhorn','prefill_combine']
            assert output == [((rows,4,1),'fp32'),((rows,4,4),'fp32'),((rows,4096),'bf16')]
        for rows in (1,3,16,32):
            assert run(rows)[1] == ['existing_small','sinkhorn']
        invalid = [dict(residual=Tensor((1024,3,4096))),dict(residual=Tensor((1024,4,2048))),
            dict(residual=Tensor((1024,4,4096),'fp32')),dict(residual=Tensor((1024,4,4096),contiguous=False)),
            dict(fn=Tensor((24,8192),'fp32')),dict(fn=Tensor((20,16384),'fp32')),
            dict(fn=Tensor((24,16384),'bf16')),dict(fn=Tensor((24,16384),'fp32',False))]
        for changes in invalid:
            assert run(**changes)[1] == ['baseline_linear','sinkhorn']
        for flag in ('0','true','2','-1',''):
            os.environ['SGLANG_GLM53_MHC_PREFILL'] = flag
            assert not scope['_glm53_mhc_prefill_enabled']() and run()[1] == ['baseline_linear','sinkhorn']
    return dict(status='PASS_ACTUAL_SOURCE_DISPATCH_CPU_STUBS_ONLY',default_disabled=True,
        default_dispatch_matches_actual_NSR2=True,eligible_rows=[33,128,1024],small_rows_unchanged=[1,3,16,32],
        negative_geometry_dtype_contiguity_controls=len(invalid),negative_flag_controls=5,
        no_Torch_Triton_or_native_module_import=True,native_or_numerical_qualification=False)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--runtime', type=Path, required=True)
    p.add_argument('--baseline', type=Path, required=True)
    p.add_argument('--profile', type=Path, required=True)
    p.add_argument('--auditor', type=Path, required=True)
    p.add_argument('--patch', type=Path, required=True)
    p.add_argument('--reviewed-test', type=Path, required=True)
    p.add_argument('--admission-fix', action='store_true')
    p.add_argument('--admission-patch', type=Path)
    p.add_argument('--admission-test', type=Path)
    p.add_argument('--checkpoint-grid-fix', action='store_true')
    p.add_argument('--checkpoint-grid-patch', type=Path)
    p.add_argument('--checkpoint-grid-test', type=Path)
    p.add_argument('--checkpoint-fixture', type=Path)
    p.add_argument('--cache-depth-diagnostic', action='store_true')
    p.add_argument('--cache-depth-patch', type=Path)
    p.add_argument('--cache-depth-test', type=Path)
    p.add_argument('--moe-wmma', action='store_true')
    p.add_argument('--moe-wmma-patch', type=Path)
    p.add_argument('--mhc-prefill', action='store_true')
    p.add_argument('--mhc-prefill-patch', type=Path)
    p.add_argument('--out', type=Path, required=True)
    a = p.parse_args()
    audit = load(a.auditor, 'installed_nsr2_source_correspondence')
    profile = json.loads(a.profile.read_bytes())
    audit.check(audit.digest(a.patch.read_bytes()) == profile['patch_sha256'], 'PATCH_CHANGED')
    audit.check(audit.digest(a.reviewed_test.read_bytes()) == profile['reviewed_test_sha256'],
                'REVIEWED_TEST_CHANGED')
    audit.admission_inputs(profile, a.admission_fix, a.admission_patch)
    audit.checkpoint_inputs(profile, a.checkpoint_grid_fix, a.checkpoint_grid_patch)
    audit.diagnostic_inputs(profile, a.cache_depth_diagnostic, a.cache_depth_patch)
    audit.wmma_inputs(profile, a.moe_wmma, a.moe_wmma_patch)
    audit.mhc_inputs(profile, a.mhc_prefill, a.mhc_prefill_patch)
    if a.admission_fix:
        audit.check(a.admission_test is not None and audit.digest(a.admission_test.read_bytes()) ==
                    profile['admission_fix']['cpu_test_sha256'], 'ADMISSION_CPU_TEST_CHANGED_OR_MISSING')
    else:
        audit.check(a.admission_test is None, 'ADMISSION_CPU_TEST_WITH_OPTION_OFF')
    if a.checkpoint_grid_fix:
        for path, pin in ((a.checkpoint_grid_test, 'cpu_test_sha256'), (a.checkpoint_fixture, 'cpu_fixture_sha256')):
            audit.check(path is not None and audit.digest(path.read_bytes()) == profile['checkpoint_grid_fix'][pin],
                        'CHECKPOINT_CPU_SOURCE_CHANGED_OR_MISSING')
    else:
        audit.check(a.checkpoint_grid_test is None and a.checkpoint_fixture is None,
                    'CHECKPOINT_CPU_SOURCE_WITH_OPTION_OFF')
    if a.cache_depth_diagnostic:
        audit.check(a.cache_depth_test is not None and audit.digest(a.cache_depth_test.read_bytes()) ==
                    profile['cache_depth_diagnostic']['cpu_test_sha256'], 'DIAGNOSTIC_CPU_SOURCE_CHANGED_OR_MISSING')
    else:
        audit.check(a.cache_depth_test is None, 'DIAGNOSTIC_CPU_SOURCE_WITH_OPTION_OFF')
    correspondence = audit.correspondence(a.baseline, a.runtime, profile, a.admission_fix, a.checkpoint_grid_fix,
                                         a.cache_depth_diagnostic, a.moe_wmma, a.mhc_prefill)
    source = a.runtime / audit.SITE / 'sglang'
    if a.moe_wmma:
        wmma_result = qualify_moe_wmma(a.runtime, profile)
    if a.mhc_prefill:
        mhc_result = qualify_mhc_prefill(a.runtime, profile)
    # Probe the real wrapper's module resolution without initializing the model.
    spec = importlib.machinery.PathFinder.find_spec('sglang', sys.path)
    audit.check(spec is not None and spec.origin == str(source / '__init__.py'),
                'WRAPPER_IMPORTS_OLD_OR_DIFFERENT_PACKAGE')
    audit.check(str(a.baseline / audit.SITE) not in sys.path,
                'OLD_BASELINE_MODULE_PATH_RETAINED')
    audit.check(Path(sys.executable).resolve() == Path(profile['python']['path']).resolve(),
                'INTERPRETER_CHANGED')
    audit.check(audit.digest(Path(sys.executable).read_bytes()) == profile['python']['sha256'],
                'INTERPRETER_BYTES_CHANGED')
    audit.check(os.environ.get('SGLANG_CACHE_NUMERICS_ID') == str(a.runtime),
                'CACHE_BUILD_ID_IS_OLD_PACKAGE')
    os.environ.update(ROCR_VISIBLE_DEVICES='', HIP_VISIBLE_DEVICES='', CUDA_VISIBLE_DEVICES='')
    import torch
    assert not torch.cuda.is_initialized()
    with patch.object(torch.cuda, '_lazy_init', forbidden), \
         patch.object(torch.cuda, 'init', forbidden), \
         patch.object(torch.cuda, 'set_device', forbidden), \
         patch.object(torch.cuda, 'synchronize', forbidden), \
         patch.object(torch._C, '_cuda_init', forbidden):
        reviewed = load(a.reviewed_test, 'installed_nsr2_actual0061_CPU')
        reviewed.qualify(source)
        with patch.dict(os.environ, {'SGLANG_GLM53_FORCE_DECODE_REFERENCE': '1'}):
            reference = reviewed.load(source / audit.ADDED.removeprefix('sglang/'),
                                      'installed_nsr2_C3_CPU')
        cls = reviewed.actual_batch_class(source, reference)
        requests = [reviewed.req([2, 1, 0, 2], prompt=n, rid='C3-' + str(i))
                    for i, n in enumerate((14500, 7586, 7586))]
        for req in requests:
            req.origin_input_ids = array('i', req.origin_input_ids)
        view = reviewed.batch(cls, requests).copy_for_forward()
        selected = reference.prepare_reference(reviewed.runner(),
            reviewed.forward(view, 'DECODE', [14501, 7587, 7587]))
        assert selected['raw_batch_size'] == 3
        assert [(r['row'], r['position'], r['seq_len'], r['token_id']) for r in selected['rows']] \
            == [(0, 1, 14501, 1), (1, 1, 7587, 1), (2, 1, 7587, 1)]
        raw = reference.capture_raw_logprobs(torch.tensor([[.1, .3, .5]] * 3), selected)
        ordinary = torch.zeros(3, dtype=torch.long)
        with patch.object(reference.logger, 'info'):
            reference.commit_reference(ordinary, raw, selected)
        assert ordinary.tolist() == [1, 1, 1]
        reviewed.fails(lambda: reference.capture_raw_logprobs(torch.ones(3, 3),
                                                             dict(selected, raw_batch_size=4)))
        for mode in ('TARGET_VERIFY', 'DRAFT_EXTEND'):
            reviewed.fails(lambda mode=mode: reference.prepare_reference(reviewed.runner(),
                reviewed.forward(view, mode, [14501, 7587, 7587])))
        if a.admission_fix:
            admission = load(a.admission_test, 'installed_nsr2_actual_admission_CPU')
            with patch.object(sys, 'argv', [str(a.admission_test), '--source', str(source)]):
                admission.main()
        if a.checkpoint_grid_fix:
            checkpoint = load(a.checkpoint_grid_test, 'installed_nsr2_actual_checkpoint_CPU')
            checkpoint_result = checkpoint.qualify(a.runtime, a.baseline, a.checkpoint_fixture, profile)
        if a.cache_depth_diagnostic:
            # Execute the unchanged reviewed diagnostic CPU fixture against
            # this installed package, under the existing CUDA-init guards.
            with tempfile.TemporaryDirectory(prefix='nsr2-installed-diagnostic-CPU-') as tmp:
                out = Path(tmp) / 'diagnostic.json'
                with patch.object(sys, 'argv', [str(a.cache_depth_test), '--runtime-root', str(a.runtime), '--out', str(out)]), \
                     redirect_stdout(io.StringIO()):
                    load(a.cache_depth_test, 'installed_nsr2_cache_depth_actual_CPU')
                diagnostic_result = json.loads(out.read_bytes())
                assert diagnostic_result['status'] == 'PASS' and diagnostic_result['gpu_initialized'] is False
                assert len(diagnostic_result['cases']) == 13 and len(diagnostic_result['guarded_actual_call_sites']) == 4
        assert not torch.cuda.is_initialized()
    # Reverse installed bytes, not a guessed baseline generated by a mock.
    with tempfile.TemporaryDirectory(prefix='nsr2-installed-reverse-CPU-') as tmp:
        root = Path(tmp)
        for name in (*audit.changed_sources(a.admission_fix, a.checkpoint_grid_fix, a.cache_depth_diagnostic, a.moe_wmma, a.mhc_prefill),
                     *audit.added_sources(a.cache_depth_diagnostic, a.moe_wmma)):
            dest = root / audit.SITE / name
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(a.runtime / audit.SITE / name, dest)
        if a.admission_fix:
            audit.exact_admission_patch(root, a.admission_patch, profile, reverse=True)
        if a.checkpoint_grid_fix:
            audit.exact_checkpoint_patch(root, a.checkpoint_grid_patch, profile, reverse=True)
        if a.cache_depth_diagnostic:
            audit.exact_diagnostic_patch(root, a.cache_depth_patch, profile, reverse=True)
        if a.moe_wmma:
            audit.exact_wmma_patch(root, a.moe_wmma_patch, profile, reverse=True)
        if a.mhc_prefill:
            audit.exact_mhc_patch(root, a.mhc_prefill_patch, profile, reverse=True)
        audit.exact_patch(root, a.patch, reverse=True)
        assert all(not (root / audit.SITE / name).exists() for name in audit.added_sources(a.cache_depth_diagnostic, a.moe_wmma))
        for name in audit.changed_sources(a.admission_fix, a.checkpoint_grid_fix, a.cache_depth_diagnostic, a.moe_wmma, a.mhc_prefill):
            assert (root / audit.SITE / name).read_bytes() == (a.baseline / audit.SITE / name).read_bytes()
    value = dict(schema='GLM53_NSR2_FORCED_REFERENCE_INSTALLED_CPU_V1',
        status='PASS_INSTALLED_ACTUAL_METHOD_AND_EXACT_NSR2_SOURCE_CPU',
        source_mode='installed store-overlay candidate',
        runtime=str(a.runtime), baseline=str(a.baseline),
        correspondence=correspondence,
        wrapper_module_origin=spec.origin, interpreter=str(Path(sys.executable).resolve()),
        wrapper_cache_numerics_id=os.environ['SGLANG_CACHE_NUMERICS_ID'],
        groups=['complete baseline/package source, binary and wrapper byte closure',
            'actual wrapper module origin, interpreter and cache identity',
            'exact installed hooks reversed to production nsr2',
            'actual constructor/filter/merge/copy and sampler raw/ordinary/force/gather/sync order',
            'actual runner CPU positions and inactive legacy API',
            'real three-array-origin rows and speculative/padded-logits refusals'],
        source_sha256={name: hashlib.sha256(path.read_bytes()).hexdigest() for name, path in
            {'test': Path(__file__), 'auditor': a.auditor, 'profile': a.profile,
             'patch': a.patch, 'reviewed_test': a.reviewed_test}.items()},
        no_model_graph_padding_numerical_or_sampling_law_qualification=True,
        GPU_initialization_selection_sync_forbidden=True)
    if a.admission_fix:
        value['admission_fix'] = {'enabled': True,
            'scheduler_exact_reverse_to_baseline': True,
            'existing_actual_source_C3_to_C4_regression': True}
        value['groups'].extend(['exact0053 scheduler reversal to NSR2',
                               'actual installed admission/pool/PP/beam/chunk regression'])
        value['source_sha256'].update(admission_patch=audit.digest(a.admission_patch.read_bytes()),
                                      admission_test=audit.digest(a.admission_test.read_bytes()))
    if a.checkpoint_grid_fix:
        value['checkpoint_grid_fix'] = checkpoint_result
        value['groups'].append('actual installed GLM absolute-grid and preserved non-GLM static cache metadata')
        value['source_sha256'].update(checkpoint_patch=audit.digest(a.checkpoint_grid_patch.read_bytes()),
            checkpoint_test=audit.digest(a.checkpoint_grid_test.read_bytes()),
            checkpoint_fixture=audit.digest(a.checkpoint_fixture.read_bytes()))
    if a.cache_depth_diagnostic:
        value['cache_depth_diagnostic'] = {'enabled': True, 'installed_actual_CPU': diagnostic_result}
        value['groups'].append('existing0060 actual flag/callsite/finished/unfinished/empty diagnostic CPU controls')
        value['source_sha256'].update(cache_depth_patch=audit.digest(a.cache_depth_patch.read_bytes()),
                                      cache_depth_test=audit.digest(a.cache_depth_test.read_bytes()))
    if a.moe_wmma:
        value['moe_wmma'] = wmma_result
        value['groups'].append('actual installed0016 flag/alignment/gate-up/down dispatch with CPU-only tensor stubs')
        value['source_sha256']['moe_wmma_patch'] = audit.digest(a.moe_wmma_patch.read_bytes())
    if a.mhc_prefill:
        value['mhc_prefill'] = mhc_result
        value['groups'].append('actual installed0017 flag/large-row/ineligible dispatch with CPU-only tensor stubs')
        value['source_sha256']['mhc_prefill_patch'] = audit.digest(a.mhc_prefill_patch.read_bytes())
    with a.out.open('x') as stream:
        json.dump(value, stream, sort_keys=True, indent=2, allow_nan=False)
        stream.write('\n')
    print(json.dumps({'status': value['status'], 'out': str(a.out)}))


if __name__ == '__main__':
    main()
