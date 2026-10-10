"""Generate an unapplied source patch from exact local installed inputs only."""
import ast
import difflib
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
BASE = Path('/nix/store/v9qq6lj0i3ypcwn7hydlm1756j6470ay-sglang-rocm-gfx1151-0.5.20')
SITE = Path('lib/python3.13/site-packages/sglang')
IMPORT = 'from sglang.srt.model_executor.runner import glm53_phase_clock as glm53_clock\n'

# A wrapper returns the original callable when OFF; original function bodies,
# decorators, signatures, arithmetic, allocations, streams and returns stay intact.
HOOKS = {
 'srt/models/glm5_next.py': {
  'Glm5NextForConditionalGeneration.forward': 'target_forward',
  'Glm5NextDecoderLayer.forward': 'layer_forward',
  'Glm5NextLinearAttention.forward_qkvbfg': 'phase("kda_input_projections")',
  'Glm5NextLinearAttention.forward_qkvbfg_fused': 'phase("kda_input_projections")',
 },
 'srt/models/deepseek_v2.py': {
  'MoEGate.forward': 'phase("moe_router")',
  'DeepseekV2MoE.forward': 'phase("moe_total_joined")',
  'DeepseekV2MoE._forward_shared_experts': 'phase("shared_expert")',
  'DeepseekV2AttentionMLA.forward_prepare': 'phase("mla_prepare")',
  'DeepseekV2AttentionMLA.forward_core': 'phase("mla_core_total")',
 },
 'srt/layers/quantization/unquant.py': {
  'UnquantizedLinearMethod.' + name: 'phase("dense_compute")' for name in
  ('apply', 'apply_into', 'apply_with_addend')},
 'srt/layers/quantization/fp8.py': {'Fp8LinearMethod.apply': 'phase("dense_compute")'},
 'srt/layers/attention/linear/kda_backend.py': {
  'KDAAttnBackend.forward_decode': 'phase("kda_core_total")',
  'KDAKernelDispatcher.decode': 'phase("kda_recurrence")',
  'KDAKernelDispatcher.packed_decode': 'phase("kda_recurrence")',
 },
 'srt/layers/attention/hybrid_linear_attn_backend.py': {
  'MambaAttnBackendBase._track_mamba_state_decode': 'phase("kda_checkpoint_copy")',
 },
 'kernels/ops/mamba/causal_conv1d_triton.py': {'causal_conv1d_update': 'phase("kda_conv")'},
 'kernels/ops/attention/kda_fused_decode.py': {'kda_fused_decode': 'phase("kda_fused_conv_state")'},
 'kernels/ops/attention/kda_fused_decode_aiter_hip.py': {'run': 'phase("kda_fused_conv_state")'},
 'kernels/ops/attention/fla/fused_norm_gate.py': {'FusedRMSNormGated.forward': 'phase("kda_norm_gate")'},
 'srt/layers/attention/dsa/dsa_indexer.py': {
  'Indexer.forward_cuda': 'phase("dsa_indexer_total")',
  'Indexer._get_topk_paged': 'phase("dsa_logits_and_topk")',
 },
 'srt/layers/attention/dsa/dsa_topk_backend.py': {'DSATopKBackend.topk_transform': 'phase("dsa_topk_transform")'},
 'srt/layers/attention/dsa_backend.py': {
  'DeepseekSparseAttnBackend._forward_triton_decode': 'phase("sparse_attention")',
  'DeepseekSparseAttnBackend._forward_aiter': 'phase("sparse_attention")',
 },
 'srt/layers/moe/topk.py': {'TopK.forward_cuda': 'phase("moe_topk")'},
 'kernels/ops/moe/fused_moe_triton_kernels.py': {
  'invoke_fused_moe_kernel': 'phase("routed_gemm")',
  'act_and_mul_triton': 'phase("routed_activation")',
  'moe_sum_reduce_triton': 'phase("routed_combine")',
 },
}
RUNNER = 'srt/model_executor/runner/decode_cuda_graph_runner.py'


BASELINE_SHA256 = {'srt/models/glm5_next.py': '51ad45d9fd873ea16f1d0f3f9877bfd1b5a343dce9894bc6197d7df477ba14c8', 'srt/models/deepseek_v2.py': '164fe1fa438925a1568772051779af3aed988bb2ab75ab57423f3976730fd533', 'srt/layers/quantization/unquant.py': '9f071f09eba9522e8d2b3e26fa0f12c0a6564da22b8062d5c8a12df9db4202bb', 'srt/layers/quantization/fp8.py': '5fac00543fd99aad8eb001e1b77381743c2bda764bcdabf82374a0b4abf6310c', 'srt/layers/attention/linear/kda_backend.py': '314aea6fa5b845db41aa91e953fc848c4d7427b3fe749083fba9a3f0a44241e6', 'srt/layers/attention/hybrid_linear_attn_backend.py': '59c07e19bc63f7300f5aea03cef348ad956cfa24cbcb79a7e274c479384e6e13', 'kernels/ops/mamba/causal_conv1d_triton.py': '31cb0e1e34b26ed0f77c28bd7505af8a1499a2e4c73efb039eb41a23f74f5c8c', 'kernels/ops/attention/kda_fused_decode.py': '0038e4b82f74ff2569a29e09b1b9f4a8d5b0008b2b6784a67152b190f36fe7f3', 'kernels/ops/attention/kda_fused_decode_aiter_hip.py': '5d3148f31319b02ce9ba99dd4e1c86e863ae53cd58da1f30d1d8b98bf685f824', 'kernels/ops/attention/fla/fused_norm_gate.py': 'ac673c57861ebe80d9d23175648f7aed793563759119ad3b329541f8509bc45c', 'srt/layers/attention/dsa/dsa_indexer.py': '3032f3d0feb0bd7d9fd41c68c1399ebf7ae7f6dc151002aeff158880a963f2eb', 'srt/layers/attention/dsa/dsa_topk_backend.py': 'd226b4579f302c295bce614e6df2525a9e1d79ba9dc3711d3f723e5b5627b203', 'srt/layers/attention/dsa_backend.py': '36a0fe80c437a85669c8efe7f8bc56a9a7a70ee311eee42fd6d25db06c03ba32', 'srt/layers/moe/topk.py': '31927149260fb559d204dd3c4a61a45414d29d577a733bdab0ef25a7921c8b59', 'kernels/ops/moe/fused_moe_triton_kernels.py': '446a841ec1e25df0ebe3b88f2778c469d5479d8beca014f00f25708f12505ded', 'srt/model_executor/runner/decode_cuda_graph_runner.py': '7022dd5e5e769c95bb53c5937a49b80c4ccb4e36be3c429b54a8a6920f757f86'}
CONTEXT_SHA256 = {'srt/model_executor/model_runner.py': 'd2d5902585e755bf3509a7f44ebdff8f169edbf4dda705c46338a860119e553a', 'srt/model_executor/runner_backend/full_cuda_graph_backend.py': '0dc52a9a581636a20f5070cbb81d921bc56e4fb3394a9a1cf601747271c6905b', 'srt/model_executor/runner/glm53_graph_timing.py': '5aafc87462aa26e48bcb6d3ef18ca1557da9315ba70d9686e8fc9d5ee2ad9da1', 'srt/model_executor/forward_batch_info.py': '94165d7ee974180efc2a845e9847b8387fcb1c017564c54403fee58de6b1bc53', 'srt/managers/glm53_layer_input_capture.py': '5ce2768cbb00b4d16889e9471f280a51dcdbc0defe51fcacb5b465d8feaaf9ab', 'kernels/ops/moe/glm53_moe_grouped.py': 'e369e043c5f8c724c5af2b62ca46fa34fe85e06c6aadb810a1c4f824b5b2c4e3'}
CONFIG = Path("/models/GLM-5.3-Flash-FP8/config.json")
CONFIG_SHA256 = "bb8f01c42cb92a52ca72e65afb4d5bd8d11aef083cd210e8de25dfb904f23e9f"


def functions(tree):
    for node in tree.body:
        if isinstance(node, ast.FunctionDef):
            yield node.name, node
        elif isinstance(node, ast.ClassDef):
            for fn in node.body:
                if isinstance(fn, ast.FunctionDef):
                    yield node.name + '.' + fn.name, fn


def decorate_source(source, hooks):
    tree = ast.parse(source)
    found = dict(functions(tree))
    if not set(hooks) <= found.keys():
        raise ValueError('SOURCE_HOOK_MISSING ' + str(set(hooks) - found.keys()))
    lines = source.splitlines(keepends=True)
    edits = []
    for name, decorator in hooks.items():
        node = found[name]
        # Insert closest to def; existing decorators keep exactly their order.
        edits.append((node.lineno - 1, ' ' * node.col_offset + '@glm53_clock.' + decorator + '\n'))
    import_index = next(n.end_lineno for n in tree.body if isinstance(n, ast.ImportFrom)
                        and n.module == '__future__') if any(isinstance(n, ast.ImportFrom)
                        and n.module == '__future__' for n in tree.body) else 0
    # Preserve module docstring status if no future import exists.
    if import_index == 0 and isinstance(tree.body[0], ast.Expr) and isinstance(tree.body[0].value, ast.Constant):
        import_index = tree.body[0].end_lineno
    edits.append((import_index, IMPORT))
    for index, text in sorted(edits, reverse=True):
        lines.insert(index, text)
    return ''.join(lines)


def runner_source(source):
    source = decorate_source(source, {})
    old = '        self.backend = resolve_decode_backend(self)\n'
    new = old + ('        self._glm53_phase_clock = glm53_clock.make_phase_clock(self)\n')
    assert source.count(old) == 1
    source = source.replace(old, new)
    old = '                self.backend.capture_one(\n'
    new = ('                phase_capture = (self._glm53_phase_clock.capture(shape_key)\n'
           '                    if self._glm53_phase_clock is not None else contextlib.nullcontext())\n'
           '                with phase_capture:\n                    self.backend.capture_one(\n')
    start = source.index(old)
    end = source.index('\n                )', start) + len('\n                )')
    block = source[start:end]
    replacement = new + ''.join('    ' + line for line in block.splitlines(keepends=True)[1:])
    source = source[:start] + replacement + source[end:]
    old = ('            if graph_timing is not None:\n'
           '                from sglang.srt.model_executor.runner.glm53_graph_timing import batch_metadata\n')
    new = ('            phase_slot = None\n'
           '            if self._glm53_phase_clock is not None:\n'
           '                from sglang.srt.model_executor.runner.glm53_graph_timing import batch_metadata\n'
           '                phase_slot = self._glm53_phase_clock.begin(\n'
           '                    self._replay_graph_key, lambda: batch_metadata(\n'
           '                        forward_batch, self._replay_graph_key, self.raw_num_token,\n'
           '                        self.captured_req_width, self.ragged_verify_mode))\n'
           + old)
    assert source.count(old) == 1
    source = source.replace(old, new)
    old = '                graph_timing.end(timing_slot)\n'
    new = old + ('            if self._glm53_phase_clock is not None:\n'
                 '                self._glm53_phase_clock.end(phase_slot)\n')
    assert source.count(old) == 1
    source = source.replace(old, new)
    ast.parse(source)
    return source


def prepared():
    changes, inventory = {}, {}
    for path, expected in CONTEXT_SHA256.items():
        assert hashlib.sha256((BASE / SITE / path).read_bytes()).hexdigest() == expected, "CONTEXT_SOURCE_PIN " + path
    assert hashlib.sha256(CONFIG.read_bytes()).hexdigest() == CONFIG_SHA256, "CONFIG_PIN"
    for path, expected in BASELINE_SHA256.items():
        before = (BASE / SITE / path).read_text()
        assert hashlib.sha256(before.encode()).hexdigest() == expected, "SOURCE_PIN " + path
        after = runner_source(before) if path == RUNNER else decorate_source(before, HOOKS[path])
        ast.parse(after)
        changes[path] = (before, after)
        inventory[path] = dict(v9qq_sha256=expected, proposed_sha256=hashlib.sha256(after.encode()).hexdigest(),
            hooks=HOOKS.get(path, {}))
    native = HERE.parent/'glm53-phase-clock-v1/glm53_phase_clock.hip.cpp'
    assert hashlib.sha256(native.read_bytes()).hexdigest() == "62a79d6c8ab3197fe6dcb60bf705c6d703a0250d595dbf4dd3504f326c5716ab", "NATIVE_SOURCE_PIN"
    for filename in ('glm53_phase_clock.py', 'glm53_phase_clock.hip.cpp'):
        path = 'srt/model_executor/runner/' + filename
        changes[path] = ('', (native if filename.endswith('.cpp') else HERE / filename).read_text())
    return changes, inventory


if __name__ == '__main__':
    changes, inventory = prepared()
    patch = ''.join(''.join(difflib.unified_diff(a.splitlines(keepends=True), b.splitlines(keepends=True),
        fromfile='a/sglang/' + p, tofile='b/sglang/' + p)) for p, (a, b) in changes.items())
    # Local preparation artifacts only; no installed or frozen input is edited.
    (HERE / 'phase-clock.patch').write_text(patch)
    (HERE / 'source-pins.json').write_text(json.dumps(dict(runtime=str(BASE), config_path=str(CONFIG), config_sha256=CONFIG_SHA256,
        files=inventory, unchanged_context_sha256=CONTEXT_SHA256, patch_sha256=hashlib.sha256(patch.encode()).hexdigest()), indent=2, sort_keys=True) + '\n')
