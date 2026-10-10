"""Generate an unapplied source patch from exact local installed inputs only."""
import ast
import difflib
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
IXIJ = Path('/nix/store/ixij0z28hx9j656rk2vw6l71aj4hi94d-sglang-rocm-gfx1151-0.5.20')
NSR2 = Path('/nix/store/nsr2b0ff9ddc2zsgkgj0pyrf8i4jmz68-sglang-rocm-gfx1151-0.5.20')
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
  'Glm5NextLinearAttention.forward': 'phase("kda_attention_total")',
 },
 'srt/models/deepseek_v2.py': {
  'DeepseekV2MLP.forward': 'phase("dense_mlp_total")',
  'MoEGate.forward': 'phase("moe_router")',
  'DeepseekV2MoE.forward': 'phase("moe_total_joined")',
  'DeepseekV2MoE._forward_shared_experts': 'phase("shared_expert")',
  'DeepseekV2AttentionMLA.forward_prepare': 'phase("mla_prepare")',
  'DeepseekV2AttentionMLA.forward_core': 'phase("mla_core_total")',
 },
 # Quant-method entries exclude RowParallelLinear's subsequent all-reduce.
 'srt/layers/linear.py': {'ColumnParallelBatchedLinear.forward': 'phase("dense_projection")'},
 'srt/layers/quantization/unquant.py': {
  'UnquantizedLinearMethod.' + name: 'phase("dense_compute")' for name in
  ('apply', 'apply_into', 'apply_with_addend')},
 'srt/layers/quantization/fp8.py': {'Fp8LinearMethod.apply': 'phase("dense_compute")'},
 'srt/layers/logits_processor.py': {'LogitsProcessor._get_logits': 'phase("lm_head_logits")'},
 'srt/layers/communicator_mhc.py': {
  'MHCLayerCommunicator.prepare_attn': 'phase("mhc_prepare_attn")',
  'MHCLayerCommunicator.prepare_mlp': 'phase("mhc_prepare_mlp")',
  'MHCLayerCommunicator.postprocess_layer': 'phase("mhc_postprocess")',
 },
 'srt/layers/attention/linear/kda_backend.py': {
  'KDAAttnBackend.forward_decode': 'phase("kda_core_total")',
  'KDAAttnBackend.forward_extend': 'phase("kda_core_total")',
  'KDAKernelDispatcher.decode': 'phase("kda_recurrence")',
  'KDAKernelDispatcher.packed_decode': 'phase("kda_recurrence")',
 },
 'srt/layers/attention/linear/kernels/kda_triton.py': {
  'TritonKDAKernel.extend': 'phase("kda_chunk_recurrence")',
 },
 'srt/layers/attention/hybrid_linear_attn_backend.py': {
  'MambaAttnBackendBase._track_mamba_state_decode': 'phase("kda_checkpoint_copy")',
  'MambaAttnBackendBase._track_mamba_state_extend': 'phase("kda_checkpoint_copy")',
 },
 'kernels/ops/mamba/causal_conv1d_triton.py': {
  'causal_conv1d_fn': 'phase("kda_conv")', 'causal_conv1d_update': 'phase("kda_conv")',
 },
 'kernels/ops/attention/kda_fused_decode.py': {'kda_fused_decode': 'phase("kda_fused_conv_state")'},
 'kernels/ops/attention/kda_fused_decode_aiter_hip.py': {'run': 'phase("kda_fused_conv_state")'},
 'kernels/ops/attention/fla/fused_norm_gate.py': {'FusedRMSNormGated.forward': 'phase("kda_norm_gate")'},
 'srt/layers/attention/dsa/dsa_indexer.py': {
  'Indexer.forward_cuda': 'phase("dsa_indexer_total")',
  'Indexer._get_topk_paged': 'phase("dsa_logits_and_topk")',
  'Indexer._get_topk_ragged': 'phase("dsa_logits_and_topk")',
 },
 'srt/layers/attention/dsa/dsa_topk_backend.py': {
  'DSATopKBackend.topk_transform': 'phase("dsa_topk_transform")',
 },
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
 'srt/distributed/parallel_state.py': {
  'GroupCoordinator.' + name: 'phase("collective_' + name + '")' for name in
  ('all_reduce', 'fused_allreduce_rmsnorm', 'reduce_scatter_tensor', 'reduce_scatterv',
   'all_gather_into_tensor', 'all_gather', 'all_gatherv')},
}
RUNNER = 'srt/model_executor/runner/decode_cuda_graph_runner.py'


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
    for path, hooks in HOOKS.items():
        before = (IXIJ / SITE / path).read_text()
        after = decorate_source(before, hooks)
        ast.parse(after)
        changes[path] = (before, after)
        nsr = NSR2 / SITE / path
        inventory[path] = dict(ixij_sha256=hashlib.sha256(before.encode()).hexdigest(),
            nsr2_sha256=hashlib.sha256(nsr.read_bytes()).hexdigest() if nsr.exists() else None,
            hooks=hooks)
    before = (IXIJ / SITE / RUNNER).read_text()
    changes[RUNNER] = (before, runner_source(before))
    inventory[RUNNER] = dict(ixij_sha256=hashlib.sha256(before.encode()).hexdigest(),
        nsr2_sha256=hashlib.sha256((NSR2 / SITE / RUNNER).read_bytes()).hexdigest())
    for filename in ('glm53_phase_clock.py', 'glm53_phase_clock.hip.cpp'):
        path = 'srt/model_executor/runner/' + filename
        changes[path] = ('', (HERE / filename).read_text())
    return changes, inventory


if __name__ == '__main__':
    changes, inventory = prepared()
    patch = ''.join(''.join(difflib.unified_diff(a.splitlines(keepends=True), b.splitlines(keepends=True),
        fromfile='a/sglang/' + p, tofile='b/sglang/' + p)) for p, (a, b) in changes.items())
    # Local preparation artifacts only; no installed or frozen input is edited.
    (HERE / 'phase-clock.patch').write_text(patch)
    (HERE / 'source-pins.json').write_text(json.dumps(dict(ixij=str(IXIJ), nsr2=str(NSR2),
        files=inventory, patch_sha256=hashlib.sha256(patch.encode()).hexdigest()), indent=2, sort_keys=True) + '\n')
