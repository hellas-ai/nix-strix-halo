#!/usr/bin/env python3
"""Local-only row-localization plan and unapplied patch for the pinned ixij runtime."""
import argparse
import ast
import difflib
import hashlib
import importlib.util
import json
from pathlib import Path
import sys

sys.dont_write_bytecode = True
BENCH = Path(__file__).resolve().parent
G = Path('/mnt/Home/src/nixos-config/artifacts/glm53-campaign')
PACKAGE = Path('/nix/store/ixij0z28hx9j656rk2vw6l71aj4hi94d-sglang-rocm-gfx1151-0.5.20/lib/python3.13/site-packages/sglang')
MODEL = Path('/models/GLM-5.3-Flash-FP8/config.json')
MODEL_SHA = 'bb8f01c42cb92a52ca72e65afb4d5bd8d11aef083cd210e8de25dfb904f23e9f'
REQUEST_HELPER = G/'codex/packed1024-construction-check-v1.py'
REQUEST_SHA = 'a307f65afda19ef26942a81de59422fd4e32e0f9044bd5892137fafcfcc0d46a'
MODULE = 'sglang.srt.managers.glm53_layer_input_capture'
NEW_FILE = 'srt/managers/glm53_layer_input_capture.py'
HELPER = BENCH/'experiments/glm53-layer-input-capture.py'
PINS = {
    'srt/models/glm5_next.py': 'afe5b646d915a3705e251ea6c9e73dfab55b8ded560b2117388e16fcefaeeb4c',
    'srt/model_executor/forward_batch_info.py': '9029c42bcac8e16d342a43a7fa59258544200e353fdb833958ed64d87554eb7d',
    'srt/layers/attention/linear/kda_backend.py': 'd6c311ba9a1fcb7b7ebe8ffbd26ddaede1bcf032a716d4269f2beab2172cfc92',
}
CONTEXT_PINS = {
    'srt/model_executor/model_runner.py': 'd2d5902585e755bf3509a7f44ebdff8f169edbf4dda705c46338a860119e553a',
    'srt/layers/attention/hybrid_linear_attn_backend.py': '59c07e19bc63f7300f5aea03cef348ad956cfa24cbcb79a7e274c479384e6e13',
    'srt/layers/attention/linear/kernels/kda_triton.py': '250b1f196a24acdcdaccedad6f8c367c05f88bde2370c93e8b57810a83fd7e89',
    'srt/layers/quantization/fp8.py': '5fac00543fd99aad8eb001e1b77381743c2bda764bcdabf82374a0b4abf6310c',
    'srt/layers/moe/fused_moe_triton/layer.py': '77db84d73ba480a48701db635e61ce3425143146b6bc9239b0fbfaf566d93932',
    'kernels/ops/layernorm/mhc.py': '48bd2b8a5629ae60576fcd7b1441efd4fdfdeb5a263aa882915c7ba0aeea4727',
    'srt/layers/linear.py': '4d6cda3bf7b69403c3a4d11d6884eb825e474b4bc49277cf02f42b79f0f4cc47',
    'srt/models/deepseek_v2.py': '164fe1fa438925a1568772051779af3aed988bb2ab75ab57423f3976730fd533',
    'srt/layers/communicator_mhc.py': 'd1b8b711df8e486fa9fd6a0028ddcb0d2a863bb23300337b5d3cc2407d168fcf',
    'srt/mem_cache/unified_radix_cache.py': '4f2ea48f6db04b835b3e0994f5f7aebd05d49841cca744a74798d7ea2876fe76',
    'srt/mem_cache/glm53_cache_depth_diagnostic.py': 'df27aff75590bd629d92ae1af68c76fe53635e9326e94e36dbe1b8aa0f73ad07',
}
TOPOLOGY_PINS = {
    'srt/distributed/parallel_state_wrapper.py': '910ac5af01eb34f2c2a5abf4699f5a40f637989d727bb3beb657e68e7ed72e8b',
    'srt/runtime_context.py': '434d4440b57362361881a921e6c33924c02a1d8dc3f03af08e99cc043aa5ee00',
}
REQUEST_METADATA_PINS = {
    'srt/managers/schedule_batch.py': '4fea828f701a98c90817b567064a5722f9c6833c6e920bcdf27610da7b2f42aa',
}


def sha(value):
    return hashlib.sha256(value if isinstance(value, bytes) else value.encode()).hexdigest()


def digest(value):
    return sha(json.dumps(value, sort_keys=True, separators=(',', ':')))


def load(name, path, pin):
    assert sha(path.read_bytes()) == pin
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    return module


def once(text, old, new):
    assert text.count(old) == 1, 'Pinned source anchor is no longer unique'
    return text.replace(old, new)


def call(kind, tensors, *, layer='self.layer_id'):
    return ('        if _glm53_capture.ENABLED:\n'
            f'            _glm53_capture.record({layer}, {kind!r}, forward_batch,\n'
            f'                {{{tensors}}})\n\n')


class StripDiagnostic(ast.NodeTransformer):
    def visit_ImportFrom(self, node):
        return None if node.module == 'sglang.srt.managers' and any(
            n.name == 'glm53_layer_input_capture' for n in node.names) else self.generic_visit(node)

    def visit_If(self, node):
        test = node.test
        if isinstance(test, ast.Attribute) and isinstance(test.value, ast.Name) and (
                test.value.id, test.attr) == ('_glm53_capture', 'ENABLED'):
            return None
        return self.generic_visit(node)

    def visit_AnnAssign(self, node):
        if isinstance(node.target, ast.Name) and node.target.id == 'glm53_layer_input_capture':
            return None
        return self.generic_visit(node)


def patched_sources():
    original = {name:(PACKAGE/name).read_text() for name in PINS}
    assert {name:sha(text) for name,text in original.items()} == PINS
    assert {name:sha((PACKAGE/name).read_bytes()) for name in CONTEXT_PINS} == CONTEXT_PINS
    assert {name:sha((PACKAGE/name).read_bytes()) for name in TOPOLOGY_PINS} == TOPOLOGY_PINS
    assert {name:sha((PACKAGE/name).read_bytes()) for name in REQUEST_METADATA_PINS} == REQUEST_METADATA_PINS
    patched = {}
    for name, text in original.items():
        text = once(text, 'from sglang.srt.environ import envs\n',
            'from sglang.srt.environ import envs\nfrom sglang.srt.managers import glm53_layer_input_capture as _glm53_capture\n')
        if name.endswith('forward_batch_info.py'):
            text = once(text, '    glm53_geometry_packet: Optional[object] = None\n',
                '    glm53_geometry_packet: Optional[object] = None\n    glm53_layer_input_capture: Optional[object] = None\n')
            text = once(text, '        return ret\n\n    def _maybe_init_non_generation_fields',
                '        if _glm53_capture.ENABLED:\n            ret.glm53_layer_input_capture = _glm53_capture.prepare(batch, ret, model_runner)\n\n        return ret\n\n    def _maybe_init_non_generation_fields')
        elif name.endswith('kda_backend.py'):
            text = once(text, '        cache_indices = self.forward_metadata.mamba_cache_indices\n\n        mamba_cache_params',
                '        cache_indices = self.forward_metadata.mamba_cache_indices\n\n        if _glm53_capture.ENABLED:\n            _glm53_capture.cache_metadata(layer.layer_id, forward_batch, self.forward_metadata)\n\n        mamba_cache_params')
        else:
            text = once(text, '        if not forward_batch.forward_mode.is_decode():\n            forget_gate = forget_gate.unsqueeze(0)',
                call('kda_projection_rows', "'qkv': (mixed_qkv, 0), 'beta': (beta, 0), 'forget': (forget_gate, 0), 'norm_gate': (g_proj_states, 0)", layer='self.layer_idx') +
                '        if not forward_batch.forward_mode.is_decode():\n            forget_gate = forget_gate.unsqueeze(0)')
            text = once(text, '        norm_gate = g_proj_states.unflatten(-1, (-1, self.head_dim))',
                call('kda_core_rows', "'core': (core_attn_out, 1)", layer='self.layer_idx') +
                '        norm_gate = g_proj_states.unflatten(-1, (-1, self.head_dim))')
            text = once(text, '        hidden_states_orig = hidden_states\n\n',
                '        hidden_states_orig = hidden_states\n\n' + call('layer_entry', "'hidden': (hidden_states, 0), 'residual': (residual, 0)"))
            text = once(text, '        hidden_states = self.self_attn(\n',
                call('attn_input', "'hidden': (hidden_states, 0), 'residual': (residual, 0), 'h_res': (self.layer_communicator.mhc.h_res, 0), 'h_post': (self.layer_communicator.mhc.h_post, 0)") +
                '        hidden_states = self.self_attn(\n')
            text = once(text, '        get_attn_tp_context().clear_attn_inputs()\n\n',
                '        get_attn_tp_context().clear_attn_inputs()\n\n' + call('attn_output', "'hidden': (hidden_states, 0)"))
            text = once(text, '        should_allreduce_fusion = (\n',
                call('mlp_input', "'hidden': (hidden_states, 0), 'residual': (residual, 0), 'h_res': (self.layer_communicator.mhc.h_res, 0), 'h_post': (self.layer_communicator.mhc.h_post, 0)") +
                '        should_allreduce_fusion = (\n')
            text = once(text, '        if should_allreduce_fusion:\n            hidden_states._sglang_needs_allreduce_fusion',
                call('mlp_output', "'hidden': (hidden_states, 0)") +
                '        if should_allreduce_fusion:\n            hidden_states._sglang_needs_allreduce_fusion')
            text = once(text, '        return hidden_states, residual, topk_indices\n',
                call('layer_exit', "'hidden': (hidden_states, 0), 'residual': (residual, 0)") +
                '        return hidden_states, residual, topk_indices\n')
        compile(text, name, 'exec')
        stripped = StripDiagnostic().visit(ast.parse(text))
        assert ast.dump(stripped, include_attributes=False) == ast.dump(ast.parse(original[name]), include_attributes=False)
        patched[name] = text
    patched[NEW_FILE] = HELPER.read_text()
    compile(patched[NEW_FILE], NEW_FILE, 'exec')
    return original, patched


def plan(capture_root):
    helper = load('capture_reviewed_request_source', REQUEST_HELPER, REQUEST_SHA)
    fixture = helper.plan(); seal = helper.sealed()
    parser = helper.load('capture_reviewed_request_parser', helper.PARSER, helper.M.PARSER_SHA)
    by_label = {r['label']:r for r in fixture['requests']}
    labels = {
        helper.COLD:[1023,1276], 'partial-seed':[1023],
        helper.B.ALIGNED_SEED:[1023], helper.NEW_SEED:[1023],
        helper.PACKED:[1276], helper.ALIGNED:[1276], helper.NEW_CACHED:[1276],
    }
    rows=[]
    for label, selected_positions in labels.items():
        _, body = helper.body(by_label[label], 'scores', 'A', '0', seal, parser)
        ids = body['input_ids']
        rows.append(dict(label=label, rid_sha256=sha(body['rid']), origin_input_ids_sha256=digest(ids),
            origin_tokens=len(ids), cache_salt_sha256=sha(body['cache_salt']), positions=selected_positions,
            sample_input_ids={str(p):ids[p] for p in selected_positions}))
    assert sha(MODEL.read_bytes()) == MODEL_SHA
    config = json.loads(MODEL.read_bytes())['text_config']
    assert config['mhc'] and (config['hidden_size'], config['num_hidden_layers'], config['hc_mult']) == (4096,45,4)
    original, patched = patched_sources()
    diff = ''.join(''.join(difflib.unified_diff(original.get(name,'').splitlines(True), text.splitlines(True),
        fromfile='a/sglang/'+name if name in original else '/dev/null', tofile='b/sglang/'+name))
        for name,text in patched.items())
    return dict(schema='glm53-layer-input-capture-v1', capture_root=str(capture_root),
        max_payload_bytes=64*1024**2, max_blocking_D2H=4096, max_packet_bytes=256*1024,
        cases=rows, phase='A', kind='scores', semantic_prefix1024_sha256=digest(by_label[helper.COLD]['payload']['input_ids'][:1024]),
        sealed_output_ids_sha256=helper.SEAL_SHA, request_helper_sha256=REQUEST_SHA,
        original_source_sha256=PINS, context_source_sha256=CONTEXT_PINS,
        topology_guard_sources_sha256=TOPOLOGY_PINS,
        request_metadata_source_sha256=REQUEST_METADATA_PINS,
        metadata_wire_contract=dict(empty='Present int32/int64/bool metadata tensor with zero shape/product/bytes, empty=true and SHA256(empty); distinct from absent=true.',
            zero_byte_packet='Unsampled metadata only; offset unchanged, blocking_transfer=false, no transfer budget consumed.',
            sampled_empty='Rejected; activation shape/dtype/device/row guards remain enabled.'),
        topology_guard_contract='Actual ParallelState fields TP4, EP1, MoE-DP1, CP1; installed derive_parallel_widths gives MoE-TP4. No moe_tp_size attribute is read. Source/CPU contract pins are separate from producer-written context hashes.',
        applied_source_sha256={name:sha(text) for name,text in patched.items()}, unapplied_patch_sha256=sha(diff),
        model_config_path=str(MODEL), model_config_sha256=MODEL_SHA,
        dimensions=dict(hidden=4096, hc_mult=4, widened_hidden=16384, local_kda_heads=16,
            head_dim=128, mixed_qkv=6144, layers=45, kda_layers=34),
        dtype_contract=dict(activations='BF16', h_res='FP32', h_post='FP32',
            beta='BF16', forget_before_recurrence='BF16', norm_gate='BF16', core='BF16',
            metadata_max_element_bytes=8, layer0_projection_header_sha256='4727368ca83ad19ddfea0bfcb0fbf4427087b5b0bf648968b863962454e85c15'),
        kda_layer_ids=config['linear_attn_config']['kda_layers'],
        required_stages=['layer_entry','attn_input','attn_output','mlp_input','mlp_output','layer_exit'],
        scope='Native samples are pending. Prefix1023 and target1276 are separate comparisons; numerical row differences localize but do not prove tail/logit causality. No timing/model-quality claim. Row samples cannot replay full GEMM/MoE or temporal KDA geometry.',
        budgets=dict(source_bounded_row_payload_bytes=65733376,
            source_bounded_metadata_bytes=991360, source_bounded_total_bytes=66724736,
            estimated_extra_device_bytes_below=1024**2,
            expected_static_transfers_at_most=2992, full_state_copies=0, explicit_blocking_transfers_limit=4096)), diff


def fresh_write(path, text):
    path = Path(path).absolute()
    assert path.parent.is_dir() and not any(p.is_symlink() for p in (path,*path.parents))
    with path.open('x') as stream:
        stream.write(text)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--capture-root', type=Path, default=Path('/tmp/glm53-layer-input-capture-review'))
    ap.add_argument('--plan-out', type=Path); ap.add_argument('--patch-out', type=Path)
    args=ap.parse_args()
    assert args.capture_root.is_absolute()
    value, patch = plan(args.capture_root)
    if args.plan_out: fresh_write(args.plan_out, json.dumps(value,sort_keys=True,indent=2)+'\n')
    if args.patch_out: fresh_write(args.patch_out, patch)
    print(json.dumps(dict(status='LOCAL_SOURCE_PLAN_UNAPPLIED_NATIVE_UNTESTED', plan=value,
        plan_sha256=digest(value), patch_sha256=sha(patch)), sort_keys=True, indent=2))


if __name__=='__main__': main()
