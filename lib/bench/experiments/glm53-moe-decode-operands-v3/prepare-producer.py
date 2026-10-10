#!/usr/bin/env python3
"""Generate an unapplied installed-wheel patch and unbound runtime plan, locally."""
import argparse
import difflib
import hashlib
import importlib.util
import json
from pathlib import Path
import sys

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location('moe_operand_proposal', HERE/'source-plan.py')
proposal = importlib.util.module_from_spec(spec); spec.loader.exec_module(proposal)
RUNTIME = proposal.RUNTIME
IMPORT = 'from sglang.srt.managers import glm53_moe_decode_operands as _glm53_moe_operands\n'
IMPORT_ANCHOR = 'from sglang.srt.managers import glm53_layer_input_capture as _glm53_capture\n'
EDITS = {
    'srt/model_executor/forward_batch_info.py': [
        ('    glm53_layer_input_capture: Optional[object] = None\n',
         '    glm53_layer_input_capture: Optional[object] = None\n'
         '    glm53_moe_decode_operands: Optional[dict] = None\n'),
        (IMPORT_ANCHOR, IMPORT_ANCHOR+IMPORT),
        ('            ret.glm53_layer_input_capture = _glm53_capture.prepare(batch, ret, model_runner)\n',
         '            ret.glm53_layer_input_capture = _glm53_capture.prepare(batch, ret, model_runner)\n\n'
         '        if _glm53_moe_operands.ENABLED:\n'
         '            ret.glm53_moe_decode_operands = _glm53_moe_operands.prepare(batch, ret, model_runner)\n')],
    'srt/models/glm5_next.py': [
        (IMPORT_ANCHOR, IMPORT_ANCHOR+IMPORT),
        ('            with _mlp_ctx:\n                hidden_states = self.mlp(\n',
         '            with _mlp_ctx, (\n'
         '                _glm53_moe_operands.layer_context(self.layer_id, forward_batch)\n'
         '                if _glm53_moe_operands.ENABLED else nullcontext()\n'
         '            ):\n                hidden_states = self.mlp(\n')],
    'srt/layers/moe/moe_runner/triton_utils/fused_moe.py': [
        ('from sglang.srt.batch_invariant_ops import is_batch_invariant_mode_enabled\n',
         'from sglang.srt.batch_invariant_ops import is_batch_invariant_mode_enabled\n'+IMPORT),
        ('    invoke_fused_moe_kernel(\n        a1_q if a1_q is not None else hidden_states,\n',
         '    if _glm53_moe_operands.ENABLED:\n'
         '        _glm53_moe_operands.before_gate(\n'
         '            hidden_states, w1, w1_scale, topk_ids, topk_weights,\n'
         '            apply_router_weight_on_input, topk, block_shape, a1_q is not None\n'
         '        )\n\n'
         '    invoke_fused_moe_kernel(\n        a1_q if a1_q is not None else hidden_states,\n')],
    'kernels/ops/moe/fused_moe_triton_kernels.py': [
        ('from sglang.srt.batch_invariant_ops import is_batch_invariant_mode_enabled\n',
         'from sglang.srt.batch_invariant_ops import is_batch_invariant_mode_enabled\n'+IMPORT),
        ('        _gfx1151_fp8_moe_gemv[(n // 2, topk_ids.numel())](\n',
         '        if _glm53_moe_operands.ENABLED:\n'
         '            _glm53_moe_operands.before_kernel(\n'
         '                A, A_scale, B, B_scale, C, topk_ids, topk_weights,\n'
         '                top_k, mul_routed_weight, block_shape, n, k, kg, 2, _GLM53_MOE_SKIP_ZERO_ROUTES\n'
         '            )\n'
         '        _gfx1151_fp8_moe_gemv[(n // 2, topk_ids.numel())](\n'),
        ('            _GLM53_MOE_SKIP_ZERO_ROUTES,\n            num_warps=4,\n            num_stages=1,\n        )\n        return\n',
         '            _GLM53_MOE_SKIP_ZERO_ROUTES,\n            num_warps=4,\n            num_stages=1,\n        )\n'
         '        if _glm53_moe_operands.ENABLED:\n'
         '            _glm53_moe_operands.after_kernel(C, top_k, mul_routed_weight)\n'
         '        return\n')],
}

def sha(data):
    return hashlib.sha256(data.encode() if isinstance(data, str) else data).hexdigest()

def generate(runtime=RUNTIME, *, checked_contract=False):
    root = Path(runtime)/'lib/python3.13/site-packages/sglang'
    if checked_contract:
        # Installed CPU qualification runs inside a package sandbox. Retain
        # checked checkpoint provenance without reopening model/campaign data.
        baseline = json.loads((HERE/'plan.json').read_text())
        assert baseline['proposal_source_sha256'] == sha((HERE/'source-plan.py').read_bytes())
        assert {name: sha((root/name).read_bytes()) for name in proposal.SOURCES} == baseline['installed_source_sha256']
        proposal.candidate_check(root)
        assert proposal.hook_check(root) == baseline['actual_installed_hook_contract']
    else:
        baseline = proposal.build(runtime)
    old, new, patches = {}, {}, []
    for name, edits in EDITS.items():
        old[name] = (root/name).read_text(); text = old[name]
        for before, after in edits:
            assert text.count(before) == 1, 'Installed hook anchor drift: '+name
            text = text.replace(before, after)
        restored = text
        for before, after in reversed(edits):
            assert restored.count(after) == 1
            restored = restored.replace(after, before)
        assert restored == old[name], 'Additional source change'
        compile(text, name, 'exec'); new[name] = text
        patches.append(''.join(difflib.unified_diff(old[name].splitlines(True), text.splitlines(True),
                       fromfile='a/sglang/'+name, tofile='b/sglang/'+name)))
    helper_name = 'srt/managers/glm53_moe_decode_operands.py'
    assert not (root/helper_name).exists(), 'New producer namespace already exists'
    new[helper_name] = (HERE/'producer.py').read_text(); compile(new[helper_name], helper_name, 'exec')
    patches.append(''.join(difflib.unified_diff([], new[helper_name].splitlines(True),
                   fromfile='/dev/null', tofile='b/sglang/'+helper_name)))
    source_pins = dict(baseline['installed_source_sha256'])
    source_pins.update({name: sha(text) for name, text in new.items()})
    for name in ('srt/environ.py', 'kernels/ops/attention/clamp_position.py'):
        source_pins[name] = sha((root/name).read_bytes())
    model = baseline['checkpoint']
    plan = dict(schema='GLM53_MOE_DECODE_OPERAND_CAPTURE_V1', capture_root=None, request_fixture=None,
        cohorts=[dict(label=c['label'], actual_M=c['actual_M'], steps=4, peers=None) for c in baseline['cohorts']],
        max_total_file_bytes=5*1024**2, max_blocking_D2H=784,
        layers=list(range(3, 45)), sampled_layers=[3, 24, 44], source_sha256=source_pins,
        checkpoint=dict(config_path=model['config']['path'], config_sha256=model['config']['sha256'],
            index_path=model['index']['path'], index_sha256=model['index']['sha256'],
            header_revision=model['header_revision'], header_archive_sha256=model['header_archive']['sha256']),
        scope='plain eager DECODE TP4 EP1 DP1 CP1 PP1; ordinary T1/top_p.95; no performance or model-law claim')
    patch = '\n'.join(patches)
    build = dict(schema='GLM53_MOE_DECODE_OPERAND_UNAPPLIED_BUILD_PLAN_V1',
        status='SOURCE_ONLY_UNAPPLIED_UNBOUND', baseline_runtime=str(runtime),
        baseline_source_sha256={name: sha(text) for name, text in old.items()},
        applied_source_sha256={name: sha(text) for name, text in new.items()},
        runtime_plan_source_pin_count=len(source_pins), producer_sha256=sha(new[helper_name]),
        patch_sha256=sha(patch), runtime_plan_sha256=sha(json.dumps(plan, sort_keys=True, indent=2)+'\n'),
        numeric_kernel_and_activation_down_combine='Exact source bytes after reversing only observer insertions; no modification to any kernel body',
        default_off_no_Torch_IO='Qualified by CPU test; new observer import uses standard library only',
        install='Apply producer.patch to installed-wheel root with zero fuzz/offset, then installed-source CPU test; Nix wiring/build is not included',
        prelease_check='Import producer.py without PLAN env and call validate_plan on bound file before lease; current None bindings refuse',
        GPU_or_fleet_or_package_build=False, numerical_graph_or_model_equivalence='UNASSESSED')
    return old, new, patch, plan, build

def main():
    p = argparse.ArgumentParser(); p.add_argument('--runtime', type=Path, default=RUNTIME)
    p.add_argument('--write', action='store_true'); args = p.parse_args()
    _, _, patch, plan, build = generate(args.runtime)
    if args.write:
        (HERE/'producer.patch').write_text(patch)
        (HERE/'runtime-plan-unbound.json').write_text(json.dumps(plan, sort_keys=True, indent=2)+'\n')
        (HERE/'build-plan.json').write_text(json.dumps(build, sort_keys=True, indent=2)+'\n')
    print(json.dumps(build, sort_keys=True, indent=2))

if __name__ == '__main__':
    main()
