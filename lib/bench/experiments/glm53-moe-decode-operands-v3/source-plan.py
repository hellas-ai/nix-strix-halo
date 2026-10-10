#!/usr/bin/env python3
"""Local, standard-library-only proposal; never imports or executes the runtime."""
import argparse
import ast
import copy
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
G = Path('/mnt/Home/src/nixos-config/artifacts/glm53-campaign')
RUNTIME = Path('/nix/store/h6wrps3l5p3syz9jikv7v4wa6mykldcv-sglang-rocm-gfx1151-0.5.20')
SOURCES = (
    'kernels/ops/moe/fused_moe_triton_kernels.py',
    'kernels/ops/moe/glm53_moe_grouped.py',
    'kernels/ops/quantization/fp8_kernel.py',
    'kernels/ops/quantization/fp8_utils.py',
    'srt/layers/moe/moe_runner/triton_utils/fused_moe.py',
    'srt/layers/moe/moe_runner/triton.py',
    'srt/layers/moe/fused_moe_triton/layer.py',
    'srt/layers/moe/token_dispatcher/base.py',
    'srt/layers/moe/token_dispatcher/standard.py',
    'srt/layers/moe/topk.py',
    'srt/layers/quantization/fp8.py',
    'srt/models/glm5_next.py',
    'srt/models/deepseek_v2.py',
    'srt/model_executor/forward_batch_info.py',
    'srt/model_executor/model_runner.py',
    'srt/model_executor/runner/eager_runner.py',
    'srt/model_executor/cuda_graph_buffer_registry.py',
    'srt/managers/schedule_batch.py',
    'srt/distributed/parallel_state_wrapper.py',
    'srt/runtime_context.py',
    'srt/managers/glm53_layer_input_capture.py',
)

def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def fn(path, name):
    return next(n for n in ast.parse(Path(path).read_text()).body
                if isinstance(n, ast.FunctionDef) and n.name == name)

def dump(node):
    return ast.dump(node, include_attributes=False)

def candidate_check(source, candidate_path=None):
    original = fn(source / SOURCES[0], '_gfx1151_fp8_moe_gemv')
    candidate_path = candidate_path or HERE / 'gate-up-route-axis.py'
    candidate = copy.deepcopy(fn(candidate_path, '_gfx1151_fp8_moe_gemv'))
    calls = [n for n in ast.walk(candidate) if isinstance(n, ast.Call)
             and isinstance(n.func, ast.Attribute) and isinstance(n.func.value, ast.Name)
             and n.func.value.id == 'tl' and n.func.attr == 'program_id']
    assert len(calls) == 2 and [n.args[0].value for n in calls] == [0, 1]
    for n in calls:
        n.args[0].value = 1 - n.args[0].value
    assert dump(original) == dump(candidate), 'Candidate changes more than physical grid axes'
    decoder = copy.deepcopy(fn(source / SOURCES[3], 'widen_e4m3fn_to_fp32'))
    standalone = copy.deepcopy(fn(candidate_path, 'widen_e4m3fn_to_fp32'))
    decoder.decorator_list = standalone.decorator_list = []
    assert dump(decoder) == dump(standalone), 'Different complete FN decoder'

def hook_check(source):
    sequence = fn(source / SOURCES[4], '_fused_moe_kernel_sequence')
    calls = [n for n in ast.walk(sequence) if isinstance(n, ast.Call)
             and isinstance(n.func, ast.Name) and n.func.id == 'invoke_fused_moe_kernel']
    assert len(calls) == 2
    gate, down = sorted(calls, key=lambda n: n.lineno)
    assert dump(gate.args[0]) == dump(ast.parse('a1_q if a1_q is not None else hidden_states', mode='eval').body)
    assert [n.id for n in gate.args[1:4]] == ['w1', 'b1', 'gemm1_out']
    assert [n.id for n in gate.args[7:9]] == ['topk_weights', 'topk_ids']
    assert [n.id for n in down.args[:3]] == ['intermediate_cache2', 'w2', 'b2']
    assert gate.args[13].id == 'topk' and down.args[13].value == 1
    layer = (source / SOURCES[6]).read_text()
    assert layer.index('hidden_states_pre_quant=pre_quant_input') > layer.index('dispatch_output = self.dispatcher.dispatch(')
    grouped = (source / SOURCES[1]).read_text()
    assert 'default = "1" if down else "24"' in grouped
    return dict(sequence='_fused_moe_kernel_sequence', first_call_line=gate.lineno,
                down_call_line=down.lineno, pre_quant_attachment_after_dispatch=True)

def build(runtime=RUNTIME):
    source = Path(runtime) / 'lib/python3.13/site-packages/sglang'
    candidate_check(source)
    hooks = hook_check(source)
    model = Path('/models/GLM-5.3-Flash-FP8')
    config = json.loads((model / 'config.json').read_text())['text_config']
    assert (config['hidden_size'], config['num_hidden_layers'], config['n_routed_experts'],
            config['num_experts_per_tok'], config['first_k_dense_replace']) == (4096, 45, 288, 8, 3)
    header = G / 'codex/roofline-audit/checkpoint-headers.json.zst'
    assert sha(header) == 'b12b9a105aedf2a4454ab8768fb7b69bea74b3cbec76254000ceb3da36562b08'
    return dict(
        schema='GLM53_MOE_DECODE_OPERAND_SOURCE_PROPOSAL_V1',
        status='SOURCE_PROPOSAL_ONLY_NOT_WIRED_OR_FROZEN', default_enabled=False,
        runtime=str(runtime), installed_source_sha256={name: sha(source / name) for name in SOURCES},
        actual_installed_hook_contract=hooks,
        proposal_source_sha256=sha(__file__),
        kernel_candidate=dict(path='gate-up-route-axis.py', sha256=sha(HERE / 'gate-up-route-axis.py'),
            baseline_grid=['N//2', 'M*8'], candidate_grid=['M*8', 'N//2'],
            BLOCK_N=2, KG=16, TOP_K=8, MUL_ROUTE=False, SKIP_ZERO_ROUTE=True,
            source_proof='Complete installed kernel AST equal after only two program-ID reversals; exact FN decoder AST'),
        checkpoint=dict(config=dict(path=str(model / 'config.json'), sha256=sha(model / 'config.json')),
            index=dict(path=str(model / 'model.safetensors.index.json'), sha256=sha(model / 'model.safetensors.index.json')),
            header_archive=dict(path=str(header), sha256=sha(header)),
            header_revision='eb9eb208eb0d988989d07a6a12d0fdeb5f52574a',
            current_loaded_payload_identity='PENDING; archive/config do not attest live loaded weights'),
        hooks=dict(
            request_identity='ForwardBatch.init_new(batch, runner): snapshot CPU Req RID/origin hash/cache salt, CPU seq lengths; no prompt or origin token payload',
            layer_identity='Glm5NextDecoderLayer.forward: observer context only around existing self.mlp call; layer_id and prepared ForwardBatch packet',
            BF16_and_routes='_fused_moe_kernel_sequence: immediately before its first invoke_fused_moe_kernel; hidden_states and actual topk_ids/topk_weights',
            quantized_input='invoke_fused_moe_kernel: after existing quantization and after grouped/WMMA eligibility decisions, immediately before per-route GEMV launch',
            baseline_output='Same selected per-route GEMV branch: after unchanged launch, before returning C to existing activation',
            existing_dispatch_hook_limit='post-dispatch can observe BF16/TopK; pre_quant is attached afterward in fused_moe_triton/layer.py and is not attested by that hook'),
        cohorts=[dict(label=label, actual_M=m, context_kind=ctx, steps=4)
                 for label, m, ctx in [('14k-c1', 1, 'Existing warmed ~14.5K control'),
                     ('14k-c4', 4, 'Warmed ~14K main plus three independent-review peers ~8K'),
                     ('long-c1', 1, 'Existing OMP long main ~115K'),
                     ('long-c4', 4, 'Existing OMP ~115K main plus three fresh ~7.5K agents')]],
        selection=dict(required_before_launch='Root freezes exact input fixture/ordered RID hashes, context ranges and normal-request JSON; proposal cannot launch',
            rule='First four DECODE forwards satisfying all sealed cohort peers and exact actual M; no selection by route union, output or timing',
            nonmatching_forwards='No tensor copies; bounded by the parent collection timeout',
            required_layers=[3, 24, 44], route_only_layers=list(range(3, 45)),
            unexpected_rows_or_missing_samples='Fail cohort; do not relabel eager padding or partial C4 as qualified'),
        payload=dict(
            sampled_layers=dict(BF16_input='uint16 storage bits [M,4096]', FP8_input='uint8 storage bits [M,4096]',
                activation_scales='FP32 [M,32], actual strides recorded', topk_ids='int32 [M,8]',
                topk_weights='FP32 [M,8], preserve zero-route values', baseline_gate_up='uint16 storage bits [M*8,1024]'),
            all_layers='TopK IDs/weights only, with layer, rank, forward index, actual M, physical input rows and skip-zero setting; report per-rank active expert union/multiplicities without assuming rank equality',
            semantic_metadata='Numeric current input IDs/positions plus CPU sequence lengths, peer hashes and readonly request/state-slot labels; no full states',
            full_selected_operand_bytes_per_rank=3463680,
            all_layer_route_bytes_per_rank=107520,
            additional_route_bytes_for_39_unsampled_layers_per_rank=99840,
            total_file_payload_bytes_limit_per_rank=5242880,
            blocking='Explicit diagnostic CPU transfers allowed only eager; exact transfer count and bytes required',
            weights='No full expert-weight copies; future component loads exact checkpoint shards/transforms and must reproduce captured baseline C before candidate comparison'),
        scope=dict(mode='plain DECODE only', topology='TP4/EP1/MoE-DP1/DP1/CP1/PP1; no TBO, no token-sharding, standard dispatcher/Triton runner',
            eager_only=True, disable_cuda_graph=True, disable_overlap_schedule=False,
            adaptive_prefill=0, indexer16k=0, PM4=1, pool_tokens=196608, memory_fraction=.83,
            prefill_chunk=1024, prefill_decode_interval=4, max_running_requests=4,
            sampled_temperature=1.0, sampled_top_p=.95, reference_switch=0,
            MoE_grouped=1, MoE_gemv_max_rows=16, grouped_up_min_rows=24, grouped_down_min_rows=1,
            skip_zero_routes=1, BF16_shadow_min_M=16,
            other_settings='Inherit and attest the frozen OMP normal settings; no prefill/quality hook enabled',
            arithmetic_correspondence='Pin same GEMV/quantization source and record actual branch/shape/strides. Eager source identity does not establish graph operand, route, state or output equivalence.',
            numerical_quality='UNASSESSED; no forced-reference or sampled-law PASS',
            performance='UNASSESSED; blocking diagnostic capture cannot time model or establish DRAM/busy/roofline'),
        future_parent=dict(reuse='Existing root-owned OMP/capture owner, before/after all-four PID/birth/boot/dropin equality, exact42+stop, seven integer-zero idle fields, strict local/remote owner cleanup and retained EX',
            whole_parent_bound_seconds=4600, collection_bound_seconds=600,
            command_or_namespace='PENDING ROOT REVIEW; no live parent or freeze generated'),
        followup='Native paired baseline/transpose graph on these exact operands: bitwise baseline reconstruction then bitwise candidate (NaNs checked separately), balanced warm/cache controls and per-layer route multiplicity. No automatic model promotion.')

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--runtime', type=Path, default=RUNTIME)
    args = p.parse_args()
    print(json.dumps(build(args.runtime), sort_keys=True, indent=2))

if __name__ == '__main__':
    main()
