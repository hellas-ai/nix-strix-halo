#!/usr/bin/env python3
"""Local source/saved-artifact transfer audit; no runtime imports or live calls."""
import argparse
import ast
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys

sys.dont_write_bytecode = True
G = Path('/mnt/Home/src/nixos-config/artifacts/glm53-campaign')
W = Path('/mnt/Home/src/nix-strix-halo-glm53-roofline')
PRODUCTION = Path('/nix/store/nsr2b0ff9ddc2zsgkgj0pyrf8i4jmz68-sglang-rocm-gfx1151-0.5.20/lib/python3.13/site-packages/sglang')
CAPTURE = Path('/nix/store/0wm0d9hfnj9fz6kkr3l18a6hir5h5z47-sglang-rocm-gfx1151-moe-operands-0.5.20/lib/python3.13/site-packages/sglang')
SOURCE = Path(__file__).parent


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def function(path, name):
    tree = ast.parse(path.read_text())
    return next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == name)


def ast_hash(value):
    return sha(ast.dump(value, include_attributes=False).encode())


def audit():
    inventory = {}
    def read(path):
        raw = path.read_bytes(); inventory[str(path)] = sha(raw)
        return json.loads(raw)
    relative = [
        'kernels/ops/moe/fused_moe_triton_kernels.py', 'kernels/ops/quantization/fp8_utils.py',
        'srt/speculative/eagle_worker_v2.py', 'srt/speculative/eagle_worker_common.py',
        'srt/speculative/eagle_utils.py', 'srt/speculative/eagle_info.py',
        'srt/speculative/spec_info.py', 'srt/speculative/spec_utils.py',
        'srt/speculative/adaptive_runtime_state.py', 'srt/speculative/adaptive_spec_params.py',
        'srt/model_executor/model_runner.py', 'srt/model_executor/runner/decode_cuda_graph_runner.py',
        'srt/model_executor/runner/base_cuda_graph_runner.py',
        'srt/arg_groups/fields/spec.py', 'srt/arg_groups/fields/schedule.py',
        'srt/arg_groups/speculative_hook.py', 'srt/arg_groups/cuda_graph_hook.py',
        'srt/arg_groups/validation_hook.py',
    ]
    files = [*(root / p for root in (PRODUCTION, CAPTURE) for p in relative),
        CAPTURE / 'kernels/ops/moe/glm53_moe_grouped.py',
        CAPTURE / 'srt/managers/glm53_moe_decode_operands.py',
        CAPTURE / 'srt/sampling/sampling_params.py',
        PRODUCTION / 'srt/sampling/sampling_params.py',
        PRODUCTION / 'srt/managers/schedule_batch.py',
        W / 'lib/bench/glm53-omp-session-graph-arm.py',
        W / 'lib/bench/glm53-omp-static-graph-supervisor.py',
        Path('/nix/store/y217sbfy6293ji4z1zc898186dlfd3v9-glm53-serve/bin/glm53-serve'),
        Path('/nix/store/sv4cy8imw63axx9s0kw7rkghyfmd3fqp-glm53-node.sh'),
        Path('/mnt/Home/src/nixos-config/machines/x86/strix-halo/glm53-serve.nix'),
        W / 'lib/bench/glm53-moe-operand-capture-arm-bound-v2.py',
        G / 'codex/omp-static-graph-fixture-v2/manifest.json',
        G / 'codex/omp-static-graph-fixture-v2/glm53-session-check.py',
        W / 'lib/bench/experiments/glm53-moe-decode-requests-v1/prepare.py',
    ]
    for path in files:
        inventory[str(path)] = sha(path.read_bytes())
    env = read(G / 'runs/codex-moe-operand-capture-v2/expected-env.json')
    capture_plan = read(G / 'runs/codex-moe-operand-capture-v2/operand-plan.json')
    fixture = read(W / 'lib/bench/experiments/glm53-moe-decode-requests-v1/data/requests.json')
    info = read(G / 'codex/moe-observer-build-v2/candidate-selected-server-info-v2.json')
    routes = read(W / 'lib/bench/results/glm53-moe-route-inventory-actual-v2.json')
    omp = read(W / 'lib/bench/results/glm53-omp-static-graph-session-v2.json')
    capture_actual = read(W / 'lib/bench/results/glm53-moe-operand-capture-actual-v2.json')
    component_actual = read(W / 'lib/bench/results/glm53-moe-repeat16-captured-route-axis-actual-v1.json')
    assert capture_actual['actual_terminal_exit'] == component_actual['actual_terminal_exit'] == 0
    assert env['GLM_CUDA_GRAPH'] == '0' and env['GLM_EXTRA_ARGS'] == '--prefill-decode-interval 4'
    assert not any('SPECULATIVE' in k or k == 'GLM_SPEC' for k in env)
    assert info['fields']['disable_cuda_graph']['value'] is True
    assert routes['all_selected_topk_slots_nonzero_and_no_within_request_duplicates'] is True
    assert [c['actual_M'] for c in capture_plan['cohorts']] == [1, 4, 1, 4]
    # Compare the real arithmetic subtree after route-skip handling, not a
    # hand-written GEMV. This does not assert compiler/GPU/model equivalence.
    kernels = [function(root / relative[0], '_gfx1151_fp8_moe_gemv') for root in (PRODUCTION, CAPTURE)]
    def active_body(node):
        first = next(i for i, n in enumerate(node.body) if isinstance(n, ast.Assign)
                     and isinstance(n.targets[0], ast.Name) and n.targets[0].id == 'offsets')
        return ast.Module(body=node.body[first:], type_ignores=[])
    assert ast.dump(active_body(kernels[0]), include_attributes=False) == ast.dump(active_body(kernels[1]), include_attributes=False)
    decoders = [function(root / relative[1], 'widen_e4m3fn_to_fp32') for root in (PRODUCTION, CAPTURE)]
    assert ast_hash(decoders[0]) == ast_hash(decoders[1])
    # Execute only the extracted real CPU bucket generator with its view mocked;
    # importing the installed module could initialize Torch/HIP.
    bucket = function(PRODUCTION / 'srt/arg_groups/cuda_graph_hook.py', 'generate_decode_cuda_graph_batch_sizes')
    scope = {'Any': object, 'resolving_view': lambda x: x}
    exec(compile(ast.Module(body=[bucket], type_ignores=[]), str(PRODUCTION / 'srt/arg_groups/cuda_graph_hook.py'), 'exec'), scope)
    from types import SimpleNamespace
    fn = scope[bucket.name]
    normal = fn(SimpleNamespace(disable_cuda_graph_padding=False, speculative_algorithm=None), 4)
    eagle = fn(SimpleNamespace(disable_cuda_graph_padding=False, speculative_algorithm='EAGLE'), 4)
    assert normal == [1, 2, 4] and eagle == [1, 2, 3, 4]
    shapes = {}
    fields = ('forward_mode', 'raw_batch_size', 'raw_num_tokens', 'captured_key_size',
              'captured_num_tokens', 'captured_tokens_per_request', 'ragged_verify', 'worker')
    for host, rows in omp['graph_samples_by_host'].items():
        assert len(rows) == 57 and all(r['forward_mode'] == 'DECODE' and r['captured_tokens_per_request'] == 1
                                     and r['worker'] == 'target' and r['ragged_verify'] is False for r in rows)
        counts = Counter(tuple(r[k] for k in fields) for r in rows)
        shapes[host] = [dict(zip(fields, values), samples=count) for values, count in sorted(counts.items())]
    cohorts = [dict(label=c['label'], M=c['actual_M'], prompt_tokens=[p['origin_tokens'] for p in c['peers']],
        output_cap=c['native_batch']['sampling_params']['max_new_tokens'],
        active_page_tokens_bound=c['active_tokens_64_page_bound']) for c in fixture['cohorts']]
    return dict(schema='GLM53_MOE_PRODUCTION_TRANSFER_SOURCE_EVIDENCE_V1',
        status='SOURCE_AND_SAVED_ONLY_TRANSFER_LIMITS_ESTABLISHED',
        production_source_runtime=str(PRODUCTION.parents[3]), capture_source_runtime=str(CAPTURE.parents[3]),
        actual_production_server_args='UNBOUND; health/PID/empty-dropin restoration is not selected argv/environment readback',
        actual_production_EAGLE_enabled='UNBOUND; local unit/launcher source has no speculative arguments and Spec defaults to None',
        capture_fixed_env={k:env[k] for k in ('GLM_RUNTIME','GLM_CUDA_GRAPH','GLM_CONTEXT_LENGTH','GLM_MAX_TOTAL_TOKENS',
            'GLM_MAX_REQUESTS','GLM_MEMORY_FRACTION','GLM_PREFILL_CHUNK','GLM_RADIX_CACHE','GLM_PM4','GLM_EXTRA_ARGS',
            'SGLANG_GLM53_MOE_GEMV_MAX_ROWS','SGLANG_GLM53_MOE_GROUPED','SGLANG_GLM53_MOE_GROUPED_UP_MIN_ROWS',
            'SGLANG_GLM53_MOE_GROUPED_DOWN_MIN_ROWS','SGLANG_GLM53_MOE_SKIP_ZERO_ROUTES','SGLANG_GLM53_BF16_SHADOW_MIN_M')},
        capture_cohorts=cohorts, capture_checkpoint=capture_plan['checkpoint'],
        active_GEMV_arithmetic_subtree_AST_equal=True, active_subtree_AST_sha256=ast_hash(active_body(kernels[0])),
        kernel_whole_AST_sha256=[ast_hash(k) for k in kernels],
        kernel_whole_AST_equal=False, extra_capture_argument='SKIP_ZERO_ROUTE',
        FN_FP32_decoder_AST_equal=True, FN_FP32_decoder_AST_sha256=ast_hash(decoders[0]),
        saved_routes_all_nonzero_no_within_request_duplicates=True,
        production_source_default_capture_buckets=normal, conditional_EAGLE_default_capture_buckets=eagle,
        plain_default_graph_mapping=[dict(real_requests=b, captured_requests=next(n for n in normal if n >= b),
            model_token_rows=next(n for n in normal if n >= b),
            gate_up_physical_route_slots=8*next(n for n in normal if n >= b),
            real_request_route_slots=8*b) for b in (1,2,3,4)],
        saved_OMP_actual_sample_shapes=shapes, saved_OMP_verify_samples=0,
        conditional_uniform_EAGLE_geometry=[dict(requests=b, width=w, unpadded_token_rows=b*w,
            gate_up_routes=8*b*w, captured_M1_or4_geometry_only=(b*w in (1,4))) for w in (1,2,4) for b in (1,2,3,4)],
        transfer='Exact saved gate/up operand bits/layout, logical route inventory and component output equality in0wm plain M1/M4. EAGLE route correlation, padded rows, other M, draft/down/whole-model intervals and production loaded state are not established.',
        CPU_work='AST parsing and extracted real bucket generator only; no Torch/Triton import, native load, GPU initialization or network',
        model_performance_or_hardware_roofline_claim=False, files_sha256=inventory)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    assert args.out.is_absolute() and not args.out.exists() and not any(p.is_symlink() for p in (args.out, *args.out.parents))
    result = audit()
    with args.out.open('x') as stream:
        json.dump(result, stream, indent=2, sort_keys=True, allow_nan=False); stream.write('\n')
    print(json.dumps(dict(out=str(args.out), sha256=sha(args.out.read_bytes()), status=result['status'])))


if __name__ == '__main__':
    main()
