#!/usr/bin/env python3
"""Generate an unbound source contract without Torch, Triton or a native call."""
import argparse
import ast
import copy
import hashlib
import json
from pathlib import Path
import sys
sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
OLD = HERE.with_name('glm53-moe-operand-route-axis-v4')
PAIR = HERE.with_name('glm53-moe-expert-pair-bn1-v1')


def sha(raw): return hashlib.sha256(raw).hexdigest()


def fn(path, name):
    node = next(n for n in ast.parse(path.read_text()).body if isinstance(n, ast.FunctionDef) and n.name == name)
    node = copy.deepcopy(node); node.decorator_list = []
    return ast.dump(node, include_attributes=False)


def make():
    raw = (OLD/'plan-unbound.json').read_bytes()
    assert sha(raw) == '3b72fd2ab754deaafa93c485fedb50d2321ac1d0faf09814e22970321cb8e33e', 'REVIEWED_GRAPH_PLAN_CHANGED'
    plan = json.loads(raw)
    for name, pin in plan['component_sources'].items():
        assert sha((OLD/name).read_bytes()) == pin
    contract = json.loads((PAIR/'api-contract.json').read_bytes())
    assert contract['runtime'] == plan['runtime'] and contract['kernel_call'] == plan['call']
    assert contract['baseline_installed_sources'] == plan['installed_sources']
    assert all(v is None for v in contract['bindings'].values())
    for name in ('baseline-kernel.py', 'pair-kernel.py', 'launch.py'):
        assert (HERE/name).read_bytes() == (PAIR/name).read_bytes()
        assert sha((HERE/name).read_bytes()) == contract['sources'][name]
    assert (HERE/'baseline-kernel.py').read_bytes() == (OLD/'baseline-kernel.py').read_bytes()
    decoder = fn(HERE/'pair-kernel.py', 'widen_e4m3fn_to_fp32')
    assert decoder == fn(HERE/'baseline-kernel.py', 'widen_e4m3fn_to_fp32')
    assert sha(decoder.encode()) == contract['baseline_decoder_AST_sha256']
    plan['schema'] = 'GLM53_MOE_CAPTURED_EXPERT_PAIR_BN1_COMPONENT_V1'
    assert contract['paired_kernel_call'] == {**plan['call'], 'BLOCK_N': 1}
    assert contract['API']['paired_M4_grid'] == [1024, 32]
    plan['paired_call'] = contract['paired_kernel_call']
    reviewed = HERE.with_name('glm53-moe-expert-pair-component-v1')/'plan-unbound.json'
    plan['dependencies']['reviewed_pair_BN2_plan'] = dict(path=str(reviewed.relative_to(HERE.parent)), sha256=sha(reviewed.read_bytes()))
    plan['dependencies'].pop('candidate_prototype')
    for key, path in [('reviewed_graph_plan', OLD/'plan-unbound.json'),
                      ('reviewed_pair_contract', PAIR/'api-contract.json')]:
        plan['dependencies'][key] = dict(path=str(path.relative_to(HERE.parent)), sha256=sha(path.read_bytes()))
    plan['kernel_modules'] = {name: sha((HERE/name).read_bytes()) for name in ('baseline-kernel.py', 'pair-kernel.py')}
    plan['component_sources'] = {name: sha((HERE/name).read_bytes()) for name in
        ('component.py', 'native.py', 'graph-timer.py', 'call-adapter.py', 'launch.py', 'compiler-evidence.py', 'route-controls.py')}
    plan['kernel_ast_sha256'] = dict(baseline=plan['kernel_ast_sha256']['baseline'],
        metadata=sha(fn(HERE/'pair-kernel.py', 'pair_original_routes32').encode()),
        candidate=sha(fn(HERE/'pair-kernel.py', '_gfx1151_fp8_moe_gemv_pair2').encode()),
        decoder=sha(decoder.encode()))
    plan['graph_events'].pop('kernel_nodes')
    plan['graph_events']['kernel_nodes_per_repeat16'] = dict(A=16, B_C1=16, B_C4=32, empty=0)
    plan['graph_events']['logical_calls_per_graph'] = 16
    plan['pairing'] = dict(workspace_bytes=256, workspace_shape=[32, 2], workspace_dtype='int32',
        original_expert_slots=288, original_route_slots_C4=32, GPU_metadata_each_logical_call=True,
        metadata_D2H_after_event_consumption=True, metadata_final_map_checked=True,
        intermediate_pair_maps='UNOBSERVED', C1='UNCHANGED_BASELINE_NO_METADATA',
        CPU_route_discovery_for_launch=False, metadata_and_projection_same_stream=True,
        fresh_workspace_per_packet=True, fresh_weight_operands_per_packet=True)
    wheel = Path(plan['graph_api_sources'][0]['path']).parents[2]
    compiler_sources = [wheel/name for name in ('triton/runtime/jit.py', 'triton/compiler/compiler.py', 'triton/backends/amd/compiler.py')]
    plan['graph_api_sources'][-1:-1] = [dict(path=str(p),sha256=sha(p.read_bytes())) for p in compiler_sources]
    plan['compiler_evidence'] = dict(host_attributes=['n_regs','n_spills','shared','num_warps'], artifacts=['amdgcn','hsaco'],
        source='Existing CompiledKernel launch result', missing_values='UNAVAILABLE', native_query=False,
        profiler=False, occupancy='UNASSESSED', specialization_bound=12, per_artifact_bytes_limit=16777216,
        total_artifact_bytes_limit=67108864, timing_excluded=True)
    plan['synthetic_route_controls'] = dict(cases=['invalid_zero_signed_zero','odd3_even4','all_same_expert','interleaved_experts'],
        packet='First selected C4 packet perrank after captured correctness cohorts', reference='Original baseline on cloned routes',
        resident_experts_only=True, captured_C_or_model_equivalence=False, timed=False, output_sentinel=True, inactive_slots_positive_zero=True)
    plan['scope'] = ('Captured gate/up component only. Fixed paired C4 BN1, baseline and C1 BN2 unchanged. C4 B is one logical call comprising GPU pairing then projection; '
        'repeat16 has32 kernel nodes, C1 B and A have16. Candidate whole graph span/16 is a logical-call average, '
        'not one kernel busy time. Final pair bytes are read and validated after event consumption. '
        'No loaded-weight/model/OMP/physical-DRAM equivalence; intermediate outputs/maps unobserved.')
    assert all(v is None for v in plan['bindings'].values())
    return plan


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out', type=Path, default=HERE/'plan-unbound.json')
    args = p.parse_args()
    assert not args.out.exists()
    with args.out.open('x') as file:
        file.write(json.dumps(make(), sort_keys=True, indent=2, allow_nan=False)+'\n')


if __name__ == '__main__': main()
