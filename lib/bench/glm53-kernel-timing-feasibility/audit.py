#!/usr/bin/env python3
"""Source-only current-package timing/dispatch feasibility; never imports runtime."""
import argparse
import ast
import hashlib
import json
from pathlib import Path
RUNTIME=Path('/nix/store/zm7d3v2fi4wn4xswc0b5pxsj8wy896gx-sglang-rocm-gfx1151-0.5.20')
G=Path('/mnt/Home/src/nixos-config/artifacts/glm53-campaign')
FIXTURE=G/'prefill/codex/fp8-scale-native-fixture-v3'
FIXTURE_SHA='f2eaeac11cd8011fadcfbf0aeb8e40d8b24d719c76a4d52d7b7de79e827964a0'
PATHS=('kernels/ops/moe/fused_moe_triton_kernels.py','kernels/ops/moe/glm53_moe_grouped.py',
 'kernels/ops/moe/glm53_moe_wmma.py','kernels/ops/quantization/fp8_utils.py',
 'kernels/ops/quantization/fp8_kernel.py','kernels/ops/gemm/glm53_wmma_gemv.py',
 'srt/layers/quantization/fp8_utils.py','srt/model_executor/runner/glm53_graph_timing.py',
 'srt/model_executor/runner/decode_cuda_graph_runner.py','srt/model_executor/runner_backend/full_cuda_graph_backend.py',
 'srt/distributed/parallel_state.py','srt/distributed/glm53_compressed_ring.py',
 'srt/models/glm5_next.py','srt/sampling/glm53_forced_decode_reference.py')
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def function(path,name):return next(n for n in ast.parse(path.read_text()).body if isinstance(n,ast.FunctionDef) and n.name==name)
def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
 roots=list(RUNTIME.glob('lib/python*/site-packages/sglang'));assert len(roots)==1;root=roots[0]
 assert sha(FIXTURE/'manifest.json')==FIXTURE_SHA
 fixture=json.loads((FIXTURE/'manifest.json').read_text())
 for name,wanted in fixture['files'].items():assert sha(FIXTURE/name)==wanted
 functions={}
 for name,rel in (('_gfx1151_fp8_moe_gemv','kernels/ops/moe/fused_moe_triton_kernels.py'),('widen_e4m3fn_to_fp32','kernels/ops/quantization/fp8_utils.py')):
  actual=function(root/rel,name);assert ast.dump(actual)==ast.dump(function(FIXTURE/'baseline.py',name))
  functions[name]=dict(file=rel,line=actual.lineno,AST_sha256=hashlib.sha256(ast.dump(actual).encode()).hexdigest(),matches_sealed_original=True)
 runner=ast.parse((root/PATHS[8]).read_text());klass=next(n for n in runner.body if isinstance(n,ast.ClassDef) and n.name=='DecodeCudaGraphRunner');execute=next(n for n in klass.body if isinstance(n,ast.FunctionDef) and n.name=='execute')
 calls={}
 for n in ast.walk(execute):
  if isinstance(n,ast.Call):calls.setdefault(ast.unparse(n.func),[]).append(n.lineno)
 names=('self.load_batch','graph_timing.begin','self.backend.replay','graph_timing.end','graph_timing.host_done')
 markers={k:calls[k][0] for k in names};assert list(markers.values())==sorted(markers.values())
 timing=(root/PATHS[7]).read_text()
 assert 'start.record(stream)' in timing and 'end.record(stream)' in timing and 'slot["end"].query()' in timing
 timing_calls=[ast.unparse(n.func) for n in ast.walk(ast.parse(timing)) if isinstance(n,ast.Call)]
 assert not any(c.endswith('.synchronize') or c.endswith('.wait_event') or 'profiler' in c for c in timing_calls)
 expected=G/'runs/codex-duplicate-decode-control-v2-repeat1/plain-arm/expected-env.json';settings=json.loads(expected.read_text())
 keys=('GLM_PM4','SGLANG_GLM53_GRAPH_TIMING','SGLANG_GLM53_BF16_SHADOW_MIN_M','SGLANG_GLM53_MOE_GROUPED','SGLANG_GLM53_MOE_GEMV_MAX_ROWS','SGLANG_GLM53_WMMA_GEMV','SGLANG_GLM53_WMMA_GEMV_MIN_ROWS','SGLANG_GLM53_WMMA_GEMV_MAX_ROWS','SGLANG_GLM53_FORCE_DECODE_REFERENCE')
 policy={k:settings[k] for k in keys};assert policy['SGLANG_GLM53_MOE_GROUPED']=='1' and policy['SGLANG_GLM53_MOE_GEMV_MAX_ROWS']=='16'
 assert 'SGLANG_GLM53_MOE_GROUPED_UP_MIN_ROWS' not in settings and 'SGLANG_GLM53_MOE_GROUPED_DOWN_MIN_ROWS' not in settings
 grouped=(root/PATHS[1]).read_text();assert 'default = "1" if down else "24"' in grouped
 receipt=dict(status='SOURCE_FEASIBLE_LIVE_ATTRIBUTION_UNASSESSED',runtime=str(RUNTIME),runtime_package_live_loaded_here_verified=False,
  source_files={rel:sha(root/rel) for rel in PATHS},fixture_manifest_sha256=FIXTURE_SHA,fixture_files_verified=len(fixture['files']),target_functions=functions,
  policy_origin=str(expected),policy_origin_sha256=sha(expected),selected_nonsecret_policy=policy,
  policy_scope='sealed duplicate control settings, not an assertion of current deployed fleet settings',
  c1_c4_dispatch=dict(gate_up='_gfx1151_fp8_moe_gemv',gate_up_shape=[1024,4096],gate_up_grouped_min_rows=24,down_grouped_min_rows=1,
   candidate_scope='Only scale_a extraction in per-route vector GEMV; grouped down and bulk WMMA are distinct',eligibility_not_observed_GPU_dispatch=True),
  graph_event_marker_source_lines=markers,
  graph_event_scope='launch-stream elapsed around full-backend replay including device dependencies; excludes pre-replay metadata/read-done and post-forward sampling',
  graph_event_is_kernel_busy_time=False,graph_event_is_cross_rank_DAG_path=False,
  eager_component_event_scope='HIP elapsed between markers around warmed eager host launches; may include enqueue/stream-idle gaps',
  actual_retained_PM4_replay_attested=False,PM4_environment_is_backend_attestation=False,
  hardware_counters_allowed=False,new_package_required_for_existing_span_collection=False,
  CPU_graph_hook_receipt_sha256=sha(Path(__file__).parent/'results/graph-hook-cpu.txt'),GPU_or_live_calls=False)
 a.out.write_text(json.dumps(receipt,indent=2,sort_keys=True)+'\n');print(json.dumps({'status':receipt['status'],'sha256':sha(a.out),'source_files':len(PATHS)},sort_keys=True))
if __name__=='__main__':main()
