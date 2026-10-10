#!/usr/bin/env python3
"""Source-only correspondence to v2; no runtime imports, model or fleet reads."""
import hashlib
import importlib.util
import json
from pathlib import Path
import sys

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
OLD = HERE.parent/'glm53-moe-decode-operands-v2'
FIELD = '    glm53_moe_decode_operands: Optional[dict] = None\n'
COPY_NAMES = ('srt/model_executor/runner/eager_runner.py', 'srt/model_executor/cuda_graph_buffer_registry.py')

def sha(data):
    return hashlib.sha256(data).hexdigest()

def main():
    def forbid(event, args):
        if event == 'import' and args[0].split('.')[0] in ('torch', 'triton'):
            raise AssertionError('GPU runtime import forbidden')
        if event in ('ctypes.dlopen', 'socket.connect', 'subprocess.Popen', 'os.system'):
            raise AssertionError('Native/network/process call forbidden')
    sys.addaudithook(forbid)
    spec = importlib.util.spec_from_file_location('actual_v3_generator', HERE/'prepare-producer.py')
    gen = importlib.util.module_from_spec(spec); spec.loader.exec_module(gen)
    _, new, patch, plan, build = gen.generate(checked_contract=True)
    assert patch == (HERE/'producer.patch').read_text()
    assert plan == json.loads((HERE/'runtime-plan-unbound.json').read_bytes())
    assert build == json.loads((HERE/'build-plan.json').read_bytes())
    previous = json.loads((OLD/'build-plan.json').read_bytes())
    old_plan = json.loads((OLD/'runtime-plan-unbound.json').read_bytes())
    baseline_forward = 'srt/model_executor/forward_batch_info.py'
    for name, text in new.items():
        restored = text
        if name == baseline_forward:
            assert restored.count(FIELD) == 1
            restored = restored.replace(FIELD, '')
        assert sha(restored.encode()) == previous['applied_source_sha256'][name]
    for name in ('producer.py', 'read-operands.py', 'gate-up-route-axis.py', 'test-reader.py'):
        assert (HERE/name).read_bytes() == (OLD/name).read_bytes()
    assert len(plan['source_sha256']) == 24 and set(plan['source_sha256'])-set(old_plan['source_sha256']) == set(COPY_NAMES)
    assert {k for k in old_plan['source_sha256'] if plan['source_sha256'][k] != old_plan['source_sha256'][k]} == {baseline_forward}
    assert all(plan[k] == old_plan[k] for k in plan if k != 'source_sha256')
    print(json.dumps(dict(schema='GLM53_MOE_DECLARED_FIELD_SOURCE_DELTA_V3', status='PASS_DECLARATION_ONLY_RUNTIME_DELTA',
        baseline_runtime=str(gen.RUNTIME), original_v2_patch_sha256=sha((OLD/'producer.patch').read_bytes()),
        patch_sha256=sha(patch.encode()), runtime_plan_sha256=sha((HERE/'runtime-plan-unbound.json').read_bytes()),
        build_plan_sha256=sha((HERE/'build-plan.json').read_bytes()),
        changed_runtime_source=baseline_forward, exact_field=FIELD.strip(),
        unchanged_added_source_pins={name: plan['source_sha256'][name] for name in COPY_NAMES},
        runtime_source_pins=24, prospective_total_stage_pins=28,
        original_callbacks_producer_reader_and_numeric_source_bytes_preserved=True,
        request_and_checkpoint_contract_preserved=True, binding_status='UNBOUND_SOURCE_ONLY',
        GPU_or_network_or_package_build=False), sort_keys=True, indent=2))

if __name__ == '__main__':
    main()
