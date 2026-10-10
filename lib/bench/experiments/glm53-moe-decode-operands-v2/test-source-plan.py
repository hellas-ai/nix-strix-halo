#!/usr/bin/env python3
"""Three focused source checks, no runtime import, tensor or executable call."""
import importlib.util
import json
from pathlib import Path
import sys
import tempfile

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent

def forbid(event, args):
    if event == 'import' and args[0].split('.')[0] in ('torch', 'triton'):
        raise AssertionError('GPU runtime import forbidden')
    if event in ('ctypes.dlopen', 'socket.connect', 'subprocess.Popen', 'os.system'):
        raise AssertionError('Native/network/process execution forbidden')

sys.addaudithook(forbid)
spec = importlib.util.spec_from_file_location('moe_operand_source_plan', HERE / 'source-plan.py')
plan = importlib.util.module_from_spec(spec)
spec.loader.exec_module(plan)
actual = plan.build()
assert actual == json.loads((HERE / 'plan.json').read_text())
assert len(actual['installed_source_sha256']) == 19
assert actual['actual_installed_hook_contract']['sequence'] == '_fused_moe_kernel_sequence'
assert actual['default_enabled'] is False and actual['scope']['eager_only'] is True
assert actual['payload']['full_selected_operand_bytes_per_rank'] == 28864 * 3 * 4 * (1 + 4 + 1 + 4)
assert actual['payload']['all_layer_route_bytes_per_rank'] == 64 * 42 * 4 * (1 + 4 + 1 + 4)
source = plan.RUNTIME / 'lib/python3.13/site-packages/sglang'
candidate = (HERE / 'gate-up-route-axis.py').read_text()
with tempfile.TemporaryDirectory() as directory:
    mutant = Path(directory) / 'candidate.py'
    for text in (candidate.replace('route = tl.program_id(0)', 'route = tl.program_id(1)'),
                 candidate.replace('acc += dot * (scale_a * scale_b)', 'acc += dot * (scale_a + scale_b)')):
        mutant.write_text(text)
        try:
            plan.candidate_check(source, mutant)
        except AssertionError:
            pass
        else:
            raise AssertionError('Wrong grid or changed arithmetic accepted')
print(json.dumps(dict(status='PASS_SOURCE_PLAN_ONLY', groups=3,
    actual_installed_source_and_hook_contract=True, sealed_plan_and_byte_bound=True,
    axis_and_arithmetic_mutations_refused=True, GPU_or_network_or_native_execution=False), sort_keys=True))
