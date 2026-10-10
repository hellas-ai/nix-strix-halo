#!/usr/bin/env python3
"""CPU/source-only exact v2→v3 scope delta, with no native imports."""
import argparse
import ast
import hashlib
import json
from pathlib import Path
import sys
sys.dont_write_bytecode = True
HERE=Path(__file__).resolve().parent

def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def functions(path):
    return {n.name:ast.dump(n,include_attributes=False) for n in ast.parse(path.read_bytes()).body if isinstance(n,ast.FunctionDef)}

def check():
    old=HERE.parent/'glm53-moe-operand-route-axis-v2'
    wo=HERE.parent/'glm53-moe-weight-reconstruction-v2';wn=HERE.parent/'glm53-moe-weight-reconstruction-v3'
    for name in ('native.py','baseline-kernel.py','candidate-kernel.py'):
        assert (old/name).read_bytes()==(HERE/name).read_bytes(),name
    assert functions(wo/'reconstruct.py')==functions(wn/'reconstruct.py'),'RECONSTRUCTION_FUNCTION_CHANGED'
    a,b=functions(old/'component.py'),functions(HERE/'component.py')
    assert a.keys()==b.keys() and {k for k in a if a[k]!=b[k]}=={'preflight'},'NON_SCOPE_COMPONENT_CHANGE'
    a=json.loads((wo/'observer-plan.json').read_bytes());b=json.loads((wn/'observer-plan.json').read_bytes())
    assert {k:v for k,v in a.items() if k not in ('schema','scope')}=={k:v for k,v in b.items() if k not in ('schema','scope')}
    expected=dict(a['scope']);del expected['expert_location_metadata'];del expected['parameter_offload_or_reload']
    expected.update(expert_location_mapping='TRIVIAL_IDENTITY_SOURCE_CONTRACT',parameter_offload=False,
                    online_reload='UNATTESTED',loaded_object_state='UNATTESTED')
    assert b['scope']==expected and b['schema']=='GLM53_MOE_GATE_UP_RECONSTRUCTION_V2'
    a=json.loads((old/'plan-unbound.json').read_bytes());b=json.loads((HERE/'plan-unbound.json').read_bytes())
    assert {k:v for k,v in a.items() if k not in ('schema','dependencies','component_sources')}=={k:v for k,v in b.items() if k not in ('schema','dependencies','component_sources')}
    assert {k:v for k,v in a['dependencies'].items() if k not in ('weight_loader','weight_plan')}=={k:v for k,v in b['dependencies'].items() if k not in ('weight_loader','weight_plan')}
    assert all(v is None for v in b['bindings'].values())
    inputs=[old/'component.py',old/'native.py',old/'baseline-kernel.py',old/'candidate-kernel.py',old/'plan-unbound.json',
            wo/'reconstruct.py',wo/'observer-plan.json',HERE/'component.py',HERE/'native.py',HERE/'baseline-kernel.py',
            HERE/'candidate-kernel.py',HERE/'plan-unbound.json',wn/'reconstruct.py',wn/'observer-plan.json']
    return dict(schema='GLM53_MOE_CONDITIONAL_SCOPE_DELTA_V1',status='PASS_SCOPE_ONLY_SOURCE_DELTA',
      native_and_both_kernels_byte_identical=True,reconstruction_functions_ast_identical=True,
      only_component_function_changed='preflight',numerical_and_timing_policies_identical=True,
      all_capture_identity_environment_numerical_bindings=None,
      pins={str(p.relative_to(HERE.parent)):sha(p) for p in inputs},script_sha256=sha(Path(__file__)),
      limits='Source/CPU contract only; no real loaded-weight identity, numerical replay, GPU, model, graph or performance proof')

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',type=Path);a=p.parse_args()
    result=check();text=json.dumps(result,sort_keys=True,indent=2)+'\n'
    if a.out:
        with a.out.open('x') as f:f.write(text)
    print(json.dumps({'status':result['status'],'receipt_sha256':hashlib.sha256(text.encode()).hexdigest()},sort_keys=True))
