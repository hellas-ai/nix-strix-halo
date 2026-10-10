#!/usr/bin/env python3
"""Local complete Python-source inventory; no runtime import or execution."""
import hashlib
import json
from pathlib import Path

HERE=Path(__file__).resolve().parent
BASELINE=Path('/nix/store/v9qq6lj0i3ypcwn7hydlm1756j6470ay-sglang-rocm-gfx1151-0.5.20/lib/python3.13/site-packages/sglang')
CANDIDATE=Path('/nix/store/h6wrps3l5p3syz9jikv7v4wa6mykldcv-sglang-rocm-gfx1151-0.5.20/lib/python3.13/site-packages/sglang')
def sha(data):return hashlib.sha256(data).hexdigest()
def digest(value):return sha(json.dumps(value,sort_keys=True,separators=(',',':')).encode())
def inventory(root):return {p.relative_to(root).as_posix():sha(p.read_bytes()) for p in root.rglob('*.py')}
def main():
    before,after=inventory(BASELINE),inventory(CANDIDATE)
    assert len(before)==len(after)==3739 and before.keys()==after.keys()
    changed={k:dict(baseline=before[k],candidate=after[k]) for k in before if before[k]!=after[k]}
    assert changed=={'srt/managers/glm53_layer_input_capture.py':dict(
        baseline='5ce2768cbb00b4d16889e9471f280a51dcdbc0defe51fcacb5b465d8feaaf9ab',
        candidate='f98d904d52ac8bed222bba6f865739e558c18a52917a920d78e17ba99eb82749')}
    proposal=json.loads((HERE/'plan.json').read_text());plan=json.loads((HERE/'runtime-plan-unbound.json').read_text())
    assert len(proposal['installed_source_sha256'])==19
    assert all(after[k]==v for k,v in proposal['installed_source_sha256'].items())
    assert len(plan['source_sha256'])==22
    assert (HERE/'producer.py').read_bytes()==(HERE.parent/'glm53-moe-decode-operands-v1/producer.py').read_bytes()
    assert (HERE/'gate-up-route-axis.py').read_bytes()==(HERE.parent/'glm53-moe-decode-operands-v1/gate-up-route-axis.py').read_bytes()
    print(json.dumps(dict(schema='GLM53_MOE_OPERAND_H6_BASELINE_REBASE_V2',status='PASS_LOCAL_SOURCE_CORRESPONDENCE',
        baseline=str(BASELINE),candidate=str(CANDIDATE),python_file_count=len(before),added=[],deleted=[],changed=changed,
        baseline_inventory_sha256=digest(before),candidate_inventory_sha256=digest(after),
        producer_byte_identity=True,kernel_candidate_byte_identity=True,runtime_source_pin_count=22,
        arithmetic_graph_or_model_equivalence='UNASSESSED'),sort_keys=True,indent=2))
if __name__=='__main__':main()
