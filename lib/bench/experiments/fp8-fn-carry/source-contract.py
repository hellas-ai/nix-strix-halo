"""The candidate changes only the FN widening helper; all route arithmetic survives."""
import ast
import hashlib

BASELINE_SHA = '16a8fb2fe2ba67117f48a815ec42d71e091659dc7d030ed29c140c26ccd89e8e'
CANDIDATE_SHA = '7b59b8356d7bde41f52409e39daa3f42c14f7e24dcbd6fa1ed334b6c35ec4885'


def source_contract(original, candidate):
    digest = lambda value: hashlib.sha256(value.encode()).hexdigest()
    if digest(original) != BASELINE_SHA or digest(candidate) != CANDIDATE_SHA:
        raise ValueError('Original/carry FN source pin mismatch')
    before, after = ast.parse(original), ast.parse(candidate)
    for tree in (before, after):
        tree.body = [n for n in tree.body if not (isinstance(n, ast.FunctionDef)
                    and n.name == 'widen_e4m3fn_to_fp32')]
    if ast.dump(before) != ast.dump(after):
        raise ValueError('Additional kernel, scale diagnostic, mask, pointer or module change')
    return dict(status='ONLY_FN_DECODER_SOURCE_CHANGED', original_sha256=BASELINE_SHA,
                candidate_sha256=CANDIDATE_SHA, axes=dict(route=1, N=0),
                native_bit_identity='UNTESTED', performance='UNMEASURED')
