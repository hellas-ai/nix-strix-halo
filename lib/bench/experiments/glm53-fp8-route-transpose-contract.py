#!/usr/bin/env python3
"""Source-only contract for a two-axis transpose of the original route kernel."""
import ast,hashlib,pathlib

BASELINE_SHA='16a8fb2fe2ba67117f48a815ec42d71e091659dc7d030ed29c140c26ccd89e8e'
def need(value,message):
    if not value:raise ValueError(message)
def digest(text):return hashlib.sha256(text.encode()).hexdigest()
def dump(node):return ast.dump(node,include_attributes=False)

def source_contract(original,candidate):
    need(digest(original)==BASELINE_SHA,'Wrong original FN/BF16 arithmetic source')
    before=ast.parse(original);after=ast.parse(candidate)
    kernel=next(node for node in after.body if isinstance(node,ast.FunctionDef) and node.name=='_gfx1151_fp8_moe_gemv')
    calls=[node for node in ast.walk(kernel) if isinstance(node,ast.Call) and isinstance(node.func,ast.Attribute)
           and isinstance(node.func.value,ast.Name) and node.func.value.id=='tl' and node.func.attr=='program_id']
    need(len(calls)==2 and all(len(node.args)==1 and not node.keywords and type(node.args[0].value) is int for node in calls),'Exactly two integer program IDs required')
    route=kernel.body[0];rows=kernel.body[2]
    need(isinstance(route,ast.Assign) and dump(route.targets[0])==dump(ast.Name(id='route',ctx=ast.Store()))
         and route.value is calls[0] and route.value.args[0].value==0,'Route must be physical axis0')
    need(isinstance(rows,ast.Assign) and dump(rows.targets[0])==dump(ast.Name(id='rows',ctx=ast.Store()))
         and isinstance(rows.value,ast.BinOp) and isinstance(rows.value.left,ast.BinOp)
         and rows.value.left.left is calls[1] and calls[1].args[0].value==1,'N tile must be physical axis1')
    calls[0].args[0].value=1;calls[1].args[0].value=0
    need(dump(before)==dump(after),'Additional arithmetic, pointer, mask, dtype, decoder or module change')
    expected=original.replace('route = tl.program_id(1)','route = tl.program_id(0)').replace('rows = tl.program_id(0) * BLOCK_N','rows = tl.program_id(1) * BLOCK_N')
    need(candidate==expected,'Candidate must contain only the two literal axis changes')
    return dict(status='EXACT_TWO_AXIS_SOURCE_CHANGE_ONLY',original_sha256=digest(original),candidate_sha256=digest(candidate),
                baseline_axes=dict(N=0,route=1),candidate_axes=dict(N=1,route=0),
                FN_decoder_BF16_store_scale_clamp_masks_dot128_ascending_groups='Unchanged complete AST and source bytes except the two program-ID integers',
                native_equivalence='UNMEASURED',scheduling_order_or_cache_benefit='UNMEASURED')

def mapping_contract(n,routes):
    need(type(n) is int and n>0 and n%128==0 and type(routes) is int and routes>0,'Unsupported native geometry')
    baseline={(route,tile) for tile in range(n//2) for route in range(routes)}
    candidate={(route,tile) for route in range(routes) for tile in range(n//2)}
    need(baseline==candidate and len(candidate)==routes*n//2,'Transpose is not a workgroup bijection')
    addresses={route*n+tile*2+lane for route,tile in candidate for lane in (0,1)}
    need(addresses==set(range(routes*n)),'Route output addresses overlap or are missing')
    return dict(n=n,routes=routes,BLOCK_N=2,baseline_grid=[n//2,routes],candidate_grid=[routes,n//2],
                workgroups=len(candidate),output_elements=len(addresses),disjoint_output_addresses=True,
                input_alias_limit='Permutation independence assumes C does not alias any read input; native fixture uses separate outputs')
