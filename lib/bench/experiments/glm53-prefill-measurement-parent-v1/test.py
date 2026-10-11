#!/usr/bin/env python3
"""Focused source reuse, unbound refusal and actual setup-prefix CPU controls."""
import ast
import copy
import hashlib
import importlib.util
import json
import contextlib
import fcntl
import io
import os
import subprocess
from pathlib import Path
import tempfile
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch
import sys

sys.dont_write_bytecode=True
HERE=Path(__file__).resolve().parent
G=Path('/mnt/Home/src/nixos-config/artifacts/glm53-campaign')


def load(name,path):
    spec=importlib.util.spec_from_file_location(name,path)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    return module


P=load('prefill_parent_tested',HERE/'parent.py')
# Exercise the actual companion sources in this checkout, including before root cherry-picks them.
P.ASSETS=HERE.parent/'glm53-prefill-measurement-v1'
P.MEASURE=P.ASSETS/'measure.py';P.SOURCE_PLAN=P.ASSETS/'source-plan.json'
S=load('prefill_supervisor_tested',HERE/'supervisor.py')
ORIGINAL_PARENT=G/'codex/omp-static-graph-fixture-v2/parent-arm.py'
ORIGINAL_OUTER=G/'codex/omp-static-graph-supervisor-v2.py'
DEVELOPMENT_BASE_COMMIT='3904ce92e69395e082fd0e569f06a2d78bf60e32'


# Only exact static-chunk deltas specialize to the pinned prior default AST.
# Unknown edits are refused; execute/Owned/finally/supervisor are never projected.
CHUNK_BASE_COMMIT = 'f330ae2fc57aa606434d6239302204e97b0d1164'
CHUNK_BASE_FILES = {'lib/bench/experiments/glm53-prefill-measurement-v1/measure.py': '10c80ab618ceb9e477bab89644468fe164e0041190af52d21f7002ed5c775864', 'lib/bench/experiments/glm53-prefill-measurement-parent-v1/parent.py': 'b0a5d43b4ba8387ea167dbeba5dfb816d896a210df191d2fb25354bbf81f0d96'}
CHUNK_DEFAULT_AST = {('helper', 'plan'): ('95f24c5f08fff56d58b98bdae0dc1b52160d9653bb33434a8581ee27c997177c', '2d66ff110a87f08546ea5a60c6146213812dcae379674d13d00137bb759be8b9'), ('helper', 'cold_request'): ('28fe93d4d092852aa1c6f021d0b5b4f0eb96aabd676261a97f77b14dcd95fbef', '48592c5b7c1fd35699f4b3494aafe43fc7c11f6be0a67b651845aed34e93793e'), ('helper', 'first_output_plan'): ('8243740484c58381941dd51c78ea6bdda6d8cb1fd177f64f69a7cf222a98f87e', '4b8f2ac9d2bd97de629f74ca17f0aec22ddf2d965c4a37cbe60792d853dc937b'), ('helper', 'native_first_output'): ('25c67a0245549e67be50a40439fc8e8b42837888d06373d41706ee588e4304c9', '86fa24b10940dd354ff7445d918bc53f3096d322c813351d02a6096550b7407f'), ('helper', 'first_output_completion'): ('dbcf216a3697343ebda150280fe22dca892415fe126efc5760b0070852335b24', '81747f32d592f007e90ae073dbed619b78360ac25512aa760f1cf48a69198e0b'), ('helper', 'assess'): ('5b6243b2ed3b963ab9b5b64a9774c4a58f2dc0d9e226396a9f0e77dda5718c84', '271142ae280b528614653de33764560830b770b89ee9d811399e0d03866e348d'), ('helper', 'real_omp_server_scope'): ('16ed2749cfb571425c7742414ee7212bea61a46fabe3726c6c737a1f2c423067', '5c7395946472063efb1baf0cfe4d042da63bc57439214491198ef5887060038a'), ('helper', 'real_omp_completion'): ('9871e0676ea555eac00570d79863dc23900e81ba05d7c629b74ab70e0b87f1c5', '916bdbc58100413f7cb22a14662a333a98a440ce59916996ce96dc731b933a46'), ('parent', 'ordinary_plan'): ('a6a6717de13f43a60b133a10b6731c9a4624908cf672221a2cef27726a18dab2', '904e90418d77277331549d7a8b030b020b3c3da1ff89a48d02823aa76ece4b49'), ('parent', 'candidate_env'): ('353339c54d5163c4527c32e1e4e26a69a427e0c1df03015c0f4acd86f29d7d54', '6ca412bf0664a86099acbab931737248888dcb3a52e3f0342faea79f51a78556'), ('parent', 'selected_environment'): ('f3a35419c8dcb8160733c62c813f66691938425dccc53a27d1418ea652e1b91f', 'f8e20da4080bd4e953e832aeb70804fe4348ed621fa31501f25ddf7baaa54d63'), ('parent', 'source_plan'): ('c8d587e48f79cff3986bc31b63273bccbd17f903ef229eaa036c27e73b772d2a', '66072ececbb53c940704828de6c0b81244216e2550387050b73150a2b648bc3a'), ('parent', 'binding'): ('b05f196bced1f33bda3ef234065109e299a477146977292870ec44571565e51c', 'afcea2a65964dc9b4e216fbb66ba05514e69cc7548ec6163e8520af9faeba08b'), ('parent', 'bind_helper'): ('769047d45340fed95339f8f2be3629eba0b7afb59cb691d61d5f3ee37ebe9dd1', '3042616b815bf42ca4954b9447afd120fdc032e8fadeab67a23b6228aa10de85'), ('parent', 'identity_code'): ('5ac6e3d59ddd21e67cccca2c9ba7e0f45cb06e974bd9579c399c85035fd805cb', 'bd867885bc9b8c49e4f12999f506b0b6636ec4545c77b6257f6e9132d69113e1')}


def project_prefill_chunk(node):
    if not isinstance(node,ast.FunctionDef):return copy.deepcopy(node)
    if node.name=='first_output_plan' and any(isinstance(n,ast.Assign) and
            isinstance(n.targets[0],ast.Name) and n.targets[0].id=='api_pins' for n in node.body):
        pin=hashlib.sha256(ast.dump(node,include_attributes=False).encode()).hexdigest()
        assert pin=='1c87ea278375b8628f7f6d3c7a5cd64d203f6a87d4f452d1b376f28d3c15494f', 'UNREVIEWED_PREFILL_CHUNK_AST_DELTA'
        node=copy.deepcopy(node)
        node.body=[n for n in node.body if not (
            isinstance(n,ast.Assign) and isinstance(n.targets[0],ast.Name) and n.targets[0].id in ('api_pins','direct')
            or isinstance(n,ast.If) and ast.unparse(n.test)=="direct is not None and RUNTIME == direct['runtime']")]
        class OriginalApi(ast.NodeTransformer):
            def visit_Name(self,value):
                if value.id=='api_pins':value.id='FIRST_OUTPUT_API_PINS'
                return value
        node=OriginalApi().visit(node)
    matches=[(key,pins) for key,pins in CHUNK_DEFAULT_AST.items() if key[1]==node.name]
    if not matches:return copy.deepcopy(node)
    assert len(matches)==1
    (tag,_),(old,new)=matches[0]
    pin=hashlib.sha256(ast.dump(node,include_attributes=False).encode()).hexdigest()
    if pin==old:return copy.deepcopy(node)
    assert pin==new,'UNREVIEWED_PREFILL_CHUNK_AST_DELTA'
    relative=next(p for p in CHUNK_BASE_FILES if p.endswith('/'+('measure.py' if tag=='helper' else 'parent.py')))
    raw=subprocess.check_output(['git','show',CHUNK_BASE_COMMIT+':'+relative],cwd=HERE)
    assert hashlib.sha256(raw).hexdigest()==CHUNK_BASE_FILES[relative],'PREFILL_CHUNK_BASE_SOURCE_PIN'
    original=next(n for n in ast.parse(raw).body if isinstance(n,ast.FunctionDef) and n.name==node.name)
    assert hashlib.sha256(ast.dump(original,include_attributes=False).encode()).hexdigest()==old
    return original


def function(path,name):
    matches=[n for n in ast.walk(ast.parse(path.read_bytes())) if isinstance(n,ast.FunctionDef) and n.name==name]
    assert len(matches)==1
    return project_prefill_chunk(matches[0]) if path.resolve() in ((HERE/'parent.py').resolve(),P.MEASURE.resolve()) else matches[0]


def same(a,b):
    return ast.dump(a,include_attributes=False)==ast.dump(b,include_attributes=False)


# Exact reviewed inactive REAL_OMP syntax only. Unknown changes are rejected;
# cleanup, request ownership, scalar deadlines and all other statements survive.
REAL_OMP_PROJECTION_AST = {
    'If': {
        'a7e5d0ac23fd5ad74e117aa5d368deda8d133d1336872e4e1c1579a866315895', # argv
        '0e70c80b1e532b142a61a1d1a25147a3ef7d02c353a5c5f3f207cf0740b92a89', # local plan
        '9800c4b1bd2f00a6601ccbee200752d81c6d1bf4058ecf9cba045b109427c3bd', # completion
        '1f4bb716bda5f2fd770db4dbc1ed997d619e61bc4714640dc7a8a2e5badd8b6b', # CLI flag
        '0e0aff285e6173d6ddfadbae50e32efe0022f8ecf4ba8f98c19311d9c609289c', # CLI output
    },
    'IfExp': {
        '10566b8197502617066a9f20268b6f63945a9d0919cb4f696da77d3138f6e59b', # scope label
        '183c13711c090023c47bf71c645fbcb402ffd7dfaf5a6ca5abc4f83be3426745', # request choice
    },
    'keyword': {'5459589e066f122fb65bd0b7d73991913b7482014117f3aa4f4c7101f6083ab8'},
    'Global': {'0b0064012fc650409237c28129b17205048f96f8de10db7d000727c396ce1db3'},
    'Expr': {
        '9a34c4d86fd5c58b7f2bb472a8c1a2045b69ade14878be337fed9aee407f3dc0', # parser option
        '2a1652b73d4f79e24f5492208623a839ed09463a1e0b184bb1bb57f73921baa8', # exclusivity
        '0953eb2e8a223a5e22bb896abb5e116a7c119c4e06f35b3417ead19ecf259c42', # mode guard
    },
    'Try': {'ea615964fabd1284289be751777b76b4c4cd15b4d650a2d987c0858d6d2202b5'},
}



COMPONENT_PROJECTION_AST = ('0638b7ef00f3080355db618ea44cc62bee53df5e480e71dce2df88a732b8350c', '07c0efa303442c480ee973af85a1245d7dd98bdc2a66768335194bb0d84f759e', '37b202ed6a7ffaa7bfcd738bf2396d12e5d7a5a3fd61100f645e479e7de05e20', '5b9c6ed11b1a15f4ff0b30ec11833c51539e87890fd9dcc11805d9e9983f46bc', '737cc2351fa70c0a0a5feedc86816169bd01510c5e46cec010d98de7bd29f461', '93a7fbacc2b6b31f03ab7d72e138f4715f47b4c4855ba9ec06ce3f7391586596', '9a88bcefcff1394ce8d91b33c5c56ab34491a4503aea406de9510a34acfbe696', 'a661d72928d899d7b952356002055acec8059ee1ef961c24e5c9b25aa24f015b', 'b326968413fa46bb8880b29f8f8bb2426e16cf58fb9f4a599fdb80b215f83c6f')


def project_components(node):
    """Only exact reviewed inactive branches; never hide changed restoration."""
    class Select(ast.NodeTransformer):
        def checked(self,value):
            pin=hashlib.sha256(ast.dump(value,include_attributes=False).encode()).hexdigest()
            assert pin in COMPONENT_PROJECTION_AST,'UNREVIEWED_COMPONENT_AST_DELTA'
        def visit_If(self,value):
            if isinstance(value.test,ast.Name) and value.test.id=='COMPONENT_CHECKS':
                self.checked(value)
                return [self.visit(v) for v in value.orelse]
            return self.generic_visit(value)
        def visit_IfExp(self,value):
            if isinstance(value.test,ast.Name) and value.test.id=='COMPONENT_CHECKS':
                self.checked(value);return self.visit(value.orelse)
            return self.generic_visit(value)
    return Select().visit(copy.deepcopy(node))


# The remote node query may omit local OMP SDK byte pins, while its runtime
# qualification remains strict. Only these exact two function deltas specialize
# to the historical local-client AST; no unrelated function is excluded.
SOURCE_SCOPE_FUNCTION_AST = {
    'bound': '13253c6fd2c4ba47fbf06ea4066c4a4c7923b0f7ddceabb1c0d0975c3dd043f4',
    'query': '59a5089ca0f7939fae629d9a4c9bba2723938d0132860646981d57ed0b352130',
}
OUTER_COMPONENT_BRANCH_AST = '960c4966d7f3aa3c454ab3901914e0d37af6712b19e445306f33a88e174773bd'


def project_source_scope(node):
    if not isinstance(node,ast.FunctionDef) or node.name not in SOURCE_SCOPE_FUNCTION_AST:
        return copy.deepcopy(node)
    node=copy.deepcopy(node)
    if node.name=='bound' and isinstance(node.body[0],ast.Assign):
        # The canonical-package path is optional. Specialize its reviewed
        # branch away before comparing the unchanged NSR2/default path.
        pin=hashlib.sha256(ast.dump(node,include_attributes=False).encode()).hexdigest()
        assert pin=='e37170eaa0ca405b2c45c812bdc47db2f5f39a8e25d3b82fe4aa0c769e51d817', 'UNREVIEWED_SOURCE_SCOPE_AST_DELTA'
        node.body[0]=ast.Expr(value=node.body[0].value)
        assert len(node.body[3].orelse)==1 and isinstance(node.body[3].orelse[0],ast.If)
        node.body[3]=node.body[3].orelse[0]
    pin=hashlib.sha256(ast.dump(node,include_attributes=False).encode()).hexdigest()
    assert pin==SOURCE_SCOPE_FUNCTION_AST[node.name], 'UNREVIEWED_SOURCE_SCOPE_AST_DELTA'
    node=copy.deepcopy(node);seen=[]
    if node.name=='bound':
        assert [a.arg for a in node.args.kwonlyargs]==['source_scope']
        assert len(node.args.kw_defaults)==1 and ast.literal_eval(node.args.kw_defaults[0])=='local_client'
        node.args.kwonlyargs=[];node.args.kw_defaults=[]
    for call in (n for n in ast.walk(node) if isinstance(n,ast.Call)):
        for keyword in list(call.keywords):
            if keyword.arg=='source_scope':
                seen.append((ast.unparse(call.func),ast.dump(keyword.value,include_attributes=False)))
                call.keywords.remove(keyword)
    if node.name=='bound':
        value=ast.dump(ast.Name(id='source_scope',ctx=ast.Load()),include_attributes=False)
        assert seen==[('plan',value),('wmma_scope',value)]
    else:
        assert seen==[('bound',ast.dump(ast.Constant(value='node_metrics'),include_attributes=False))]
        assert ast.get_docstring(node)=='Node-local metrics: runtime sources verified; local OMP client pins are separate.'
        node.body[0].value.value='Root runs once on that host through existing run_owned; read-only HTTP.'
    return node


def project_outer_components(node):
    """Select only the pinned inactive component branch; keep all cleanup AST."""
    class Select(ast.NodeTransformer):
        def __init__(self):self.seen=0
        def visit_If(self,value):
            if ast.unparse(value.test)=='parent().COMPONENT_CHECKS':
                pin=hashlib.sha256(ast.dump(value,include_attributes=False).encode()).hexdigest()
                assert pin==OUTER_COMPONENT_BRANCH_AST, 'UNREVIEWED_OUTER_COMPONENT_AST_DELTA'
                self.seen+=1
                assert self.seen==1, 'DUPLICATE_OUTER_COMPONENT_AST_DELTA'
                return [self.visit(v) for v in value.orelse]
            return self.generic_visit(value)
    selected=Select();result=selected.visit(copy.deepcopy(node))
    assert selected.seen==1, 'MISSING_OUTER_COMPONENT_AST_DELTA'
    return result


def project_real_omp(node):
    """Prove default-path equality without hiding any new cleanup changes."""
    class Select(ast.NodeTransformer):
        def __init__(self):self.seen=set()
        def checked(self,value):
            pin=hashlib.sha256(ast.dump(value,include_attributes=False).encode()).hexdigest()
            assert pin in REAL_OMP_PROJECTION_AST[type(value).__name__], 'UNREVIEWED_REAL_OMP_AST_DELTA'
            assert pin not in self.seen, 'DUPLICATE_REAL_OMP_AST_DELTA'
            self.seen.add(pin)
        def statements(self,values):
            result=[]
            for value in values:
                selected=self.visit(value)
                if selected is not None:result.extend(selected if isinstance(selected,list) else [selected])
            return result
        def visit_If(self,value):
            if ast.unparse(value.test) in ('REAL_OMP','args.real_omp','args.request and REAL_OMP'):
                self.checked(value);return self.statements(value.orelse)
            return self.generic_visit(value)
        def visit_IfExp(self,value):
            if isinstance(value.test,ast.Name) and value.test.id=='REAL_OMP':
                self.checked(value);return self.visit(value.orelse)
            return self.generic_visit(value)
        def visit_Call(self,value):
            kept=[]
            for keyword in value.keywords:
                if keyword.arg is None and isinstance(keyword.value,ast.IfExp) and \
                   isinstance(keyword.value.test,ast.Name) and keyword.value.test.id=='REAL_OMP':
                    self.checked(keyword)
                    assert isinstance(keyword.value.orelse,ast.Dict) and not keyword.value.orelse.keys
                else:kept.append(keyword)
            value.keywords=kept
            return self.generic_visit(value)
        def visit_Global(self,value):
            if 'REAL_OMP' in value.names:
                self.checked(value);value.names=[n for n in value.names if n!='REAL_OMP']
            return value
        def visit_Expr(self,value):
            text=ast.unparse(value)
            if text.startswith("parser.add_argument('--real-omp'") or \
               (isinstance(value.value,ast.Call) and any(isinstance(a,ast.Constant) and a.value in
                ('REAL_OMP_EXCLUSIVE_MODE','REAL_OMP_REQUEST_MODE_ONLY') for a in value.value.args)):
                self.checked(value);return None
            return self.generic_visit(value)
        def visit_Try(self,value):
            if any(isinstance(n,ast.Constant) and n.value=='GLM53_REAL_OMP_FILTERED_ERROR_V1'
                   for handler in value.handlers for n in ast.walk(handler)):
                self.checked(value)
                assert not value.orelse and not value.finalbody
                return self.statements(value.body)
            return self.generic_visit(value)
    return Select().visit(project_components(project_prefill_chunk(node)))


PRE_OMP_SOURCES = {
    'parent': (G/'codex/prefill-mhc-prefill-matched-source-v1/parent-off-1.py',
               'bb2cc90cf0ecc9f5d21bd42d78d8cb8fc887054dbb6983a5c529cc6cf2e7b95c'),
    'helper': (G/'codex/prefill-mhc-prefill-matched-source-v1/measure.py',
               '07b043e7497d8634a0c37a1f918e851cd44a1c9e68dbdfef447a631cb18a4d86'),
}


def pre_omp_function(kind,name):
    """Immutable reviewed mHC source; module bindings do not change functions."""
    path,pin=PRE_OMP_SOURCES[kind]
    assert P.sha(path)==pin, 'PRE_OMP_SOURCE_PIN'
    return function(path,name)


def cold_only(node):
    class Select(ast.NodeTransformer):
        def visit_If(self, value):
            if any(name in ast.dump(value.test) for name in ('COLLECTION_PLAN','NATIVE_FIRST_OUTPUT')):
                result=[]
                for node in value.orelse:
                    selected=self.visit(node)
                    result.extend(selected if isinstance(selected,list) else [selected])
                return result
            return self.generic_visit(value)
        def visit_IfExp(self, value):
            if any(name in ast.dump(value.test) for name in ('COLLECTION_PLAN','NATIVE_FIRST_OUTPUT')):
                return self.visit(value.orelse)
            return self.generic_visit(value)
    return Select().visit(project_real_omp(node))


def historical_ordinary_fixture():
    """Resolve the closed D3 historical view for CPU fixtures, using its real hash."""
    packet=HERE.parents[1]/'results/glm53-nsr2-moe-wmma-quality-original-ordinary-seal-actual-v3.json'
    assert P.sha(packet)=='c400246e66df4e5baa8193f3aa1f07b2ec55be80dcfbf6ee87ff8801b0a8be0b'
    root=json.loads(packet.read_bytes())
    assert root['status']=='ORIGINAL_UNFORCED_COLLECTION_RESTORATION_AND_OWNED_CLEANUP_PASS'
    def pinned(ref):
        path=Path(ref['path']);assert P.sha(path)==ref['sha256']
        return json.loads(path.read_bytes())
    assert root['independent_closure']['sha256']=='441d21ef44874ec07db5362387bf0f32f11c4832ab919b4b012125878dc6f627'
    closure=pinned(root['independent_closure']);binding=pinned(root['source_bindings'])
    original=pinned(root['seal_collection']['collection_plan'])
    assert original==P.ordinary_source_plan()
    archived=root['seal_collection']['original_archived_source']
    assert archived==closure['seal_collection']['original_archived_source']==binding['archived_configuration_source']
    assert original['source_refs']['envelope_view']=={
        'path':archived['original_path'],'sha256':archived['sha256']}
    assert archived['sha256']=='ecb6af7efc8a4d62bc07ff31c1b5ab6e6b81cd396031e9abf5d0763fb57cdc43'
    assert P.sha(Path(archived['path']))==archived['sha256']
    # Only this temporary CPU fixture uses the authenticated archive path. The
    # original plan, closed artifacts and runtime resolver remain unchanged.
    fixture=copy.deepcopy(original)
    fixture['source_refs']['envelope_view']['path']=archived['path']
    return fixture


def development_tail(out, *, fault=None, component=False, real=False):
    """Execute the actual post-setup parent body with local service/Owned stubs."""
    node=copy.deepcopy(function(HERE/'parent.py','execute'))
    start=next(i for i,n in enumerate(node.body) if isinstance(n,ast.Assign)
               and any(isinstance(t,ast.Name) and t.id=='before' for t in n.targets))
    node.body=node.body[start:]
    src=out/'src';src.mkdir();events=[];handlers={}
    def atom(path,value):path.write_text(json.dumps(value))
    def owned(name):
        atom(out/(name+'.owner.json'),{'CPU_stub':True})
        atom(out/(name+'.cleanup.json'),dict(status='PASS' if fault!='owned' else 'FAIL',
             remaining_owned_descendants=[] if fault!='owned' else [{'pid':123,'birth':456}]))
    def run(argv,name,timeout,mode=None):
        assert '--remove' not in argv
        events.append((name,timeout));owned(name)
        if fault=='launch':raise RuntimeError('CPU launch failure')
    def snapshot(label):
        events.append((label,None));owned(label)
        return {h:dict(pid=0 if label=='before' else 123,birth=0 if label=='before' else 456,
                       boot=('different' if fault=='boot' and label=='after' else 'CPU-boot'),
                       dropins=[dict(path='preceding.conf' if label=='before' else 'current.conf',sha256='0'*64)])
                for h in P.HOSTS}
    def candidate(label):
        events.append((label,None))
        return {h:dict(rank=i,main_pid=123,main_birth=456,
                       runtime='wrong' if fault=='identity' and label=='candidate-after' else 'CPU-selected')
                for i,h in enumerate(P.HOSTS)}
    def idle(path):
        events.append((path.name,None))
        atom(path,dict(loads=[{k:0 for k in ('num_running_reqs','num_waiting_reqs','num_waiting_uncached_tokens',
             'num_used_tokens','num_total_tokens','num_active_tokens','num_prealloc_ready_tokens')}]))
    def request(base,argv,log,seconds,ownership,receipt):
        events.append(('request',seconds));owned('request')
        if fault=='cancel':handlers[P.signal.SIGTERM](P.signal.SIGTERM,None)
        if fault=='request':raise RuntimeError('CPU request failure')
        atom(out/'cold.json',{'CPU_stub':True})
    def components(*_):
        events.append(('component-stopped',None));owned('component')
        atom(out/'component-checks.json',dict(status='COMPLETE_SYNTHETIC_MHC_NUMERICS_AND_REMOTE_CLEANUP',
             remote_cleanup=dict(status='PASS',remaining_owned_descendants=[])))
    ns=dict(P.__dict__,out=out,src=src,base=NS(atom=atom),ownership=NS(),lock_receipt={'CPU_stub':True},
       expected={'CPU_stub':True},snapshot=snapshot,candidate_snapshot=candidate,run=run,
       metrics=lambda label:dict(label=label),support=NS(wait_idle=idle),request_owned=request,
       helper=NS(plan=lambda:{'optional_real_omp':{'parent_request_seconds':1560}},
                 assess=lambda *_:{'CPU_stub':True},real_omp_completion=lambda *_:{'CPU_stub':True}),
       measurement_argv=lambda *_:['CPU-request'],launch_argv=lambda *_:['CPU-launch'],component_sequence=components,
       COMPONENT_CHECKS=component,REAL_OMP=real,NATIVE_FIRST_OUTPUT=False,COLLECTION_PLAN=None,
       signal=NS(SIGTERM=P.signal.SIGTERM,SIGINT=P.signal.SIGINT,SIG_IGN=P.signal.SIG_IGN,
                 signal=lambda signum,handler:handlers.__setitem__(signum,handler)))
    exec(compile(ast.Module([node],type_ignores=[]),'actual-development-parent-tail','exec'),ns)
    with patch.object(P,'REAL_OMP',real):code=ns['execute'](NS(adaptive='0'))
    return code,json.loads((out/'parent-result.json').read_bytes()),events


class Controls(unittest.TestCase):
    def test_development_success_failure_cancel_and_owned_zero(self):
        with tempfile.TemporaryDirectory() as temporary:
            for fault in (None,'request','cancel','owned','identity','boot','launch'):
                out=Path(temporary)/str(fault);out.mkdir()
                code,result,events=development_tail(out,fault=fault)
                self.assertEqual(code,0 if fault is None else 1,fault)
                self.assertIs(result['services_left_as_is'],True)
                self.assertEqual(set(result['checks']),{'session_completed','metric_scope_complete','same_four_boots','owned_cleanup_zero'})
                self.assertIn(('after',None),events)
                self.assertFalse(any('restore' in name or '42' in name for name,_ in events))
                self.assertNotIn(('idle-before.json',None),events)
                if fault in ('request','cancel','launch'):
                    self.assertIs(result['checks']['owned_cleanup_zero'],True)
                    self.assertEqual(result['failures'][0],{'phase':'candidate','error_type':'RuntimeError'})
                if fault=='owned':self.assertIs(result['checks']['owned_cleanup_zero'],False)
            out=Path(temporary)/'real';out.mkdir()
            code,result,events=development_tail(out,real=True)
            self.assertEqual(code,0);self.assertIn(('request',1560),events)
            out=Path(temporary)/'component';out.mkdir()
            code,result,events=development_tail(out,component=True)
            self.assertEqual(code,0);self.assertIn(('component-stopped',None),events)
            self.assertFalse(any(name in ('launch.jsonl','idle-candidate.json','idle-after-session.json','request') for name,_ in events))

    def test_actual_snapshot_accepts_inactive_unit_and_prior_dropin(self):
        node=function(HERE/'parent.py','snapshot')
        assignment=next(n for n in node.body if isinstance(n,ast.Assign)
                        and any(isinstance(t,ast.Name) and t.id=='code' for t in n.targets))
        code=ast.literal_eval(assignment.value)
        with tempfile.TemporaryDirectory() as temporary:
            dropin=Path(temporary)/'99-glm53.conf';dropin.write_text('preceding experiment')
            original=Path.read_text
            def text(path,*args,**kwargs):
                if str(path)=='/proc/sys/kernel/random/boot_id':return 'CPU-boot'
                if str(path).startswith('/proc/'):raise AssertionError('INACTIVE_UNIT_HAS_NO_PROCESS_READ')
                return original(path,*args,**kwargs)
            with patch.object(subprocess,'check_output',return_value='0'), \
                 patch.object(subprocess,'run',side_effect=AssertionError('NO_ACTIVE_UNIT_GATE')), \
                 patch.object(Path,'glob',return_value=[dropin]),patch.object(Path,'read_text',text), \
                 contextlib.redirect_stdout(io.StringIO()) as output:
                exec(compile(code,'actual-development-snapshot','exec'),{})
            row=json.loads(output.getvalue())
            self.assertEqual((row['pid'],row['birth']),(0,0));self.assertEqual(row['boot'],'CPU-boot')
            self.assertEqual(row['dropins'],[dict(path=str(dropin),sha256=P.sha(dropin))])
            # Exercise the inherited record_mode='snapshot' parser itself,
            # including its real local Owned leader reservation and cleanup.
            row['boot']='12345678-1234-1234-1234-123456789abc'
            row['dropins'][0]['path']='/run/systemd/system/glm53-serve.service.d/99-glm53.conf'
            base=load('development_snapshot_actual_base',P.BUNDLE/'src/parent-arm.py')
            owned=load('development_snapshot_actual_owned',P.BUNDLE/'src/owned-process.py')
            log=Path(temporary)/'snapshot.jsonl'
            values=base.run_owned([P.PYTHON,'-B','-c','import json;print(json.dumps('+repr(row)+'))'],
                                  log,10,owned,'snapshot')
            self.assertEqual(values,[row])
            self.assertEqual(json.loads(log.read_bytes()),row)
            cleanup=json.loads(log.with_suffix('.jsonl.cleanup.json').read_bytes())
            self.assertEqual(cleanup['status'],'PASS');self.assertEqual(cleanup['remaining_owned_descendants'],[])

    def test_actual_outer_serving_and_component_completion(self):
        outer=function(HERE/'supervisor.py','run')
        loop=next(n for n in ast.walk(outer) if isinstance(n,ast.For) and ast.unparse(n.target)=='(adaptive, label)')
        start=next(i for i,n in enumerate(loop.body) if isinstance(n,ast.Assign)
                   and any(isinstance(t,ast.Name) and t.id=='result' for t in n.targets))
        end=next(i for i,n in enumerate(loop.body) if isinstance(n,ast.Expr) and ast.unparse(n.value.func)=='completed.append')
        block=ast.Module(copy.deepcopy(loop.body[start:end]),type_ignores=[])
        with tempfile.TemporaryDirectory() as temporary:
            for component,fault in ((False,None),(True,None),(False,'idle'),(False,'owned'),(True,'remote')):
                lane=Path(temporary)/(str(component)+str(fault));lane.mkdir()
                code,result,_=development_tail(lane,component=component,fault='owned' if fault=='owned' else None)
                if fault=='idle':
                    path=lane/'idle-after-session.json';value=json.loads(path.read_bytes());value['loads'][0]['num_running_reqs']=False
                    path.write_text(json.dumps(value))
                if fault=='remote':
                    path=lane/'component-checks.json';value=json.loads(path.read_bytes());value['remote_cleanup']['status']='FAIL'
                    path.write_text(json.dumps(value))
                def need(ok,message):
                    if not ok:raise AssertionError(message)
                env=dict(h=NS(read=lambda path:json.loads(path.read_bytes()),need=need,sha=P.sha),lane=lane,code=code,adaptive='0',
                         parent=lambda:NS(COMPONENT_CHECKS=component,COLLECTION_PLAN=None))
                if fault is None:exec(compile(block,'actual-development-outer-completion','exec'),env)
                else:
                    with self.assertRaises(AssertionError):exec(compile(block,'actual-development-outer-completion','exec'),env)

    def test_native_first_output_copied_child_cli(self):
        helper=load('native_first_output_parent_companion',P.MEASURE)
        inputs=G/'codex/nsr2-cache-depth-bridge-root/nsr2-cold114990-input-ids-v1.json'
        pin='cd0083e2271cfddb868fd0ce06376194ccdd13c346dff76eb3ff67241c77ca8c'
        stage=G/'runs/codex-nsr2-diagnostic-runtime-stage-v1/result.json'
        stage_sha='cfc49703f9a4bfe0d09cf9bc25d4b1e570875c6762c76576bdbe28d83bc55c5f'
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary);src=root/'src';src.mkdir()
            with patch.object(P,'G',root),patch.object(P,'NATIVE_FIRST_OUTPUT',True), \
                 patch.object(P,'FIRST_OUTPUT_INPUTS',str(inputs)),patch.object(P,'FIRST_OUTPUT_INPUTS_SHA',pin), \
                 patch.object(P,'RUNTIME',helper.NSR2),patch.object(P,'SERVE',helper.PRODUCTION_SERVE), \
                 patch.object(P,'STAGE',str(stage)),patch.object(P,'STAGE_SHA',stage_sha), \
                 patch.object(P,'LABEL','codex-prefill-first-output-cpu'):
                bound=P.binding();self.assertTrue(bound.NATIVE_FIRST_OUTPUT)
                copied=P.bind_helper(src/'measure.py')
                self.assertEqual(copied.FIRST_OUTPUT_INPUTS,str(inputs));self.assertEqual(copied.FIRST_OUTPUT_INPUTS_SHA,pin)
                self.assertEqual(copied.first_output_plan(require_bound=True),bound.first_output_plan(require_bound=True))
                argv=P.measurement_argv(src,root)
                self.assertIn('--native-first-output',argv)
                self.assertEqual(argv[argv.index('--first-output-inputs')+1],str(inputs))
                self.assertEqual(argv[argv.index('--first-output-inputs-sha256')+1],pin)
                observed=[];native=copied.native_first_output
                def diagnostic(out):
                    self.assertEqual(out,root/'cold.json')
                    self.assertEqual(copied.first_output_plan(require_bound=True)['input_ids']['compact_json_sha256'],
                                     'a5c49340e41f2cdb8bc6e6156ec75068f835abf0b412af59ad25fd703ff2219a')
                    observed.append('actual copied child CLI selected native')
                    return dict(schema='CPU_CLI_SELECTION_ONLY',status='CPU_STUB',input_ids_sha256=helper.FIRST_OUTPUT_ID_SHA,
                                prompt_tokens=114990,cached_tokens=0,completion_tokens=1,timing_qualification=False,model_quality='UNASSESSED')
                # Process-local CLI selection survives copying: the child starts with defaults.
                copied.NATIVE_FIRST_OUTPUT=False;copied.FIRST_OUTPUT_INPUTS=copied.FIRST_OUTPUT_INPUTS_SHA=None
                with patch.object(copied,'native_first_output',diagnostic), \
                     patch.object(copied,'cold_request',side_effect=AssertionError('NO_COLD_TIMING_REQUEST')), \
                     patch.object(sys,'argv',argv[2:]),contextlib.redirect_stdout(io.StringIO()) as stdout:
                    copied.main()
                self.assertEqual(observed,['actual copied child CLI selected native'])
                self.assertEqual(json.loads(stdout.getvalue())['schema'],'CPU_CLI_SELECTION_ONLY')
                self.assertFalse((root/'cold.json').exists());self.assertFalse((root/'runs').exists())
                self.assertIs(P.local_plan()['timing_qualification'],False)
                self.assertEqual(P.local_plan()['primary_bounds_seconds']['request'],900)
                self.assertEqual(P.local_plan()['whole_outer_seconds'],4200)
            # Defaults retain the original argv exactly, without new opt-in fields.
            self.assertEqual(P.measurement_argv(src,root),[P.PYTHON,'-B',str(src/'measure.py'),'--request',
                                                       '--campaign-lock-held','--out',str(root/'cold.json')])

    def test_exact_outer_and_source_scope_specializations_refuse_unknown_changes(self):
        outer=ast.parse((HERE/'supervisor.py').read_bytes())
        original=ast.parse(subprocess.check_output(['git','show',
            'e6249c262c672f531868edb3d4bb089ecaac3279:lib/bench/experiments/glm53-prefill-measurement-parent-v1/supervisor.py'],cwd=HERE))
        old_run=next(n for n in original.body if isinstance(n,ast.FunctionDef) and n.name=='run')
        new_run=next(n for n in outer.body if isinstance(n,ast.FunctionDef) and n.name=='run')
        outer_cleanup=lambda n:ast.Module(next(v for v in n.body if isinstance(v,ast.Try) and v.finalbody).finalbody,type_ignores=[])
        self.assertTrue(same(outer_cleanup(new_run),outer_cleanup(old_run)))
        changed=copy.deepcopy(outer)
        branch=next(n for n in ast.walk(changed) if isinstance(n,ast.If) and ast.unparse(n.test)=='parent().COMPONENT_CHECKS')
        label=next(n for n in ast.walk(branch.body[2]) if isinstance(n,ast.Constant) and
                   n.value=='OUTER_COMPONENT_NUMERICS_AND_REMOTE_ZERO')
        label.value='unreviewed component assertion'
        with self.assertRaisesRegex(AssertionError,'UNREVIEWED_OUTER_COMPONENT_AST_DELTA'):project_outer_components(changed)
        changed=copy.deepcopy(outer)
        branch=next(n for n in ast.walk(changed) if isinstance(n,ast.If) and ast.unparse(n.test)=='parent().COMPONENT_CHECKS')
        changed.body.append(copy.deepcopy(branch))
        with self.assertRaisesRegex(AssertionError,'DUPLICATE_OUTER_COMPONENT_AST_DELTA'):project_outer_components(changed)
        changed=copy.deepcopy(outer)
        closes=[n for n in ast.walk(changed) if isinstance(n,ast.Call) and ast.unparse(n.func)=='os.close']
        self.assertEqual(len(closes),2)
        max(closes,key=lambda n:n.lineno).args[0]=ast.Constant(value=-1)
        changed_run=next(n for n in changed.body if isinstance(n,ast.FunctionDef) and n.name=='run')
        self.assertFalse(same(outer_cleanup(changed_run),outer_cleanup(old_run)))
        for name in ('bound','query'):
            node=function(P.MEASURE,name)
            for fault in ('forwarding','duplicate','default_or_doc'):
                changed=copy.deepcopy(node)
                keywords=[n for n in ast.walk(changed) if isinstance(n,ast.keyword) and n.arg=='source_scope']
                if fault=='forwarding':keywords[0].value=ast.Constant(value='unreviewed')
                elif fault=='duplicate':
                    call=next(n for n in ast.walk(changed) if isinstance(n,ast.Call) and keywords[0] in n.keywords)
                    call.keywords.append(copy.deepcopy(keywords[0]))
                elif name=='bound':changed.args.kw_defaults[0]=ast.Constant(value='node_metrics')
                else:changed.body[0].value.value='unreviewed docstring'
                with self.assertRaisesRegex(AssertionError,'UNREVIEWED_SOURCE_SCOPE_AST_DELTA'):project_source_scope(changed)

    def test_native_first_output_default_and_ownership_vs_immutable(self):
        commit='e6249c262c672f531868edb3d4bb089ecaac3279'
        def immutable(relative):
            return subprocess.check_output(['git','show',commit+':lib/bench/experiments/'+relative],cwd=HERE)
        old_helper=immutable('glm53-prefill-measurement-v1/measure.py')
        old_parent=immutable('glm53-prefill-measurement-parent-v1/parent.py')
        old_outer=immutable('glm53-prefill-measurement-parent-v1/supervisor.py')
        self.assertEqual(hashlib.sha256(old_helper).hexdigest(),'4637acc3bdb9b264c673d25620a8bbbeda327886a3f67ecad4f3f3a4c2be1cef')
        self.assertEqual(hashlib.sha256(old_parent).hexdigest(),'2d4358d7739d2cda975107e8982caa8dda2248ee67453de2aafb8f8e4eb82595')
        self.assertEqual(hashlib.sha256(old_outer).hexdigest(),'d7a5107516b566cf19cd45f23f384ede8bae77941ae13c1d7afb03bdc5675ee7')
        defaults=[n.value for n in ast.parse((HERE/'parent.py').read_bytes()).body if isinstance(n,ast.Assign)
                  and any(isinstance(t,ast.Name) and t.id=='COMPONENT_CHECKS' for t in n.targets)]
        self.assertEqual(len(defaults),1);self.assertIs(ast.literal_eval(defaults[0]),False)
        helper=load('native_first_output_default_companion',P.MEASURE)
        with tempfile.TemporaryDirectory(prefix='immutable-prefill-default-CPU-') as tmp:
            original_helper=Path(tmp)/'measure.py'
            (Path(tmp)/'source-plan.json').write_bytes(immutable('glm53-prefill-measurement-v1/source-plan.json'))
            old={'__file__':str(original_helper),'__name__':'immutable_prefill_default'}
            exec(compile(old_helper,'immutable-e624-prefill-helper','exec'),old)
            self.assertEqual(helper.plan(),old['plan']())
            a=io.StringIO();b=io.StringIO()
            with patch.object(sys,'argv',['measure.py']),contextlib.redirect_stdout(a):old['main']()
            with patch.object(sys,'argv',['measure.py']),contextlib.redirect_stdout(b):helper.main()
            self.assertEqual(a.getvalue(),b.getvalue())
        old_tree=ast.parse(old_helper)
        for name in ('cold_request','assess','bound','query','samples'):
            self.assertTrue(same(next(n for n in old_tree.body if isinstance(n,ast.FunctionDef) and n.name==name),
                                 project_source_scope(function(P.MEASURE,name))),name)
        previous=ast.parse(old_parent)
        for name in ('launch_argv','request_owned','collect_ordinary','ordinary_seal',
                     'ordinary_completion','ordinary_failure_evidence'):
            self.assertTrue(same(next(n for n in previous.body if isinstance(n,ast.FunctionDef) and n.name==name),
                                 function(HERE/'parent.py',name)),name)
        before=next(n for n in previous.body if isinstance(n,ast.FunctionDef) and n.name=='execute')
        after=function(HERE/'parent.py','execute')
        # The development lifecycle deliberately changes; request ownership and
        # the final owner/cleanup bijection retain the historical implementation.
        def ledger(node):
            body=next(n for n in node.body if isinstance(n,ast.Try)).finalbody
            start=next(i for i,n in enumerate(body) if isinstance(n,ast.Assign)
                       and any(isinstance(t,ast.Name) and t.id=='owners' for t in n.targets))
            return ast.Module(body[start:-1],type_ignores=[])
        self.assertTrue(same(ledger(before),ledger(after)))
        for n in ast.walk(after):
            if isinstance(n,ast.Call) and ast.unparse(n.func)=='request_owned':
                if isinstance(n.args[3],ast.Constant):self.assertEqual(ast.literal_eval(n.args[3]),300)
                else:self.assertEqual(ast.unparse(n.args[3]),'request_seconds')
        with patch.object(P,'NATIVE_FIRST_OUTPUT',True),patch.object(P,'module',side_effect=AssertionError('NO_SETUP_OR_OWNED_CHILD')):
            with self.assertRaisesRegex(AssertionError,'PREFILL_ROOT_SCOPE_UNBOUND'):P.execute(NS(label=P.LABEL,adaptive='0'))

    def test_actual_owned_child_same_description_forwarding(self):
        base=load('prefill_actual_original_owned',P.BUNDLE/'src/parent-arm.py')
        ownership=load('prefill_actual_child_ownership',P.BUNDLE/'src/owned-process.py')
        lock=load('prefill_actual_original_lock',P.LOCK_SOURCE)
        original_code=base.run_owned.__code__
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary);(root/'cluster.lock').touch()
            fd=os.open(root/'cluster.lock',os.O_RDWR)
            try:
                fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
                with patch.object(lock,'G',root):receipt=lock.lock_attested()
                self.assertEqual(receipt['inherited_fd'],fd)
                child_code='''import importlib.util,json,sys
from pathlib import Path
sys.dont_write_bytecode=True
s=importlib.util.spec_from_file_location('actual_lock',sys.argv[1])
m=importlib.util.module_from_spec(s);s.loader.exec_module(m)
m.G=Path(sys.argv[2])
v=m.lock_attested()
Path(sys.argv[3]).write_text(json.dumps(v))
'''
                def argv(name):return [sys.executable,'-B','-c',child_code,str(P.LOCK_SOURCE),str(root),str(root/name)]
                with self.assertRaises(subprocess.CalledProcessError):
                    base.run_owned(argv('old.json'),root/'old.jsonl',10,ownership)
                self.assertFalse((root/'old.json').exists())
                logs=[json.loads(line) for line in (root/'old.jsonl').read_text().splitlines()]
                expected=hashlib.sha256(b'RuntimeError: Inherited caller cluster.lock descriptor required\n').hexdigest()
                self.assertTrue(any(row.get('redacted_line_sha256')==expected for row in logs))
                P.request_owned(base,argv('new.json'),root/'new.jsonl',10,ownership,receipt)
                self.assertEqual(json.loads((root/'new.json').read_bytes()),receipt)
                self.assertIs(base.run_owned.__code__,original_code)
                for label in ('old','new'):
                    cert=json.loads((root/(label+'.jsonl.cleanup.json')).read_bytes())
                    self.assertEqual(cert['status'],'PASS');self.assertEqual(cert['remaining_owned_descendants'],[])
                with (root/'cluster.lock').open('r') as other:
                    with self.assertRaises(BlockingIOError):fcntl.flock(other,fcntl.LOCK_SH|fcntl.LOCK_NB)
                # Same gate, unchanged full cleanup body; only signature/pass_fds differ.
                source=P.inspect.getsource(base.run_owned)
                derived=source.replace('depth=None):','depth=None,*,inherited_fds=()):').replace(
                    'pass_fds=(gate_read,)','pass_fds=(gate_read,*inherited_fds)')
                node=ast.parse(derived).body[0]
                self.assertEqual(node.args.kwonlyargs[0].arg,'inherited_fds')
                node.args.kwonlyargs=[];node.args.kw_defaults=[]
                calls=[n for n in ast.walk(node) if isinstance(n,ast.Call) and ast.unparse(n.func)=='subprocess.Popen']
                self.assertEqual(len(calls),1)
                kw=next(k for k in calls[0].keywords if k.arg=='pass_fds')
                self.assertEqual(ast.unparse(kw.value),'(gate_read, *inherited_fds)')
                kw.value.elts=kw.value.elts[:1]
                self.assertTrue(same(node,ast.parse(source).body[0]))
                global FD_REPRODUCTION
                FD_REPRODUCTION=dict(old_child_rejected=True,same_open_child_attested=True,
                    parent_still_exclusive=True,actual_two_child_cleanup_zero=True,
                    original_run_owned_unchanged=True,temporary_local_lock_only=True)
            finally:os.close(fd)

    def test_actual_request_cli_messages_and_stream_parser_with_transport_stubs(self):
        helper=load('prefill_full_request_helper',P.MEASURE)
        lock=load('prefill_full_request_lock',P.LOCK_SOURCE)
        stage=G/'runs/codex-nsr2-diagnostic-runtime-stage-v1/result.json'
        helper.RUNTIME,helper.SERVE,helper.STAGE,helper.STAGE_SHA,helper.LABEL=(
            helper.NSR2,helper.PRODUCTION_SERVE,str(stage),
            'cfc49703f9a4bfe0d09cf9bc25d4b1e570875c6762c76576bdbe28d83bc55c5f',P.LABEL)
        # Controlled API fixture, not a live readback or model receipt.
        info=dict(tp_size=4,pp_size=1,dp_size=1,enable_metrics=True,
            enable_metrics_for_all_schedulers=True,enable_cache_report=True,context_length=131072,
            mem_fraction_static=.75,chunked_prefill_size=1024,max_running_requests=4,
            prefill_decode_interval=0,enable_mixed_chunk=False,disable_overlap_schedule=False,
            disable_radix_cache=False,page_size=64,speculative_algorithm=None,max_total_tokens=131072,
            cuda_graph_config={'prefill':{'backend':'disabled'},'decode':{'backend':'full','bs':[1,2,4]}})
        ids=[17]*115002
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary);(root/'cluster.lock').touch()
            fd=os.open(root/'cluster.lock',os.O_RDWR)
            try:
                fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
                packets=[];fixed_payloads=[]
                for case in ('good','wrong_graph','no_done','missing_ids','fixed_a','fixed_b'):
                    helper.LABEL=P.LABEL if not case.startswith('fixed_') else 'codex-prefill-nonce-'+case.replace('_','-')
                    helper.SEMANTIC_NONCE=P.LABEL if case.startswith('fixed_') else None
                    bench=load('prefill_actual_omp_'+case,helper.FIXTURE/'glm53-session-check.py')
                    queries=[];submissions=[]
                    def get_json(url,timeout=10):
                        queries.append((url,timeout))
                        if url.endswith('/server_info'):
                            value=copy.deepcopy(info)
                            if case=='wrong_graph':value['cuda_graph_config']['decode']['bs']=[1,2,3,4]
                            return value
                        self.assertEqual((url,timeout),('http://192.168.23.25:31041/v1/loads?include=core,spec',5))
                        return {'loads':[dict.fromkeys(helper.IDLE_KEYS,0)]}
                    def transport(request,timeout):
                        self.assertEqual(request.full_url,'http://192.168.23.25:31041/v1/chat/completions')
                        self.assertEqual(timeout,600)
                        payload=json.loads(request.data);submissions.append(payload)
                        self.assertEqual(payload['messages'],helper.original_messages(
                            (helper.FIXTURE/'code115k.txt').read_text(),P.LABEL))
                        self.assertEqual(payload['tools'],bench.TOOLS)
                        self.assertEqual({k:payload[k] for k in ('model','temperature','top_p','reasoning_effort',
                            'max_tokens','stream','tool_choice','n','return_input_ids_in_sglext')},
                            dict(model='glm-5.3-flash',temperature=1.,top_p=.95,reasoning_effort='low',
                                 max_tokens=1024,stream=True,tool_choice='auto',n=1,return_input_ids_in_sglext=True))
                        self.assertEqual(payload['rid'],helper.LABEL+'-cold')
                        self.assertEqual(payload['cache_salt'],helper.LABEL+'-cold-cache')
                        self.assertEqual(payload['stream_options'],{'include_usage':True,'continuous_usage_stats':True})
                        first=dict(choices=[{'delta':{'content':'controlled CPU stream'},'finish_reason':None}],
                            usage={'prompt_tokens':len(ids),'completion_tokens':1})
                        if case!='missing_ids':first['sglext']={'input_ids':ids}
                        last=dict(choices=[{'delta':{},'finish_reason':'stop'}],
                            usage={'prompt_tokens':len(ids),'completion_tokens':2,'prompt_tokens_details':None})
                        raw=b''.join(b'data: '+json.dumps(row).encode()+b'\n\n' for row in (first,last))
                        if case!='no_done':raw+=b'data: [DONE]\n\n'
                        return io.BytesIO(raw)
                    def loader(name,path):
                        if name=='prefill_existing_lock':return lock
                        self.assertEqual((name,path),('prefill_original_omp',helper.FIXTURE/'glm53-session-check.py'))
                        return bench
                    out=root/(case+'.json')
                    argv=P.measurement_argv(root,root)
                    self.assertEqual(argv[3:6],['--request','--campaign-lock-held','--out'])
                    with patch.object(lock,'G',root),patch.object(helper,'load',loader),patch.object(bench,'get_json',get_json),\
                         patch.object(bench.urllib.request,'urlopen',transport),patch.object(sys,'argv',[argv[2],*argv[3:-1],str(out)]),\
                         contextlib.redirect_stdout(io.StringIO()):
                        if case in ('good','fixed_a','fixed_b'):helper.main()
                        else:
                            expected={'wrong_graph':'OBSERVED_EAGER_PREFILL_FULL_DECODE',
                                'no_done':'ORIGINAL_OMP_REQUEST_FAILED','missing_ids':'PROMPT_USAGE_IDS'}[case]
                            with self.assertRaisesRegex(ValueError,expected):helper.main()
                    if case in ('good','fixed_a','fixed_b'):
                        report=json.loads(out.read_bytes())
                        self.assertEqual((report['prompt_tokens'],report['cached_tokens'],report['uncached_tokens']),(115002,0,115002))
                        self.assertEqual(report['finish_reason'],'stop')
                        self.assertEqual(report['page_rounded_prompt_and_output_reserve'],116032)
                        self.assertEqual(report['model_quality'],'UNASSESSED')
                        if case=='good':default_payload=copy.deepcopy(submissions[0])
                        if case.startswith('fixed_'):
                            fixed_payloads.append(copy.deepcopy(submissions[0]))
                    else:self.assertFalse(out.exists())
                    self.assertEqual(len(submissions),0 if case=='wrong_graph' else 1)
                    packets.append(dict(case=case,http_calls=len(submissions),outcome='CPU_EXPECTED'))
                a,b=fixed_payloads
                self.assertNotEqual(a['rid'],b['rid']);self.assertNotEqual(a['cache_salt'],b['cache_salt'])
                semantic=lambda v:{k:x for k,x in v.items() if k not in ('rid','cache_salt')}
                self.assertEqual(semantic(a),semantic(b));self.assertEqual(semantic(a),semantic(default_payload))
                # Actual pinned server rendering method; controlled tokenizer facade,
                # not a claim that the fake stream IDs are model-tokenization evidence.
                serving=Path(helper.NSR2)/'lib/python3.13/site-packages/sglang/srt/entrypoints/openai/serving_chat.py'
                self.assertEqual(P.sha(serving),'047e4391dc87816a62da34392eea9379fcb1f93025e70c3b327de8b596f59b09')
                node=copy.deepcopy(function(serving,'_render_and_encode_chat_template'))
                ns={};exec(compile(ast.fix_missing_locations(ast.Module([
                    ast.ImportFrom(module='__future__',names=[ast.alias(name='annotations')],level=0),node],
                    type_ignores=[])),'actual-NSR2-render-method','exec'),ns)
                inputs=[]
                def apply_chat_template(messages,**kwargs):
                    inputs.append(copy.deepcopy((messages,kwargs)))
                    return json.dumps([messages,kwargs],sort_keys=True,separators=(',',':'))
                tokenizer=NS(apply_chat_template=apply_chat_template,encode=lambda text,**kwargs:list(hashlib.sha256(text.encode()).digest()))
                owner=NS(tokenizer_manager=NS(tokenizer=tokenizer))
                rendered=[ns['_render_and_encode_chat_template'](owner,v['messages'],tools=v['tools'],
                    template_kwargs={'reasoning_effort':v['reasoning_effort']},encode_kwargs={'add_special_tokens':False},
                    use_cache=False) for v in (default_payload,a,b)]
                self.assertEqual(inputs[0],inputs[1]);self.assertEqual(inputs[1],inputs[2])
                self.assertEqual(rendered[0],rendered[1]);self.assertEqual(rendered[1],rendered[2])
                for invalid in ('','contains space','line\nbreak','/path','x'*129,True,7):
                    helper.SEMANTIC_NONCE=invalid
                    with (patch.object(helper,'load',side_effect=AssertionError('no lock or request module')),
                          patch.object(helper,'sha',side_effect=AssertionError('no source/stage reads'))):
                        with self.assertRaisesRegex(ValueError,'INVALID_SEMANTIC_NONCE'):
                            helper.cold_request(root/'invalid.json')
                    self.assertFalse((root/'invalid.json').exists())
                global REQUEST_API_REPRODUCTION
                REQUEST_API_REPRODUCTION=dict(actual_helper_main_and_cold_request=True,
                    actual_OMP_request_and_parse_stream=True,actual_original_messages=True,
                    real_temporary_EX_attestation=True,transport_stubbed=True,cases=packets,
                    semantic_nonce_default_unchanged=True,fresh_labels_same_renderer_arguments=True,
                    rid_and_salt_distinct=True,actual_server_render_method=True,tokenizer_facade_controlled=True,
                    invalid_nonce_refused_before_source_lock_or_HTTP=True,
                    model_or_performance_evidence=False)
            finally:os.close(fd)

    def test_static_chunk_copy_scheduler_readback_and_default_environment(self):
        with tempfile.TemporaryDirectory(prefix='tmp') as temporary:
            root=Path(temporary)
            with patch.object(P,'RUNTIME','/CPU-source-only'),patch.object(P,'SERVE','/CPU-serve-only'):
                default=P.candidate_env('0')
                self.assertEqual(default['GLM_PREFILL_CHUNK'],'1024')
                for chunk in (None,1024,4096):
                    with patch.object(P,'PREFILL_CHUNK',chunk):
                        environment=P.candidate_env('0')
                        self.assertEqual(environment,dict(default,GLM_PREFILL_CHUNK=str(1024 if chunk is None else chunk)))
                        copied=P.bind_helper(root/('helper-'+str(chunk)+'.py'))
                        self.assertEqual(copied.PREFILL_CHUNK,chunk)
                        self.assertEqual(copied.effective_prefill_chunk(),1024 if chunk is None else chunk)
                        value=P.source_plan()
                        self.assertEqual('PREFILL_CHUNK' in value['bindings'],chunk is not None)
                        invocation=ast.parse(P.identity_code(root/'not-executed.json',0)).body[-1].value
                        expected=ast.literal_eval(invocation.args[-1])
                        self.assertEqual('GLM_PREFILL_CHUNK' in expected,chunk is not None)
                        raw=b'\0'.join(k.encode()+b'='+v.encode() for k,v in expected.items())+b'\0PROMETHEUS_MULTIPROC_DIR='+temporary.encode()+b'\0'
                        stat=root.stat();fixed=NS(st_mode=stat.st_mode,st_uid=1000,st_dev=stat.st_dev,st_ino=stat.st_ino)
                        with patch.object(Path,'stat',return_value=fixed):
                            receipt=P.selected_environment(raw,expected)
                            if chunk is not None:
                                self.assertEqual(receipt['GLM_PREFILL_CHUNK']['value_sha256'],hashlib.sha256(str(chunk).encode()).hexdigest())
                                bad=raw.replace(b'GLM_PREFILL_CHUNK='+str(chunk).encode()+b'\0',b'GLM_PREFILL_CHUNK=2048\0')
                                with self.assertRaisesRegex(AssertionError,'FIXED_METRIC_ENVIRONMENT'):P.selected_environment(bad,expected)
                        # Actual copied request CLI uses its sealed header, no new CLI state.
                        argv=P.measurement_argv(root,root)
                        selected=[];stdout=io.StringIO()
                        with patch.object(copied,'cold_request',side_effect=lambda out:selected.append(copied.effective_prefill_chunk()) or {}), \
                             patch.object(sys,'argv',argv[2:]),contextlib.redirect_stdout(stdout):
                            copied.main()
                        self.assertEqual(selected,[1024 if chunk is None else chunk])
                for chunk in (True,False,1024.,4096.,'1024','4096',2048):
                    with patch.object(P,'PREFILL_CHUNK',chunk):
                        with self.assertRaisesRegex(AssertionError,'INVALID_PREFILL_CHUNK'):P.candidate_env('0')
                with patch.object(P,'PREFILL_CHUNK',4096),patch.object(P,'COLLECTION_PLAN','/not-opened.json'), \
                     patch.object(P,'COLLECTION_PLAN_SHA','0'*64),patch.object(P,'sha',side_effect=AssertionError('NO_FILE_READ')):
                    with self.assertRaisesRegex(AssertionError,'ORDINARY_COLLECTION_FIXED_CHUNK'):P.ordinary_plan()
                self.assertEqual(P.ordinary_source_plan()['envelope']['chunk'],1024)
        # A default normalization cannot mask a new cleanup/lifetime edit.
        raw=ast.parse((HERE/'parent.py').read_bytes())
        candidate=next(n for n in raw.body if isinstance(n,ast.FunctionDef) and n.name=='candidate_env')
        wrong=copy.deepcopy(candidate);wrong.body.append(ast.parse('raise RuntimeError("UNREVIEWED")').body[0])
        with self.assertRaisesRegex(AssertionError,'UNREVIEWED_PREFILL_CHUNK_AST_DELTA'):project_prefill_chunk(wrong)
        execute=next(n for n in raw.body if isinstance(n,ast.FunctionDef) and n.name=='execute')
        altered=copy.deepcopy(execute)
        final=next(n for n in altered.body if isinstance(n,ast.Try)).finalbody
        final.append(ast.parse('raise RuntimeError("CLEANUP_CHANGED")').body[0])
        self.assertFalse(same(project_prefill_chunk(execute),project_prefill_chunk(altered)))

    def test_nonce_parent_binding_copy_and_unchanged_cold_body(self):
        helper=load('prefill_nonce_companion',P.MEASURE)
        frozen=G/'runs/codex-prefill-current-nsr2-v3/src/measure.py'
        self.assertEqual(P.sha(frozen),'e8d261bb9513ed9748847e59378bcf5c8636fd93120c4ce15248266aa90cf9aa')
        old=function(frozen,'cold_request');new=copy.deepcopy(function(P.MEASURE,'cold_request'))
        calls=[n for n in ast.walk(new) if isinstance(n,ast.Call) and ast.unparse(n.func)=='original_messages']
        self.assertEqual(len(calls),1);self.assertEqual(ast.unparse(calls[0].args[1]),'effective_nonce()')
        calls[0].args[1]=ast.Name(id='LABEL',ctx=ast.Load())
        self.assertTrue(same(old,new))
        stage=G/'runs/codex-nsr2-diagnostic-runtime-stage-v1/result.json'
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary)
            with (patch.object(P,'G',root),patch.object(P,'RUNTIME',helper.NSR2),
                  patch.object(P,'SERVE',helper.PRODUCTION_SERVE),patch.object(P,'STAGE',str(stage)),
                  patch.object(P,'STAGE_SHA','cfc49703f9a4bfe0d09cf9bc25d4b1e570875c6762c76576bdbe28d83bc55c5f'),
                  patch.object(P,'LABEL','codex-prefill-new-nonce-control')):
                for index,nonce in enumerate((None,'codex-prefill-current-nsr2-v3')):
                    with patch.object(P,'SEMANTIC_NONCE',nonce):
                        live=P.binding();copied=P.bind_helper(root/('measure-'+str(index)+'.py'))
                        for actual in (live,copied):
                            self.assertEqual(actual.SEMANTIC_NONCE,nonce)
                            self.assertEqual(actual.effective_nonce(),P.LABEL if nonce is None else nonce)
                            self.assertEqual(actual.plan()['bindings']['SEMANTIC_NONCE'],nonce)
                        value=P.local_plan()['source_plan']
                        self.assertEqual(value['effective_semantic_nonce'],live.effective_nonce())
                with patch.object(P,'SEMANTIC_NONCE','bad nonce'):
                    with self.assertRaisesRegex(ValueError,'INVALID_SEMANTIC_NONCE'):P.binding()
                self.assertFalse((root/'runs').exists())

    def test_optional_wmma_same_environment_copy_and_actual_scheduler_guard(self):
        helper=load('prefill_wmma_parent_companion',P.MEASURE)
        runtime='/nix/store/CPU-source-only-common-nsr2-0016';serve='/nix/store/CPU-source-only-rebased-serve'
        base_environment=None
        with patch.object(P,'RUNTIME',runtime),patch.object(P,'SERVE',serve), tempfile.TemporaryDirectory(prefix='tmp') as tmp:
            for flag in (None,'0','1'):
                with patch.object(P,'MOE_WMMA',flag):
                    env=P.candidate_env('0')
                    if flag is None:base_environment=env;self.assertNotIn('SGLANG_GLM53_MOE_WMMA',env)
                    else:
                        tuning={k:v for k,v in env.items() if k.startswith('SGLANG_GLM53_MOE_WMMA')}
                        self.assertEqual(len(tuning),7);self.assertEqual(tuning.pop('SGLANG_GLM53_MOE_WMMA'),flag)
                        self.assertEqual(tuning,dict(SGLANG_GLM53_MOE_WMMA_BLOCK_M='auto',SGLANG_GLM53_MOE_WMMA_BLOCK_N='0',
                            SGLANG_GLM53_MOE_WMMA_WARPS='0',SGLANG_GLM53_MOE_WMMA_BLOCK_K='0',
                            SGLANG_GLM53_MOE_WMMA_GROUP_M='8',SGLANG_GLM53_MOE_WMMA_STAGES='1'))
                        self.assertEqual({k:v for k,v in env.items() if not k.startswith('SGLANG_GLM53_MOE_WMMA')},base_environment)
                        argv=P.launch_argv(Path('/CPU-only'),env)
                        self.assertIn('SGLANG_GLM53_MOE_WMMA='+flag,argv)
                    copied=P.bind_helper(Path(tmp)/('helper-'+str(flag)+'.py'))
                    self.assertEqual(copied.MOE_WMMA,flag)
                    self.assertEqual('MOE_WMMA' in copied.plan()['bindings'],flag is not None)
                    code=P.identity_code(Path(tmp)/'unexecuted.json',0)
                    invocation=ast.parse(code).body[-1].value
                    expected=ast.literal_eval(invocation.args[-1])
                    self.assertEqual(expected,{k:v for k,v in env.items() if k in
                        ('GLM_RUNTIME','SGLANG_ENABLE_METRICS_DEVICE_TIMER','SPT_NOENV') or k.startswith('SGLANG_GLM53_MOE_WMMA')})
                    raw=b'\0'.join(k.encode()+b'='+v.encode() for k,v in expected.items())+b'\0PROMETHEUS_MULTIPROC_DIR='+tmp.encode()+b'\0'
                    stat=Path(tmp).stat()
                    fixed=NS(st_mode=stat.st_mode,st_uid=1000,st_dev=stat.st_dev,st_ino=stat.st_ino)
                    with patch.object(Path,'stat',return_value=fixed):
                        result=P.selected_environment(raw,expected)
                        for k,v in expected.items():self.assertEqual(result[k]['value_sha256'],hashlib.sha256(v.encode()).hexdigest())
                        if flag is not None:
                            for k in ('SGLANG_GLM53_MOE_WMMA','SGLANG_GLM53_MOE_WMMA_BLOCK_K'):
                                bad=raw.replace(k.encode()+b'='+expected[k].encode()+b'\0',k.encode()+b'=bad\0')
                                with self.assertRaisesRegex(AssertionError,'FIXED_METRIC_ENVIRONMENT'):P.selected_environment(bad,expected)
            for flag in (True,0,'true'):
                with patch.object(P,'MOE_WMMA',flag):
                    with self.assertRaisesRegex(AssertionError,'INVALID_MOE_WMMA_FLAG'):P.candidate_env('0')
        # Option defaults and the request ownership body remain historical;
        # the separately exercised development lifecycle leaves services as-is.
        previous=subprocess.check_output(['git','show','5ec77397fdfc95f1da718e5a6548c98126bebaa1:'+
            'lib/bench/experiments/glm53-prefill-measurement-parent-v1/parent.py'],cwd=HERE)
        prior=next(n for n in ast.parse(previous).body if isinstance(n,ast.FunctionDef) and n.name=='execute')
        old_env=next(n for n in ast.parse(previous).body if isinstance(n,ast.FunctionDef) and n.name=='candidate_env')
        namespace={'RUNTIME':runtime,'SERVE':serve}
        exec(compile(ast.Module([old_env],type_ignores=[]),'immutable-pre-WMMA-environment','exec'),namespace)
        self.assertEqual(namespace['candidate_env']('0'),base_environment)
        self.assertTrue(same(function(HERE/'parent.py','request_owned'),next(n for n in ast.parse(previous).body
            if isinstance(n,ast.FunctionDef) and n.name=='request_owned')))

    def test_optional_mhc_parent_copy_readback_and_default_control_invariants(self):
        with patch.object(P,'RUNTIME','/CPU-only-common-runtime'),patch.object(P,'SERVE','/CPU-only-common-serve'), \
             patch.object(P,'MOE_WMMA','1'),tempfile.TemporaryDirectory(prefix='tmp') as tmp:
            baseline=P.candidate_env('0')
            for flag in ('0','1'):
                with patch.object(P,'MHC_PREFILL',flag):
                    environment=P.candidate_env('0')
                    self.assertEqual({k:v for k,v in environment.items() if not k.startswith('SGLANG_GLM53_MHC_')},baseline)
                    self.assertEqual(environment['SGLANG_GLM53_MHC_PREFILL'],flag)
                    self.assertEqual(environment['SGLANG_GLM53_MHC_TILES'],'32,32,64,4')
                    self.assertIn('SGLANG_GLM53_MHC_PREFILL='+flag,P.launch_argv(Path('/CPU-only'),environment))
                    copied=P.bind_helper(Path(tmp)/('mhc-'+flag+'.py'))
                    self.assertEqual(copied.MHC_PREFILL,flag)
                    self.assertEqual(copied.plan()['bindings']['MHC_PREFILL'],flag)
                    self.assertEqual(copied.plan()['bindings']['MOE_WMMA'],'1')
                    invocation=ast.parse(P.identity_code(Path(tmp)/'not-executed.json',0)).body[-1].value
                    expected=ast.literal_eval(invocation.args[-1])
                    self.assertEqual(expected['SGLANG_GLM53_MHC_PREFILL'],flag)
                    self.assertEqual(expected['SGLANG_GLM53_MHC_TILES'],'32,32,64,4')
                    raw=b'\0'.join(k.encode()+b'='+v.encode() for k,v in expected.items())+b'\0PROMETHEUS_MULTIPROC_DIR='+tmp.encode()+b'\0'
                    stat=Path(tmp).stat();fixed=NS(st_mode=stat.st_mode,st_uid=1000,st_dev=stat.st_dev,st_ino=stat.st_ino)
                    with patch.object(Path,'stat',return_value=fixed):
                        selected=P.selected_environment(raw,expected)
                        for key in ('SGLANG_GLM53_MHC_PREFILL','SGLANG_GLM53_MHC_TILES'):
                            self.assertEqual(selected[key]['value_sha256'],hashlib.sha256(expected[key].encode()).hexdigest())
                            bad=raw.replace(key.encode()+b'='+expected[key].encode()+b'\0',key.encode()+b'=wrong\0')
                            with self.assertRaisesRegex(AssertionError,'FIXED_METRIC_ENVIRONMENT'):P.selected_environment(bad,expected)
                        wrong=dict(expected,SGLANG_GLM53_MOE_WMMA='0')
                        with self.assertRaises(AssertionError):P.selected_environment(raw,wrong)
                        wrong=dict(expected,SGLANG_GLM53_MHC_TILES='32,32,128,4')
                        with self.assertRaises(AssertionError):P.selected_environment(raw,wrong)
            for flag in (False,0,'2'):
                with patch.object(P,'MHC_PREFILL',flag):
                    with self.assertRaisesRegex(AssertionError,'INVALID_MHC_PREFILL_FLAG'):P.candidate_env('0')
            with patch.object(P,'MHC_PREFILL','0'),patch.object(P,'MOE_WMMA','0'):
                with self.assertRaisesRegex(AssertionError,'MHC_PREFILL_REQUIRES_MOE_WMMA1'):P.candidate_env('0')
        commit='bd3e191ee7e839fa2b0cec80db9bc7d04c7b0cb0'
        old_parent=subprocess.check_output(['git','show',commit+':lib/bench/experiments/glm53-prefill-measurement-parent-v1/parent.py'],cwd=HERE)
        old_helper=subprocess.check_output(['git','show',commit+':lib/bench/experiments/glm53-prefill-measurement-v1/measure.py'],cwd=HERE)
        helper=load('mhc_default_control_companion',P.MEASURE)
        current_parent=ast.parse((HERE/'parent.py').read_bytes());prior_parent=ast.parse(old_parent)
        allowed={'candidate_env','selected_environment','source_plan','binding','bind_helper','identity_code','local_plan','execute'}
        for old in (n for n in prior_parent.body if isinstance(n,ast.FunctionDef) and n.name not in allowed):
            self.assertTrue(same(old,project_real_omp(next(n for n in current_parent.body if isinstance(n,ast.FunctionDef) and n.name==old.name))),old.name)
        prior_helper=ast.parse(old_helper)
        for old in (n for n in prior_helper.body if isinstance(n,ast.FunctionDef) and n.name not in {'plan','wmma_scope'}):
            self.assertTrue(same(old,project_real_omp(project_source_scope(function(P.MEASURE,old.name)))),old.name)
        # Compare old default views against its real immutable plan bytes,
        # never the extended mutable plan reinterpreted as historical output.
        with tempfile.TemporaryDirectory(prefix='immutable-mhc-default-CPU-') as tmp:
            old_plan=subprocess.check_output(['git','show',commit+':lib/bench/experiments/glm53-prefill-measurement-v1/source-plan.json'],cwd=HERE)
            (Path(tmp)/'source-plan.json').write_bytes(old_plan)
            old={'__file__':str(Path(tmp)/'measure.py'),'__name__':'immutable_mhc_default'}
            exec(compile(old_helper,'immutable-bd3-helper','exec'),old)
            self.assertEqual(helper.plan(),old['plan']())
            a=io.StringIO();b=io.StringIO()
            with patch.object(sys,'argv',['measure.py']),contextlib.redirect_stdout(a):old['main']()
            with patch.object(sys,'argv',['measure.py']),contextlib.redirect_stdout(b):helper.main()
            self.assertEqual(a.getvalue(),b.getvalue())

    def test_unbound_before_lock_or_owned_work(self):
        p=P.local_plan()
        self.assertTrue(p['binding_pending'])
        self.assertEqual(p['root_bindings'],dict.fromkeys(('runtime','serve','scope_attestation','scope_sha256')))
        with patch.object(P,'module',side_effect=AssertionError('no lock/dependency load')):
            with self.assertRaisesRegex(AssertionError,'PREFILL_ROOT_SCOPE_UNBOUND'):
                P.execute(NS(label=P.LABEL,adaptive='0'))
        def need(ok,code):
            if not ok:raise ValueError(code)
        with patch.object(S.os,'open',side_effect=AssertionError('no lease open')):
            with self.assertRaisesRegex(ValueError,'PREFILL_ROOT_PARENT_PIN_UNBOUND'):
                S.run(NS(need=need))
        helper=load('prefill_source_helper',P.MEASURE)
        with patch.object(P,'RUNTIME',helper.NSR2),patch.object(P,'SERVE',helper.PRODUCTION_SERVE):
            env=P.candidate_env('0')
            self.assertEqual(env['SGLANG_ENABLE_METRICS_DEVICE_TIMER'],'1')
            self.assertEqual(env['SPT_NOENV'],'1')
            self.assertEqual(env['GLM_MAX_TOTAL_TOKENS'],'131072')
            self.assertEqual(env['GLM_MEMORY_FRACTION'],'0.75')
            self.assertEqual(set(k for k in env if k.startswith('SGLANG_')),{'SGLANG_ENABLE_METRICS_DEVICE_TIMER'})
            self.assertTrue(all(flag in env['GLM_EXTRA_ARGS'].split() for flag in helper.FLAGS))
            self.assertIn('--prefill-decode-interval 0',env['GLM_EXTRA_ARGS'])
            self.assertNotIn('GLM_PM4',env)  # y217 selects its own original bootstrap/default.
            argv=P.launch_argv(Path('/source-only'),env)
            self.assertIn('SGLANG_ENABLE_METRICS_DEVICE_TIMER=1',argv)
            self.assertIn('SPT_NOENV=1',argv)

    def test_actual_scheduler_title_proc_environment(self):
        runtime=Path('/nix/store/nsr2b0ff9ddc2zsgkgj0pyrf8i4jmz68-sglang-rocm-gfx1151-0.5.20')
        scheduler=runtime/'lib/python3.13/site-packages/sglang/srt/managers/scheduler.py'
        statements=[n for n in ast.walk(ast.parse(scheduler.read_bytes())) if isinstance(n,ast.Expr)
                    and isinstance(n.value,ast.Call) and ast.unparse(n.value.func)=='setproctitle.setproctitle']
        self.assertEqual(len(statements),1)
        statement=ast.unparse(statements[0])
        old_parent=G/'codex/prefill-current-nsr2-source-v1/parent.py'
        self.assertEqual(P.sha(old_parent),'ebfb7c241a1226687b6dada9178858e554b574066446105cd730a501e9437591')
        title_site='/nix/store/vmx4r7fhxxffw7iixr85s13rvvh1zabs-python3.13-setproctitle-1.3.7/lib/python3.13/site-packages'
        py='/nix/store/wj1f56qky4pmjc7l0r6b6l7whnnw7hp6-python3-3.13.15/bin/python3.13'
        with tempfile.TemporaryDirectory() as prom:
            expected={'GLM_RUNTIME':str(runtime),'SGLANG_ENABLE_METRICS_DEVICE_TIMER':'1','SPT_NOENV':'1'}
            # Restricted child environment contains only these controlled values.
            # The real installed C extension changes only this harmless child.
            code='''import sys,os,json,importlib.util
from pathlib import Path
sys.dont_write_bytecode=True
sys.path.insert(0, TITLE_SITE)
import setproctitle
before=Path('/proc/self/environ').read_bytes()
prefix=' TP0'
STATEMENT
after=Path('/proc/self/environ').read_bytes()
protected=os.environ.get('SPT_NOENV')=='1'
spec=importlib.util.spec_from_file_location('actual_source_guard', PARENT if protected else OLD_PARENT)
p=importlib.util.module_from_spec(spec);spec.loader.exec_module(p)
expected=EXPECTED
if not protected:expected.pop('SPT_NOENV')
def matches(raw,key,value):return (key+'='+value).encode() in raw.split(b'\\0')
try:
 p.selected_environment(after,expected);guard='PASS'
except AssertionError as error:
 guard=str(error)
print(json.dumps(dict(before_fixed=all(matches(before,k,v) for k,v in expected.items() if k!='SPT_NOENV'),
 python_fixed=all(os.environ.get(k)==v for k,v in expected.items() if k!='SPT_NOENV'),
 proc_fixed=all(matches(after,k,v) for k,v in expected.items() if k!='SPT_NOENV'),
 guard=guard,title=Path('/proc/self/cmdline').read_bytes().split(b'\\0')[0].decode(),
 torch_or_triton_loaded='torch' in sys.modules or 'triton' in sys.modules)))
'''.replace('TITLE_SITE',repr(title_site)).replace('STATEMENT',statement).replace('OLD_PARENT',repr(str(old_parent))).replace('PARENT',repr(str(HERE/'parent.py'))).replace('EXPECTED',repr(expected))
            results=[]
            for protect in (False,True):
                env={'GLM_RUNTIME':str(runtime),'SGLANG_ENABLE_METRICS_DEVICE_TIMER':'1',
                     'PROMETHEUS_MULTIPROC_DIR':prom}
                if protect:env['SPT_NOENV']='1'
                r=subprocess.run([py,'-B','-S','-c',code],env=env,text=True,capture_output=True,timeout=15,check=True)
                results.append(json.loads(r.stdout))
            bad,good=results
            self.assertTrue(all(r['before_fixed'] and r['python_fixed'] for r in results))
            self.assertFalse(bad['proc_fixed']);self.assertEqual(bad['guard'],'FIXED_METRIC_ENVIRONMENT')
            self.assertTrue(good['proc_fixed']);self.assertEqual(good['guard'],'PASS')
            self.assertTrue(all(r['title']=='sglang::scheduler_TP0' and not r['torch_or_triton_loaded'] for r in results))
            global TITLE_REPRODUCTION
            TITLE_REPRODUCTION=results

    def test_original_ownership_and_outer_cleanup_ast(self):
        self.assertEqual(P.sha(ORIGINAL_PARENT),'0f8e5ebaf6c7a2ca33287a909f744fc764fc5bd8487e6fea6b172218a6e2398c')
        self.assertEqual(P.sha(ORIGINAL_OUTER),'5086976ff77f2c30d4f04b32b026ff1a443b50087b113f4c5c2ccff2c2d9579f')
        for name in ('sha','module','launch_argv','run','interrupted'):
            self.assertTrue(same(function(ORIGINAL_PARENT,name),function(HERE/'parent.py',name)),name)
        old_outer=function(ORIGINAL_OUTER,'run')
        new_outer=function(HERE/'supervisor.py','run')
        self.assertTrue(same(function(ORIGINAL_OUTER,'helper'),function(HERE/'supervisor.py','helper')))
        self.assertTrue(same(ast.Module(next(n for n in old_outer.body if isinstance(n,ast.Try) and n.finalbody).finalbody,type_ignores=[]),
                             ast.Module(next(n for n in new_outer.body if isinstance(n,ast.Try) and n.finalbody).finalbody,type_ignores=[])))
        self.assertNotIn('graph-window', (HERE/'parent.py').read_text())
        self.assertNotIn('harvest(', (HERE/'parent.py').read_text())

    def test_ordinary_plan_refusals_and_default_cold_invariants(self):
        frozen='bfb19a7e9c6b42b030663c578f286718f6e275a3'
        previous=subprocess.check_output(['git','show',frozen+':'+
            'lib/bench/experiments/glm53-prefill-measurement-parent-v1/parent.py'],cwd=HERE)
        self.assertEqual(hashlib.sha256(previous).hexdigest(),'fb7b9557999168afcf2fdaef8f2057af2f439fe1a8f2bcea6c6f6030b5ddacff')
        old=NS();namespace={'__file__':str(HERE/'parent.py'),'__name__':'immutable_prefill_source'}
        exec(compile(previous,'immutable-prefill-source','exec'),namespace)
        original=next(n for n in ast.parse(previous).body if isinstance(n,ast.FunctionDef) and n.name=='execute')
        for name in ('candidate_env','request_owned','selected_environment','identity_code'):
            historical=next(n for n in ast.parse(previous).body if isinstance(n,ast.FunctionDef) and n.name==name)
            current=function(HERE/'parent.py',name)
            if name=='request_owned':
                self.assertTrue(same(historical,current),name)
            else:
                # These three contain the already reviewed optional mHC scope.
                # Preserve its exact frozen pre-OMP body; the mHC control above
                # still tests inactive defaults and positive/malformed flags.
                self.assertTrue(same(pre_omp_function('parent',name),current),name)
        # Historical plan expression, supplied the current helper's default source
        # plan. Its original helper pin is preserved, not presented as current.
        self.assertEqual(namespace['MEASURE_SHA'],'4637acc3bdb9b264c673d25620a8bbbeda327886a3f67ecad4f3f3a4c2be1cef')
        namespace['source_plan']=P.source_plan
        # Plan metadata must name the current pinned helper plan, rather than
        # relabel the immutable historical plan SHA as today's source bytes.
        namespace['SOURCE_PLAN_SHA']=P.SOURCE_PLAN_SHA
        a=namespace['local_plan']();b=P.local_plan()
        for row in (a,b):
            row.pop('source_sha256');row.pop('helper_sha256')
            row['primary_bounds_seconds'].pop('removal',None);row['primary_bounds_seconds'].pop('restoration',None)
        self.assertEqual(a,b)
        self.assertEqual(P.sha(P.MEASURE),P.MEASURE_SHA)
        old_plan=subprocess.check_output(['git','show',frozen+':'+
            'lib/bench/experiments/glm53-prefill-measurement-v1/source-plan.json'],cwd=HERE)
        self.assertEqual(hashlib.sha256(old_plan).hexdigest(),'d10981413edfc6228f7afb5e374943558e22ba008021bfb3982bade0446a0dc2')
        current_plan=json.loads(P.SOURCE_PLAN.read_bytes())
        current_plan.pop('optional_mhc_prefill');current_plan.pop('optional_real_omp')
        current_plan.pop('optional_direct_package')
        self.assertEqual(current_plan,json.loads(old_plan))
        self.assertEqual(P.sha(P.SOURCE_PLAN),P.SOURCE_PLAN_SHA)
        original_template=P.ordinary_source_plan()
        template=historical_ordinary_fixture()
        with tempfile.TemporaryDirectory() as temporary:
            path=Path(temporary)/'plan.json';path.write_text(json.dumps(original_template))
            # The mutable working source must never be presented as historical ecb6.
            self.assertNotEqual(P.sha(Path(original_template['source_refs']['envelope_view']['path'])),
                                original_template['source_refs']['envelope_view']['sha256'])
            with patch.object(P,'COLLECTION_PLAN',path),patch.object(P,'COLLECTION_PLAN_SHA',P.sha(path)):
                with self.assertRaisesRegex(AssertionError,'ORDINARY_SOURCE_OR_FIXTURE_CHANGED'):P.ordinary_plan()
            path.write_text(json.dumps(template))
            pin=P.sha(path)
            with patch.object(P,'COLLECTION_PLAN',path),patch.object(P,'COLLECTION_PLAN_SHA',pin), \
                 patch.object(P,'ordinary_source_plan',return_value=template):
                self.assertEqual(P.ordinary_plan(),template)
                self.assertTrue(P.local_plan()['binding_pending'])
                with patch.object(P,'RUNTIME','/nix/store/wrong-runtime'):
                    with self.assertRaisesRegex(AssertionError,'ORIGINAL_ORDINARY_NSR2_REQUIRED'):P.ordinary_plan()
                with patch.object(P,'MOE_WMMA','0'):
                    with self.assertRaisesRegex(AssertionError,'ORIGINAL_ORDINARY_NSR2_REQUIRED'):P.ordinary_plan()
                with patch.object(P,'COLLECTION_PLAN_SHA','0'*64):
                    with self.assertRaisesRegex(AssertionError,'ORDINARY_PLAN_PIN'):P.ordinary_plan()
                with patch.object(P,'module',side_effect=AssertionError('NO_ACTION_BEFORE_ROOT_BINDINGS')):
                    with self.assertRaisesRegex(AssertionError,'PREFILL_ROOT_SCOPE_UNBOUND'):P.binding()
                for change in (lambda v:v['envelope'].update(pool=196608),
                               lambda v:v['envelope'].update(tp=True),
                               lambda v:v['fixtures']['scores'].update(sha256='0'*64),
                               lambda v:v.update(warm_prefixes=False)):
                    bad=copy.deepcopy(template);change(bad);path.write_text(json.dumps(bad))
                    with patch.object(P,'COLLECTION_PLAN_SHA',P.sha(path)):
                        with self.assertRaisesRegex(AssertionError,'ORDINARY_SOURCE_PLAN_CHANGED'):P.ordinary_plan()
            with patch.object(P,'COLLECTION_PLAN',path),patch.object(P,'COLLECTION_PLAN_SHA',None):
                with self.assertRaisesRegex(AssertionError,'ORDINARY_PLAN_ALL_OR_NONE'):P.ordinary_plan()

    def test_ordinary_execute_child_cli_preserves_cli_only_plan(self):
        template=historical_ordinary_fixture()
        loops=[node for node in ast.walk(function(HERE/'parent.py','execute')) if isinstance(node,ast.For)
               and isinstance(node.target,ast.Name) and node.target.id=='kind'
               and ast.literal_eval(node.iter)==('scores','full')]
        self.assertEqual(len(loops),1)
        captured=[]
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary);out=root/'runs'/'codex-prefill-ordinary-cli-cpu-only';out.mkdir(parents=True)
            plan=root/'plan.json';plan.write_text(json.dumps(template));pin=P.sha(plan)
            copied=out/'parent-arm.py';copied.write_bytes((HERE/'parent.py').read_bytes())
            self.assertEqual(P.sha(copied),P.sha(HERE/'parent.py'))
            stage=G/'runs/codex-nsr2-diagnostic-runtime-stage-v1/result.json'
            def invoke(base,argv,log,timeout,ownership,lock_receipt):
                self.assertEqual(timeout,300)
                self.assertEqual(argv[:3],[P.PYTHON,'-B',str(copied)])
                child=load('ordinary_cli_copied_'+str(len(captured)),copied)
                self.assertIsNone(child.COLLECTION_PLAN);self.assertIsNone(child.COLLECTION_PLAN_SHA)
                actual_module=child.module;seen=[]
                def module(name,path):
                    if name=='original_ordinary_inherited_lock':
                        self.assertEqual(child.ordinary_plan(),template)
                        self.assertEqual(child.COLLECTION_PLAN,str(plan));self.assertEqual(child.COLLECTION_PLAN_SHA,pin)
                        seen.append('source-plan-accepted-before-EX')
                        return NS(lock_attested=lambda:(_ for _ in ()).throw(RuntimeError('CPU_EX_BOUNDARY')))
                    return actual_module(name,path)
                with patch.object(child,'RUNTIME',template['runtime']),patch.object(child,'SERVE',template['serve']), \
                     patch.object(child,'STAGE',str(stage)), \
                     patch.object(child,'STAGE_SHA','cfc49703f9a4bfe0d09cf9bc25d4b1e570875c6762c76576bdbe28d83bc55c5f'), \
                     patch.object(child,'LABEL',out.name),patch.object(child,'module',module), \
                     patch.object(child,'ordinary_source_plan',return_value=template), \
                     patch.object(child,'ordinary_modules',side_effect=AssertionError('NO_HTTP_OR_COLLECTION')):
                    # The old argv ends at --out: the copied source's unset plan refuses before EX/HTTP.
                    old=argv[:argv.index('--ordinary-seal-plan')]
                    with patch.object(sys,'argv',old[2:]):
                        with self.assertRaisesRegex(AssertionError,'ORIGINAL_ORDINARY_NSR2_REQUIRED'):child.main()
                    self.assertEqual(seen,[])
                    with patch.object(sys,'argv',argv[2:]):
                        with self.assertRaisesRegex(RuntimeError,'CPU_EX_BOUNDARY'):child.main()
                self.assertEqual(seen,['source-plan-accepted-before-EX'])
                self.assertFalse((out/('ordinary-'+argv[argv.index('--collect-ordinary')+1]+'.json')).exists())
                captured.append(argv[argv.index('--collect-ordinary')+1])
            namespace=dict(P.__dict__,out=out,COLLECTION_PLAN=str(plan),COLLECTION_PLAN_SHA=pin,
                           base=NS(),ownership=NS(),lock_receipt={},request_owned=invoke)
            with patch.object(subprocess,'Popen',side_effect=AssertionError('NO_CHILD')):
                exec(compile(ast.Module([copy.deepcopy(loops[0])],type_ignores=[]),
                             'actual-execute-collection-loop','exec'),namespace)
            self.assertEqual(captured,['scores','full'])
        global ORDINARY_CLI_FORWARDING
        ORDINARY_CLI_FORWARDING=dict(actual_execute_loop=True,byte_identical_copied_source=True,
            copied_source_plan_constants_initially_None=True,old_missing_pair_refused_before_EX=True,
            CLI_plan_accepted_for_both_phases_before_EX=True,EX_HTTP_and_children_not_executed=True)

    def test_ordinary_child_actual_collect_and_seal_with_fake_transport(self):
        import math
        template=historical_ordinary_fixture();source_modules=P.ordinary_modules;actual_module=P.module
        observed=[];receipt=dict(inherited_fd=4,device=41,inode=1,
            same_open_description_exclusive=True,separate_shared_open_blocked=True)
        secret='SECRET_TRANSPORT_TEXT_NOT_TO_PERSIST'
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary);label='codex-prefill-ordinary-cpu-only';out=root/'runs'/label;out.mkdir(parents=True)
            plan=root/'plan.json';plan.write_text(json.dumps(template));(out/'caller-lock.json').write_text(json.dumps(receipt))
            stage=G/'runs/codex-nsr2-diagnostic-runtime-stage-v1/result.json'
            def load(name,path):
                if name=='original_ordinary_inherited_lock':
                    def attested():observed.append('EX-attested');return dict(receipt)
                    lock=actual_module(name,path);lock.lock_attested=attested
                    queries=[];clock={'now':0.0}
                    def published(url,timeout):
                        self.assertIn('EX-attested',observed)
                        self.assertEqual(url,'http://strix-3:31041/v1/loads?include=core,spec')
                        self.assertGreater(timeout,0);self.assertLessEqual(timeout,5)
                        row=dict.fromkeys(('num_running_reqs','num_waiting_reqs','num_waiting_uncached_tokens',
                            'num_used_tokens','num_total_tokens','num_active_tokens','num_prealloc_ready_tokens'),0)
                        if len(queries)==1:
                            self.assertTrue(any(u.endswith('/generate') for u in seen_http))
                            row.update(num_running_reqs=1,num_used_tokens=4224,num_total_tokens=4224,num_active_tokens=4224)
                        if len(queries)==2:
                            queries.append(None);raise OSError(secret)
                        queries.append(row)
                        return io.BytesIO(json.dumps({'loads':[row]}).encode())
                    lock.urllib=NS(request=NS(urlopen=published))
                    lock.time=NS(monotonic=lambda:clock['now'],sleep=lambda seconds:clock.update(now=clock['now']+seconds))
                    return lock
                return actual_module(name,path)
            vocab=154880;lp=-math.log(vocab);vector=[[lp,i] for i in range(vocab)]
            expected_groups=[];seen_http=[]
            def sources(value):
                checker,bridge,adapter=source_modules(value)
                info=copy.deepcopy(adapter.CURRENT_QUALITY_SERVER)
                info['internal_states']=[{'prefill_decode_interval':0}]
                def http(url,body=None,timeout=120):
                    self.assertIn('EX-attested',observed);seen_http.append(url)
                    if url.endswith('/server_info'):return info
                    if '/loads?' in url or '/loads' in url:
                        return {'loads':[dict.fromkeys(('num_running_reqs','num_waiting_reqs','num_waiting_uncached_tokens',
                            'num_used_tokens','num_total_tokens','num_active_tokens','num_prealloc_ready_tokens'),0)]}
                    self.assertEqual(url,'http://192.168.23.25:31041/generate')
                    self.assertNotIn('custom_params',body['sampling_params']);self.assertNotIn('rid',body);self.assertNotIn('cache_salt',body)
                    count=body['sampling_params']['max_new_tokens'];ids=[0]*count
                    meta=dict(prompt_tokens=len(body['input_ids']),completion_tokens=count,cached_tokens=0,finish_reason='length',
                        output_token_logprobs=[[lp,0]]*count,output_top_logprobs=[[[lp,0],[lp,1],[lp,2]]]*count)
                    if 'token_ids_logprob' in body:
                        self.assertEqual(body['token_ids_logprob'],list(range(vocab)))
                        meta['output_token_ids_logprobs']=[vector]*count
                    return dict(output_ids=ids,meta_info=meta)
                checker.http_json=http
                real_collect=checker.collect
                def collect(args):
                    expected_groups.append([len(g) for g in json.loads(args.fixtures.read_bytes())['groups']])
                    self.assertTrue(args.warm_prefixes);self.assertFalse(args.expect_spec)
                    return real_collect(args)
                checker.collect=collect
                return checker,bridge,adapter
            with patch.object(P,'G',root),patch.object(P,'LABEL',label),patch.object(P,'RUNTIME',template['runtime']), \
                 patch.object(P,'SERVE',template['serve']),patch.object(P,'STAGE',str(stage)), \
                 patch.object(P,'STAGE_SHA','cfc49703f9a4bfe0d09cf9bc25d4b1e570875c6762c76576bdbe28d83bc55c5f'), \
                 patch.object(P,'COLLECTION_PLAN',plan),patch.object(P,'COLLECTION_PLAN_SHA',P.sha(plan)), \
                 patch.object(P,'ordinary_source_plan',return_value=template),patch.object(P,'module',load), \
                 patch.object(P,'ordinary_modules',sources),patch.object(subprocess,'Popen',side_effect=AssertionError('NO_CHILD')):
                for kind in ('scores','full'):
                    with patch.object(sys,'argv',['parent.py','--collect-ordinary',kind,'--campaign-lock-held',
                        '--out',str(out/('ordinary-'+kind+'.json'))]),contextlib.redirect_stdout(io.StringIO()):
                        self.assertEqual(P.main(),0)
                self.assertEqual(expected_groups,[[1,1,4,4],[1,1,4]])
                for kind in ('scores','full'):
                    samples=out/('ordinary-'+kind+'-strict_idle_after-idle.samples.jsonl')
                    rows=[json.loads(line) for line in samples.read_text().splitlines()]
                    self.assertEqual([row['passed'] for row in rows],[False,False,True])
                    raw=[json.loads((out/row['raw_file']).read_bytes()) for row in rows if row['raw_file'] is not None]
                    self.assertEqual(raw[0]['loads'][0]['num_active_tokens'],4224)
                    self.assertTrue(all(type(v) is int and v==0 for v in raw[1]['loads'][0].values()))
                    self.assertIsNone(rows[1]['raw_file']);self.assertEqual(rows[1]['error']['type'],'OSError')
                    self.assertEqual(rows[1]['error']['message_sha256'],hashlib.sha256(secret.encode()).hexdigest())
                    self.assertNotIn(secret,samples.read_text())
                    self.assertTrue(all(type(row['attempt']) is int and type(row['monotonic']) is float for row in rows))
                self.assertEqual(sum(u.endswith('/generate') for u in seen_http),24)
                seal=P.ordinary_seal(out)
                self.assertEqual(seal['status'],'COMPLETE_ORIGINAL_NSR2_ORDINARY_TOKEN_SEAL')
                self.assertFalse(seal['numerical_quality_or_performance_qualified'])
                (out/'ordinary-token-seal.json').write_text(json.dumps(seal))
                fields=P.ordinary_completion(out)
                self.assertNotIn('metrics_sha256',fields);self.assertNotIn('request_sha256',fields)
                self.assertTrue(fields['original_unforced_token_seal_only'])
                self.assertEqual(fields['ordinary_scores_sha256'],P.sha(out/'ordinary-scores.json'))
                self.assertFalse((out/'cold.json').exists());self.assertFalse((out/'prefill-metrics.json').exists())
                score_path=out/'ordinary-scores.json';raw=score_path.read_bytes();value=json.loads(raw)
                value['groups'][2].reverse();score_path.write_text(json.dumps(value))
                with self.assertRaisesRegex(RuntimeError,'Reordered or duplicate normal label'):P.ordinary_seal(out)
                score_path.write_bytes(raw)
                value=json.loads(raw);value['groups'][0][0]['output_logprobs'][0]=float('nan');score_path.write_text(json.dumps(value))
                with self.assertRaises(RuntimeError):P.ordinary_seal(out)
                score_path.write_bytes(raw)
                original_load=load
                def reject_lock(name,path):
                    if name=='original_ordinary_inherited_lock':return NS(lock_attested=lambda:(_ for _ in ()).throw(RuntimeError('EX_REQUIRED')))
                    return original_load(name,path)
                count=len(seen_http)
                with patch.object(P,'module',reject_lock):
                    with self.assertRaisesRegex(RuntimeError,'EX_REQUIRED'):P.collect_ordinary('scores',out/'ordinary-scores.json')
                self.assertEqual(len(seen_http),count)
        global ORDINARY_REPRODUCTION
        ORDINARY_REPRODUCTION=dict(actual_child_CLI_and_checker_collect=True,outputs={'scores':320,'full':24},
            fake_network_only=True,all_full_vectors_parsed=True,EX_rejection_before_HTTP=True,
            wrong_geometry_nonfinite_refused=True,ordinary_seal_is_not_quality_or_metrics_PASS=True,
            actual_pinned_wait_idle_after_HTTP_busy_then_seven_zero=True,no_generation_retry=True)
        ORDINARY_REPRODUCTION.update(secret_transport_retry_ledger_hashed_before_persist=True)

    def test_ordinary_failure_retention_and_actual_parent_attachment(self):
        import math
        import threading
        template=historical_ordinary_fixture();actual_sources=P.ordinary_modules;actual_module=P.module
        keys=('num_running_reqs','num_waiting_reqs','num_waiting_uncached_tokens','num_used_tokens',
              'num_total_tokens','num_active_tokens','num_prealloc_ready_tokens')
        lease=dict(inherited_fd=4,device=41,inode=1,same_open_description_exclusive=True,separate_shared_open_blocked=True)
        sentinel='SECRET_RESPONSE_OR_EXCEPTION_TEXT_NOT_TO_PERSIST'
        for fault in ('nonzero','float','false','configuration','collect','monitor','transport'):
            with self.subTest(fault=fault),tempfile.TemporaryDirectory() as temporary:
                root=Path(temporary);label='codex-prefill-observability-'+fault+'-cpu';out=root/'runs'/label;out.mkdir(parents=True)
                plan=root/'plan.json';plan.write_text(json.dumps(template));pin=P.sha(plan)
                (out/'parent-arm.py').write_bytes((HERE/'parent.py').read_bytes())
                (out/'caller-lock.json').write_text(json.dumps(lease))
                counters={'strict':0,'info':0,'generates':0}
                monitor_failed=threading.Event();returned={};transport={};clock={'now':0.0}
                def module(name,path):
                    if name=='original_ordinary_inherited_lock':
                        lock=actual_module(name,path);lock.lock_attested=lambda:dict(lease)
                        def published(url,timeout):
                            if fault=='transport' and counters['strict']>=1:
                                counters['strict']+=1;raise OSError(sentinel)
                            return io.BytesIO(json.dumps(transport['http'](url,timeout=timeout)).encode())
                        lock.urllib=NS(request=NS(urlopen=published))
                        lock.time=NS(monotonic=lambda:clock['now'],sleep=lambda seconds:clock.update(now=clock['now']+seconds))
                        return lock
                    return actual_module(name,path)
                def sources(value):
                    checker,bridge,adapter=actual_sources(value);info=copy.deepcopy(adapter.CURRENT_QUALITY_SERVER)
                    info['internal_states']=[{'prefill_decode_interval':0}]
                    def http(url,body=None,timeout=120):
                        if url.endswith('/server_info'):
                            counters['info']+=1;observed=copy.deepcopy(info)
                            if fault=='configuration' and counters['info']==3:observed['mem_fraction_static']=.76
                            return observed
                        if '/loads' in url:
                            if fault=='monitor' and 'include=core,spec' not in url and threading.current_thread() is not threading.main_thread():
                                monitor_failed.set();raise RuntimeError(sentinel)
                            row=dict.fromkeys(keys,0);row['unrelated_private_field']=sentinel
                            if 'include=core,spec' in url:
                                counters['strict']+=1
                                if counters['strict']>=2:
                                    if fault in ('nonzero','monitor'):row['num_active_tokens']=1
                                    if fault=='float':row['num_waiting_uncached_tokens']=0.0
                                    if fault=='false':row['num_running_reqs']=False
                            return {'loads':[row],'unrelated_private_field':sentinel}
                        self.assertEqual(url,'http://192.168.23.25:31041/generate')
                        self.assertEqual(timeout,150);self.assertNotIn('custom_params',body['sampling_params'])
                        self.assertNotIn('rid',body);self.assertNotIn('cache_salt',body)
                        counters['generates']+=1;n=body['sampling_params']['max_new_tokens'];lp=-math.log(154880)
                        if fault=='monitor' and n>1:self.assertTrue(monitor_failed.wait(1))
                        return {'output_ids':[0]*n,'meta_info':{'prompt_tokens':len(body['input_ids']),
                            'completion_tokens':n,'output_token_logprobs':[[lp,0]]*n,
                            'output_top_logprobs':[[[lp,0],[lp,1],[lp,2]]]*n,'cached_tokens':0,'finish_reason':'length'}}
                    checker.http_json=http
                    transport['http']=http
                    if fault=='collect':checker.collect=lambda args:(_ for _ in ()).throw(RuntimeError(sentinel))
                    if fault=='monitor':
                        original_collect=checker.collect
                        def retain_original(args):
                            value=original_collect(args);returned['trace']=value;return value
                        checker.collect=retain_original
                    return checker,bridge,adapter
                stage=G/'runs/codex-nsr2-diagnostic-runtime-stage-v1/result.json'
                with patch.object(P,'G',root),patch.object(P,'LABEL',label),patch.object(P,'RUNTIME',template['runtime']), \
                     patch.object(P,'SERVE',template['serve']),patch.object(P,'STAGE',str(stage)), \
                     patch.object(P,'STAGE_SHA','cfc49703f9a4bfe0d09cf9bc25d4b1e570875c6762c76576bdbe28d83bc55c5f'), \
                     patch.object(P,'COLLECTION_PLAN',plan),patch.object(P,'COLLECTION_PLAN_SHA',pin), \
                     patch.object(P,'ordinary_source_plan',return_value=template),patch.object(P,'module',module), \
                     patch.object(P,'ordinary_modules',sources),patch.object(subprocess,'Popen',side_effect=AssertionError('NO_CHILD')):
                    with self.assertRaises((AssertionError,ValueError,RuntimeError)):
                        P.collect_ordinary('scores',out/'ordinary-scores.json')
                    path=out/'ordinary-scores-failure.json';failure=json.loads(path.read_bytes())
                    self.assertEqual(failure['phase'],{'nonzero':'strict_idle_after','float':'strict_idle_after',
                        'false':'strict_idle_after','configuration':'configuration_after','collect':'collect',
                        'monitor':'strict_idle_after','transport':'strict_idle_after'}[fault])
                    self.assertFalse((out/'ordinary-scores.json').exists());self.assertFalse((out/'ordinary-token-seal.json').exists())
                    self.assertNotIn(sentinel,path.read_text());self.assertNotIn('input_ids',path.read_text())
                    self.assertNotIn('output_ids',path.read_text());self.assertNotIn('unrelated_private_field',path.read_text())
                    self.assertFalse(failure['quality_or_performance_qualified'])
                    for row in failure['loads']['rows']:self.assertEqual(set(row),set(keys))
                    if fault=='collect':
                        self.assertIsNone(failure['partial_trace']);self.assertFalse(failure['trace_returned'])
                        self.assertEqual(failure['exception']['message_sha256'],hashlib.sha256(sentinel.encode()).hexdigest())
                    else:
                        partial=failure['partial_trace'];self.assertEqual(partial['sha256'],P.sha(Path(partial['path'])))
                        retained=json.loads(Path(partial['path']).read_bytes())
                        self.assertNotIn(sentinel,Path(partial['path']).read_text())
                        self.assertEqual(retained['status'],'PARTIAL_UNQUALIFIED');self.assertTrue(failure['fixture_validation_completed'])
                        rows=[r for group in retained['trace']['groups'] for r in group]
                        self.assertEqual(sum(len(r['output_ids']) for r in rows),320)
                        self.assertEqual([len(g) for g in retained['trace']['groups']],[1,1,4,4])
                        self.assertEqual(counters['generates'],14)  # Four original warmups + ten original scored requests.
                        self.assertEqual(failure['loads']['phase'],'strict_idle_before' if fault=='transport' else 'strict_idle_after')
                        if fault=='monitor':
                            raw_error='RuntimeError: '+sentinel
                            original_errors=returned['trace']['observations']['errors']
                            self.assertTrue(original_errors);self.assertTrue(all(error==raw_error for error in original_errors))
                            self.assertEqual(retained['trace']['observations']['errors'],[{
                                'type':'RuntimeError','type_sha256':hashlib.sha256(b'RuntimeError').hexdigest(),
                                'error_sha256':hashlib.sha256(raw_error.encode()).hexdigest(),'error_bytes':len(raw_error.encode())}
                                for error in original_errors])
                    if fault=='nonzero':self.assertEqual(failure['loads']['rows'][0]['num_active_tokens'],{'type':'int','value':1})
                    if fault=='float':self.assertEqual(failure['loads']['rows'][0]['num_waiting_uncached_tokens'],{'type':'float','value':None})
                    if fault=='false':self.assertEqual(failure['loads']['rows'][0]['num_running_reqs'],{'type':'bool','value':None})
                    if fault in ('nonzero','float','false','monitor','transport'):
                        self.assertEqual(failure['exception']['type'],'RuntimeError')
                        self.assertEqual(clock['now'],15.0)
                        samples=out/'ordinary-scores-strict_idle_after-idle.samples.jsonl'
                        attempts=[json.loads(line) for line in samples.read_text().splitlines()]
                        self.assertEqual(len(attempts),60);self.assertTrue(all(not row['passed'] for row in attempts))
                        self.assertTrue(all((out/row['raw_file']).is_file() for row in attempts if row['raw_file'] is not None))
                        if fault=='transport':
                            self.assertTrue(all(row['raw_file'] is None for row in attempts))
                            self.assertTrue(all(row['error']['type']=='OSError' and
                                row['error']['message_sha256']==hashlib.sha256(sentinel.encode()).hexdigest() for row in attempts))
                            self.assertNotIn(sentinel,samples.read_text())
                    # Execute the real parent's failure handler, without running lifecycle or commands.
                    node=function(HERE/'parent.py','execute');handler=next(n for n in node.body if isinstance(n,ast.Try)).handlers
                    attempt=ast.Try(body=ast.parse("raise RuntimeError('CPU parent child failed')").body,
                                    handlers=copy.deepcopy(handler),orelse=[],finalbody=[])
                    namespace=dict(P.__dict__,out=out,failures=[])
                    exec(compile(ast.fix_missing_locations(ast.Module([attempt],type_ignores=[])),
                                 'actual-parent-failure-handler','exec'),namespace)
                    evidence=namespace['failures'][0]['ordinary_failure_evidence'];self.assertEqual(len(evidence),1)
                    self.assertEqual(evidence[0]['failure'],{'path':str(path),'sha256':P.sha(path)})
                    self.assertEqual(evidence[0]['partial_trace'],failure['partial_trace'])
                    raw=path.read_bytes();bad=copy.deepcopy(failure);bad['plan_sha256']='0'*64;path.write_text(json.dumps(bad))
                    with self.assertRaisesRegex(AssertionError,'ORDINARY_FAILURE_BINDING'):P.ordinary_failure_evidence(out)
                    path.write_bytes(raw)
                    if failure['partial_trace'] is not None:
                        q=Path(failure['partial_trace']['path']);old=q.read_bytes();q.write_bytes(old+b' ')
                        with self.assertRaisesRegex(AssertionError,'ORDINARY_PARTIAL_BINDING'):P.ordinary_failure_evidence(out)
                        q.write_bytes(old)
        global ORDINARY_FAILURE_REPRODUCTION
        ORDINARY_FAILURE_REPRODUCTION=dict(actual_checker_scores_and_original_four_warmups=True,
            post_nonzero_and_float_idle_still_fail=True,typed_post_configuration_still_fails=True,
            returned320_positions_retained_unqualified=True,no_final_trace_or_seal_on_failure=True,
            actual_parent_failure_handler_authenticates_refs=True,corrupt_plan_or_partial_ref_refused=True,
            raw_sensitive_response_and_exception_text_absent=True,collect_failure_without_return_does_not_invent_trace=True)
        ORDINARY_FAILURE_REPRODUCTION.update(actual_returned_monitor_error_hashed=True,original_returned_trace_unmodified=True,
            actual_pinned_wait_idle_persistent_busy_and_malformed_expire=True,all_samples_retained=True)
        ORDINARY_FAILURE_REPRODUCTION.update(secret_transport_expiry_ledger_diagnostic_partial_hashed=True)

    def test_actual_setup_prefix_and_bound_helper(self):
        node=copy.deepcopy(function(HERE/'parent.py','execute'))
        stop=next(i for i,n in enumerate(node.body) if isinstance(n,ast.FunctionDef) and n.name=='run')
        node.body=node.body[:stop]
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary);(root/'runs').mkdir()
            helper=load('prefill_test_helper',P.MEASURE)
            original_module=P.module
            def module(name,path):
                if name=='adaptive_session_lock':
                    return NS(lock_attested=lambda:dict(scope='CPU fake inherited descriptor'),idle=lambda *_:None)
                return original_module(name,path)
            with patch.object(P,'G',root),patch.object(P,'RUNTIME',helper.NSR2),patch.object(P,'SERVE',helper.PRODUCTION_SERVE),\
                 patch.object(P,'STAGE','/source-only-unbound-native-proof'),patch.object(P,'STAGE_SHA','0'*64),\
                 patch.object(P,'binding',lambda:None),patch.object(P,'module',module):
                ns=dict(P.__dict__)
                exec(compile(ast.Module([node],type_ignores=[]),'actual-prefill-execute-setup-prefix','exec'),ns)
                ns['execute'](NS(label=P.LABEL,adaptive='0'))
                src=root/'runs'/P.LABEL/'src'
                copied=load('prefill_actual_copied_helper',src/'measure.py')
                self.assertEqual(copied.RUNTIME,helper.NSR2)
                self.assertEqual(copied.LABEL,P.LABEL)
                self.assertEqual(copied.plan()['bindings']['STAGE'],'/source-only-unbound-native-proof')
                self.assertEqual(P.sha(src/'source-plan.json'),P.SOURCE_PLAN_SHA)
                before=ast.parse(P.MEASURE.read_bytes());after=ast.parse((src/'measure.py').read_bytes())
                funcs=lambda t:{n.name:ast.dump(n,include_attributes=False) for n in t.body if isinstance(n,(ast.FunctionDef,ast.ClassDef))}
                self.assertEqual(funcs(before),funcs(after))
                code=P.identity_code(src/'not-executed-identity.json',0)
                ast.parse(code)
                self.assertIn('NO_INHERITED_SHARED_PROMETHEUS_DIRECTORY',code)
                self.assertEqual(code.count('identity_query('),2)  # definition and one invocation
                self.assertFalse((src/'not-executed-identity.json').exists())
                global SETUP_PREFIX_REPRODUCTION
                SETUP_PREFIX_REPRODUCTION=True




class RealOmpParentControls(unittest.TestCase):
    def test_exact_inactive_projection_keeps_cleanup_and_refuses_unknown_metadata(self):
        current=function(HERE/'parent.py','execute')
        main=function(P.MEASURE,'main')
        self.assertTrue(same(project_real_omp(main),pre_omp_function('helper','main')))
        publication=next(n for n in ast.walk(current) if isinstance(n,ast.Call) and ast.unparse(n.func)=='dict'
                         and any(k.arg=='measurement_scope' for k in n.keywords))
        selected=ast.Module([ast.Expr(copy.deepcopy(publication))],type_ignores=[])
        project_real_omp(selected)
        changed=copy.deepcopy(current)
        extra=next(n for n in ast.walk(changed) if isinstance(n,ast.keyword) and n.arg is None
                   and isinstance(n.value,ast.IfExp) and ast.unparse(n.value.test)=='REAL_OMP')
        extra.value.body.keys[0].value='unreviewed_scope'
        changed_publication=next(n for n in ast.walk(changed) if isinstance(n,ast.Call) and ast.unparse(n.func)=='dict'
                                and any(k.arg=='measurement_scope' for k in n.keywords))
        with self.assertRaisesRegex(AssertionError,'UNREVIEWED_(REAL_OMP|COMPONENT)_AST_DELTA'):
            project_real_omp(ast.Module([ast.Expr(changed_publication)],type_ignores=[]))
        changed=copy.deepcopy(current)
        labels=[n for n in ast.walk(changed) if isinstance(n,ast.IfExp) and
                ast.unparse(n.test)=='REAL_OMP' and isinstance(n.body,ast.Constant)]
        self.assertEqual(len(labels),1);labels[0].body.value='unreviewed label'
        changed_publication=next(n for n in ast.walk(changed) if isinstance(n,ast.Call) and ast.unparse(n.func)=='dict'
                                and any(k.arg=='measurement_scope' for k in n.keywords))
        with self.assertRaisesRegex(AssertionError,'UNREVIEWED_(REAL_OMP|COMPONENT)_AST_DELTA'):
            project_real_omp(ast.Module([ast.Expr(changed_publication)],type_ignores=[]))

    def test_explicit_test_class_selection_and_default_complete_inventory(self):
        for names in (None,['Controls'],['RealOmpParentControls']):
            suite,selected=selected_cpu_tests(names)
            expected=['Controls','RealOmpParentControls','ComponentParentControls'] if names is None else names
            self.assertEqual(selected,expected)
            self.assertEqual(suite.countTestCases(),sum(len(unittest.defaultTestLoader.getTestCaseNames(globals()[n])) for n in expected))
        for names in (['unknown'],['Controls','Controls']):
            with self.assertRaisesRegex(ValueError,'EXPLICIT_CPU_TEST_CLASS_REQUIRED'):selected_cpu_tests(names)

    def test_reuses_request_argv_and_default(self):
        src=Path('/cpu-owned-src');out=Path('/cpu-owned-out')
        original=[P.PYTHON,'-B',str(src/'measure.py'),'--request','--campaign-lock-held','--out',str(out/'cold.json')]
        with patch.object(P,'REAL_OMP',False),patch.object(P,'NATIVE_FIRST_OUTPUT',False):
            self.assertEqual(P.measurement_argv(src,out),original)
        with patch.object(P,'REAL_OMP',True),patch.object(P,'NATIVE_FIRST_OUTPUT',False):
            self.assertEqual(P.measurement_argv(src,out),original+['--real-omp'])


    def test_actual_publication_scope_and_legacy_values(self):
        tree=ast.parse(P.__file__ and Path(P.__file__).read_text())
        execute=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='execute')
        calls=[n for n in ast.walk(execute) if isinstance(n,ast.Call)
               and isinstance(n.func,ast.Name) and n.func.id=='dict'
               and any(k.arg=='measurement_scope' for k in n.keywords)]
        self.assertEqual(len(calls),1)
        scope=next(k.value for k in calls[0].keywords if k.arg=='measurement_scope')
        extra=next(k.value for k in calls[0].keywords if k.arg is None)
        out=Path('/cpu-existing-owned-out')
        for real,collection in ((False,None),(False,'CPU_PINNED_PLAN'),(True,None)):
            env={'COMPONENT_CHECKS':False,'REAL_OMP':real,'COLLECTION_PLAN':collection,'real_omp_request_scope':P.real_omp_request_scope,
                 'checks':dict(session_completed=True,metric_scope_complete=True),'out':out}
            with patch.object(P,'REAL_OMP',real):
                label=eval(compile(ast.Expression(scope),'<actual-publication-scope>','eval'),env)
                values=eval(compile(ast.Expression(extra),'<actual-publication-extra>','eval'),env)
            if real:
                self.assertEqual(label,'real OMP long-context three-turn coding task; current public oracle only')
                self.assertEqual(values['request_scope']['oracle_current_case_count'],11)
                self.assertEqual(values['request_scope']['task_completion'],'COMPLETE_TASK_WITH_CURRENT_PUBLIC_ORACLE')
                self.assertIn('legacy wrapper lifecycle label',values['request_scope']['supervisor_status'])
                self.assertFalse(values['request_scope']['ordinary_distribution_quality_assessed'])
                with patch.object(P,'REAL_OMP',True):
                    failed=P.real_omp_request_scope(dict(session_completed=True,metric_scope_complete=False),out)
                self.assertEqual(failed['task_completion'],'FAILED_OR_INCOMPLETE_TASK')
            else:
                self.assertEqual(values,{})
                expected=('original ordinary NSR2 token-seal collection only' if collection is not None else
                          'cold initial OMP prompt; host and per-rank event diagnostic only')
                self.assertEqual(label,expected)
        env={'COMPONENT_CHECKS':True,'REAL_OMP':False,'COLLECTION_PLAN':None,
             'real_omp_request_scope':P.real_omp_request_scope,'checks':{},'out':out}
        self.assertEqual(eval(compile(ast.Expression(scope),'<actual-component-publication-scope>','eval'),env),
                         'synthetic mHC numerics on stopped strix3; no model or timing qualification')
        self.assertEqual(eval(compile(ast.Expression(extra),'<actual-component-publication-extra>','eval'),env),{})

    def test_actual_copy_preserves_opt_in_and_closed_default(self):
        with tempfile.TemporaryDirectory() as temporary:
            destination=Path(temporary)/'measure.py'
            with patch.object(P,'REAL_OMP',True):copied=P.bind_helper(destination)
            self.assertTrue(copied.REAL_OMP);self.assertFalse(copied.NATIVE_FIRST_OUTPUT)
            self.assertEqual(copied.RUNTIME,P.RUNTIME)
            self.assertIsNone(copied.STAGE)


class ComponentParentControls(unittest.TestCase):
    def test_component_modes_refuse_before_source_children_or_lease(self):
        with patch.object(P,'COMPONENT_CHECKS',True),patch.object(P,'REAL_OMP',True):
            with self.assertRaisesRegex(AssertionError,'EXCLUSIVE_COMPONENT_CHECKS_MODE'):P.local_plan()
        with patch.object(P,'COMPONENT_CHECKS',True),patch.object(P,'COLLECTION_PLAN','unproven'):
            with self.assertRaisesRegex(AssertionError,'EXCLUSIVE_COMPONENT_CHECKS_MODE'):P.local_plan()

    def test_launch_failure_still_cleans_guardian_and_fetches_typed_evidence(self):
        helper=load('component_parent_companion',P.MEASURE);events=[]
        with tempfile.TemporaryDirectory() as temporary:
            out=Path(temporary);src=out/'src';src.mkdir();(src/'measure.py').write_text('CPU source stub')
            def run(argv,name,timeout):
                events.append((name,timeout))
                if name=='component-launch.jsonl':raise RuntimeError('CPU injected command failure')
            with patch.object(P,'LABEL','codex-prefill-component-cpu'),patch.object(P,'RUNTIME',helper.COMPONENT_RUNTIME), \
                 patch.object(helper,'component_checks_profile',return_value={'CPU_stub':True}), \
                 patch.object(P,'COMPONENT_GUARDIAN',HERE.parent/'glm53-kda-boundary-replay-owned-v1/remote-guardian.py'):
                with self.assertRaisesRegex(RuntimeError,'CPU injected command failure'):
                    P.component_sequence(run,NS(atom=lambda p,v:p.write_text(json.dumps(v))),helper,src,out,
                        {h:{'boot':'CPU-boot'} for h in P.HOSTS})
            names=[name for name,_ in events]
            self.assertLess(names.index('component-launch.jsonl'),names.index('component-cleanup.jsonl'))
            self.assertEqual(sum(name.startswith('component-fetch-') for name in names),5)
            self.assertEqual(dict(events)['component-launch.jsonl'],1300)
            self.assertEqual(dict(events)['component-cleanup.jsonl'],30)

    def test_component_cancellation_keeps_owned_cleanup_without_service_restore(self):
        execute=function(HERE/'parent.py','execute')
        final=next(n for n in execute.body if isinstance(n,ast.Try)).finalbody
        self.assertEqual([ast.unparse(n) for n in final[:2]],
                         ['signal.signal(signal.SIGTERM, signal.SIG_IGN)','signal.signal(signal.SIGINT, signal.SIG_IGN)'])
        constants=[n.value for n in ast.walk(execute) if isinstance(n,ast.Constant) and isinstance(n.value,str)]
        self.assertNotIn('--remove',constants);self.assertNotIn('restore.jsonl',constants)
        self.assertNotIn('idle-after-restored-chat.json',constants)
        self.assertIn('owned_cleanup_zero',constants)
        baseline=subprocess.check_output(['git','show',DEVELOPMENT_BASE_COMMIT+':'+
             'lib/bench/experiments/glm53-prefill-measurement-parent-v1/parent.py'],cwd=HERE)
        original=next(n for n in ast.parse(baseline).body if isinstance(n,ast.FunctionDef) and n.name=='execute')
        old_final=next(n for n in original.body if isinstance(n,ast.Try)).finalbody
        ledger=lambda values:next(n for n in values if isinstance(n,ast.Assign)
             and any(isinstance(t,ast.Subscript) and ast.unparse(t)=="checks['owned_cleanup_zero']" for t in n.targets))
        self.assertTrue(same(ledger(final),ledger(old_final)))


def selected_cpu_tests(selectors=None):
    """No silent selector omission; default executes every maintained class."""
    available={'Controls':Controls,'RealOmpParentControls':RealOmpParentControls,'ComponentParentControls':ComponentParentControls}
    selected=list(selectors) if selectors else list(available)
    if len(selected)!=len(set(selected)) or any(n not in available for n in selected):
        raise ValueError('EXPLICIT_CPU_TEST_CLASS_REQUIRED')
    suite=unittest.TestSuite(unittest.defaultTestLoader.loadTestsFromTestCase(available[n]) for n in selected)
    assert suite.countTestCases()>0, 'EMPTY_CPU_TEST_SUITE'
    return suite,selected


if __name__=='__main__':
    suite,selected=selected_cpu_tests(sys.argv[1:])
    result=unittest.TextTestRunner(verbosity=2).run(suite)
    assert 'torch' not in sys.modules and 'triton' not in sys.modules
    print(json.dumps(dict(status='PASS_SOURCE_CPU_ONLY' if result.wasSuccessful() else 'FAIL',groups=result.testsRun,test_classes=selected,
        source_pins={n:P.sha(HERE/n) for n in ('parent.py','supervisor.py','test.py')},
        original_parent_sha256=P.sha(ORIGINAL_PARENT),original_outer_sha256=P.sha(ORIGINAL_OUTER),
        actual_setup_prefix_exercised=globals().get('SETUP_PREFIX_REPRODUCTION',False),
        actual_CPU_setproctitle_reproduction=globals().get('TITLE_REPRODUCTION'),
        actual_owned_same_description_reproduction=globals().get('FD_REPRODUCTION'),
        actual_full_request_API_reproduction=globals().get('REQUEST_API_REPRODUCTION'),
        CPU_setproctitle_extension_loaded=globals().get('TITLE_REPRODUCTION') is not None,
        lease_http_GPU_native_model_or_service_actions=False),sort_keys=True))
    raise SystemExit(not result.wasSuccessful())
