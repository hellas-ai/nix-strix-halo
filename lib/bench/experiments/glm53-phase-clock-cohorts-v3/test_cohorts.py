"""Actual source/decorator/dispatch CPU controls; native and torch loads forbidden."""
import argparse
import ast
import atexit
import builtins
import copy
from collections import namedtuple
import hashlib
import importlib.util
import math
import os
import json
import shutil
import subprocess
import tempfile
from pathlib import Path
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

HERE=Path(__file__).resolve().parent
parser=argparse.ArgumentParser(add_help=False)
parser.add_argument('--source',type=Path)
parser.add_argument('--installed',action='store_true')
options,unittest_arguments=parser.parse_known_args()
if options.installed != (options.source is not None):
    parser.error('--installed and --source must be supplied together')
Key=namedtuple('Key','size attention_variant variant_label stream_idx')
C1=Key(1,None,None,None)
SOURCE_ROOT=None
PHASE_MODULE=HERE/'glm53_phase_clock.py'
INSTALLED_GATE=None
# Exact v2 ASTs: unchanged ring, event, publication and callable semantics.
PROTECTED_V2_AST_SHA256={'Native.__init__': 'b4f0b05f1463874d7870e9547ffb0a53c951e5e208957f86bd4682642627da3f', 'Native.checked': '73de34861dde166d4b58d7ad2010487655d00e04bbf140cb9f3eace45139d32f', 'Native.read': 'af5eac5101b4c54f772cb95f5fbfc06ce50ad00e104093997511c0c729ae0d50', 'PhaseClock.__init__': 'd8a221202e7cc941c79f3100da335f76930b3170116ad1f2c32a982e97befd54', 'PhaseClock.marker_pair': '1e14cc81e0d0362644a9a7745bfd402d4d466e1c1c842d246b76e0f603f08abb', 'PhaseClock.poll': 'ef498abf01c9f75f7d3fd67b371a683829cac3baab64ab7d888647daa0ea2010', 'PhaseClock.begin': 'bb76af54418006025b88eb6153389b6e54c5ec7dc83c790fd97046d2fcd0dd37', 'PhaseClock.end': '50b085aaceab6055a741790263569978db3c246c9e90ce4dbf7fc5dab2ae46e0', 'phase': '3d827502928f7e988bad9fde0046bc0fc363b2a151d33640cc615473a1db1436', 'target_forward': 'c7f95feda03394341e210f17acb1ec85ffa1c121c21288d4d2c47e0d786c79a8', 'layer_forward': '422bb694399fc4049a9cf34c9b6be869c09340c3fcf70340211b3b983d95ad3d'}


def read_module(name,path):
    spec=importlib.util.spec_from_file_location(name,path);module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module);return module

prepare=read_module('cohort_prepare',HERE/'prepare_patch.py')
support=read_module('original_phase_CPU_support',HERE/'support/phase-v1/test_phase_clock.py')


def file_sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def validate_installed_sources(source):
    # Read-only exact complete proposal inventory: 16 hooks + six context files
    # + observer Python and native source. No import from the installed package.
    pins=json.loads((HERE/'source-pins.json').read_text())
    expected={path:row['proposed_sha256'] for path,row in pins['files'].items()}
    expected.update(pins['unchanged_context_sha256'])
    expected['srt/model_executor/runner/glm53_phase_clock.py']='14ce1a917cf5095df2086cc37410b94c457b6d48cb2fd4e19d02fe5d669ba759'
    expected['srt/model_executor/runner/glm53_phase_clock.hip.cpp']='62a79d6c8ab3197fe6dcb60bf705c6d703a0250d595dbf4dd3504f326c5716ab'
    if len(expected)!=24:raise AssertionError('INSTALLED_COMPLETE_PIN_INVENTORY')
    for path,pin in expected.items():
        if file_sha(source/path)!=pin:raise AssertionError('INSTALLED_SOURCE_PIN '+path)
    return expected


def installed_baseline(source):
    expected=validate_installed_sources(source)
    temporary=tempfile.TemporaryDirectory(prefix='glm53-phase-clock-installed-CPU-')
    atexit.register(temporary.cleanup)
    root=Path(temporary.name)
    for path in expected:
        destination=root/'sglang'/path
        destination.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(source/path,destination)
    patchfile=HERE/'phase-clock.patch'
    if file_sha(patchfile)!='96c78198ddddb39bd2876b4f03ce0a773bd2d733e867bff8bb9e02135f832362':
        raise AssertionError('INSTALLED_REVERSE_PATCH_PIN')
    tool=shutil.which('patch')
    if tool is None:raise AssertionError('INSTALLED_REVERSE_PATCH_TOOL')
    result=subprocess.run([tool,'--batch','--fuzz=0','--reverse','--remove-empty-files','-p1','--input',str(patchfile)],
        cwd=root,capture_output=True,text=True,timeout=20)
    if result.returncode or 'offset' in (result.stdout+result.stderr).lower() or 'fuzz' in (result.stdout+result.stderr).lower():
        raise AssertionError('INSTALLED_REVERSE_NOT_ZERO_FUZZ_ZERO_OFFSET')
    # Reverse only the observer delta, requiring exact original text, including
    # every pre-existing numerical-capture call/guard. Context stays unchanged.
    for path,pin in dict(prepare.BASELINE_SHA256,**prepare.CONTEXT_SHA256).items():
        if file_sha(root/'sglang'/path)!=pin:raise AssertionError('INSTALLED_RESTORED_BASELINE_PIN '+path)
    for name in ('glm53_phase_clock.py','glm53_phase_clock.hip.cpp'):
        if (root/'sglang/srt/model_executor/runner'/name).exists():
            raise AssertionError('INSTALLED_REVERSE_ADDED_FILE_NOT_REMOVED')
    config=HERE/'model-config.json'
    if file_sha(config)!=prepare.CONFIG_SHA256:raise AssertionError('PORTABLE_PUBLIC_MODEL_CONFIG_PIN')
    return root,dict(source_root=str(source),postpatch_files=len(expected),reverse_zero_fuzz=True,
        reverse_zero_offset=True,restored_hook_modules=16,unchanged_context_files=6,
        restored_original_byte_pins=True,installed_python_used_for_guards=True,
        native_library_loaded=False,GPU_initialized=False)

if options.installed:
    SOURCE_ROOT=options.source.resolve(strict=True)
    if not SOURCE_ROOT.is_dir():parser.error('--source must name the installed sglang source directory')
    restored,INSTALLED_GATE=installed_baseline(SOURCE_ROOT)
    prepare.BASE,prepare.SITE,prepare.CONFIG=restored,Path('sglang'),HERE/'model-config.json'
    PHASE_MODULE=SOURCE_ROOT/'srt/model_executor/runner/glm53_phase_clock.py'
else:
    SOURCE_ROOT=prepare.BASE/prepare.SITE


def load(enabled=True,cohort='whole'):
    with patch.dict(os.environ,{'SGLANG_GLM53_PHASE_CLOCK':'1' if enabled else '0',
            'SGLANG_GLM53_PHASE_CLOCK_COHORT':cohort}),patch('ctypes.CDLL',side_effect=AssertionError('Native load forbidden')):
        return read_module('phase_cohort_'+cohort,PHASE_MODULE)

def manager(module,every=1):
    layers=[NS(layer_id=i,is_linear_attn=(i%4!=3),is_nextn=False,
        self_attn=NS(o_proj=NS(),do_fuse_qkvbfg=True),mlp=NS(num_fused_shared_experts=0)) for i in range(45)]
    target=NS(model=NS(layers=layers));device,native,rows=support.Device(),support.Native(),[]
    clock=module.PhaseClock(device,native,target=target,rank=0,
        config=NS(hidden_size=4096,num_hidden_layers=45),every=every,emit=rows.append)
    module._owner=clock
    return clock,device,native,rows

class RemoveHooks(ast.NodeTransformer):
    def visit_ImportFrom(self,node):
        return None if node.module=='sglang.srt.model_executor.runner' and any(n.name=='glm53_phase_clock' for n in node.names) else node
    def visit_FunctionDef(self,node):
        node.decorator_list=[d for d in node.decorator_list if 'glm53_clock' not in ast.unparse(d)]
        return self.generic_visit(node)
    def visit_Assign(self,node):
        return None if any(ast.unparse(t) in ('self._glm53_phase_clock','phase_capture','phase_slot') for t in node.targets) else self.generic_visit(node)
    def visit_If(self,node):
        return None if ast.unparse(node.test)=='self._glm53_phase_clock is not None' else self.generic_visit(node)
    def visit_With(self,node):
        if len(node.items)==1 and ast.unparse(node.items[0].context_expr)=='phase_capture':
            return [self.visit(n) for n in node.body]
        return self.generic_visit(node)

class Tests(unittest.TestCase):
    def test_default_off_callable_identity_no_torch_or_native(self):
        original=builtins.__import__
        def imports(name,*a,**kw):
            if name=='torch' or name.startswith('torch.'):raise AssertionError('Torch import forbidden')
            return original(name,*a,**kw)
        with patch('builtins.__import__',side_effect=imports):
            module=load(False,'not-a-cohort')
            def fn(*a,**k):return a,k
            for label in ('full_forward','dense_compute','routed_gemm','kda_core_total'):
                self.assertIs(module.phase(label)(fn),fn)
            self.assertIs(module.target_forward(fn),fn);self.assertIs(module.layer_forward(fn),fn)
            with patch.object(module,'resolved_HIP_identity',side_effect=AssertionError('OFF identity IO')),\
                 patch.object(module,'persist_identity',side_effect=AssertionError('OFF persistence IO')),\
                 patch.object(module,'Native',side_effect=AssertionError('OFF native constructor')),\
                 patch.object(Path,'read_bytes',side_effect=AssertionError('OFF file IO')):
                self.assertIsNone(module.make_phase_clock(None))

    def test_exact_bound_whole_module_AST_restores_capture_diagnostic(self):
        changes,pins=prepare.prepared()
        if options.installed:
            # Compare actual installed function/module text, not a constructed
            # after-source surrogate. Generation must agree byte-for-byte too.
            for path,(before,after) in list(changes.items()):
                actual=(SOURCE_ROOT/path).read_text()
                self.assertEqual(actual,after,path)
                changes[path]=(before,actual)
        for path,(before,after) in changes.items():
            if not before:continue
            restored=RemoveHooks().visit(ast.parse(after))
            self.assertEqual(ast.dump(ast.parse(before),include_attributes=False),ast.dump(restored,include_attributes=False),path)
        source=changes['srt/models/glm5_next.py'][1]
        self.assertEqual(source.count('_glm53_capture.record('),changes['srt/models/glm5_next.py'][0].count('_glm53_capture.record('))
        runner=changes[prepare.RUNNER][1]
        self.assertLess(runner.index('make_phase_clock(self)'),runner.index('self.capture()'))
        start=runner.index('phase_slot = None');window=runner[start:runner.index('if isinstance(output, LogitsProcessorOutput)',start)]
        positions=[window.index(s) for s in ('self._glm53_phase_clock.begin(','graph_timing.begin(','self.backend.replay(',
                                           'graph_timing.end(','self._glm53_phase_clock.end(')]
        self.assertEqual(positions,sorted(positions))
        config=__import__('json').loads(prepare.CONFIG.read_bytes())['text_config']
        self.assertEqual((config['hidden_size'],config['num_hidden_layers'],config['hc_mult']),(4096,45,4))
        self.assertEqual(config['layer_types'][24],'linear_attention');self.assertEqual(config['layer_types'][23],'deepseek_sparse_attention')
        self.assertEqual(config['mlp_layer_types'][24],'sparse')
        self.assertEqual(len(pins),16)
        backend=(SOURCE_ROOT/'srt/model_executor/runner_backend/full_cuda_graph_backend.py').read_text()
        capture=dict(prepare.functions(ast.parse(backend)))['FullCudaGraphBackend.capture_one']
        captured=[n for n in ast.walk(capture) if isinstance(n,ast.With) and
                  any('graph_ctx(' in ast.unparse(item.context_expr) for item in n.items)]
        self.assertEqual(len(captured),1)
        calls=[n for n in ast.walk(captured[0]) if isinstance(n,ast.Call) and ast.unparse(n.func)=='forward_fn']
        self.assertEqual(len(calls),1)
        python=ast.parse(PHASE_MODULE.read_text())
        for node in ast.walk(python):
            if isinstance(node,ast.Call) and isinstance(node.func,ast.Attribute):
                self.assertNotIn(node.func.attr,('item','tolist','synchronize','wait_event','cpu'))
        actual_functions=dict(prepare.functions(python))
        for name,pin in PROTECTED_V2_AST_SHA256.items():
            self.assertEqual(hashlib.sha256(ast.dump(actual_functions[name],include_attributes=False).encode()).hexdigest(),pin,name)
        original=ast.parse((HERE/'support/phase-v1/glm53_phase_clock.py').read_text())
        old=dict(prepare.functions(original));new=dict(prepare.functions(python))
        for name in ('PhaseClock.end','Native.checked','Native.read'):
            self.assertEqual(ast.dump(old[name],include_attributes=False),ast.dump(new[name],include_attributes=False))

    def test_excluded_phase_returns_before_device_geometry_ordinals_registry(self):
        for cohort in ('whole','kda','dsa','moe'):
            module=load(cohort=cohort);clock,device,native,rows=manager(module)
            device.is_current_stream_capturing=lambda:(_ for _ in ()).throw(AssertionError('Excluded capture query'))
            device.current_stream=lambda:(_ for _ in ()).throw(AssertionError('Excluded stream query'))
            counts={};token=module._active.set((clock,-1,counts))
            class Hostile:
                def __getattribute__(self,name):raise AssertionError('Excluded geometry read')
            try:
                fn=module.phase('routed_gemm')(lambda *a,**kw:a[0])
                value=Hostile();self.assertIs(fn(value,value),value)
                fn=module.phase('dense_compute')(lambda *a,**kw:a[0]);self.assertIs(fn(value,value),value)
                fn=module.phase('kda_core_total')(lambda *a,**kw:a[0]);self.assertIs(fn(value),value)
            finally:module._active.reset(token)
            self.assertEqual(counts,{});self.assertEqual(clock.pairs,{});self.assertEqual(len(native.calls),1)
            self.assertEqual(rows,[])

    def test_selected_layers_small_capture_limits_and_excluded_peers(self):
        for cohort in ('whole','kda','dsa','moe'):
            module=load(cohort=cohort);clock,device,native,rows=manager(module)
            label={'whole':'kda_core_total','kda':'kda_core_total','dsa':'dsa_indexer_total','moe':'moe_router'}[cohort]
            body_calls=[]
            @module.phase(label)
            def leaf(value):body_calls.append(value);return value
            @module.layer_forward
            def layer(self,value):return leaf(value)
            @module.target_forward
            def forward(self,value):
                for item in self.model.layers:layer(item,value)
                return value
            value=object();self.assertIs(forward(clock.target,value),value)
            self.assertEqual(clock.pairs,{})
            with clock.capture(C1):
                self.assertIs(forward(clock.target,value),value);self.assertEqual(clock.pairs,{})
                device.capturing=True;self.assertIs(forward(clock.target,value),value);device.capturing=False
            inventory=clock.captures[C1]
            self.assertEqual(len(inventory),1 if cohort=='whole' else 2)
            self.assertEqual({tag[1] for tag,_ in inventory},{-1} if cohort=='whole' else {-1,clock.selected_layer})
            self.assertEqual(len(body_calls),45*3)
            receipt=rows[-1];self.assertEqual(receipt['record'],'capture_inventory')
            self.assertEqual(receipt['marker_nodes'],2*len(inventory))
            self.assertEqual(clock.max_intervals,{'whole':1,'kda':10,'dsa':7,'moe':9}[cohort])
            # Whole markers survive every replay irrespective of sampling cadence.
            calls=len(native.calls);clock.every=64
            self.assertIsNone(clock.begin(C1,lambda:(_ for _ in ()).throw(AssertionError('Unsampled metadata'))))
            self.assertEqual(len(native.calls),calls)

    def test_capacity_failure_and_selected_dense_module_only(self):
        module=load(cohort='kda');clock,device,native,rows=manager(module);device.capturing=True
        @module.phase('dense_compute')
        def dense(self,layer,x):return x
        @module.target_forward
        def forward(self,x):
            token=module._active.set((clock,24,module._active.get()[2]))
            try:
                dense(None,NS(),x)
                dense(None,self.model.layers[24].self_attn.o_proj,x)
                return x
            finally:module._active.reset(token)
        with clock.capture(C1):self.assertIs(forward(clock.target,None),None)
        self.assertEqual({k[0] for k,_ in clock.captures[C1]},{'full_forward','kda_output_projection'})
        @module.phase('kda_core_total')
        def repeated():return 1
        @module.target_forward
        def bad(self):
            token=module._active.set((clock,24,module._active.get()[2]))
            try:repeated();repeated()
            finally:module._active.reset(token)
        with self.assertRaisesRegex(RuntimeError,'COHORT_PHASE_CAPACITY'):
            with clock.capture('bad'):bad(clock.target)
        clock.pairs={('full_forward',-1,i,123):2*i for i in range(clock.max_registry_pairs)}
        with self.assertRaisesRegex(RuntimeError,'COHORT_REGISTRY_CAPACITY'):clock.marker_pair('extra',24,0,device.stream)
        with self.assertRaisesRegex(RuntimeError,'EMPTY_CAPTURE'):
            with clock.capture('empty'):pass

    def test_preserved_four_slot_completion_and_raw_queried_conversion(self):
        module=load();clock,device,native,rows=manager(module)
        key=('full_forward',-1,0,123);clock.pairs[key]=0;clock.captures[C1]=((key,{}),)
        native.khz_value=99810
        for i in range(4):clock.end(clock.begin(C1,lambda:{}))
        self.assertEqual(native.reads,0);self.assertIsNone(clock.begin(C1,lambda:{}));self.assertEqual(clock.dropped,1)
        slot=clock.slots[0];native.data[0]=[100,200]+[0]*4094;slot['event'].complete=True;clock.poll()
        row=rows[-1];self.assertEqual(row['clock_khz'],99810)
        self.assertEqual(row['intervals'][0]['elapsed_us'],100*1000/99810)
        self.assertEqual(row['clock_rate_qualification'],'QUERIED_RATE_ONLY_NOT_CALIBRATED')
        self.assertEqual(slot['state'],'free');self.assertEqual(native.reads,1)
        self.assertEqual([s['state'] for s in clock.slots],['free','pending','pending','pending'])
        self.assertEqual(sum(c[0]=='select' for c in native.calls),4)
        self.assertEqual(sum(c[0]=='snapshot' for c in native.calls),4)
        native.data[1]=[0]*4096;clock.slots[1]['event'].complete=True;clock.poll()
        self.assertEqual(rows[-1]['status'],'INVALID_PARTIAL')

    def test_actual_make_guard_target_draft_dimensions_and_buckets(self):
        module=load(cohort='kda');clock,device,native,rows=manager(module)
        model_type=type('Glm5NextForConditionalGeneration',(),{})
        model=model_type();model.model=clock.target.model
        model.model.layers[24].mlp=type('DeepseekV2MoE',(),{'num_fused_shared_experts':0})()
        kda=model.model.layers[24].self_attn
        kda.local_num_heads,kda.head_dim,kda.conv_size=16,128,4
        config=NS(model_type='glm5_next_text',hidden_size=4096,num_hidden_layers=45,hc_mult=4)
        backend=type('FullCudaGraphBackend',(),{})
        mr=NS(model_config=NS(hf_config=NS(text_config=config)),is_draft_worker=False,
            spec_algorithm=NS(is_none=lambda:True),ps=NS(pp_size=1,tp_size=4,tp_rank=0),model=model,
            server_args=NS(enable_torch_compile=False))
        runner=NS(model_runner=mr,backend=backend(),capture_bs=[1,2,3,4],captured_req_width=1,
            capture_forward_mode=NS(is_decode=lambda:True),enable_two_batch_overlap=False,
            enable_pdmux=False,device_module=device)
        original=builtins.__import__
        def imports(name,*a,**kw):
            if name=='torch':return NS(version=NS(hip='CPU_STUB'))
            if name=='sglang.srt.model_executor.runner_backend.full_cuda_graph_backend':return NS(FullCudaGraphBackend=backend)
            return original(name,*a,**kw)
        with patch('builtins.__import__',side_effect=imports),patch.object(module,'Native',return_value=native) as constructor,\
                patch.object(module,'resolved_HIP_identity',return_value={'pid':1,'rank':0,'birth':1,'boot':'00000000-0000-0000-0000-000000000001'}),\
                patch.object(module,'persist_identity',return_value='0'*64),\
                patch.dict(os.environ,{'SGLANG_GLM53_PHASE_CLOCK_LIBRARY':'CPU_ONLY_UNUSED',
                    'SGLANG_GLM53_PHASE_CLOCK_HIP_ELF':'CPU_ONLY_UNUSED',
                    'SGLANG_GLM53_PHASE_CLOCK_HIP_ELF_SHA256':'0'*64,
                    'SGLANG_GLM53_PHASE_CLOCK_IDENTITY_OUTPUT':'/CPU_ONLY_UNUSED/identity-rank{rank}-pid{pid}.json'}):
            module._owner=None;actual=module.make_phase_clock(runner)
            self.assertIs(actual.target,model);self.assertEqual(actual.hidden,4096);constructor.assert_called_once()
            for obj,attr,value in ((mr,'is_draft_worker',True),(mr.ps,'tp_size',2),(config,'hidden_size',6144),
                    (runner,'capture_bs',[1,2,4]),(runner,'captured_req_width',2),(kda,'local_num_heads',32)):
                module._owner=None;old=getattr(obj,attr);setattr(obj,attr,value);constructor.reset_mock()
                try:
                    with self.assertRaises(RuntimeError):module.make_phase_clock(runner)
                    constructor.assert_not_called()
                finally:setattr(obj,attr,old)

    def test_actual_model_routed_GEMV_grouped_WMMA_dispatch(self):
        # Execute the pinned installed entry body; kernels/tensors are CPU stubs.
        module=load(cohort='moe');clock,device,native,rows=manager(module)
        path=SOURCE_ROOT/'kernels/ops/moe/fused_moe_triton_kernels.py'
        function=next(n for n in ast.parse(path.read_text()).body if isinstance(n,ast.FunctionDef) and n.name=='invoke_fused_moe_kernel')
        function.decorator_list=[];function.returns=None
        for arg in function.args.args:arg.annotation=None
        calls=[]
        class Tensor:
            def __init__(self,shape,dtype):self.shape,self.dtype,self.ndim=shape,dtype,len(shape)
            def stride(self,dim):return math.prod(self.shape[dim+1:])
            def numel(self):return math.prod(self.shape)
            def is_contiguous(self):return True
            def contiguous(self):return self
        class Kernel:
            def __getitem__(self,grid):return lambda *a,**kw:calls.append(('per_route',grid))
        grouped=NS(SHAPES={(1024,4096),(4096,512)},serves=lambda *a:False,grouped_gemv=lambda *a:calls.append(('grouped',None)))
        ns=dict(torch=NS(float8_e4m3fn='fp8',bfloat16='bf16',float32='f32'),tl=NS(bfloat16='bf16'),
            triton=NS(cdiv=lambda a,b:(a+b-1)//b),_is_cuda=False,_gfx1151_fp8_widen=NS(value=True),
            _GLM53_MOE_GEMV_MAX_ROWS=4,_GLM53_MOE_SKIP_ZERO_ROUTES=True,_glm53_moe_grouped=grouped,
            should_enable_swap_ab=lambda *a:False,_gfx1151_fp8_moe_gemv=Kernel(),
            _glm53_moe_wmma=NS(applies=lambda *a:True,widen=lambda a:a,moe_gemm=lambda *a,**kw:calls.append(('wmma',None))))
        exec(compile(ast.fix_missing_locations(ast.Module(body=[function],type_ignores=[])),str(path),'exec'),ns)
        actual=module.phase('routed_gemm')(ns['invoke_fused_moe_kernel'])
        for label,m,down in [('per_route',1,False),('grouped',4,True),('wmma',16,False)]:
            n,k,topk=(4096,512,1) if down else (1024,4096,8);grouped.serves=lambda *a:down
            values=dict(A=Tensor((m*8//topk,k),'fp8'),B=Tensor((288,n,k),'fp8'),bias=None,C=Tensor((m*8,n),'bf16'),
                A_scale=Tensor((m*8//topk,k//128),'f32'),B_scale=Tensor((288,n//128,k//128),'f32'),B_zp=None,
                topk_weights=Tensor((m,8),'f32'),topk_ids=Tensor((m,8),'i32'),sorted_token_ids=Tensor((128,),'i32'),
                expert_ids=Tensor((8,),'i32'),num_tokens_post_padded=Tensor((1,),'i32'),mul_routed_weight=down,top_k=topk,
                config={'BLOCK_SIZE_M':16,'BLOCK_SIZE_N':32,'GLM53_MOE_WMMA':True},compute_type='bf16',use_fp8_w8a8=True,
                use_int8_w8a8=False,use_int8_w8a16=False,use_int4_w4a16=False,per_channel_quant=False,block_shape=[128,128])
            @module.target_forward
            def forward(self):
                token=module._active.set((clock,24,module._active.get()[2]))
                try:actual(**values)
                finally:module._active.reset(token)
            key=Key(m,None,None,None)
            with clock.capture(key):device.capturing=True;forward(clock.target);device.capturing=False
            self.assertEqual(calls[-1][0],label);self.assertEqual(len(clock.captures[key]),2)
            tags={k[0] for k,_ in clock.captures[key]};self.assertIn('routed_down' if down else 'routed_gate_up',tags)
        self.assertNotIn('collective_all_reduce',module.COHORT_LIMITS['moe'])

extra=read_module('phase_identity_journal_CPU',HERE/'test_identity_journal.py')
extra.context=NS(load=load,support=support,Key=Key,read_module=read_module,HERE=HERE)
IdentityJournalTests=extra.Tests

if __name__=='__main__':
    if INSTALLED_GATE is not None:print(json.dumps(INSTALLED_GATE,sort_keys=True),flush=True)
    unittest.main(argv=[str(HERE/'test_cohorts.py'),*unittest_arguments])
