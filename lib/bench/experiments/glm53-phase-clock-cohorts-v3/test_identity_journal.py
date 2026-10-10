"""Actual observer identity/persistence/emitter/filter CPU controls; no HIP load."""
import copy
import ctypes
import hashlib
import json
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

context=None  # Bound by the actual repository/installed source gate.


def fixture():
    module=context.load()
    device,native=context.support.Device(),context.support.Native()
    native.khz_value=99810
    temporary=tempfile.TemporaryDirectory(prefix='glm53-phase-identity-CPU-')
    root=Path(temporary.name);provider=root/'libamdhip64.so';provider.write_bytes(b'CPU fake provider; never loaded')
    pin=hashlib.sha256(provider.read_bytes()).hexdigest()
    names={name for values in module.HIP_SYMBOLS.values() for name in values}
    library=NS(**{name:NS(name=name,address=0x10000+i*8) for i,name in enumerate(sorted(names))})
    native.lib=library
    mutable=NS(path=provider,base=0x4000)
    def dladdr(address,pointer):
        pointer._obj.filename=os.fsencode(mutable.path)
        pointer._obj.base=mutable.base
        return 1
    dl=NS(dladdr=dladdr)
    def cdll(path,**kwargs):
        if path is None:return dl
        if path=='CPU_TORCH_ALREADY_LOADED' and kwargs.get('mode')==os.RTLD_LOCAL|os.RTLD_NOLOAD:return library
        raise AssertionError('Unexpected library load')
    model=type('Glm5NextForConditionalGeneration',(),{})()
    model.model=NS(layers=[NS(layer_id=i,is_linear_attn=i%4!=3,is_nextn=False,
        self_attn=NS(o_proj=NS(),do_fuse_qkvbfg=True),mlp=NS(num_fused_shared_experts=0)) for i in range(45)])
    model.model.layers[24].mlp=type('DeepseekV2MoE',(),{'num_fused_shared_experts':0})()
    attn=model.model.layers[24].self_attn;attn.local_num_heads,attn.head_dim,attn.conv_size=16,128,4
    config=NS(model_type='glm5_next_text',hidden_size=4096,num_hidden_layers=45,hc_mult=4)
    backend=type('FullCudaGraphBackend',(),{})
    runner=NS(model_runner=NS(model_config=NS(hf_config=NS(text_config=config)),is_draft_worker=False,
        spec_algorithm=NS(is_none=lambda:True),ps=NS(pp_size=1,tp_size=4,tp_rank=0),model=model,
        server_args=NS(enable_torch_compile=False)),backend=backend(),capture_bs=[1,2,3,4],captured_req_width=1,
        capture_forward_mode=NS(is_decode=lambda:True),enable_two_batch_overlap=False,enable_pdmux=False,device_module=device)
    torch=NS(version=NS(hip='CPU_STUB'),_C=NS(__file__='CPU_TORCH_ALREADY_LOADED'))
    real_import=__import__
    def imports(name,*args,**kwargs):
        if name=='torch':return torch
        if name=='sglang.srt.model_executor.runner_backend.full_cuda_graph_backend':return NS(FullCudaGraphBackend=backend)
        return real_import(name,*args,**kwargs)
    output=root/('identity-rank0-pid%d.json'%os.getpid());rows=[]
    with patch('builtins.__import__',side_effect=imports),patch.object(module,'Native',return_value=native),\
        patch.object(module,'_HIP_mappings',return_value={str(provider):pin}),\
        patch.object(module.ctypes,'CDLL',side_effect=cdll),\
        patch.object(module.ctypes,'cast',side_effect=lambda symbol,kind:NS(value=symbol.address)),\
        patch.object(module.time,'monotonic_ns',return_value=1_500_000),\
        patch.object(module.logger,'info',side_effect=lambda format,value:rows.append(json.loads(value))),\
        patch.dict(os.environ,{'SGLANG_GLM53_PHASE_CLOCK_LIBRARY':'CPU_ONLY_NATIVE',
            'SGLANG_GLM53_PHASE_CLOCK_HIP_ELF':str(provider),'SGLANG_GLM53_PHASE_CLOCK_HIP_ELF_SHA256':pin,
            'SGLANG_GLM53_PHASE_CLOCK_IDENTITY_OUTPUT':str(root/'identity-rank{rank}-pid{pid}.json')}):
        clock=module.make_phase_clock(runner)
    # Retain the same production emitter provenance wrapper, with only sink swapped.
    identity=rows[0]
    clock.emit=lambda row:rows.append(dict(row,birth=identity['birth'],boot=identity['boot'],
                                          startup_identity_sha256=identity['startup_identity_sha256']))
    @module.target_forward
    def forward(self):return 123
    for size in range(1,5):
        with clock.capture(context.Key(size,None,None,None)):
            device.capturing=True;assert forward(model)==123;device.capturing=False
    for sequence,size in enumerate((1,4)):
        clock.step=63+sequence*64
        metadata=dict(forward_mode='DECODE',raw_batch_size=size,raw_num_tokens=size,captured_key_size=size,
            capture_size_unit='requests',captured_num_tokens=size,captured_tokens_per_request=1,ragged_verify=False,
            attention_variant=None,lora_variant=None,stream_index=None,live_context_lengths=[14000]*size,live_context_max=14000)
        with patch.object(module.time,'monotonic_ns',return_value=5_000_000+sequence*1_000_000):
            slot=clock.begin(context.Key(size,None,None,None),lambda:metadata)
        with patch.object(module.time,'monotonic_ns',return_value=5_100_000+sequence*1_000_000):clock.end(slot)
        native.data[slot['index']]=[1000,5000]+[0]*4094
        slot['event'].complete=True;clock.step+=1;clock.poll()
    filter=context.read_module('phase_journal_CPU',context.HERE/'phase_journal.py')
    binding={key:identity[key] for key in ('pid','birth','boot','rank','provider_path','provider_sha256')}
    binding.update(expected_capture_keys=[dict(captured_key_size=size,attention_variant=None,lora_variant=None,stream_index=None)
        for size in range(1,5)],sample_every=64)
    windows=dict(startup_start_ns=1_000_000,startup_end_ns=3_000_000,measurement_start_ns=4_000_000,
                 measurement_end_ns=8_000_000,publication_end_ns=10_000_000)
    def envelope(row):
        mono=2_000_000 if row['record'] in ('hip_identity','capture_inventory') else row['host_select_monotonic_ns']+500_000
        return dict(MESSAGE='[fixed formatter] GLM53_PHASE_CLOCK '+json.dumps(row,sort_keys=True),
            _PID=str(binding['pid']),_BOOT_ID=binding['boot'].replace('-',''),
            __MONOTONIC_TIMESTAMP=str(mono//1000),__REALTIME_TIMESTAMP=str(10**15+mono//1000))
    entries=[envelope(row) for row in rows]
    return NS(module=module,clock=clock,native=native,temporary=temporary,provider=provider,pin=pin,
        cdll=cdll,mutable=mutable,library=library,torch=torch,output=output,rows=rows,binding=binding,
        windows=windows,entries=entries,envelope=envelope,filter=filter)


class Tests(unittest.TestCase):
    def test_actual_factory_identity_and_durable_exact_file(self):
        x=fixture();self.addCleanup(x.temporary.cleanup)
        identity=x.rows[0];stored=json.loads(x.output.read_text())
        self.assertEqual(hashlib.sha256(x.output.read_bytes()).hexdigest(),identity['startup_identity_sha256'])
        self.assertEqual(stored,{k:v for k,v in identity.items() if k!='startup_identity_sha256'})
        self.assertEqual(x.filter.HIP_SYMBOLS,x.module.HIP_SYMBOLS)
        self.assertEqual(len(identity['api_symbols']),31)
        self.assertEqual(identity['narrow_HIP_mappings'],{str(x.provider):x.pin})
        self.assertEqual(x.output.stat().st_mode&0o777,0o600)
        self.assertEqual(x.module.identity_output_path(stored,str(x.output.parent/'identity-rank{rank}-pid{pid}.json')),str(x.output))
        for template in (str(x.output),str(x.output.parent/'identity-pid{pid}.json'),
                         str(x.output.parent/'..'/x.output.parent.name/'identity-rank{rank}-pid{pid}.json')):
            with self.assertRaisesRegex(RuntimeError,'OUTPUT_TEMPLATE'):
                x.module.identity_output_path(stored,template)
        with self.assertRaises(FileExistsError):x.module.persist_identity(stored,str(x.output))
        link=x.output.parent/'link';link.symlink_to(x.output.parent,target_is_directory=True)
        with self.assertRaises(OSError):x.module.persist_identity(stored,str(link/x.output.name))
        with self.assertRaisesRegex(RuntimeError,'OUTPUT_PATH'):
            x.module.persist_identity(stored,str(x.output.parent/'..'/x.output.parent.name/x.output.name))

    def test_actual_identity_provider_base_inventory_and_birth_negatives(self):
        x=fixture();self.addCleanup(x.temporary.cleanup)
        def resolved():return x.module.resolved_HIP_identity(x.torch,x.native,str(x.provider),x.pin,0)
        with patch.object(x.module.ctypes,'CDLL',side_effect=x.cdll),\
            patch.object(x.module.ctypes,'cast',side_effect=lambda symbol,kind:NS(value=symbol.address)),\
            patch.object(x.module,'_HIP_mappings',return_value={str(x.provider):x.pin}):
            self.assertEqual(resolved()['provider_sha256'],x.pin)
            with self.assertRaisesRegex(RuntimeError,'EXPECTED_HIP_PIN'):
                x.module.resolved_HIP_identity(x.torch,x.native,str(x.provider),'0'*64,0)
            other=x.provider.with_name('different.so');other.write_bytes(b'wrong provider');x.mutable.path=other
            with self.assertRaisesRegex(RuntimeError,'SYMBOL_PROVIDER'):resolved()
            x.mutable.path=x.provider
            real_process=x.module._process_identity();changed=dict(real_process,birth=real_process['birth']+1)
            with patch.object(x.module,'_process_identity',side_effect=[real_process,changed]):
                with self.assertRaisesRegex(RuntimeError,'PROCESS_CHANGED'):resolved()
            original=x.cdll(None).dladdr;calls=[0]
            def base_change(address,pointer):
                result=original(address,pointer);calls[0]+=1
                if calls[0]==2:pointer._obj.base+=1
                return result
            with patch.object(x.cdll(None),'dladdr',side_effect=base_change):
                with self.assertRaisesRegex(RuntimeError,'SYMBOL_BASE'):resolved()
        with patch.object(x.module,'_HIP_mappings',return_value={str(x.provider):x.pin,str(other):'0'*64}):
            with self.assertRaisesRegex(RuntimeError,'MAPPED_HIP_INVENTORY'):resolved()

    def test_actual_emitter_filter_complete_and_publication_grace(self):
        x=fixture();self.addCleanup(x.temporary.cleanup)
        report=x.filter.filter_entries(x.entries,x.binding,x.windows)
        self.assertEqual(report['status'],'PASS_COMPLETE_WHOLE_PHASE_TRACE')
        self.assertEqual(report['completed_measurement_steps'],[64,128])
        self.assertEqual(report['final_pending_samples'],[])
        self.assertFalse(any(report['counts'].values()))
        self.assertEqual(len(report['sanitized_records']),9)
        self.assertEqual(report['captured_key_count'],4)
        # A completed part published after measurement is matched by its arm.
        later=copy.deepcopy(x.entries);later[-1]['__MONOTONIC_TIMESTAMP']='9000'
        self.assertEqual(x.filter.filter_entries(later,x.binding,x.windows)['status'],'PASS_COMPLETE_WHOLE_PHASE_TRACE')
        for record in report['sanitized_records']:
            if record['record']['record']=='sample_part':
                self.assertEqual(record['record']['clock_khz'],99810)
                self.assertEqual(record['record']['intervals'][0]['elapsed_us'],4000*1000/99810)

    def test_actual_filter_structural_identity_and_numeric_corruptions(self):
        x=fixture();self.addCleanup(x.temporary.cleanup)
        original=x.rows
        cases=[]
        def mutated(index,update):
            rows=copy.deepcopy(original);update(rows[index]);cases.append([x.envelope(row) for row in rows])
        mutated(0,lambda row:row.update(provider_sha256='0'*64))
        mutated(1,lambda row:row['capture_key'].update(captured_key_size=3))
        mutated(5,lambda row:row.update(sampled_step=65))
        mutated(6,lambda row:row.update(sample_slot=True))
        mutated(6,lambda row:row.update(clock_khz=100001))
        mutated(6,lambda row:row['intervals'][0].update(end_tick=999))
        mutated(6,lambda row:row['intervals'][0].update(operand_geometry={'secret':'PRIVATE_SENTINEL'}))
        mutated(6,lambda row:row.update(secret='PRIVATE_SENTINEL'))
        cases.extend((x.entries[:-1],x.entries+[x.entries[-1]],x.entries[1:]))
        wrong=copy.deepcopy(x.entries);wrong[-1]['_BOOT_ID']='0'*32;cases.append(wrong)
        wrong=copy.deepcopy(x.entries);wrong[-1]['__CURSOR']={'secret':'PRIVATE_SENTINEL'};cases.append(wrong)
        for entries in cases:
            with self.subTest(case=len(entries)):
                result=x.filter.filter_entries(entries,x.binding,x.windows)
                self.assertNotEqual(result['status'],'PASS_COMPLETE_WHOLE_PHASE_TRACE')
                self.assertNotIn('PRIVATE_SENTINEL',json.dumps(result))
        pending=x.filter.filter_entries(x.entries[:-1],x.binding,x.windows)
        self.assertEqual(pending['final_pending_samples'],[{'sampled_step':128,'sample_slot':0,'window':'measurement'}])
        self.assertEqual(x.filter.filter_entries(x.entries+[x.entries[-1]],x.binding,x.windows)['counts']['duplicate_parts'],1)

    def test_actual_filter_partial_drop_truncation_and_unknown_bytes(self):
        x=fixture();self.addCleanup(x.temporary.cleanup)
        rows=copy.deepcopy(x.rows);part=rows[6]
        part.update(status='INVALID_PARTIAL',invalid_count=1,interval_count=0,intervals=[],
            invalid=[dict(phase='full_forward',layer=-1,ordinal=0,reason='MISSING_OR_REVERSED_ENDPOINT')])
        report=x.filter.filter_entries([x.envelope(row) for row in rows],x.binding,x.windows)
        self.assertEqual(report['counts']['partial_samples'],1);self.assertEqual(report['final_pending_samples'],[])
        self.assertNotEqual(report['status'],'PASS_COMPLETE_WHOLE_PHASE_TRACE')
        drop={key:rows[7][key] for key in x.filter.PROVENANCE}
        drop.update(record='sample_dropped',status='INVALID_BUSY_SLOTS',sampled_step=192,
            host_select_monotonic_ns=7_000_000,dropped_busy_slots=1)
        report=x.filter.filter_entries(x.entries+[x.envelope(drop)],x.binding,x.windows)
        self.assertEqual(report['counts']['drop_samples'],1)
        self.assertNotEqual(report['status'],'PASS_COMPLETE_WHOLE_PHASE_TRACE')
        self.assertTrue(x.filter.filter_entries(x.entries,x.binding,x.windows,truncated=True)['truncated'])
        bad=dict(x.entries[-1]);bad['MESSAGE']='GLM53_PHASE_CLOCK {"secret":"PRIVATE_SENTINEL"}'
        report=x.filter.filter_entries(x.entries+[bad],x.binding,x.windows)
        self.assertNotIn('PRIVATE_SENTINEL',json.dumps(report));self.assertTrue(report['rejected_sha256'])
        duplicate=dict(x.entries[-1]);duplicate['MESSAGE']='GLM53_PHASE_CLOCK {"record":"sample_part","record":"PRIVATE_SENTINEL"}'
        self.assertNotIn('PRIVATE_SENTINEL',json.dumps(x.filter.filter_entries([duplicate],x.binding,x.windows)))

    def test_actual_node_collect_mocked_command_bounds_and_no_raw_export(self):
        x=fixture();self.addCleanup(x.temporary.cleanup)
        raw=('\n'.join(json.dumps(row) for row in x.entries)+'\n').encode()
        with patch.object(x.filter,'process_matches',return_value=True),\
            patch.object(x.filter,'bounded_query',return_value=(raw,False)) as query:
            report=x.filter.collect_node(x.binding,x.windows,10**18,10**18+10**9)
        self.assertEqual(report['status'],'PASS_COMPLETE_WHOLE_PHASE_TRACE')
        argv=query.call_args.args[0]
        self.assertIn('_PID='+str(x.binding['pid']),argv)
        self.assertIn('_BOOT_ID='+x.binding['boot'].replace('-',''),argv)
        self.assertIn('--lines=10001',argv)
        self.assertFalse(report['raw_journal_persisted'])
        with patch.object(x.filter,'process_matches',return_value=True),\
            patch.object(x.filter,'bounded_query',return_value=(b'PRIVATE_SENTINEL',True)),\
            patch.object(x.filter,'MAX_BYTES',1):
            failed=x.filter.collect_node(x.binding,x.windows,10**18,10**18+10**9)
        self.assertEqual(failed['status'],'INVALID_QUERY_TRUNCATED')
        self.assertNotIn('PRIVATE_SENTINEL',json.dumps(failed))
        with patch.object(x.filter,'process_matches',side_effect=[True,False]),\
            patch.object(x.filter,'bounded_query',return_value=(raw,False)):
            self.assertEqual(x.filter.collect_node(x.binding,x.windows,10**18,10**18+10**9)['status'],'INVALID_NODE_IDENTITY_CHANGED')
        with patch.object(x.filter,'process_matches',return_value=False),\
            patch.object(x.filter,'bounded_query',side_effect=AssertionError('query after invalid identity')):
            self.assertEqual(x.filter.collect_node(x.binding,x.windows,10**18,10**18+10**9)['status'],'INVALID_NODE_IDENTITY_BEFORE')
        with patch.object(x.filter.Path,'read_text',side_effect=FileNotFoundError):
            self.assertFalse(x.filter.process_matches(x.binding))


    def test_actual_bounded_reader_pipe_limit_and_owned_child_only(self):
        x=fixture();self.addCleanup(x.temporary.cleanup)
        class Child:
            def __init__(self,contents):
                read,write=os.pipe();os.write(write,contents);os.close(write)
                self.stdout=os.fdopen(read,'rb');self.kills=0;self.waits=0
            def kill(self):self.kills+=1
            def wait(self,timeout):self.waits+=1;return 0
        child=Child(b'1234')
        with patch.object(x.filter.subprocess,'Popen',return_value=child):
            self.assertEqual(x.filter.bounded_query(['CPU_ONLY_JOURNAL']), (b'1234',False))
        self.assertEqual((child.kills,child.waits),(0,1));self.assertTrue(child.stdout.closed)
        child=Child(b'1234')
        with patch.object(x.filter.subprocess,'Popen',return_value=child),patch.object(x.filter,'MAX_BYTES',2):
            self.assertEqual(x.filter.bounded_query(['CPU_ONLY_JOURNAL']), (b'123',True))
        self.assertEqual((child.kills,child.waits),(1,1));self.assertTrue(child.stdout.closed)
        child=Child(b'1234')
        with patch.object(x.filter.subprocess,'Popen',return_value=child),                patch.object(x.filter.time,'monotonic',side_effect=[0,36]):
            with self.assertRaises(x.filter.subprocess.TimeoutExpired):x.filter.bounded_query(['CPU_ONLY_JOURNAL'])
        self.assertEqual((child.kills,child.waits),(1,1));self.assertTrue(child.stdout.closed)
