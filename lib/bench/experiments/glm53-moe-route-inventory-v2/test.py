#!/usr/bin/env python3
"""Actual writer/strict-reader CPU fixtures; all captures are temporary surrogates."""
import copy
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import struct
import sys
import tempfile
from types import SimpleNamespace as NS
import unittest

sys.dont_write_bytecode=True
HERE=Path(__file__).resolve().parent

def load(path,name):
    spec=importlib.util.spec_from_file_location(name,path)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    return module

analyzer=load(HERE/'analyze.py','route_inventory_candidate')
surrogate=load(analyzer.OPERANDS/'test-producer.py','route_writer_cpu_surrogates')
REQUESTS=HERE.parent/'glm53-moe-decode-requests-v1/data/requests.json'
REQUESTS_SHA='bee754a4e36d232c985f7f406515e2d3ead465029da3f5a931daa93f0e0bc8b9'

def raw(value):return json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False).encode()
def hashed(data):return hashlib.sha256(data).hexdigest()

def routes(rank,layer,step,row):
    # Duplicate within one peer is different from sharing between peers.
    layout=[([1,1,2,3,-1,4,5,6],[1,1,1,0,1,1,0,1]),
            ([1,7,8,9,10,11,12,13],[1,1,1,0,0,0,0,0]),
            ([2,7,14,15,16,17,18,19],[1,1,1,0,0,0,0,0]),
            ([20,21,22,23,24,25,26,27],[1,1,0,0,0,0,0,0])]
    ids,weights=layout[row]
    shift=rank*40+(layer-3)*3+(0,1,5,0)[step]
    return [(-1 if e<0 else (e+shift)%288) for e in ids],weights

def make_capture(directory):
    """Run unchanged producer callbacks/Writer using CPU-backed packet tensor objects."""
    assert 'torch' not in sys.modules and 'triton' not in sys.modules
    identity=dict(pid=os.getpid(),birth=int(Path('/proc/self/stat').read_text().rsplit(')',1)[1].split()[19]),
                  boot=Path('/proc/sys/kernel/random/boot_id').read_text().strip())
    fixture=REQUESTS.read_bytes();assert hashed(fixture)==REQUESTS_SHA
    plan=json.loads((analyzer.OPERANDS/'runtime-plan-unbound.json').read_bytes())
    plan['cohorts']=json.loads(fixture)['collector_cohorts']
    root=directory/'original-native-namespace';root.mkdir()
    plan['capture_root']=str(root);plan['request_fixture']=dict(path=str(REQUESTS),sha256=REQUESTS_SHA)
    sys.modules['torch']=surrogate.TORCH
    try:
        for rank in range(4):
            p=load(analyzer.OPERANDS/'producer.py','actual_route_writer_'+str(rank));p.ENABLED=True
            for case in plan['cohorts']:
                m=case['actual_M']
                B=surrogate.Tensor((288,1024,4096),'torch.float8_e4m3fn') # Shape only, no 1.2-GiB allocation.
                Bs=surrogate.Tensor((288,8,32),'torch.float32')
                hidden=surrogate.zeros((m,4096),'torch.bfloat16')
                A=surrogate.zeros((m,4096),'torch.float8_e4m3fn');As=surrogate.zeros((m,32),'torch.float32')
                C=surrogate.zeros((m*8,1024),'torch.bfloat16')
                for step in range(4):
                    order=list(range(m)) if step%2==0 or m==1 else [2,0,3,1]
                    peers=[]
                    for row in order:
                        peer=case['peers'][row]
                        peers.append(dict(rid_sha256=peer['rid_sha256'],origin_sha256=peer['origin_sha256'],
                            origin_tokens=peer['origin_tokens'],cache_salt_sha256=peer['cache_salt_sha256'],
                            seq_len=peer['seq_len_range'][0]+step,req_slot=row+1,
                            keep_buffer_index=None,checkpoint_depth=None))
                    lengths=[peer['seq_len'] for peer in peers]
                    packet=dict(plan=plan,rank=rank,cohort=case['label'],step=step,M=m,peers=peers,
                                seq_lens=lengths,semantic_done=False)
                    forward=NS(glm53_moe_decode_operands=packet,batch_size=m,seq_lens_cpu=lengths,
                        input_ids=surrogate.integers([100+row+step for row in order]),
                        positions=surrogate.integers([n-1 for n in lengths]),
                        req_pool_indices=surrogate.integers([peer['req_slot'] for peer in peers]),
                        attn_tp_sequence_sharded=False,can_run_tbo=False)
                    for layer in p.LAYERS:
                        pairs=[routes(rank,layer,step,row) for row in order]
                        ids=surrogate.Tensor((m,8),'torch.int32',b''.join(struct.pack('<i',n) for pair in pairs for n in pair[0]))
                        weights=surrogate.Tensor((m,8),'torch.float32',b''.join(struct.pack('<f',n) for pair in pairs for n in pair[1]))
                        with p.layer_context(layer,forward):
                            p.before_gate(hidden,B,Bs,ids,weights,False,8,[128,128],False)
                            p.before_kernel(A,As,B,Bs,C,ids,weights,8,False,[128,128],1024,4096,16,2,True)
                            p.after_kernel(C,8,False)
            assert p._writer.complete
    finally:
        del sys.modules['torch']
    # An archive fetch can relocate files without rewriting the original plan.
    snapshot=directory/'snapshot';root.rename(snapshot)
    expected=dict(schema='GLM53_MOE_OPERAND_EXPECTED_PRODUCERS_V1',ranks={str(i):dict(identity) for i in range(4)})
    return snapshot,raw(plan),raw(expected)

def call(root,plan,identities):
    return analyzer.analyze(root,plan,identities,original_plan_sha256=hashed(plan),identities_sha256=hashed(identities))

class ActualWriterInventory(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp=tempfile.TemporaryDirectory();cls.directory=Path(cls.temp.name)
        cls.root,cls.plan,cls.identities=make_capture(cls.directory)
        cls.result=call(cls.root,cls.plan,cls.identities)
    @classmethod
    def tearDownClass(cls):cls.temp.cleanup()

    def test_actual_writer_independent_rank_routes_masks_and_sharing(self):
        result=self.result
        self.assertEqual([len(r['forwards']) for r in result['ranks']],[672]*4)
        self.assertEqual([r['strict_qualification']['records'] for r in result['ranks']],[2818]*4)
        self.assertEqual(result['storage_per_expert'],dict(FP8_weight_bytes=6291456,FP32_scale_bytes=1536,total_bytes=6292992))
        first=next(f for f in result['ranks'][0]['forwards'] if (f['cohort'],f['layer'],f['step'])==('14k-c4',3,0))
        self.assertEqual((first['active_slots'],first['unique_experts']),(13,9))
        self.assertEqual(first['expert_multiplicity'],[[1,3],[2,2],[4,1],[6,1],[7,2],[8,1],[14,1],[20,1],[21,1]])
        self.assertEqual(first['shared_across_request_experts'],[1,2,7])
        self.assertEqual(first['request_count_per_expert'][:2],[[1,2],[2,2]])
        self.assertEqual(first['peers'][0]['negative_id_slots'],1)
        self.assertEqual(first['peers'][0]['zero_weight_slots'],2)
        self.assertEqual(first['conditional_distinct_storage']['total_bytes'],9*6292992)
        self.assertEqual(first['conditional_no_reuse_per_active_slot_reference']['total_bytes'],13*6292992)
        c1=next(f for f in result['ranks'][0]['forwards'] if (f['cohort'],f['layer'],f['step'])==('14k-c1',3,0))
        self.assertEqual(c1['shared_across_request_experts'],[])
        self.assertEqual(c1['experts_with_repeated_slots'],[1])
        other=next(f for f in result['ranks'][1]['forwards'] if (f['cohort'],f['layer'],f['step'])==('14k-c4',3,0))
        self.assertEqual(other['shared_across_request_experts'],[41,42,47])
        self.assertNotEqual(other['payload_field_sha256'],first['payload_field_sha256'])

    def test_step_union_reuse_and_rid_correspondence_after_row_permutation(self):
        rank=self.result['ranks'][0]
        window=next(w for w in rank['four_step_windows'] if (w['cohort'],w['layer'])==('14k-c4',3))
        self.assertEqual(window['union_experts'],[1,2,3,4,5,6,7,8,9,11,12,13,14,15,19,20,21,22,25,26])
        self.assertEqual(window['adjacent_steps'][0]['intersection'],[2,7,8,21])
        rid=next(f for f in rank['forwards'] if (f['cohort'],f['layer'],f['step'])==('14k-c4',3,0))['peers'][0]['rid_sha256']
        peer=next(p for p in window['adjacent_steps'][0]['per_peer'] if p['rid_sha256']==rid)
        self.assertEqual(peer['intersection'],[2]);self.assertEqual(peer['new_experts'],[3,5,7])
        self.assertEqual(window['conditional_union_storage']['total_bytes'],20*6292992)
        self.assertEqual(window['conditional_no_cross_step_reuse_reference']['total_bytes'],36*6292992)
        totals=next(t for t in rank['cohort_totals'] if t['cohort']=='14k-c4')
        self.assertEqual(totals['distinct_layer_expert_pairs_across_four_steps'],42*20)
        self.assertEqual(totals['sum_active_slots'],42*4*13)

    def test_missing_capture_rejected_before_any_aggregation(self):
        path=self.root/'rank-3/records.jsonl';original=path.read_bytes()
        try:
            path.write_bytes(b'\n'.join(original.splitlines()[:-1])+b'\n')
            with self.assertRaisesRegex(AssertionError,'Incomplete or extra records'):call(self.root,self.plan,self.identities)
        finally:path.write_bytes(original)
        rank=self.root/'rank-3';moved=self.directory/'missing-rank';rank.rename(moved)
        try:
            with self.assertRaises(AssertionError):call(self.root,self.plan,self.identities)
        finally:moved.rename(rank)

    def test_payload_corruption_and_wrong_independent_identity_refused(self):
        path=self.root/'rank-2/operands.bin';original=path.read_bytes()
        try:
            damaged=bytearray(original);damaged[32]^=1;path.write_bytes(damaged)
            with self.assertRaisesRegex(AssertionError,'Packet hash mismatch'):call(self.root,self.plan,self.identities)
        finally:path.write_bytes(original)
        wrong=json.loads(self.identities);wrong['ranks']['1']['birth']+=1
        with self.assertRaises(AssertionError):call(self.root,self.plan,raw(wrong))

    def test_original_plan_not_rewritten_and_explicit_byte_pins_required(self):
        plan=json.loads(self.plan)
        self.assertNotEqual(str(self.root),plan['capture_root'])
        self.assertEqual(self.result['original_plan_raw_sha256'],hashed(self.plan))
        plan['capture_root']=str(self.root)
        with self.assertRaises(AssertionError):call(self.root,raw(plan),self.identities)
        with self.assertRaisesRegex(AssertionError,'Caller-pinned'):
            analyzer.analyze(self.root,self.plan,self.identities,original_plan_sha256='0'*64,identities_sha256=hashed(self.identities))

    def test_fresh_output_refusals_and_no_GPU_library_import(self):
        file=self.directory/'present.json';file.write_text('{}')
        with self.assertRaises(AssertionError):analyzer.fresh_output(file,self.root)
        link=self.directory/'link';link.symlink_to(self.root,target_is_directory=True)
        with self.assertRaises(AssertionError):analyzer.fresh_output(link/'invent.json',self.root)
        with self.assertRaises(AssertionError):analyzer.fresh_output(self.root/'new.json',self.root)
        self.assertNotIn('torch',sys.modules);self.assertNotIn('triton',sys.modules)

class StorageSource(unittest.TestCase):
    def test_actual_source_allocation_and_all_header_coverage(self):
        proof=load(HERE/'storage-proof.py','route_storage_proof').build()
        self.assertEqual(proof,json.loads((HERE/'storage-contract.json').read_bytes()))
        self.assertEqual(proof['checkpoint']['checked_header_count'],42*288*6)
        self.assertEqual(proof['source_proof']['shapes']['w2_weight']['shape'],[288,4096,512])
        self.assertEqual(proof['source_proof']['shapes']['w2_weight_scale_inv']['shape'],[288,32,4])
        self.assertNotIn('torch',sys.modules);self.assertNotIn('triton',sys.modules)

if __name__=='__main__':unittest.main()
