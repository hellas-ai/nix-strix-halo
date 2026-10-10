#!/usr/bin/env python3
"""Saved-data corruption and BF16 ordering controls; no native dependencies."""
import copy
import importlib.util
import json
from pathlib import Path
import struct
import tempfile
import unittest
from unittest import mock

HERE=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('placement_comparison_cpu',HERE/'compare-rows.py')
C=importlib.util.module_from_spec(spec);spec.loader.exec_module(C)
PACKET=C.G/'codex/bf16-projection-placement-root-terminal-packet-v1.json'
PACKET_SHA='36014e09a4580ec7b66a951bdf7c16baf314f0adff4c1db77aa3742620068a9c'
RUN=C.G/'runs/codex-bf16-projection-placement-v1'
FIXTURE=C.G/'codex/bf16-projection-placement-owned-fixture-v1'


class Tests(unittest.TestCase):
    def test_BF16_ordering_zeros_nan_and_Inf_are_separate(self):
        pack=lambda *w:struct.pack('<'+'H'*len(w),*w)
        result=C.distance(pack(0x3f80,0xbf80,0,0x7fc1,0x7f80),pack(0x3f81,0xbf81,0x8000,0xffc2,0xff80))
        self.assertEqual(result['bits_differing'],5)
        self.assertEqual(result['finite_pairs'],3)
        self.assertEqual(result['finite_BF16_steps_max'],1)
        self.assertEqual(result['finite_BF16_steps_histogram']['1'],2)
        self.assertEqual(result['signed_zero_bits_differing'],1)
        self.assertEqual(result['nan_payload_or_sign_differing'],1)
        self.assertEqual(result['nonfinite_bits_differing'],2)
        self.assertEqual(C.distance(pack(0x8001),pack(1))['finite_BF16_steps_max'],2)
        with self.assertRaises(ValueError):C.distance(b'1',b'1')

    def test_actual_packet_and_closure_then_terminal_corruptions(self):
        evidence=C.completed(RUN,FIXTURE,PACKET,PACKET_SHA)
        self.assertEqual(evidence[str(PACKET)],PACKET_SHA)
        with self.assertRaisesRegex(ValueError,'ROOT_TERMINAL_PIN_REQUIRED'):C.completed(RUN,FIXTURE,PACKET,None)
        with self.assertRaisesRegex(ValueError,'ROOT_TERMINAL_PACKET_HASH'):C.completed(RUN,FIXTURE,PACKET,'0'*64)
        packet=json.loads(PACKET.read_bytes())
        with tempfile.TemporaryDirectory() as directory:
            for modify in [lambda r:r.__setitem__('actual_tool_exit',False),lambda r:r.__setitem__('actual_tool_exit',1),
                           lambda r:r.__setitem__('status','RUNNING'),lambda r:r['parent_result'].__setitem__('sha256','0'*64)]:
                changed=copy.deepcopy(packet);modify(changed)
                p=Path(directory)/'changed.json';p.write_text(json.dumps(changed))
                with self.assertRaises(ValueError):C.completed(RUN,FIXTURE,p,C.file_sha(p))
        original=json.loads
        def corrupted(raw,*args,**kwargs):
            result=original(raw,*args,**kwargs)
            if isinstance(result,dict) and result.get('status')=='COMPLETE_INDEPENDENT_COMPONENTS':
                result['cleanup']['aggregate']['remaining_owned_descendants']=[99999999]
            return result
        with mock.patch.object(C.json,'loads',side_effect=corrupted):
            with self.assertRaisesRegex(ValueError,'OUTER_COMPLETE_RETAINED_EX_ZERO'):C.completed(RUN,FIXTURE,PACKET,PACKET_SHA)

    def test_targeted_actual_capture_fields_and_inputs(self):
        p,s,reader,pins=C.sources();refs,evidence=C.captured_rows(reader)
        self.assertEqual(len(refs),12)
        self.assertEqual(len({r['metadata']['input_sha256'] for r in refs.values()}),1)
        self.assertEqual({rank:C.distance(refs[(rank,'cold')]['raw'],refs[(rank,'seed')]['raw'])['bits_differing'] for rank in range(4)},
                         {0:3,1:9,2:5,3:4})
        self.assertTrue(all(refs[(r,'seed')]['raw']==refs[(r,'packed')]['raw'] for r in range(4)))
        with mock.patch.object(C,'CAPTURE_RECEIPT_SHA','0'*64):
            with self.assertRaisesRegex(ValueError,'COMPLETE_CAPTURE_RECEIPT_HASH'):C.captured_rows(reader)

    def test_fresh_output_refuses_existing_symlink_and_protected_tree(self):
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'out.json';C.write_fresh(path,{'value':1})
            with self.assertRaisesRegex(ValueError,'FRESH_OUTPUT'):C.write_fresh(path,{'value':2})
            self.assertEqual(json.loads(path.read_bytes()),{'value':1})
            link=Path(directory)/'linked';link.symlink_to(directory,target_is_directory=True)
            with self.assertRaisesRegex(ValueError,'PATH_SYMLINK'):C.write_fresh(link/'fresh.json',{})
            with self.assertRaisesRegex(ValueError,'PROTECTED_OUTPUT'):C.write_fresh(Path(directory)/'fresh.json',{},(directory,))
        with self.assertRaisesRegex(ValueError,'PROTECTED_OUTPUT'):C.write_fresh(HERE/'should-not-exist.json',{})

    def test_actual_complete_comparison_interning_is_lossless(self):
        result=C.assess(RUN,FIXTURE,PACKET,PACKET_SHA)
        self.assertEqual((result['rows'],result['comparisons']),(48,144))
        self.assertEqual(len(result['row_comparisons']),48)
        used=set()
        for row in result['row_comparisons']:
            for label,key in row['comparisons'].items():
                metrics=result['unique_comparisons'][key];used.add(key)
                self.assertEqual(key,C.sha(json.dumps(metrics,sort_keys=True,separators=(',',':'),allow_nan=False).encode()))
                self.assertEqual(set(metrics),set(C.SEGMENTS))
        self.assertEqual(used,set(result['unique_comparisons']))
        self.assertTrue(all(all(v is True for k,v in r.items() if k!='saved_cold_vs_seed_full_QKV') for r in result['rank_summary'].values()))
        self.assertEqual(result['model_loaded_weights'],'UNOBSERVED')
        self.assertEqual(result['component_cause'],'UNASSIGNED')


if __name__=='__main__':unittest.main()
