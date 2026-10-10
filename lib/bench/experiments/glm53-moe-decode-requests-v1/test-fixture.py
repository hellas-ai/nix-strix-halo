"""Local saved-ID/native-source checks; no requests, GPU or runtime binding."""
import ast
from array import array
from collections import Counter
import copy
import dataclasses
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
from types import ModuleType,SimpleNamespace as NS
import typing
import unittest
from unittest.mock import patch
import uuid

sys.dont_write_bytecode=True
HERE=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('moe_request_fixture',HERE/'prepare.py')
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
DATA=HERE/'data'
SOURCE=Path('/mnt/Home/src/nix-strix-halo-glm53-capture-cpu-fix/lib/bench/experiments/glm53-moe-decode-operands-v1')


def native_class():
    """Compile actual native dataclass without importing SGLang/Torch modules.

    The external hidden-state validator is limited to the unused False case;
    every RID/salt/batch extraction method is the actual installed method.
    """
    scope=ModuleType('actual_native_generate_req_cpu');sys.modules[scope.__name__]=scope
    scope.__dict__.update(vars(typing),dataclass=dataclasses.dataclass,field=dataclasses.field,
        copy=copy,uuid=uuid,Counter=Counter)
    def disabled_hidden_state(value):
        assert value is False
        return value
    scope.get_return_hidden_states_mode=disabled_hidden_state
    path=m.SITE/'srt/managers/io_struct.py'
    m.compile_nodes([m.actual_node(path,'GenerateReqInput',ast.ClassDef)],path,scope.__dict__)
    return scope.GenerateReqInput


class Fixture(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.value=json.loads((DATA/'requests.json').read_bytes())

    def test_saved_arrays_provenance_sampling_and_budgets(self):
        m.source_contract();m.validate_fixture(self.value)
        inventory=json.loads((DATA/'inventory.json').read_bytes())
        for name,row in inventory['files'].items():
            raw=(DATA/name).read_bytes()
            self.assertEqual((len(raw),m.sha(raw)),(row['bytes'],row['sha256']))
        self.assertEqual(self.value['provenance']['generator_sha256'],m.sha((HERE/'prepare.py').read_bytes()))
        self.assertEqual(self.value['serialization']['chat_template_kwargs'],{'thinking':True,'enable_thinking':True})
        prompts=json.loads((DATA/'prompts.json').read_bytes())
        by={(p['cohort'],p['peer']):p for p in prompts}
        for case in self.value['cohorts']:
            for i,p in enumerate(case['peers']):self.assertEqual(m.digest(by[case['label'],i]['messages']),p['messages_sha256'])
        self.assertLess(sum(r['bytes'] for r in inventory['files'].values()),m.MAX_BYTES)
        bad=copy.deepcopy(self.value);bad['cohorts'][0]['native_batch']['input_ids'][0][0]+=1
        with self.assertRaises(AssertionError):m.validate_fixture(bad)
        bad=copy.deepcopy(self.value);bad['cohorts'][0]['warmups'][0]['rid']=bad['cohorts'][0]['peers'][0]['rid']
        with self.assertRaises(AssertionError):m.validate_fixture(bad)
        bad=copy.deepcopy(self.value);bad['cohorts'][0]['native_batch']['sampling_params']['temperature']=0
        with self.assertRaises(AssertionError):m.validate_fixture(bad)
        bad=copy.deepcopy(self.value);bad['collector_cohorts'][0]['peers'][0]['origin_sha256']='0'*64
        with self.assertRaises(AssertionError):m.validate_fixture(bad)
        bad=copy.deepcopy(self.value);bad['cohorts'][0]['peers'][0]['seq_len_range'][1]=131073
        with self.assertRaises(AssertionError):m.validate_fixture(bad)
        bad=copy.deepcopy(self.value);bad['cohorts'][3]['active_tokens_64_page_bound']=196609
        with self.assertRaises(AssertionError):m.validate_fixture(bad)
        self.assertNotIn('torch',sys.modules);self.assertNotIn('triton',sys.modules)

    def test_actual_native_rid_salt_normalization_and_item_extraction(self):
        C=native_class()
        for case in self.value['cohorts']:
            obj=C(**case['native_batch']);obj.normalize_batch_and_arguments()
            self.assertEqual(obj.batch_size,case['actual_M'])
            for i,peer in enumerate(case['peers']):
                child=obj[i];child.normalize_batch_and_arguments()
                self.assertEqual((child.rid,child.cache_salt,child.input_ids),
                    (peer['rid'],peer['cache_salt'],case['native_batch']['input_ids'][i]))
                self.assertIs(obj[i],child)
        payload=copy.deepcopy(self.value['cohorts'][1]['native_batch'])
        for change in ({'rid':['same']*4},{'rid':['short']},{'cache_salt':['short']},{'cache_salt':[None]*4}):
            with self.assertRaises(ValueError):C(**(payload|change)).normalize_batch_and_arguments()
        prefixed=C(**(payload|{'rid':'prefix'}));prefixed.normalize_batch_and_arguments()
        self.assertEqual(prefixed.rid,['prefix_0','prefix_1','prefix_2','prefix_3'])

    def test_actual_producer_peer_schema_and_unselected_warmups(self):
        p=SOURCE/'producer.py'
        self.assertEqual(m.sha(p.read_bytes()),'a85695c8c51c54a7102ce5d3bb1db09de9ba6cda34eac913192135547707a1d5')
        spec=importlib.util.spec_from_file_location('moe_request_producer_cpu',p)
        producer=importlib.util.module_from_spec(spec);spec.loader.exec_module(producer)
        plan=json.loads((SOURCE/'runtime-plan-unbound.json').read_bytes())
        plan['cohorts']=self.value['collector_cohorts']
        self.assertIs(producer.validate_plan(plan,require_bound=False),plan)
        with self.assertRaises(AssertionError):producer.validate_plan(plan)
        case=self.value['cohorts'][1]
        def req(peer,rid=None):
            return NS(rid=rid or peer['rid'],cache_salt=peer['cache_salt'],
                origin_input_ids=array('q',case['native_batch']['input_ids'][case['peers'].index(peer)]),
                kv=NS(req_pool_idx=1,mamba_last_track_idx=2,mamba_last_track_seqlen=1024))
        config=NS(mhc=True,hidden_size=4096,num_hidden_layers=45,hc_mult=4)
        ps=NS(tp_size=4,attn_tp_size=4,pp_size=1,tp_rank=0,dp_size=1,attn_dp_size=1,
            attn_dcp_size=1,moe_ep_size=1,moe_dp_size=1,attn_cp_size=1)
        runner=NS(server_args=NS(disable_cuda_graph=True),is_draft_worker=False,ps=ps,
            model_config=NS(hf_text_config=config,dtype='torch.bfloat16'))
        forward=NS(spec_info=None,can_run_tbo=False,attn_tp_sequence_sharded=False,batch_size=4,
            forward_mode=NS(is_decode=lambda:True),seq_lens_cpu=[p['origin_tokens']+1 for p in reversed(case['peers'])])
        batch=NS(spec_algorithm=NS(is_none=lambda:True),reqs=[req(p) for p in reversed(case['peers'])])
        with patch.object(producer,'ENABLED',True),patch.object(producer,'load_plan',return_value=plan):
            producer._steps.clear()
            warm=NS(spec_algorithm=batch.spec_algorithm,reqs=[req(p,p['rid']+'-warm') for p in reversed(case['peers'])])
            self.assertIsNone(producer.prepare(warm,forward,runner));self.assertEqual(producer._steps,{})
            for step in range(4):self.assertEqual(producer.prepare(batch,forward,runner)['step'],step)
            self.assertIsNone(producer.prepare(batch,forward,runner))
            producer._steps.clear();batch.reqs[0].origin_input_ids[0]+=1
            with self.assertRaises(AssertionError):producer.prepare(batch,forward,runner)
        self.assertNotIn('torch',sys.modules);self.assertNotIn('triton',sys.modules)


if __name__=='__main__':unittest.main()
