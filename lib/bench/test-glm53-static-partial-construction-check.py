#!/usr/bin/env python3
"""Focused local request/parent bindings; no HTTP or native result simulation."""
import importlib.util
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

sys.dont_write_bytecode=True
HERE=Path(__file__).parent

def load(name,path):
    spec=importlib.util.spec_from_file_location(name,path)
    m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m


class Check(unittest.TestCase):
    def test_real_prompts_sealed_ids_cache_namespaces_and_hook_counts(self):
        m=load('static_request_bindings',HERE/'glm53-static-partial-construction-check.py')
        p=m.plan();seal=m.sealed();parser=m.load('partial_parser',m.PARSER,m.M.PARSER_SHA)
        rows={r['label']:r for r in p['requests']}
        self.assertEqual(p['threshold_policy'],m.M.load('threshold_original',m.FORCED,m.FORCED_SHA).threshold_policy())
        self.assertEqual(rows[m.ALIGNED_SEED]['payload']['input_ids'],rows[m.COLD]['payload']['input_ids'][:1024])
        self.assertEqual([rows[k]['expected_cached_tokens'] for k in m.TARGETS],[0,1024,1024])
        identities=set();records=positive=responses=calls=0
        for phase in ('A','B'):
            for kind in ('scores','full'):
                bodies={}
                for group in p['groups']:
                    calls+=1
                    for label in group:
                        row=rows[label];case,body=m.body(row,kind,phase,'0',seal,parser)
                        self.assertEqual(m.M.digest(case['input_ids']),row['sha256'])
                        ids=body['sampling_params']['custom_params']['glm53_forced_decode_ids']
                        original=m.COLD if label in m.TARGETS else 'partial-seed' if label==m.ALIGNED_SEED else label
                        self.assertEqual(ids,seal['ids'][kind][original])
                        self.assertEqual(len(ids),case['max_new_tokens'])
                        self.assertNotIn(body['rid'],identities);identities.add(body['rid'])
                        responses+=1;records+=len(ids);positive+=len(ids)-1;bodies[label]=body
                self.assertEqual(bodies['partial-seed']['cache_salt'],bodies[m.PACKED]['cache_salt'])
                self.assertEqual(bodies[m.ALIGNED_SEED]['cache_salt'],bodies[m.ALIGNED]['cache_salt'])
                self.assertEqual(len({bodies[k]['cache_salt'] for k in m.TARGETS}),3)
                self.assertEqual(p['groups'][1],['partial-filler','partial-seed'])
        self.assertEqual((calls,responses,records,positive),(20,24,228,204))
        self.assertEqual(m.M.sha(m.SEAL),m.SEAL_SHA)
        self.assertNotIn('torch',sys.modules)

    def test_actual_outer_argv_selects_static_parent_and_same_candidate_environment(self):
        outer=load('static_outer_bindings',HERE/'glm53-static-partial-construction-supervisor.py').supervisor()
        parent=load('static_parent_bindings',HERE/'glm53-static-partial-construction-arm.py')
        reused=parent.arm();original=load('original_numeric_parent',parent.BASE)
        self.assertEqual(reused.candidate_env('0'),original.candidate_env('0'))
        class SelectedParent(Exception):pass
        selected=[]
        def execute(args):selected.append(args);raise SelectedParent()
        reused.execute=execute
        argv=outer.argv('0','codex-static-partial-construction-v1')
        with patch.object(parent,'arm',return_value=reused),patch.object(sys,'argv',[argv[2],*argv[3:]]):
            with self.assertRaises(SelectedParent):parent.main()
        self.assertEqual(selected[0].adaptive,'0');self.assertTrue(selected[0].run)
        self.assertTrue(selected[0].campaign_lock_held)
        self.assertEqual(reused.NUMERIC,parent.CHECK)
        self.assertNotIn('torch',sys.modules)


if __name__=='__main__':unittest.main()
