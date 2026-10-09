"""CPU-only source-emitter and fail-closed geometry/capture controls."""
import importlib.util
import io
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import patch


def load(name,path):
    spec=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m

depth=load('depth_check',Path(__file__).with_name('glm53-cache-depth-check.py'))
runtime=Path('/nix/store/96558ww9zkpjw9igr00m6lhabva6xjj2-sglang-rocm-gfx1151-0.5.20')
emitter=load('actual_installed_depth',runtime/'lib/python3.13/site-packages/sglang/srt/mem_cache/glm53_cache_depth_diagnostic.py')
reference=Path('/mnt/Home/src/nixos-config/artifacts/glm53-campaign/runs/codex-plain-adaptive-cache-v1/cache-plan.json')


def journals(directory,plan,wrong_partial=False):
    paths={}
    for host,rank in depth.RANKS.items():
        lines=[]
        def logger(fmt,body):lines.append(f'[2026-10-09 TP{rank}] '+fmt%body+'\n')
        with patch.object(emitter,'ENABLED',True),patch.object(emitter.logger,'info',side_effect=logger):
            for item in plan['requests']:
                cases=plan['expected_seed_geometry'].get(item['label'],[{'prefix':0,'extend':item['prompt_len'],'tracked_depth':item['prompt_len']//1024*1024 or None}])
                for case in cases:
                    prefix,length=case['prefix'],case['extend'];saved=case.get('tracked_depth')
                    if wrong_partial and item['label']=='partial-seed' and prefix==576:saved=1600
                    req=NS(rid=item['payload']['rid'],prefix_indices=range(prefix),extend_range=NS(start=prefix,end=prefix+length),
                           mamba_branching_seqlen=None,kv=NS(mamba_last_track_seqlen=saved))
                    cache=NS(tree_core=NS(is_eagle=False),page_size=1024)
                    effective=saved or 0
                    finished=prefix+length==item['prompt_len']
                    emitter.emit(cache,req,stage='before_mamba_prepare',finished=finished,available_raw_token_count=prefix+length,
                                 effective_cache_depth=effective,raw_key_token_count=effective)
                    stage='before_insert' if effective else 'skip_insert'
                    emitter.emit(cache,req,stage=stage,finished=finished,available_raw_token_count=prefix+length,
                                 effective_cache_depth=effective,raw_key_token_count=effective,key_floor=effective//1024*1024)
        out=io.StringIO();depth.filter_stream(lines,out)
        path=directory/(host+'-journal.jsonl');path.write_text(out.getvalue());paths[host]=path
    return paths


class GeometryCPU(unittest.TestCase):
    def test_static_plan_retains_requests_and_requires_both_old_state_and_no_new_tail_state(self):
        original=json.loads(reference.read_text());plan=depth.static_plan(original)
        self.assertEqual(plan['requests'],original['requests'])
        self.assertEqual(plan['execution_groups'],original['execution_groups'])
        self.assertEqual(original['configuration']['SGLANG_GLM53_ADAPTIVE_PREFILL'],'1')
        self.assertEqual(plan['configuration']['cold_budget'],1024)
        geometry=plan['expected_seed_geometry']['long-seed']
        self.assertEqual([e['tracked_depth'] for e in geometry],[1024,2048,3072,4096,5120,6144,7168,None])
        self.assertEqual(geometry[-1],{'prefix':7168,'extend':412,'tracked_depth':None,'previously_donated_depth':7168})
        with tempfile.TemporaryDirectory() as tmp:
            paths=journals(Path(tmp),plan);result=depth.analyze(plan,paths)
            self.assertEqual(result['status'],'PASS',result['failures'])
            # Remove the valid prior state on ALL ranks while retaining the
            # final null tail and every request; cross-rank checks still agree.
            for path in paths.values():
                rows=[json.loads(line) for line in path.read_text().splitlines()]
                rows=[r for r in rows if not (r['row']['extend_start']==6144 and r['row']['extend_end']==7168)]
                path.write_text(''.join(json.dumps(r)+'\n' for r in rows))
            result=depth.analyze(plan,paths);self.assertEqual(result['status'],'FAIL')
            self.assertTrue(any('missing preceding aligned donation at7168' in x for x in result['failures']))

    def test_unexpected_aligned_donation_in_null_tail_is_rejected_even_when_other_invariants_hold(self):
        plan=depth.static_plan(json.loads(reference.read_text()))
        with tempfile.TemporaryDirectory() as tmp:
            paths=journals(Path(tmp),plan)
            for path in paths.values():
                rows=[json.loads(line) for line in path.read_text().splitlines()]
                for record in rows:
                    r=record['row']
                    if r['extend_start']==7168 and r['extend_end']==7580:
                        r.update(raw_tracked_depth=7168,effective_cache_depth=7168,key_floor=7168,raw_key_token_count=7168)
                        if r['stage']=='skip_insert':r['stage']='before_insert'
                path.write_text(''.join(json.dumps(r)+'\n' for r in rows))
            result=depth.analyze(plan,paths)
            self.assertEqual(result['status'],'FAIL')
            self.assertEqual(len(result['failures']),4)
            self.assertTrue(all('unexpected donation in null tail at7580' in x for x in result['failures']))

    def test_missing_null_tail_is_rejected_despite_complete_previous_donations(self):
        plan=depth.static_plan(json.loads(reference.read_text()))
        with tempfile.TemporaryDirectory() as tmp:
            paths=journals(Path(tmp),plan)
            for path in paths.values():
                rows=[json.loads(line) for line in path.read_text().splitlines()]
                rows=[r for r in rows if not (r['row']['extend_start']==7168 and r['row']['extend_end']==7580)]
                path.write_text(''.join(json.dumps(r)+'\n' for r in rows))
            result=depth.analyze(plan,paths);self.assertEqual(result['status'],'FAIL')
            self.assertTrue(all('required unique source geometry not observed at7580' in x for x in result['failures']))

    def test_installed_emitter_positive_four_rank_geometry(self):
        plan=json.loads(reference.read_text())
        with tempfile.TemporaryDirectory() as tmp:
            result=depth.analyze(plan,journals(Path(tmp),plan))
            self.assertEqual(result['status'],'PASS',result['failures'])
            self.assertEqual(len(result['rid_sha256_to_label']),11)
            self.assertFalse(result['performance_claim']);self.assertEqual(result['numerical_equivalence'],'UNASSESSED')

    def test_source_emitted_offgrid_state_rejected_even_if_key_and_requests_present(self):
        plan=json.loads(reference.read_text())
        with tempfile.TemporaryDirectory() as tmp:
            result=depth.analyze(plan,journals(Path(tmp),plan,wrong_partial=True))
            self.assertEqual(result['status'],'FAIL')
            self.assertTrue(any('tracked/effective/key mismatch' in x for x in result['failures']))

    def test_missing_rank_label_and_wrong_rank_fail_closed(self):
        plan=json.loads(reference.read_text())
        with tempfile.TemporaryDirectory() as tmp:
            paths=journals(Path(tmp),plan)
            path=paths['strix-2'];rows=[json.loads(x) for x in path.read_text().splitlines()]
            forbidden=next(r['row']['rid_sha256'] for r in rows)
            rows=[r for r in rows if r['row']['rid_sha256']!=forbidden]
            rows[0]['tp_rank']=0;path.write_text(''.join(json.dumps(r)+'\n' for r in rows))
            result=depth.analyze(plan,paths);self.assertEqual(result['status'],'FAIL')
            self.assertTrue(any('rank mismatch' in x for x in result['failures']))
            self.assertTrue(any('no diagnostic observation' in x for x in result['failures']))

    def test_before_prepare_only_and_malformed_capture_do_not_pass(self):
        plan=json.loads(reference.read_text())
        with tempfile.TemporaryDirectory() as tmp:
            paths=journals(Path(tmp),plan)
            path=paths['strix-3'];rows=[json.loads(x) for x in path.read_text().splitlines()]
            forbidden=rows[0]['row']['rid_sha256']
            rows=[r for r in rows if r['row']['rid_sha256']!=forbidden or r['row']['stage']=='before_mamba_prepare']
            path.write_text(''.join(json.dumps(r)+'\n' for r in rows)+'not-json\n')
            result=depth.analyze(plan,paths)
            self.assertEqual(result['status'],'FAIL')
            self.assertTrue(any('no insert/skip observation' in x for x in result['failures']))
            self.assertTrue(any('invalid filtered record' in x for x in result['failures']))

    def test_source_filter_never_persists_raw_credentials(self):
        secret='CANARY_SECRET_DO_NOT_PERSIST'
        out=io.StringIO()
        lines=['Authorization: Bearer '+secret+'\n','[TP0] GLM53_CACHE_DEPTH '+json.dumps({'Authorization':secret})+'\n',
               '[TP0] Prefill batch, #new-seq: 1, #new-token: 1024, #cached-token: 0 Authorization='+secret+'\n']
        depth.filter_stream(lines,out)
        self.assertNotIn(secret,out.getvalue());self.assertNotIn('Authorization',out.getvalue())
        rows=[json.loads(x) for x in out.getvalue().splitlines()]
        self.assertEqual([r['kind'] for r in rows],['invalid_depth','prefill'])


if __name__=='__main__':unittest.main(verbosity=2)
