"""Focused CPU request, parent and actual-source host-observer bindings."""
import importlib.util
import copy
import io
import json
from pathlib import Path
import shlex
import sys
import tempfile
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

sys.dont_write_bytecode=True
HERE=Path(__file__).parent


def load(name,path):
    spec=importlib.util.spec_from_file_location(name,path)
    m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m


def emitted(m):
    """CPU synthetic events from the installed emitter, never native evidence."""
    source=Path('/nix/store/ixij0z28hx9j656rk2vw6l71aj4hi94d-sglang-rocm-gfx1151-0.5.20/lib/python3.13/site-packages/sglang/srt/mem_cache/glm53_cache_depth_diagnostic.py')
    emitter=load('packed1024_actual_host_emitter',source)
    assert m.M.sha(source)=='df27aff75590bd629d92ae1af68c76fe53635e9326e94e36dbe1b8aa0f73ad07'
    fixture=m.plan();seal=m.sealed();parser=m.load('packed1024_emitter_parser',m.PARSER,m.M.PARSER_SHA)
    geometry={'partial-seed':[(0,576,None),(576,1600,1024)],
              m.B.ALIGNED_SEED:[(0,1024,1024)],m.NEW_SEED:[(0,576,None),(576,1024,1024)],
              'partial-filler':[(0,448,None)],m.NEW_FILLER:[(0,448,None)]}
    result={}
    for host,rank in {'strix-3':0,'strix-4':1,'strix-2':2,'strix-1':3}.items():
        lines=[]
        with patch.object(emitter,'ENABLED',True),patch.object(emitter.logger,'info',side_effect=lambda fmt,body:lines.append(f'[TP{rank}] '+fmt%body+'\n')):
            for phase in ('A','B'):
                for kind in m.M.COUNTS:
                    for row in fixture['requests']:
                        _,request=m.body(row,kind,phase,'0',seal,parser)
                        for start,end,saved in geometry.get(row['label'],[(0,row['prompt_len'],1024)]):
                            req=NS(rid=request['rid'],prefix_indices=range(start),extend_range=NS(start=start,end=end),
                                   mamba_branching_seqlen=None,kv=NS(mamba_last_track_seqlen=saved))
                            cache=NS(tree_core=NS(is_eagle=False),page_size=1024);effective=saved or 0
                            finished=end==row['prompt_len']
                            emitter.emit(cache,req,stage='before_mamba_prepare',finished=finished,
                                available_raw_token_count=end,effective_cache_depth=effective,raw_key_token_count=effective)
                            emitter.emit(cache,req,stage='before_insert' if effective else 'skip_insert',finished=finished,
                                available_raw_token_count=end,effective_cache_depth=effective,raw_key_token_count=effective,key_floor=effective)
        result[host]=lines
    return result


class Check(unittest.TestCase):
    def test_saved_numeric_reference_controls_remain_failed_with_new_match_separate(self):
        m=load('packed1024_assessment_bindings',HERE/'glm53-packed1024-construction-check.py')
        saved=m.G/'runs/codex-static-partial-construction-v1/numeric'
        with tempfile.TemporaryDirectory() as tmp:
            directory=Path(tmp)
            for phase in ('A','B'):
                for kind in m.M.COUNTS:
                    trace=json.loads((saved/(phase+'-'+kind+'.json')).read_bytes())
                    rows={r['label']:r for r in trace['rows']}
                    # This is a local analyzer-wiring fixture based on saved
                    # native references, not a new model observation.
                    for new,old in [(m.NEW_FILLER,'partial-filler'),(m.NEW_SEED,m.B.ALIGNED_SEED),(m.NEW_CACHED,m.ALIGNED)]:
                        row=copy.deepcopy(rows[old]);row['label']=new;trace['rows'].append(row)
                    (directory/(phase+'-'+kind+'.json')).write_text(json.dumps(trace))
            report=m.assess(directory,'0')
            self.assertEqual(report['status'],'FAIL_BOUNDED_CHOSEN_ID_CHECK')
            self.assertEqual(report['truncated_packed_chosen_ID_matches_cold'],dict(scores=True,full=True))
            for control in report['controls'].values():
                self.assertEqual(control['max_abs_limit'],.002)
                self.assertEqual(control['abs_mean_nll_limit'],.0005)
                self.assertEqual(control['caps'],dict(max_abs=.02,abs_mean_nll=.005))
            for phase in ('A','B'):
                for kind in m.M.COUNTS:
                    path=directory/(phase+'-'+kind+'.json');trace=json.loads(path.read_bytes())
                    packed=next(r for r in trace['rows'] if r['label']==m.PACKED)
                    replacement=copy.deepcopy(packed);replacement['label']=m.NEW_CACHED
                    trace['rows']=[replacement if r['label']==m.NEW_CACHED else r for r in trace['rows']]
                    path.write_text(json.dumps(trace))
            report=m.assess(directory,'0')
            self.assertEqual(report['truncated_packed_chosen_ID_matches_cold'],dict(scores=False,full=False))
            self.assertEqual(report['truncated_packed_calibration_valid'],dict(scores=True,full=True))
            self.assertFalse(report['full_vector_pass']);self.assertFalse(report['sampled_law_pass'])

    def test_actual_request_seal_parent_argv_and_uniform_observer(self):
        m=load('packed1024_request_bindings',HERE/'glm53-packed1024-construction-check.py')
        p=m.plan();seal=m.sealed();parser=m.load('packed1024_parser',m.PARSER,m.M.PARSER_SHA)
        rows={r['label']:r for r in p['requests']};calls=records=positive=0;identities=set()
        self.assertEqual(rows[m.NEW_SEED]['payload']['input_ids'],rows[m.COLD]['payload']['input_ids'][:1024])
        self.assertEqual(rows[m.NEW_FILLER]['payload']['input_ids'],rows['partial-filler']['payload']['input_ids'])
        self.assertEqual(p['groups'][-2:],[ [m.NEW_FILLER,m.NEW_SEED],[m.NEW_CACHED] ])
        for phase in ('A','B'):
            for kind in m.M.COUNTS:
                bodies={}
                for group in p['groups']:
                    calls+=1
                    for label in group:
                        row=rows[label];case,request=m.body(row,kind,phase,'0',seal,parser)
                        self.assertEqual(m.M.digest(case['input_ids']),row['sha256'])
                        ids=request['sampling_params']['custom_params']['glm53_forced_decode_ids']
                        self.assertEqual(ids,seal['ids'][kind][m.ALIASES.get(label,label)])
                        self.assertEqual(len(ids),case['max_new_tokens'])
                        self.assertNotIn(request['rid'],identities);identities.add(request['rid'])
                        records+=len(ids);positive+=len(ids)-1;bodies[label]=request
                self.assertEqual(bodies[m.NEW_SEED]['cache_salt'],bodies[m.NEW_CACHED]['cache_salt'])
                self.assertEqual(len({bodies[t]['cache_salt'] for t in m.TARGETS}),4)
        self.assertEqual((calls,len(identities),records,positive),(28,36,308,272))
        policy=m.load('packed1024_policy',m.FORCED,m.FORCED_SHA).threshold_policy()
        self.assertEqual(p['threshold_policy'],policy)
        outer=load('packed1024_outer',HERE/'glm53-packed1024-construction-supervisor.py').supervisor()
        adapter=load('packed1024_adapter',HERE/'glm53-packed1024-construction-arm.py');parent=adapter.arm()
        original=load('packed1024_original_parent',adapter.BASE)
        env=parent.candidate_env('0');expected=original.candidate_env('0');expected['SGLANG_GLM53_CACHE_DEPTH_DIAGNOSTIC']='1'
        self.assertEqual(env,expected)
        class Selected(Exception):pass
        called=[]
        parent.execute=lambda args:called.append(args) or (_ for _ in ()).throw(Selected())
        argv=outer.argv('0','codex-packed1024-construction-v1')
        with patch.object(adapter,'arm',return_value=parent),patch.object(sys,'argv',[argv[2],*argv[3:]]):
            with self.assertRaises(Selected):adapter.main()
        self.assertEqual(called[0].label,'codex-packed1024-construction-v1')
        self.assertTrue(called[0].campaign_lock_held);self.assertTrue(called[0].run)
        self.assertEqual(parent.NUMERIC,adapter.CHECK);self.assertNotIn('torch',sys.modules)

    def test_actual_emitter_filter_and_parent_pid_scoped_capture_with_geometry_negatives(self):
        m=load('packed1024_observer_bindings',HERE/'glm53-packed1024-construction-check.py')
        lines=emitted(m);depth=m.module('packed1024_filter',m.DEPTH,m.DEPTH_SHA)
        adapter=load('packed1024_capture_adapter',HERE/'glm53-packed1024-construction-arm.py');parent=adapter.arm()
        pids={h:100+rank for h,rank in depth.RANKS.items()};queries=[]
        # Only the remote process creation is mocked. The generated capture
        # program runs locally with actual emitter lines and pinned filter.
        def popen(argv,**kwargs):
            pid=int(next(v.split('=',1)[1] for v in argv if v.startswith('_PID=')))
            host=next(h for h,p in pids.items() if p==pid);queries.append((host,argv))
            self.assertEqual(argv[:7],['journalctl','-u','glm53-serve','--no-pager','-o','cat','--since'])
            return NS(stdout=io.StringIO(''.join(lines[host])),wait=lambda:0,poll=lambda:0,kill=lambda:None)
        def coverage(directory,journals):
            return dict(status='CPU_FAKE_COVERAGE_NOT_NATIVE',ranks={h:dict(scheduler_journal_pid=pids[h]) for h in pids})
        with tempfile.TemporaryDirectory() as tmp:
            out=Path(tmp)
            def run(argv,name,timeout,*unused):
                host=argv[-2] if argv[-2] in pids else next(h for h in pids if h in argv)
                if name.startswith('forced-'):
                    (out/('forced-'+host+'.json')).write_text('{}');return
                self.assertTrue(name.startswith('depth-collect-'));self.assertEqual(timeout,45)
                command=shlex.split(argv[-1]);self.assertEqual(command[-2],'-c')
                with patch('subprocess.Popen',side_effect=popen):exec(compile(command[-1],'<actual-capture-program>','exec'),{})
            with patch.object(m,'coverage',side_effect=coverage):parent.forced_journals(run,m,out,123456)
            report=json.loads((out/'host-geometry.json').read_text())
            self.assertEqual(report['status'],'PASS',report['failures']);self.assertEqual(len(queries),4)
            paths={h:out/('depth-records-'+h+'.jsonl') for h in pids}
            original=paths['strix-3'].read_text();records=[json.loads(x) for x in original.splitlines()]
            victim=next(r['row']['rid_sha256'] for r in records if r['kind']=='depth' and r['row']['extend_start']==576 and r['row']['extend_end']==1024)
            # Same1024 key with a false1600 payload depth must be rejected.
            for record in records:
                if record['kind']=='depth' and record['row']['rid_sha256']==victim and record['row']['extend_start']==576:
                    record['row']['raw_tracked_depth']=1600
            paths['strix-3'].write_text(''.join(json.dumps(r)+'\n' for r in records))
            self.assertEqual(m.geometry(paths)['status'],'FAIL')
            # A request-group promise without its actual576 first extent fails.
            records=[json.loads(x) for x in original.splitlines()]
            records=[r for r in records if not (r['kind']=='depth' and r['row']['rid_sha256']==victim and r['row']['extend_end']==576)]
            paths['strix-3'].write_text(''.join(json.dumps(r)+'\n' for r in records))
            self.assertEqual(m.geometry(paths)['status'],'FAIL')
            paths['strix-3'].write_text(original);records=[json.loads(x) for x in original.splitlines()]
            records[0]['tp_rank']=1
            paths['strix-3'].write_text(''.join(json.dumps(r)+'\n' for r in records))
            with self.assertRaises(AssertionError):m.geometry(paths)
        self.assertNotIn('torch',sys.modules)


if __name__=='__main__':unittest.main(verbosity=2)
