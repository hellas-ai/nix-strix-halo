"""Focused source/CPU controls; constructed bytes are never native captures."""
import ast
import contextlib
import copy
import importlib.util
import io
import json
from pathlib import Path
import struct
import sys
import tempfile
import unittest

sys.dont_write_bytecode=True
HERE=Path(__file__).resolve().parent


def load(name,path):
    spec=importlib.util.spec_from_file_location(name,path)
    value=importlib.util.module_from_spec(spec);spec.loader.exec_module(value);return value


class Check(unittest.TestCase):
    def test_exact_requests_limits_and_actual_saved_finished_empty_observer(self):
        m=load('capture_numeric',HERE/'glm53-layer-input-capture-check.py')
        plan=m.plan();parser=m.load('capture_cpu_parser',m.PARSER,m.M.PARSER_SHA);seal=m.sealed()
        original=m.B
        # The request functions are retained, not reconstructed approximations.
        self.assertIs(m.body,original.body);self.assertIs(m.plan,original.plan)
        fixture=json.loads((HERE/'experiments/glm53-layer-input-capture-plan-v1.json').read_bytes())
        cases={r['label']:r for r in fixture['cases']}
        for row in plan['requests']:
            _,body=m.body(row,'scores','A','0',seal,parser)
            if row['label'] in cases:
                case=cases[row['label']]
                self.assertEqual(m.M.digest(body['input_ids']),case['origin_input_ids_sha256'])
                import hashlib
                self.assertEqual(hashlib.sha256(body['rid'].encode()).hexdigest(),case['rid_sha256'])
                self.assertEqual(hashlib.sha256(body['cache_salt'].encode()).hexdigest(),case['cache_salt_sha256'])
        self.assertEqual((plan['threshold_policy']['absolute_floor'],plan['threshold_policy']['mean_floor'],
                          plan['threshold_policy']['absolute_cap'],plan['threshold_policy']['mean_cap']),(.002,.0005,.02,.005))
        directory=Path('/mnt/Home/src/nixos-config/artifacts/glm53-campaign/runs/codex-packed1024-construction-v1')
        paths={host:directory/('depth-records-'+host+'.jsonl') for host in ('strix-1','strix-2','strix-3','strix-4')}
        report=m.geometry(paths)
        self.assertEqual(report['status'],'PASS',report['failures'])
        original_report=json.loads((directory/'host-geometry.json').read_bytes())
        self.assertEqual(original_report['status'],'FAIL');self.assertEqual(len(original_report['failures']),32)
        with tempfile.TemporaryDirectory() as tmp:
            amended=dict(paths);path=Path(tmp)/'wrong.jsonl';rows=[json.loads(x) for x in paths['strix-3'].read_text().splitlines()]
            # Finished zero-depth is before_insert; unfinished zero-depth is
            # skip_insert. Do not waive either event type to repair the old test.
            victim=next(r for r in rows if r['kind']=='depth' and r['row']['stage']=='skip_insert' and r['row']['finished'] is False)
            victim['row']['stage']='before_insert'
            path.write_text(''.join(json.dumps(r)+'\n' for r in rows));amended['strix-3']=path
            self.assertEqual(m.geometry(amended)['status'],'FAIL')

    def test_actual_parent_setup_only_env_and_launch_binding(self):
        adapter=load('capture_parent',HERE/'glm53-layer-input-capture-arm.py')
        parent=adapter.arm('codex-layer-input-capture-cpu')
        original=load('capture_parent_original',adapter.BASE).arm()
        baseline=original.candidate_env('0');env=parent.candidate_env('0')
        baseline.update(GLM_RUNTIME=adapter.RUNTIME,GLM_SERVE_BIN=adapter.SERVE+'/bin/glm53-serve',
                        SGLANG_GLM53_LAYER_INPUT_CAPTURE_PLAN=str(adapter.G/'runs/codex-layer-input-capture-cpu/capture-plan.json'))
        self.assertEqual(env,baseline)
        self.assertEqual(parent.NUMERIC,adapter.CHECK)
        argv=parent.launch_argv(Path('/cpu-fixture/src'),env)
        self.assertIn('GLM_COPY_PATHS='+adapter.SERVE,argv);self.assertIn(adapter.RUNTIME,argv)
        self.assertEqual(sum(v.startswith('SGLANG_GLM53_LAYER_INPUT_CAPTURE_PLAN=') for v in argv),1)
        self.assertEqual(parent.capture_execute_source.replace('    prepare_capture(out,args)\n',''),parent.capture_execute_original)
        for name in ('snapshot','chat42','run'):
            self.assertIn('def '+name+'(',parent.capture_execute_source)
        self.assertNotIn('torch',sys.modules);self.assertNotIn('triton',sys.modules)
        outer=load('capture_outer',HERE/'glm53-layer-input-capture-supervisor.py').supervisor()
        self.assertEqual(outer.SECONDS,3600)
        self.assertEqual(outer.PARENT_SHA,adapter.sha(Path(adapter.__file__)))
        self.assertEqual(outer.LANES,(('0','codex-layer-input-capture-v1'),))
        self.assertEqual(outer.argv('0','codex-layer-input-capture-v1')[2:],
            [str(outer.PARENT),'--campaign-lock-held','--adaptive','0','--label','codex-layer-input-capture-v1','--run'])

    def test_bounded_copy_freshness_raw_hash_offset_and_finite_guards(self):
        adapter=load('capture_copy',HERE/'glm53-layer-input-capture-arm.py')
        reader=load('capture_reader_bytes',HERE/'glm53-layer-input-capture-read.py')
        raw=struct.pack('<HH',0x3f80,0x4000)
        field=dict(dtype='torch.bfloat16',packet_byte_offset=0,bytes=4,selected_shape=[1,2],
            original_shape=[1024,2],original_stride=[2,1],sha256=reader.sha(raw),finite=True)
        self.assertEqual(reader.field_bytes(raw,field),raw)
        for replacement in (dict(packet_byte_offset=1),dict(sha256='0'*64),dict(finite=False),dict(selected_shape=[1,3])):
            with self.assertRaises(AssertionError):reader.field_bytes(raw,dict(field,**replacement))
        nan=struct.pack('<HH',0x7fc1,0x4000)
        self.assertEqual(reader.field_bytes(nan,dict(field,sha256=reader.sha(nan),finite=False)),nan)
        with tempfile.TemporaryDirectory() as tmp,contextlib.redirect_stdout(io.StringIO()):
            root=Path(tmp);source=root/'rank-0';source.mkdir()
            (source/'samples.bin').write_bytes(raw);(source/'samples.jsonl').write_text('{}\n')
            adapter.copy_capture(source,root/'copy',0)
            fetched=json.loads((root/'copy/fetch.json').read_bytes())
            self.assertEqual(fetched['files']['samples.bin']['sha256'],reader.sha(raw))
            self.assertTrue(fetched['source_stable_during_copy'])
            with self.assertRaises(FileExistsError):adapter.copy_capture(source,root/'copy',0)
            link=root/'alias';link.symlink_to(source,target_is_directory=True)
            with self.assertRaises(AssertionError):adapter.copy_capture(link,root/'other',0)
            with self.assertRaises((AssertionError,KeyError)):reader.read_rank(root/'copy',{},0)

    def test_prefix_and_tail_localization_remain_separate(self):
        reader=load('capture_reader_comparisons',HERE/'glm53-layer-input-capture-read.py')
        plan=json.loads((HERE/'experiments/glm53-layer-input-capture-plan-v1.json').read_bytes())
        self.assertEqual(len(reader.required(plan)),3536)
        fields={};metadata={}
        for case in plan['cases']:
            for pos in case['positions']:
                for stage in ('layer_entry','attn_input','kda_core_rows','mlp_output'):
                    raw=struct.pack('<H',0x3f80)
                    field=dict(dtype='torch.bfloat16',selected_shape=[1],original_shape=[1024],finite=True)
                    key=(case['label'],pos,0,stage,'core' if stage=='kda_core_rows' else 'hidden')
                    fields[key]=dict(raw=raw,field=field,context={'CPU_CONSTRUCTED_TEST_ONLY':True})
        key=('partial-packed1024-seed',1023,0,'attn_input','hidden')
        fields[key]['raw']=struct.pack('<H',0x4000)
        key=('partial-cached-branch',1276,0,'kda_core_rows','core')
        fields[key]['raw']=struct.pack('<H',0x4040)
        result=reader.compare(dict(fields=fields,metadata=metadata),plan)
        self.assertEqual(result['1023']['partial-packed1024-seed']['first_difference']['stage'],'attn_input')
        self.assertTrue(result['1276']['partial-packed1024-cached']['all_sampled_fields_bitexact'])
        self.assertEqual(result['1276']['partial-cached-branch']['first_difference']['stage'],'kda_core_rows')
        self.assertTrue(result['1023']['partial-seed']['all_sampled_fields_bitexact'])

    def test_copy_capture_explicit_128MiB_and_default_64MiB_bound(self):
        adapter=load('capture_copy_explicit_bound',HERE/'glm53-layer-input-capture-arm.py')
        with tempfile.TemporaryDirectory() as tmp,contextlib.redirect_stdout(io.StringIO()):
            root=Path(tmp);source=root/'rank-0';source.mkdir()
            raw=source/'samples.bin'
            with raw.open('wb') as stream:
                stream.write(b'first packet\n');stream.truncate(64*1024**2+1)
                stream.seek(-16,2);stream.write(b'last packet bytes')
            (source/'samples.jsonl').write_text('{}\n')
            # The unmodified default rejects this real file before copying any
            # bytes; the same file is accepted only with the explicit V2 cap.
            with self.assertRaises(AssertionError):adapter.copy_capture(source,root/'default',0)
            self.assertEqual(list((root/'default').iterdir()),[])
            adapter.copy_capture(source,root/'packed',0,binary_limit=128*1024**2)
            fetched=json.loads((root/'packed/fetch.json').read_bytes())
            self.assertTrue(fetched['source_stable_during_copy'])
            self.assertEqual(fetched['files']['samples.bin']['bytes'],raw.stat().st_size)
            self.assertEqual(fetched['files']['samples.bin']['sha256'],adapter.sha(raw))
            self.assertEqual(adapter.sha(root/'packed/samples.bin'),adapter.sha(raw))
            with raw.open('r+b') as stream:stream.truncate(128*1024**2+1)
            with self.assertRaises(AssertionError):
                adapter.copy_capture(source,root/'oversized',0,binary_limit=128*1024**2)
            self.assertEqual(list((root/'oversized').iterdir()),[])
            with self.assertRaises(FileExistsError):
                adapter.copy_capture(source,root/'packed',0,binary_limit=128*1024**2)

    def test_copy_capture_invalid_binary_limits_refuse_before_filesystem_work(self):
        adapter=load('capture_copy_invalid_bound',HERE/'glm53-layer-input-capture-arm.py')
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            for index,cap in enumerate((None,True,False,0,-1,1,64*1024**2+1,128*1024**2+1,
                                        float(128*1024**2),str(128*1024**2))):
                destination=root/str(index)
                with self.subTest(cap=cap),self.assertRaises(AssertionError):
                    adapter.copy_capture(root/'nonexistent-source',destination,0,binary_limit=cap)
                self.assertFalse(destination.exists())


if __name__=='__main__':unittest.main()
