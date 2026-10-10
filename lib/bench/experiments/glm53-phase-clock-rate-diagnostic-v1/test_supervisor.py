"""Saved-data validator controls; actual CPU stamp/publication paths, no HIP load."""
import copy
import hashlib
import importlib.util
import json
from pathlib import Path
import shutil
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import patch

HERE=Path(__file__).resolve().parent

def load(path,name):
    spec=importlib.util.spec_from_file_location(name,path);module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module);return module

component=load(HERE/'component.py','rate_component_validator_CPU')
support=load(HERE/'test_source.py','rate_publication_CPU_support')
validator=load(HERE.parents[1]/'glm53-phase-clock-rate-diagnostic-supervisor.py','rate_validator_CPU')


def fixture(root):
    report=dict(status='PHASE_CLOCK_RATE_DIAGNOSTIC_RECORDED',scope=component.SCOPE,timing_scope='RAW_CAPTURED_AND_COMPLETE_CALL',
        native_clock_slots_canaries='PASS',model_quality='UNASSESSED',PM4_retention='UNASSESSED',model_requests=False,
        hardware_counters=False,report_only=True,calibration_qualification='NOT_QUALIFIED_REPORT_ONLY',fit_policy=component.FIT_POLICY,
        clock_records_scope='SLOT_PUBLICATION_ONLY_CLOCK_RATE_UNQUALIFIED',stage={'name':'FINALIZE'},gpu_arch='gfx1151',
        native_clock_khz=800,topologies=[],timings=[],controls={},memory={k:{n:0 for n in
            ('allocated_bytes','reserved_bytes','max_allocated_bytes','max_reserved_bytes')} for k in ('torch','torch_final')},
        replay_checkpoints=[],clock_records=[])
    identity=dict(status='ONE_RESOLVED_HIP_ELF',path=str(Path(validator.HIP_PATH).resolve()),sha256=validator.HIP_SHA,
        retained_PM4_backend='UNASSESSED',symbols=[])
    for scope,names in validator.SYMBOLS.items():
        for name in names:identity['symbols'].append(dict(scope=scope,symbol=name,address=100+len(identity['symbols']),
            ELF_base=4096,resolved_path=identity['path'],sha256=validator.HIP_SHA))
    report['HIP_API_identity']=identity;report['loaded_HIP_runtime']={identity['path']:validator.HIP_SHA}
    plan=dict(schema='GLM53_PHASE_CLOCK_RATE_DIAGNOSTIC_PLAN_V1',scope=component.SCOPE,counts=list(component.COUNTS),
        capture_counts=list(component.CAPTURE_COUNTS),modes=list(component.MODES),repetitions=4,
        clock_policy=component.CLOCK_POLICY,fit_policy=component.FIT_POLICY,report_only=True)
    (root/'replay-records').mkdir();out=root/'gpu.json';component.fresh_json(out,report)
    checkpoint=lambda kind,row,metadata:component.checkpoint_replay(report,out,kind,row,metadata)
    d,n,c,t,rows=support.fixture(4096);n.khz_value=800;c.emit=report['clock_records'].append
    timers={}
    for payload in (False,True):
        for count in component.CAPTURE_COUNTS:
            kernels=count+int(payload)
            report['topologies'].append(dict(payload_kernel=payload,marker_nodes=count,instantiated=True,
                payload_pair_ordinal=((count//2)&~1)//2 if payload and count else None,prior_event_window_us=32.,
                capture_stream_handle=7,replay_stream_handle=7,topology=dict(kernel_nodes=kernels,node_count=kernels+2,
                    event_record_nodes=2,edges=kernels+1,retained_event_handles_match=True,linear_event_kernel_event_chain=True)))
            timer=component.Timer.__new__(component.Timer);timer.clock=c;timer.count=count;timer.payload=payload
            timer.key=(count,int(payload));timer.stream=d.stream;timer.checkpoint=checkpoint;timer.first_replay=False
            timer.start=support.support.Event(d.log,(max(0,count-1)+5)/1000);timer.end=support.support.Event(d.log)
            timer.outer_start=support.support.Event(d.log,(max(0,count-1)+100)/1000);timer.outer_end=support.support.Event(d.log)
            def replay(count=count):
                for index in range(count):n.checked('stamp',d.stream,index)
            timer.graph=SimpleNamespace(replay=replay)
            c.captures[timer.key]=tuple((('calibration',-1,i,7),{}) for i in range(count//2))
            timers[payload,count]=timer
        raw_by_count={count:[] for count in component.COUNTS}
        for count in component.COUNTS:
            report['timings'].append(dict(payload_kernel=payload,marker_nodes=count,raw=raw_by_count[count],
                disabled_enabled_same_graph=True,numerical_freshness_canaries_input_bits_exact=True,scope=component.SCOPE))
        for rep,count,modes in component.measurement_schedule():
            for mode in modes:
                timer=timers[payload,0 if mode=='trace_disabled' else count]
                row=timer.submit(mode,dict(rep=rep,payload_kernel=payload,marker_nodes=count))
                raw_by_count[count].append(dict(rep=rep,**row))
    report['controls']['flag_disabled_zero_writes']=True
    report['controls']['backpressure']=component.backpressure(SimpleNamespace(cuda=d,equal=lambda a,b:a==b),c,timers[True,4096],None,5,5,report['clock_records'])
    report['rate_diagnostic']=component.diagnostic_summary(report)
    (root/'remote-evidence').mkdir();shutil.copytree(root/'replay-records',root/'remote-evidence/replay-records')
    component.atom(out,report)
    return report,plan


class Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temporary=tempfile.TemporaryDirectory();cls.root=Path(cls.temporary.name)
        with patch('ctypes.CDLL',side_effect=AssertionError('HIP library load forbidden')):
            cls.report,cls.plan=fixture(cls.root)
    @classmethod
    def tearDownClass(cls):cls.temporary.cleanup()

    def test_actual_100_checkpoints_1133_publications_and_retained_disagreements(self):
        with patch('ctypes.CDLL',side_effect=AssertionError('HIP library load forbidden')):
            result=validator.validate_data(self.report,self.plan,self.root)
        self.assertEqual(result['status'],'REPORT_ONLY_RECOMPUTED_STRUCTURE_AND_OBSERVATIONS')
        self.assertEqual(result['calibration_qualification'],'NOT_QUALIFIED_REPORT_ONLY')
        self.assertGreater(self.report['rate_diagnostic']['queried_rate_assessment_counts']['timed_disagreements'],0)

    def test_unbound_refusal_precedes_support_and_lease(self):
        with patch.object(validator,'MANIFEST_SHA',None),patch.object(validator,'PARENT_SHA',None),\
             patch.object(validator,'load',side_effect=AssertionError('support import forbidden')):
            with self.assertRaisesRegex(validator.InvalidDiagnostic,'UNBOUND_SOURCE_ONLY_NO_LEASE'):validator.supervisor()

    def test_raw_assessment_fit_and_scope_corruptions_refused(self):
        cases=[]
        r=copy.deepcopy(self.report);r['timings'][0]['raw'][2]['clock_agreement']['accepted']=not r['timings'][0]['raw'][2]['clock_agreement']['accepted'];cases.append(r)
        r=copy.deepcopy(self.report);r['rate_diagnostic']['training_fit']['effective_khz_diagnostic']*=2;cases.append(r)
        r=copy.deepcopy(self.report);r['rate_diagnostic']['long_empty_held_out']['raw_predictions'][0]['prediction_residual_us']+=1;cases.append(r)
        r=copy.deepcopy(self.report);r['calibration_qualification']='PASS';cases.append(r)
        r=copy.deepcopy(self.report);a=r['timings'][0]['raw'][2]['clock_agreement'];a['contained']=int(a['contained']);cases.append(r)
        for report in cases:
            with self.assertRaises(validator.InvalidDiagnostic):validator.validate_data(report,self.plan,self.root)

    def test_actual_outer_validator_binds_gated_fixture_pid(self):
        with tempfile.TemporaryDirectory() as directory:
            base=Path(directory);root=base/'runs'/validator.LABEL;root.parent.mkdir()
            shutil.copytree(self.root,root);frozen=base/'CPU-plan';frozen.mkdir()
            (frozen/'plan.json').write_text(json.dumps(self.plan))
            owner=root/'fixture-owner.json'
            owner.write_text(json.dumps(dict(pid=self.report['clock_records'][0]['pid'],birth=1)))
            helper=SimpleNamespace(read=lambda path:json.loads(path.read_text()),need=validator.need)
            with patch.object(validator,'G',base),patch.object(validator,'FIXTURE',frozen):
                report=copy.deepcopy(self.report)
                for topology in report['topologies']:topology['replay_stream_handle']=0
                validator.validate_report(helper,report)
                for invalid in (-1,False,True,1):
                    with self.subTest(replay_stream=invalid):
                        damaged=copy.deepcopy(report);damaged['topologies'][0]['replay_stream_handle']=invalid
                        with self.assertRaises(validator.InvalidDiagnostic):validator.validate_report(helper,damaged)
                for invalid in (0,-1,False):
                    with self.subTest(capture_stream=invalid):
                        damaged=copy.deepcopy(report);damaged['topologies'][0]['capture_stream_handle']=invalid
                        with self.assertRaises(validator.InvalidDiagnostic):validator.validate_report(helper,damaged)
                owner.write_text(json.dumps(dict(pid=1+self.report['clock_records'][0]['pid'],birth=1)))
                with self.assertRaisesRegex(validator.InvalidDiagnostic,'ACTUAL_GATED_FIXTURE_PID_BINDING'):
                    validator.validate_report(helper,report)

    def test_outside_duplicate_missing_and_extra_raw_files_refused(self):
        for mutation in ('outside','duplicate','missing','extra','symlink'):
            with self.subTest(mutation=mutation),tempfile.TemporaryDirectory() as directory:
                root=Path(directory)/'evidence';shutil.copytree(self.root,root);report=copy.deepcopy(self.report)
                if mutation=='outside':report['replay_checkpoints'][0]['file']='../outside.json'
                if mutation=='duplicate':report['replay_checkpoints'][1]=copy.deepcopy(report['replay_checkpoints'][0])
                if mutation=='missing':(root/'replay-records/005.json').unlink()
                if mutation=='extra':(root/'replay-records/100.json').write_text('{}')
                if mutation=='symlink':
                    path=root/'replay-records/005.json';path.unlink();path.symlink_to(root/'remote-evidence/replay-records/005.json')
                with self.assertRaises(validator.InvalidDiagnostic):validator.validate_data(report,self.plan,root)

    def test_rehashed_sidecar_aggregate_mismatch_refused(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)/'evidence';shutil.copytree(self.root,root);report=copy.deepcopy(self.report)
            path=root/'replay-records/000.json';row=json.loads(path.read_text());row['raw']['host_enqueue_ns']+=1
            path.write_text(json.dumps(row));shutil.copyfile(path,root/'remote-evidence/replay-records/000.json')
            report['replay_checkpoints'][0]['sha256']=validator.sha(path)
            report['timings'][0]['raw'][0]['durable_replay_checkpoint']['sha256']=validator.sha(path)
            with self.assertRaisesRegex(validator.InvalidDiagnostic,'EXCLUSIVE_RAW_AGGREGATE_CORRESPONDENCE'):
                validator.validate_data(report,self.plan,root)

    def test_publication_control_topology_memory_and_identity_corruption_refused(self):
        for mutation in ('part','endpoint','control','topology','memory','identity','chronology'):
            with self.subTest(mutation=mutation):
                r=copy.deepcopy(self.report)
                if mutation=='part':r['clock_records'].pop()
                if mutation=='endpoint':next(p for p in r['clock_records'] if p['record']=='sample_part')['intervals'][0]['end_tick']+=1
                if mutation=='control':r['controls']['backpressure']['clock_agreements'][0]['ticks']['first']+=1
                if mutation=='topology':r['topologies'][0]['topology']['event_record_nodes']=1
                if mutation=='memory':r['memory']['torch_final']['reserved_bytes']=1<<30
                if mutation=='identity':r['HIP_API_identity']['symbols'][0]['symbol']='not_the_pinned_API'
                if mutation=='chronology':r['clock_records'][0],r['clock_records'][1]=r['clock_records'][1],r['clock_records'][0]
                with self.assertRaises(validator.InvalidDiagnostic):validator.validate_data(r,self.plan,self.root)


if __name__=='__main__':unittest.main()
