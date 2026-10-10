"""Focused CPU controls for the report-only derivative; no native/Torch load."""
import copy
import hashlib
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

HERE=Path(__file__).resolve().parent
PREVIOUS=HERE.parent/'glm53-phase-clock-calibration-v2'


def load(path,name):
    spec=importlib.util.spec_from_file_location(name,path);module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module);return module


component=load(HERE/'component.py','report_only_component')
support=load(PREVIOUS/'test_source.py','reused_phase_CPU_stubs')


def fixture(count):
    d,n,c,t,records=support.fixture(count)
    t.__class__=component.Timer
    return d,n,c,t,records


def analytical_report():
    timings=[]
    for payload in (False,True):
        for count in component.COUNTS:
            raw=[]
            for rep in range(4):
                delta=(count-1)*1000
                # A known affine relation; later empty cohort deliberately has
                # a different relation. These are synthetic math controls.
                graph_us=(6+.0102*delta) if not payload and rep>=2 and count!=4096 else (5+.01*delta)
                assessment=component.clock_agreement(100,100+delta,graph_us,99810,count)
                raw.append(dict(payload_kernel=payload,marker_nodes=count,rep=rep,transport_enabled=True,
                    ticks=dict(first=100,last=100+delta),graph_elapsed_us=graph_us,
                    chain_elapsed_us=assessment['chain_elapsed_us'],clock_agreement=assessment))
            timings.append(dict(payload_kernel=payload,marker_nodes=count,raw=raw))
    controls=[dict(clock_agreement=component.clock_agreement(100,4095100,40955,99810,4096)) for _ in range(4)]
    return dict(timings=timings,controls=dict(backpressure=dict(clock_agreements=controls)))


class Tests(unittest.TestCase):
    def test_actual_submit_retains_wrong_rates_and_drains_publication(self):
        for rate in (1,1000000):
            with self.subTest(rate=rate):
                d,n,c,t,records=fixture(512);n.khz_value=rate
                row=t.submit('flag_enabled',{})
                self.assertFalse(row['clock_agreement']['accepted'])
                self.assertEqual(row['clock_agreement']['chain_to_graph_ratio'],1000 if rate==1 else .001)
                self.assertEqual(row['clock_agreement']['native_clock_khz'],rate)
                self.assertEqual(c.slots[0]['state'],'free')
                self.assertTrue(any(r['record']=='sample_part' for r in records))
                self.assertLess(d.log.index('snapshot'),d.log.index('read'))
                self.assertIn('event_query',d.log[d.log.index('snapshot'):d.log.index('read')])

    def test_actual_backpressure_retains_all_four_disagreements(self):
        d,n,c,t,records=fixture(4096)
        row=component.backpressure(SimpleNamespace(cuda=d,equal=lambda a,b:a==b),c,t,None,5,5,records)
        self.assertEqual(len(row['clock_agreements']),4)
        self.assertTrue(all(not r['clock_agreement']['accepted'] for r in row['clock_agreements']))
        self.assertEqual([r['sequence'] for r in row['clock_agreements']],[0,1,2,3])
        self.assertTrue(all(r['interval_scope']=='REPLAY_ONLY_EXTERNAL_EVENT_PAIR' for r in row['clock_agreements']))
        self.assertTrue(row['fifth_refused']);self.assertEqual(row['dropped'],1)
        self.assertEqual({s['state'] for s in c.slots},{'free'})

    def test_fixed_balanced_chronological_schedule(self):
        schedule=component.measurement_schedule()
        self.assertEqual(len(schedule),16)
        self.assertEqual([r for r,c,m in schedule],[r for r in range(4) for _ in range(4)])
        for rep in range(4):
            rows=[(c,m) for r,c,m in schedule if r==rep]
            counts=(2,512,2048,4096) if rep%2==0 else (4096,2048,512,2)
            modes=component.MODES if rep%2==0 else tuple(reversed(component.MODES))
            self.assertEqual(rows,[(c,modes) for c in counts])
        self.assertEqual(component.FIT_POLICY['training_reps'],[0,1])
        self.assertEqual(component.FIT_POLICY['training_counts'],[2,512,2048])
        self.assertEqual(component.FIT_POLICY['later_reps'],[2,3])

    def test_actual_summary_known_fit_held_out_and_drift_without_pass(self):
        report=analytical_report();before=copy.deepcopy(report)
        summary=component.diagnostic_summary(report)
        self.assertEqual(report,before)
        self.assertEqual(summary['status'],'REPORT_ONLY_AFFINE_AND_HELD_OUT_PREDICTIONS')
        self.assertEqual(summary['calibration_qualification'],'NOT_QUALIFIED_REPORT_ONLY')
        self.assertIs(summary['corrected_timestamps'],False)
        self.assertAlmostEqual(summary['training_fit']['intercept_us'],5,places=8)
        self.assertAlmostEqual(summary['training_fit']['effective_khz_diagnostic'],100000,places=7)
        self.assertEqual(summary['long_empty_held_out']['points'],4)
        self.assertLess(summary['long_empty_held_out']['residual_us_RMS'],1e-8)
        self.assertEqual(summary['payload_held_out']['points'],16)
        self.assertAlmostEqual(summary['later_empty_fit']['effective_khz_diagnostic'],1000/.0102,places=7)
        self.assertAlmostEqual(summary['cohort_drift']['intercept_us_difference'],1,places=8)
        self.assertGreater(summary['queried_rate_assessment_counts']['timed_disagreements'],0)
        self.assertEqual(summary['queried_rate_assessment_counts']['backpressure_disagreements'],4)

    def test_summary_refuses_missing_duplicate_or_structurally_bad_points(self):
        report=analytical_report();report['timings'][0]['raw'].pop()
        with self.assertRaises(RuntimeError):component.diagnostic_summary(report)
        report=analytical_report();report['timings'][0]['raw'][0]['rep']=1
        with self.assertRaises(RuntimeError):component.diagnostic_summary(report)
        d,n,c,t,records=fixture(512);n.read=lambda index:[0]*4096
        with self.assertRaises(RuntimeError):t.submit('flag_enabled',{})

    def test_source_default_and_unchanged_v2_policy_lifecycle(self):
        with patch('ctypes.CDLL',side_effect=AssertionError('native load forbidden')):
            row=component.source_cpu()
        self.assertFalse(row['GPU_initialized']);self.assertTrue(row['report_only'])
        self.assertEqual(row['timed_records_required'],96);self.assertEqual(row['timing_groups_required'],8)
        self.assertEqual(component.CLOCK_POLICY,support.component.CLOCK_POLICY)
        self.assertEqual((HERE/'remote-guardian.py').read_bytes(),(PREVIOUS/'remote-guardian.py').read_bytes())
        expected=(PREVIOUS/'parent-arm.py').read_text().replace('phase-clock-calibration-fixture-v2','phase-clock-rate-diagnostic-fixture-v1').replace('CALIBRATION_BUNDLE_V2','RATE_DIAGNOSTIC_BUNDLE_V1')
        expected=expected.replace('native clock calibration only, model/PM4/performance unassessed',
                                  'report-only clock-domain observations; calibration/model/PM4/performance unassessed')
        self.assertEqual((HERE/'parent-arm.py').read_text(),expected)
        self.assertIn("HELPER_SHA='__HELPER_SHA__'",expected)
        old=component.G/'codex/phase-clock-calibration-fixture-v2'
        manifest=json.loads((old/'manifest.json').read_text())
        self.assertEqual(hashlib.sha256((old/'manifest.json').read_bytes()).hexdigest(),'df286fa3e1403ba99e2b4a1aaf521618c8f9125bf36838cea03d0b13f6eed138')
        self.assertTrue(all(hashlib.sha256((old/n).read_bytes()).hexdigest()==pin for n,pin in manifest['files'].items()))


if __name__=='__main__':unittest.main()
