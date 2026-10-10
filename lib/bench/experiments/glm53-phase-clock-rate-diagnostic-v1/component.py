#!/usr/bin/env python3
"""Unexecuted REPORT_ONLY clock diagnostic; default is source-only CPU checks."""
import argparse
import ctypes
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import shutil
import statistics
import sys
import time
from types import SimpleNamespace

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
ARCHIVED = HERE.parent/'glm53-phase-clock-v1'
G = Path('/mnt/Home/src/nixos-config/artifacts/glm53-campaign')
ORIGIN = G/'codex/bf16-layout-prefill-fixture-v1'
ORIGIN_SHA = '8ec61f65fb64ddae790294cbd5aae157d671a3505b3ee214fb734fc9ad1baf48'
RUNTIME = '/nix/store/ixij0z28hx9j656rk2vw6l71aj4hi94d-sglang-rocm-gfx1151-0.5.20'
BUILD = G/'codex/phase-clock-offline-build-v1'
BUILD_RECEIPT = '832abc3dbc8ae309e2d903fc54064f450addf61c1b5644a374d079c953c11426'
COUNTS = (2, 512, 2048, 4096)
CAPTURE_COUNTS = (0, *COUNTS)  # zero-marker graph is the trace-disabled control only
MODES = ('trace_disabled', 'flag_disabled', 'flag_enabled')
REPETITIONS = 4
CLOCK_POLICY = dict(ratio_min=.8, ratio_max=1.05, ratio_min_marker_nodes=512,
                    containment_floor_us=1., containment_RTC_ticks=2,
                    interpretation='EMPIRICAL_GUARD_NOT_PHYSICAL_CLOCK_PRECISION_PROOF')
FAILURE_STAGES = ('INITIALIZE', 'CAPTURE', 'TIMING', 'CONTROL', 'COVERAGE', 'FINALIZE')
FIT_POLICY = dict(training_payload=False, training_counts=[2,512,2048], training_reps=[0,1],
                  later_counts=[2,512,2048], later_reps=[2,3], long_held_out_count=4096,
                  equation='graph_us = intercept_us + slope_us_per_RTC_tick * tick_delta',
                  corrected_timestamps=False, numerical_or_physical_qualification=False)
BOUNDS = dict(fixture_seconds=90, guardian_seconds=120, parent_seconds=150,
              completion_seconds=5, GPU_tensor_bytes_exclusive=1<<20,
              native_timestamp_bytes=262144, device_control_bytes=4, pinned_constants_bytes=20)
MODULES = {'graph-v1-helper.py', 'native-v5-helper.py', 'phase-clock.py', 'phase-clock.hip.cpp',
           'phase-clock.so', 'compile-receipt.json'}
SCOPE = ('REPORT_ONLY standalone native-HIP clock-domain diagnostic; marker launches occur on every replay. '
         'Raw graph and whole stream-operation spans retain event/graph/transport overhead. '
         'Queried-rate disagreements retained; no corrected timestamps or calibration qualification. '
         'No constant subtraction, PM4 retention, model correctness/performance, physical busy/DRAM claim.')


def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m); return m


def fresh(path, protected=()):
    if '..' in Path(path).parts: raise RuntimeError('Parent traversal in output path')
    path = Path(os.path.abspath(path))
    if '..' in Path(path).parts or path.exists() or any(p.is_symlink() for p in (path, *path.parents)):
        raise RuntimeError('Fresh nonsymlink output required')
    if not path.parent.is_dir() or any(path == p or path.is_relative_to(p) for p in
                                     (HERE, ARCHIVED, ORIGIN, Path('/nix/store'), *protected)):
        raise RuntimeError('Protected output path')
    return path


def fresh_json(path, row):
    with os.fdopen(os.open(path, os.O_WRONLY|os.O_CREAT|os.O_EXCL|os.O_NOFOLLOW, 0o600), 'w') as f:
        json.dump(row, f, indent=2, sort_keys=True, allow_nan=False); f.write('\n'); f.flush(); os.fsync(f.fileno())


def atom(path, row):
    tmp = path.with_suffix(path.suffix+'.tmp')
    fresh_json(fresh(tmp), row); os.replace(tmp, path)


def sync_directory(path):
    fd = os.open(path, os.O_RDONLY|os.O_DIRECTORY|os.O_NOFOLLOW)
    try: os.fsync(fd)
    finally: os.close(fd)


def checkpoint_replay(report, out, kind, raw, metadata):
    if kind not in ('timed_replay', 'backpressure_replay'):
        raise RuntimeError('Unknown replay checkpoint kind')
    # Exclusive files preserve completed observations even if a later operation
    # fails or the mutable aggregate never reaches another checkpoint.
    sequence = len(report['replay_checkpoints'])
    directory = out.parent/'replay-records'
    path = directory/f'{sequence:03d}.json'
    frozen = json.loads(json.dumps(dict(schema='GLM53_PHASE_CLOCK_RAW_REPLAY_V1',
        sequence=sequence, kind=kind, metadata=metadata, raw=raw), allow_nan=False))
    fresh_json(fresh(path), frozen); sync_directory(directory)
    receipt = dict(sequence=sequence, kind=kind, file=str(path.relative_to(out.parent)), sha256=sha(path))
    report['replay_checkpoints'].append(receipt)
    # The aggregate stays cumulative and is saved at existing checkpoints. Raw
    # sidecars are already durable even if that aggregate is later interrupted.
    return receipt


def verify(plan, bundle):
    if (plan['schema'] != 'GLM53_PHASE_CLOCK_RATE_DIAGNOSTIC_PLAN_V1' or plan['runtime'] != RUNTIME or
        plan['remote_helper_sha256'] != sha(__file__) or plan['bounds'] != BOUNDS or
        plan['counts'] != list(COUNTS) or plan['modes'] != list(MODES) or
        plan['repetitions'] != REPETITIONS or plan['scope'] != SCOPE or
        plan['clock_policy'] != CLOCK_POLICY or plan['fit_policy'] != FIT_POLICY or
        plan['report_only'] is not True or plan['capture_counts'] != list(CAPTURE_COUNTS) or
        plan['model_requests'] is not False or plan['hardware_counters'] is not False):
        raise RuntimeError('Calibration source/plan mismatch')
    if set(plan['modules']) != MODULES:
        raise RuntimeError('Calibration dependency inventory mismatch')
    if plan['origin_manifest_sha256'] != ORIGIN_SHA: raise RuntimeError('Reusable lifecycle origin changed')
    for name, pin in plan['modules'].items():
        p = bundle/name
        if p.is_symlink() or sha(p) != pin: raise RuntimeError('Calibration dependency changed')
    receipt = json.loads((bundle/'compile-receipt.json').read_text())
    if sha(bundle/'compile-receipt.json') != BUILD_RECEIPT or receipt['generated_outputs_executed'] is not False:
        raise RuntimeError('Offline compiler receipt changed')
    if (sha(bundle/'phase-clock.so') != receipt['products']['phase-clock.so']['sha256'] or
        sha(bundle/'phase-clock.hip.cpp') != receipt['source']['sha256']):
        raise RuntimeError('Native source/ELF correspondence changed')
    for row in plan['API_sources']:
        if sha(row['path']) != row['sha256']: raise RuntimeError('HIP/Torch API source changed')
    graph=load(bundle/'graph-v1-helper.py','phase_calibration_verify_API')
    if [row['path'] for row in plan['API_sources']] != [str(p) for p in graph.API_SOURCES]:
        raise RuntimeError('Missing or substituted captured-event API source')


def prepare(out):
    # Root may invoke after review. This only prepares files; it does not seal,
    # stage, call APIs, acquire a lease or execute a generated library.
    out = fresh(out)
    if sha(ORIGIN/'manifest.json') != ORIGIN_SHA: raise RuntimeError('Reusable lifecycle origin changed')
    manifest = json.loads((ORIGIN/'manifest.json').read_text())
    for name, pin in manifest['files'].items():
        if sha(ORIGIN/name) != pin: raise RuntimeError('Reusable fixture changed')
    if sha(BUILD/'compile-receipt.json') != BUILD_RECEIPT: raise RuntimeError('Build receipt changed')
    out.mkdir(mode=0o700)
    for name in ('graph-v1-helper.py', 'native-v5-helper.py'): shutil.copyfile(ORIGIN/name, out/name)
    for a, b in ((ARCHIVED/'glm53_phase_clock.py','phase-clock.py'),
                 (ARCHIVED/'glm53_phase_clock.hip.cpp','phase-clock.hip.cpp'),
                 (BUILD/'phase-clock.so','phase-clock.so'),
                 (BUILD/'compile-receipt.json','compile-receipt.json'), (Path(__file__),'remote-helper.py')):
        shutil.copyfile(a,out/b)
    api = json.loads((ORIGIN/'graph-v1-plan.json').read_text())['API_sources']
    plan = dict(schema='GLM53_PHASE_CLOCK_RATE_DIAGNOSTIC_PLAN_V1', runtime=RUNTIME,
        remote_helper_sha256=sha(out/'remote-helper.py'), origin_manifest_sha256=sha(ORIGIN/'manifest.json'),
        modules={n:sha(out/n) for n in sorted(MODULES)}, API_sources=api, bounds=BOUNDS,
        counts=list(COUNTS), modes=list(MODES), repetitions=REPETITIONS, scope=SCOPE,
        clock_policy=CLOCK_POLICY,fit_policy=FIT_POLICY,report_only=True,capture_counts=list(CAPTURE_COUNTS),
        model_requests=False, hardware_counters=False, status='GPU_NOT_RUN')
    fresh_json(out/'plan.json',plan); verify(plan,out); fresh_json(out/'cpu.json',source_cpu())


def source_cpu():
    for p in HERE.glob('*.py'): compile(p.read_text(),str(p),'exec')
    native_source=ARCHIVED/'glm53_phase_clock.hip.cpp'
    if (HERE/'plan.json').exists():
        verify(json.loads((HERE/'plan.json').read_text()),HERE);native_source=HERE/'phase-clock.hip.cpp'
    if sha(native_source) != '62a79d6c8ab3197fe6dcb60bf705c6d703a0250d595dbf4dd3504f326c5716ab':
        raise RuntimeError('Archived native source changed')
    return dict(status='CPU_SOURCE_AND_REFERENCE_PASS', GPU_initialized=False, GPU_run=False,
        calibration='NOT_QUALIFIED_REPORT_ONLY', counts=list(COUNTS), modes=list(MODES), repetitions=REPETITIONS,
        timing_groups_required=8, timed_records_required=96, captured_graphs_required=10,native_clock='UNASSESSED',
        durable_replay_records_required=100,clock_publication_records_required=1133,
        clock_policy=CLOCK_POLICY, fit_policy=FIT_POLICY,report_only=True,
        failure_stages=list(FAILURE_STAGES), scope=SCOPE)


def wait(event, deadline):
    # Standalone bounded polling. The model proposal itself never waits per step.
    while not event.query():
        if time.monotonic() >= deadline: raise TimeoutError('Calibration completion deadline')
        time.sleep(.0005)


def ticks_gate(values, count):
    if any(type(v) is not int or v <= 0 for v in values[:count]): raise RuntimeError('Missing native ticks')
    if any(a >= b for a,b in zip(values[:count],values[1:count])): raise RuntimeError('Nonincreasing native ticks')
    if any(values[count:]): raise RuntimeError('Unexpected marker write outside capture inventory')
    return dict(count=count, first=values[0] if count else None, last=values[count-1] if count else None,
                strictly_increasing=True, unused_endpoints_zero=True,
                ticks_sha256=hashlib.sha256(b''.join(v.to_bytes(8,'little') for v in values)).hexdigest())


def clock_agreement(first, last, graph_us, khz, count):
    if (type(khz) is not int or khz <= 0 or not math.isfinite(graph_us) or graph_us <= 0 or
        type(first) is not int or type(last) is not int or first <= 0 or last <= first):
        raise RuntimeError('Invalid clock agreement inputs')
    chain_us = (last-first)*1000/khz
    allowance_us = max(CLOCK_POLICY['containment_floor_us'], CLOCK_POLICY['containment_RTC_ticks']*1000/khz)
    ratio = chain_us/graph_us
    contained = chain_us <= graph_us+allowance_us
    ratio_required = count >= CLOCK_POLICY['ratio_min_marker_nodes']
    ratio_accepted = CLOCK_POLICY['ratio_min'] <= ratio <= CLOCK_POLICY['ratio_max']
    accepted = contained and (not ratio_required or ratio_accepted)
    return dict(status=('PASS_EMPIRICAL_RATIO_AND_CONTAINMENT' if ratio_required else 'PASS_CONTAINMENT_ONLY')
                if accepted else 'FAIL_EMPIRICAL_CLOCK_AGREEMENT', accepted=accepted,
                chain_elapsed_us=chain_us, graph_elapsed_us=graph_us, chain_to_graph_ratio=ratio,
                containment_allowance_us=allowance_us, contained=contained,
                two_sided_ratio_required=ratio_required, two_sided_ratio_accepted=ratio_accepted,
                native_clock_khz=khz, policy=CLOCK_POLICY)


def set_stage(report, stage, **context):
    if stage not in FAILURE_STAGES: raise RuntimeError('Unknown calibration failure stage')
    report['stage'] = dict(name=stage, **context)


def publish_topology(timer, report, out):
    index = len(report['topologies'])
    report['topologies'].append(dict(payload_kernel=timer.payload, marker_nodes=timer.count,
        topology=timer.topology, capture_stream_handle=timer.capture_stream_handle,
        replay_stream_handle=int(timer.stream.cuda_stream), prior_event_window_us=timer.prior_elapsed_us,
        payload_pair_ordinal=timer.payload_marker//2 if timer.payload and timer.count else None,
        instantiated=False))
    atom(out, report)
    return index


def capture_group(torch, graph, api, clock, payload, job, report, out, timers, checkpoint):
    group = []
    for count in CAPTURE_COUNTS:
        set_stage(report, 'CAPTURE', payload_kernel=payload, marker_nodes=count)
        def captured(timer):
            timer.topology_receipt_index = publish_topology(timer, report, out)
            timers.append(timer)  # retain/reset the captured graph even if instantiate fails
        timer = Timer(torch, graph, api, clock, count, payload, job, on_topology=captured, checkpoint=checkpoint)
        report['topologies'][timer.topology_receipt_index]['instantiated'] = True
        atom(out, report); group.append(timer)
    return group


def affine_fit(points):
    x=[p['tick_delta'] for p in points];y=[p['graph_elapsed_us'] for p in points]
    xm=statistics.mean(x);ym=statistics.mean(y)
    denominator=sum((v-xm)**2 for v in x)
    if denominator <= 0: raise RuntimeError('Diagnostic fit lacks endpoint range')
    slope=sum((a-xm)*(b-ym) for a,b in zip(x,y))/denominator
    intercept=ym-slope*xm
    if not math.isfinite(slope) or slope <= 0 or not math.isfinite(intercept):
        raise RuntimeError('Diagnostic affine fit invalid')
    return dict(status='AFFINE_FIT_RECORDED_NO_QUALIFICATION',points=len(points),
                intercept_us=intercept,slope_us_per_RTC_tick=slope,
                effective_khz_diagnostic=1000/slope,equation=FIT_POLICY['equation'])


def prediction_summary(points, fit):
    residuals=[]
    for point in points:
        prediction=fit['intercept_us']+fit['slope_us_per_RTC_tick']*point['tick_delta']
        residuals.append(dict(payload_kernel=point['payload_kernel'],marker_nodes=point['marker_nodes'],
            rep=point['rep'],graph_prediction_us=prediction,
            prediction_residual_us=point['graph_elapsed_us']-prediction))
    values=[p['prediction_residual_us'] for p in residuals]
    return dict(points=len(points),residual_us_min=min(values),residual_us_max=max(values),
                residual_us_median=statistics.median(values),
                residual_us_RMS=math.sqrt(statistics.mean(v*v for v in values)),raw_predictions=residuals)


def measurement_schedule():
    return tuple((rep,count,MODES if rep%2==0 else tuple(reversed(MODES)))
        for rep in range(REPETITIONS) for count in (COUNTS if rep%2==0 else tuple(reversed(COUNTS))))


def diagnostic_summary(report):
    points=[]
    for group in report['timings']:
        for row in group['raw']:
            if row['transport_enabled']:
                points.append(dict(payload_kernel=row['payload_kernel'],marker_nodes=row['marker_nodes'],rep=row['rep'],
                    tick_delta=row['ticks']['last']-row['ticks']['first'],graph_elapsed_us=row['graph_elapsed_us'],
                    queried_rate_chain_us=row['chain_elapsed_us'],queried_rate_assessment=row['clock_agreement']))
    expected={(p,c,r) for p in (False,True) for c in COUNTS for r in range(REPETITIONS)}
    if len(points)!=32 or {(p['payload_kernel'],p['marker_nodes'],p['rep']) for p in points}!=expected:
        raise RuntimeError('Incomplete or duplicate diagnostic endpoint inventory')
    training=[p for p in points if not p['payload_kernel'] and p['marker_nodes'] in FIT_POLICY['training_counts']
              and p['rep'] in FIT_POLICY['training_reps']]
    later=[p for p in points if not p['payload_kernel'] and p['marker_nodes'] in FIT_POLICY['later_counts']
           and p['rep'] in FIT_POLICY['later_reps']]
    long=[p for p in points if not p['payload_kernel'] and p['marker_nodes']==FIT_POLICY['long_held_out_count']]
    payload=[p for p in points if p['payload_kernel']]
    if tuple(map(len,(training,later,long,payload)))!=(6,6,4,16): raise RuntimeError('Diagnostic cohort inventory')
    fit=affine_fit(training);later_fit=affine_fit(later)
    controls=report['controls']['backpressure']['clock_agreements']
    if len(controls)!=4: raise RuntimeError('Diagnostic control endpoint inventory')
    return dict(status='REPORT_ONLY_AFFINE_AND_HELD_OUT_PREDICTIONS',policy=FIT_POLICY,
        training_points=training,training_fit=fit,training_residuals=prediction_summary(training,fit),
        later_empty_cohort=prediction_summary(later,fit),long_empty_held_out=prediction_summary(long,fit),
        payload_held_out=prediction_summary(payload,fit),later_empty_fit=later_fit,
        cohort_drift=dict(effective_khz_difference=later_fit['effective_khz_diagnostic']-fit['effective_khz_diagnostic'],
            effective_khz_difference_percent=100*(later_fit['effective_khz_diagnostic']/fit['effective_khz_diagnostic']-1),
            intercept_us_difference=later_fit['intercept_us']-fit['intercept_us'],
            interpretation='ORDERED_EMPTY_REPETITION_COHORTS_NOT_PHYSICAL_CLOCK_DRIFT_PROOF'),
        queried_rate_assessment_counts=dict(timed_chains=32,timed_disagreements=sum(not p['queried_rate_assessment']['accepted'] for p in points),
            backpressure_chains=4,backpressure_disagreements=sum(not r['clock_agreement']['accepted'] for r in controls)),
        corrected_timestamps=False,calibration_qualification='NOT_QUALIFIED_REPORT_ONLY',physical_clock_precision='UNASSESSED')


def inspect(graph_module, api, captured, start, end, kernels):
    handle=captured.raw_cuda_graph(); count=ctypes.c_size_t()
    api.call('hipGraphGetNodes',handle,None,ctypes.byref(count))
    if count.value != kernels+2 or count.value > 4099: raise graph_module.Unsupported('Calibration node count')
    array=(ctypes.c_void_p*count.value)();api.call('hipGraphGetNodes',handle,array,ctypes.byref(count)); nodes={}
    for node in array:
        kind=ctypes.c_int();event=ctypes.c_void_p();api.call('hipGraphNodeGetType',node,ctypes.byref(kind))
        if kind.value == 7: api.call('hipGraphEventRecordNodeGetEvent',node,ctypes.byref(event))
        nodes[node]=(kind.value,event.value)
    size=ctypes.c_size_t();api.call('hipGraphGetEdges',handle,None,None,ctypes.byref(size))
    if size.value != count.value-1: raise graph_module.Unsupported('Calibration edge count')
    a=(ctypes.c_void_p*size.value)();b=(ctypes.c_void_p*size.value)()
    api.call('hipGraphGetEdges',handle,a,b,ctypes.byref(size))
    return graph_module.validate_chain(nodes,list(zip(a,b)),int(start.cuda_event),int(end.cuda_event),kernels)


class Timer:
    def __init__(self, torch, graph_module, api, clock, count, payload, job, on_topology=None, checkpoint=None):
        if not callable(checkpoint): raise RuntimeError('Durable replay checkpoint required')
        self.checkpoint = checkpoint
        self.torch,self.clock,self.count,self.payload=torch,clock,count,payload
        self.key=(count,int(payload));self.stream=torch.cuda.current_stream()
        self.start=torch.cuda.Event(enable_timing=True,external=True);self.end=torch.cuda.Event(enable_timing=True,external=True)
        self.outer_start=torch.cuda.Event(enable_timing=True);self.outer_end=torch.cuda.Event(enable_timing=True)
        self.start.record(self.stream)
        for _ in range(32): job()
        self.end.record(self.stream)
        wait(self.end,time.monotonic()+BOUNDS['completion_seconds'])
        self.prior_elapsed_us=self.start.elapsed_time(self.end)*1000
        if not math.isfinite(self.prior_elapsed_us) or self.prior_elapsed_us <= 0:
            raise graph_module.Unsupported('Calibration prior event window')
        for event in (self.outer_start,self.outer_end):event.record(self.stream)
        wait(self.outer_end,time.monotonic()+BOUNDS['completion_seconds'])
        self.first_replay=True
        self.payload_marker = (count//2)&~1
        self.graph=torch.cuda.CUDAGraph(keep_graph=True)
        context=clock.capture(self.key) if count else __import__('contextlib').nullcontext()
        with context,torch.cuda.graph(self.graph):
            capture_stream=torch.cuda.current_stream()
            self.capture_stream_handle=int(capture_stream.cuda_stream)
            self.start.record(capture_stream)
            for marker in range(count):
                index=clock.marker_pair('calibration',-1,marker//2,capture_stream)
                clock.native.checked('stamp',capture_stream,index+marker%2)
                if payload and marker == self.payload_marker: job()
            if payload and not count: job()
            self.end.record(capture_stream)
        self.topology=inspect(graph_module,api,self.graph,self.start,self.end,count+int(payload))
        if on_topology is not None: on_topology(self)
        self.graph.instantiate()

    def submit(self, mode, metadata):
        if mode not in MODES or (mode != 'trace_disabled' and not self.count): raise RuntimeError('Calibration mode')
        # trace_disabled is the separate graph with no stamp nodes, not an env
        # claim. Disabled/enabled share the exact same graph and event objects.
        self.outer_start.record(self.stream); submitted=time.monotonic_ns()
        slot=self.clock.begin(self.key,lambda:metadata) if mode == 'flag_enabled' else None
        self.graph.replay()
        if mode == 'flag_enabled':
            if slot is None: raise RuntimeError('Unexpected calibration backpressure')
            self.clock.end(slot)
        self.outer_end.record(self.stream); host_end=time.monotonic_ns()
        wait(self.outer_end,time.monotonic()+BOUNDS['completion_seconds'])
        if not self.start.query() or not self.end.query(): raise RuntimeError('Internal event incomplete')
        row=dict(mode=mode, marker_nodes=self.count, payload_kernel=self.payload,
                 graph_elapsed_us=self.start.elapsed_time(self.end)*1000,
                 complete_stream_operation_us=self.outer_start.elapsed_time(self.outer_end)*1000,
                 host_enqueue_ns=host_end-submitted, transport_enabled=mode == 'flag_enabled',
                 event_completed_before_read=True, empty_control_subtracted=False)
        if any(not math.isfinite(row[k]) or row[k] < 0 for k in ('graph_elapsed_us','complete_stream_operation_us')):
            raise RuntimeError('Invalid event timing')
        if self.first_replay and row['graph_elapsed_us']==self.prior_elapsed_us:
            raise RuntimeError('Captured event timestamp retained prior window')
        self.first_replay=False
        if slot is not None:
            if not slot['event'].query(): raise RuntimeError('Snapshot event incomplete')
            values=self.clock.native.read(slot['index']);row['ticks']=ticks_gate(values,self.count)
            row['chain_elapsed_us']=(values[self.count-1]-values[0])*1000/self.clock.native.khz_value
            row['clock_agreement']=clock_agreement(values[0],values[self.count-1],
                row['graph_elapsed_us'],self.clock.native.khz_value,self.count)
            row.update(clock_sample_step=slot['step'], clock_sample_slot=slot['index'])
        # Checkpoint raw events/assessments before publication frees a slot and
        # before the caller's next mode, numerical guard or graph can fail.
        row['durable_replay_checkpoint'] = self.checkpoint('timed_replay', row, metadata)
        if slot is not None: self.clock.poll()
        return row

    def reset(self): self.graph.reset()


class HiddenCompletion:
    """Withhold host query visibility, without an artificial GPU stall."""
    def __init__(self,event): self.event=event;self.hidden=True
    def record(self,stream): self.event.record(stream)
    def query(self): return False if self.hidden else self.event.query()


def backpressure(torch, clock, timer, job, out, expected, rows):
    events=[s['event'] for s in clock.slots]
    # Distinct replay-only events retain an interval for each queued replay;
    # the captured event pair is overwritten by these successive replays.
    replay_events=[(torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)) for _ in events]
    for slot,event in zip(clock.slots,events): slot['event']=HiddenCompletion(event)
    try:
        selected=[]
        for index in range(4):
            slot=clock.begin(timer.key,lambda:dict(control='withheld_host_completion',sequence=index))
            if slot is None: raise RuntimeError('Premature slot exhaustion')
            start,end=replay_events[index]
            start.record(timer.stream);timer.graph.replay();end.record(timer.stream)
            clock.end(slot);selected.append(slot['index'])
        if clock.begin(timer.key,lambda:{'control':'fifth'}) is not None: raise RuntimeError('Busy slot reused')
        timer.graph.replay()  # prior end reset control0; this must write no slot
        values=[];assessments=[]
        for index,(sample_slot,event,(start,end)) in enumerate(zip(selected,events,replay_events)):
            wait(event,time.monotonic()+BOUNDS['completion_seconds'])
            if not start.query() or not end.query(): raise RuntimeError('Backpressure replay interval incomplete')
            ticks=ticks_gate(clock.native.read(sample_slot),timer.count);values.append(ticks)
            assessment=clock_agreement(ticks['first'],ticks['last'],start.elapsed_time(end)*1000,
                                       clock.native.khz_value,timer.count)
            raw=dict(control='withheld_host_completion',sequence=index,ticks=ticks,
                clock_agreement=assessment, clock_sample_step=clock.slots[sample_slot]['step'],
                clock_sample_slot=sample_slot, interval_scope='REPLAY_ONLY_EXTERNAL_EVENT_PAIR')
            raw['durable_replay_checkpoint']=timer.checkpoint('backpressure_replay', raw,
                dict(payload_kernel=timer.payload,marker_nodes=timer.count,sequence=index))
            assessments.append(raw)
        done=torch.cuda.Event();done.record(timer.stream);wait(done,time.monotonic()+BOUNDS['completion_seconds'])
        if len({v['first'] for v in values}) != 4: raise RuntimeError('Native snapshots did not retain distinct replays')
        for s in clock.slots: s['event'].hidden=False
        clock.poll()
        if any(s['state'] != 'free' for s in clock.slots) or not torch.equal(out,expected):
            raise RuntimeError('Backpressure drain/numerics')
        if not any(r.get('status')=='INVALID_BUSY_SLOTS' for r in rows): raise RuntimeError('Missing dropped receipt')
        return dict(selected_slots=selected,fifth_refused=True,dropped=clock.dropped,drained_slots=4,
                    snapshots=values,clock_agreements=assessments,
                    query_visibility='HOST_WITHHELD_UNTIL_REAL_EVENTS_COMPLETE',
                    natural_GPU_backpressure='UNASSESSED', model_step_waiting='NOT_EXERCISED')
    finally:
        for slot,event in zip(clock.slots,events): slot['event']=event


def HIP_mappings():
    paths={Path(line.split()[-1]).resolve() for line in Path('/proc/self/maps').read_text().splitlines()
           if 'libamdhip64.so' in line and line.split()[-1].startswith('/')}
    return {str(p):sha(p) for p in paths}


def HIP_identity(torch, api, device_native, expected):
    # Inspect only this process's already loaded dependencies. dladdr is a CPU
    # loader query, not a HIP call. Never print maps/environment/raw paths other
    # than these allowlisted resolved library identities.
    class Info(ctypes.Structure):
        _fields_=[('filename',ctypes.c_char_p),('base',ctypes.c_void_p),
                  ('symbol',ctypes.c_char_p),('address',ctypes.c_void_p)]
    dl=ctypes.CDLL(None);dl.dladdr.argtypes=[ctypes.c_void_p,ctypes.POINTER(Info)];dl.dladdr.restype=ctypes.c_int
    torch_elf=ctypes.CDLL(torch._C.__file__,mode=os.RTLD_LOCAL|os.RTLD_NOLOAD)
    symbols={
        'helper':(device_native.lib,('hipGetDevice','hipMalloc','hipHostMalloc','hipMemset','hipDeviceGetAttribute',
            'hipFree','hipHostFree','__hipPushCallConfiguration','__hipPopCallConfiguration','hipLaunchKernel',
            'hipGetLastError','hipMemsetAsync','hipMemcpyAsync','__hipRegisterFatBinary',
            '__hipRegisterFunction','__hipUnregisterFatBinary')),
        'torch_graph_events':(torch_elf,('hipStreamBeginCapture','hipStreamEndCapture','hipGraphInstantiate',
            'hipGraphLaunch','hipEventCreateWithFlags','hipEventRecord','hipEventRecordWithFlags',
            'hipEventQuery','hipEventElapsedTime')),
        'graph_inspector':(api.lib,('hipGraphGetNodes','hipGraphGetEdges','hipGraphNodeGetType','hipGraphEventRecordNodeGetEvent'))}
    expected=Path(expected).resolve();pin=sha(expected);rows=[]
    for scope,(library,names) in symbols.items():
        for name in names:
            address=ctypes.cast(getattr(library,name),ctypes.c_void_p).value;info=Info()
            if not address or dl.dladdr(address,ctypes.byref(info)) != 1 or not info.filename:
                raise RuntimeError('HIP symbol identity unavailable')
            path=Path(os.fsdecode(info.filename)).resolve()
            if path != expected or sha(path) != pin:raise RuntimeError('HIP dependency symbol resolves to a different runtime')
            rows.append(dict(scope=scope,symbol=name,address=address,ELF_base=info.base,
                             resolved_path=str(path),sha256=pin))
    if len({r['ELF_base'] for r in rows}) != 1:raise RuntimeError('HIP API bases differ')
    return dict(status='ONE_RESOLVED_HIP_ELF',path=str(expected),sha256=pin,symbols=rows,
                scope='Dependency-resolved helper/Torch/inspection API identity; native execution still required',
                retained_PM4_backend='UNASSESSED')


def run(plan,bundle,out):
    out=fresh(out,(bundle,));verify(plan,bundle);fresh_json(out,{'status':'GPU_NOT_INITIALIZED'})
    for name in ('progress.json','progress.jsonl','failure.json','replay-records'): fresh(out.parent/name,(bundle,))
    (out.parent/'replay-records').mkdir(mode=0o700);sync_directory(out.parent)
    native=load(bundle/'native-v5-helper.py','clock_calibration_native');native.atom=atom
    graph=load(bundle/'graph-v1-helper.py','clock_calibration_graph')
    module=load(bundle/'phase-clock.py','clock_calibration_phase')
    progress=native.Progress(out);progress.emit('START','phase-clock-rate-diagnostic')
    report=dict(status='RUNNING',scope=SCOPE,timings=[],topologies=[],clock_records=[],controls={},memory={},
                PM4_retention='UNASSESSED',model_requests=False,hardware_counters=False,
                calibration_qualification='NOT_QUALIFIED_REPORT_ONLY',report_only=True,fit_policy=FIT_POLICY,
                clock_records_scope='SLOT_PUBLICATION_ONLY_CLOCK_RATE_UNQUALIFIED', replay_checkpoints=[])
    checkpoint=lambda kind,row,metadata:checkpoint_replay(report,out,kind,row,metadata)
    timers=[];clock=None;device_native=None
    try:
        set_stage(report,'INITIALIZE')
        with progress.stage('torch-initialize-and-bound-native-load'):
            import torch
            report['gpu_arch']=native.initialize(torch);api=graph.HIPGraphAPI()
            before=HIP_mappings();device_native=module.Native(str(bundle/'phase-clock.so'));after=HIP_mappings()
            if before != after or len(after) != 1 or sha(graph.HIPLIB) not in after.values():
                raise RuntimeError('Native helper changed the loaded HIP runtime')
            report['loaded_HIP_runtime']=after;report['native_clock_khz']=device_native.khz_value
            report['HIP_API_identity']=HIP_identity(torch,api,device_native,graph.HIPLIB)
            clock=module.PhaseClock(torch.cuda,device_native,target=SimpleNamespace(model=SimpleNamespace(layers=[])),
                rank=0,config=SimpleNamespace(hidden_size=4096,num_hidden_layers=45),every=1,emit=report['clock_records'].append)
            x=torch.arange(1024,device='cuda',dtype=torch.int32);saved=x.clone()
            buffer=torch.full((1056,),-123,device='cuda',dtype=torch.int32);output=buffer[16:-16]
            expected=x+1;pointer=output.data_ptr();job=lambda:torch.add(x,1,out=output)
            for _ in range(3):job()
            done=torch.cuda.Event();done.record();wait(done,time.monotonic()+5)
            report['memory']['torch']=native.check_memory(torch)
            if sum(t.numel()*t.element_size() for t in (x,saved,buffer,expected)) >= BOUNDS['GPU_tensor_bytes_exclusive']:
                raise RuntimeError('Calibration tensor allocation bound')
        for payload in (False,True):
            with progress.stage('capture-'+str(int(payload))):
                group=capture_group(torch,graph,api,clock,payload,job,report,out,timers,checkpoint)
            traced_by_count={t.count:t for t in group};raw_by_count={}
            for count in COUNTS:
                raw_by_count[count]=[]
                report['timings'].append(dict(payload_kernel=payload,marker_nodes=count,raw=raw_by_count[count],
                    disabled_enabled_same_graph=True,numerical_freshness_canaries_input_bits_exact=True,scope=SCOPE))
            # Repetition cohorts are chronologically separated within payload.
            # Count and mode orders both alternate; no result-dependent choice.
            for rep,count,order_modes in measurement_schedule():
                with progress.stage('timing-'+str(int(payload))+'-'+str(rep)+'-'+str(count)):
                    for mode in order_modes:
                        set_stage(report,'TIMING',payload_kernel=payload,marker_nodes=count,rep=rep,mode=mode)
                        output.fill_(-456)
                        timer=traced_by_count[0 if mode == 'trace_disabled' else count]
                        row=timer.submit(mode,dict(rep=rep,payload_kernel=payload,marker_nodes=count))
                        if (payload and not torch.equal(output,expected)) or not torch.equal(x,saved) or output.data_ptr()!=pointer:
                            raise RuntimeError('Captured numerical freshness or input/pointer changed')
                        if not bool((buffer[:16]==-123).all()) or not bool((buffer[-16:]==-123).all()):
                            raise RuntimeError('Output canary changed')
                        raw_by_count[count].append(dict(rep=rep,**row))
                    atom(out,report)
        with progress.stage('native-control-zero-writes-and-backpressure'):
            set_stage(report,'CONTROL')
            # Clear slot0, reset control0, then prove a disabled4096-node graph
            # does not write any endpoint. This proof is separate from timings.
            t=next(t for t in timers if t.count==4096 and t.payload)
            device_native.checked('select',t.stream,0);device_native.checked('snapshot',t.stream,0)
            t.graph.replay();device_native.checked('snapshot',t.stream,0)
            done=torch.cuda.Event();done.record(t.stream);wait(done,time.monotonic()+5)
            if any(device_native.read(0)):raise RuntimeError('Control-zero markers wrote timestamps')
            report['controls']['flag_disabled_zero_writes']=True
            report['controls']['backpressure']=backpressure(torch,clock,t,job,output,expected,report['clock_records'])
        set_stage(report,'COVERAGE')
        if len(report['topologies'])!=10 or len(report['timings'])!=8 or sum(len(t['raw']) for t in report['timings'])!=96:
            raise RuntimeError('Incomplete diagnostic coverage')
        if (len(report['replay_checkpoints'])!=100 or
            [r['kind'] for r in report['replay_checkpoints']]!=['timed_replay']*96+['backpressure_replay']*4):
            raise RuntimeError('Incomplete durable replay coverage')
        kinds=[r['record'] for r in report['clock_records']]
        if (len(kinds)!=1133 or kinds.count('sample_part')!=1096 or
            kinds.count('sample_armed')!=36 or kinds.count('sample_dropped')!=1):
            raise RuntimeError('Incomplete publication record coverage')
        if any(s['state']!='free' for s in clock.slots):raise RuntimeError('Undrained final slots')
        report['rate_diagnostic']=diagnostic_summary(report)
        set_stage(report,'FINALIZE')
        report.update(status='PHASE_CLOCK_RATE_DIAGNOSTIC_RECORDED',timing_scope='RAW_CAPTURED_AND_COMPLETE_CALL',
                      native_clock_slots_canaries='PASS',model_quality='UNASSESSED')
        report['memory']['torch_final']=native.check_memory(torch);atom(out,report);progress.emit('RECORDED','phase-clock-rate-diagnostic');return 0
    except BaseException as error:
        failure=dict(error_type=type(error).__name__,failure_stage=report['stage']['name'],
                     stage_context=report['stage'])
        report.update(status='INCOMPLETE',**failure)
        atom(out,report);atom(out.parent/'failure.json',failure)
        raise
    finally:
        # Retain graphs/events/native state through all replay completion. An
        # exceptional pending operation is left to the owned process lifetime.
        for timer in timers:timer.reset()


def main():
    p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest='mode')
    a=sub.add_parser('prepare');a.add_argument('--out',type=Path,required=True)
    a=sub.add_parser('run');a.add_argument('--campaign-lock-held',action='store_true',required=True)
    a.add_argument('--plan',type=Path,required=True);a.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    if a.mode is None:print(json.dumps(source_cpu(),sort_keys=True));return 0
    if a.mode=='prepare':prepare(a.out);return 0
    return run(json.loads(a.plan.read_text()),a.plan.parent,a.out)


if __name__=='__main__':raise SystemExit(main())
