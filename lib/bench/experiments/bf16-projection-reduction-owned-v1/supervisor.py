#!/usr/bin/env python3
"""Unbound BF16 projection reduction diagnostic under the existing EX lifecycle."""
import argparse
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import re
import signal
import sys
import time

sys.dont_write_bytecode = True
G = Path('/mnt/Home/src/nixos-config/artifacts/glm53-campaign')
SUPPORT = G / 'codex/serial-prefix-control-v4-supervisor-root-v2.py'
SUPPORT_SHA = 'd6e2f1b7ea907d8c0d1c4c938082ac7dacbbee0151b1db1d35e41a1baa5bbf95'
PYTHON = '/nix/store/d64q19q1xjdwfhqx6czvrjgrhq0n3lcc-python3-3.14.7/bin/python3'
OUT = G / 'runs/codex-bf16-projection-reduction-v1-supervisor'
RUNTIME = None
LANES = (('projection', None, None, None, 'codex-bf16-projection-reduction-v1'),)



def helper():
    assert hashlib.sha256(SUPPORT.read_bytes()).hexdigest() == SUPPORT_SHA
    spec = importlib.util.spec_from_file_location('independent_kernel_support', SUPPORT)
    h = importlib.util.module_from_spec(spec); spec.loader.exec_module(h)
    return h


def plan(h):
    h.need(RUNTIME is not None and all(value is not None for row in LANES for value in row), 'UNBOUND_PLACEMENT_OUTER_BEFORE_LEASE')
    for _, fixture, manifest, parent, label in LANES:
        h.need(h.sha(fixture / 'manifest.json') == manifest and h.sha(fixture / 'parent-arm.py') == parent, 'COMPONENT_SOURCE_PINS')
        h.need(not (G / 'runs' / label).exists(), 'FRESH_COMPONENT_OUTPUT')
    h.need(not OUT.exists(), 'FRESH_OUTER_OUTPUT')
    return {'status': 'LOCAL_PLAN_ONLY', 'source_sha256': h.sha(__file__), 'lanes': [r[4] for r in LANES],
            'seconds_per_parent': 2100, 'lease_or_child_opened': False,
            'GPU_run': False, 'model_quality': 'UNASSESSED', 'physical_roofline': 'UNASSESSED'}


def validate_report(h, report, *, raw=None, component=None, references=None,
                    expected_provider=None, expected_hip=None):
    """Authenticate complete collection; retain numerical outcomes without PASS."""
    fixture=LANES[0][1]
    exact=lambda a,b:json.dumps(a,sort_keys=True,separators=(',',':'),allow_nan=False)==json.dumps(b,sort_keys=True,separators=(',',':'),allow_nan=False)
    if component is None:
        path=fixture/'component.py'
        spec=importlib.util.spec_from_file_location('reduction_numeric_control',path)
        component=importlib.util.module_from_spec(spec);spec.loader.exec_module(component)
    if references is None:references=json.loads((fixture/'channel-references.json').read_text())
    if expected_provider is None:expected_provider=json.loads((fixture/'provider-evidence.json').read_text())
    if expected_hip is None:expected_hip=json.loads((fixture/'plan.json').read_text())['bindings']['HIP_library']
    if raw is None:
        path=G/'runs'/LANES[0][4]/'phase-rows.bin'
        h.need(path.is_file() and not path.is_symlink() and path.stat().st_size==1316352,'RAW_PHASE_PRIVATE_FILE')
        raw=path.read_bytes()
    h.need(report['schema']=='GLM53_BF16_PROJECTION_REDUCTION_CONTROL_V1'
           and report['status']=='NUMERICAL_CONTROL_COLLECTED_WITHOUT_PASS'
           and report['timing']=='NOT_COLLECTED' and report['model_quality']=='UNASSESSED'
           and report['model_loaded_weight_identity']=='UNOBSERVED'
           and report['model_BLAS_solution_identity']=='UNOBSERVED'
           and report['projection_cause']=='UNASSIGNED','REDUCTION_COLLECTION_SCOPE')
    h.need(report['gpu_arch']=='gfx1151' and report['provider_environment']==expected_provider
           and report['loaded_Torch_path']==expected_provider['modules']['torch']['path']
           and isinstance(report['loaded_Torch_version'],str) and bool(report['loaded_Torch_version']),
           'ACTUAL_COMPONENT_PROVIDER_METADATA')
    hip={'path':str(Path(expected_hip['path']).resolve()),'sha256':expected_hip['sha256']}
    for field in ('loaded_provider_libraries_before','loaded_provider_libraries_after'):
        libs=report[field]
        h.need(isinstance(libs,list) and all(set(r)=={'path','sha256'} and isinstance(r['path'],str)
               and Path(r['path']).is_absolute() and isinstance(r['sha256'],str)
               and re.fullmatch('[0-9a-f]{64}',r['sha256']) for r in libs)
               and len({r['path'] for r in libs})==len(libs)
               and [r for r in libs if Path(r['path']).name.startswith('libamdhip64.so')]==[hip],
               'ACTUAL_HIP_IMAGE_METADATA')
    settings=report['original_backend_settings'];keys={'allow_bf16_reduced_precision_reduction','allow_bf16_reduced_precision_reduction_split_k','allow_tf32'}
    h.need(set(settings)==keys and all(type(v) is bool for v in settings.values()),'ORIGINAL_BACKEND_SETTINGS')
    h.need(report['orders']==[list(o) for o in component.ORDERS]
           and report['reference_channels_sha256']==hashlib.sha256(json.dumps(references,indent=2,sort_keys=True,allow_nan=False).encode()+b'\n').hexdigest(),
           'PREDECLARED_ORDER_REFERENCES')
    calls=report['calls'];expected=[(rank,rep,lane) for rank in range(4) for rep,order in enumerate(component.ORDERS) for lane in order]
    h.need(len(calls)==24 and all(type(r[k]) is int for r in calls for k in ('rank','repetition'))
           and [(r['rank'],r['repetition'],r['lane']) for r in calls]==expected,'EXACT_24_ORDERED_CALLS')
    receipt=report['snapshots'];inventory=receipt['inventory']
    h.need(receipt['file']=='phase-rows.bin' and type(receipt['bytes']) is int and receipt['bytes']==1316352
           and type(receipt['maximum_bytes']) is int and receipt['maximum_bytes']==1316352
           and receipt['fsynced_before_following_call'] is True and len(raw)==1316352
           and receipt['sha256']==hashlib.sha256(raw).hexdigest() and len(inventory)==72,'RAW_PHASE_INVENTORY')
    projection=component.base();offset=0;flat=[];first={}
    for r in calls:
        rank,rep,lane=r['rank'],r['repetition'],r['lane'];ref=references['ranks'][rank]
        h.need(r['input_row_sha256']==projection.INPUT_SHA and r['weight_sha256']==ref['weight_receipt']['fused_weight_sha256']
               and all(type(v) is int for v in r['output_shape']+r['output_stride'])
               and r['output_shape']==[1024,6416] and r['output_stride']==[6416,1] and r['full_output_dtype']=='BF16',
               'SOURCE_INPUT_WEIGHT_LAYOUT')
        applied=dict(settings)
        if lane=='strict_bf16':applied.update(allow_bf16_reduced_precision_reduction=False,allow_bf16_reduced_precision_reduction_split_k=False)
        if lane=='fp32_cast_bf16':applied['allow_tf32']=False
        for field,value in [('backend_before',settings),('backend_applied',applied),('backend_after',settings)]:
            h.need(set(r[field])==keys and all(type(v) is bool for v in r[field].values()) and r[field]==value,'BACKEND_MODE_AND_RESTORATION')
        channels=[c['channel'] for c in ref['channels']];values=[]
        kinds=[('all_positions_selected_channels',1024*len(channels)*2,[1024,len(channels)],None),
               ('full_row447',12832,[1,6416],[447]),('full_row1023',12832,[1,6416],[1023])]
        h.need(len(r['snapshot_refs'])==3,'THREE_CALL_SNAPSHOTS')
        for stored,(kind,count,shape,positions) in zip(r['snapshot_refs'],kinds,strict=True):
            h.need(all(type(stored[k]) is int for k in ('rank','repetition','offset','bytes'))
                   and (stored['rank'],stored['repetition'],stored['lane'])==(rank,rep,lane)
                   and stored['kind']==kind and stored['offset']==offset and stored['bytes']==count
                   and all(type(v) is int for v in stored['shape'])
                   and (stored['physical_rows'] is None or all(type(v) is int for v in stored['physical_rows']))
                   and stored['dtype']=='BF16_LE' and stored['shape']==shape and stored['physical_rows']==positions,
                   'RAW_PHASE_ORDER_EXTENT')
            value=raw[offset:offset+count];offset+=count;values.append(value);flat.append(stored)
            h.need(len(value)==count and stored['sha256']==hashlib.sha256(value).hexdigest(),'RAW_PHASE_HASH')
            if kind=='all_positions_selected_channels':h.need(exact(stored['channels'],channels),'SELECTED_CHANNEL_ORDER')
            else:
                h.need(stored['segment_sha256']=={name:hashlib.sha256(value[a*2:b*2]).hexdigest()
                       for name,a,b in [('full_QKV',0,6144),('Q',0,2048),('K',2048,4096),('V',4096,6144)]},'RAW_FULL_ROW_SEGMENT_HASH')
        selected,rows=values[0],values[1:]
        # Reconstruct only archived columns plus the two full rows. Full-output
        # producer hash/counts remain typed claims, not archive-recomputed facts.
        scratch=bytearray(1024*6416*2)
        for position in range(1024):
            for j,channel in enumerate(channels):
                source=(position*len(channels)+j)*2;target=(position*6416+channel)*2
                scratch[target:target+2]=selected[source:source+2]
        for position,value in zip((447,1023),rows,strict=True):
            for j,channel in enumerate(channels):
                h.need(value[channel*2:channel*2+2]==selected[(position*len(channels)+j)*2:(position*len(channels)+j+1)*2],
                       'SELECTED_COLUMNS_FULL_ROWS_BINDING')
            scratch[position*6416*2:(position+1)*6416*2]=value
        recomputed_selected,recomputed_rows,metrics=component.phase_metrics(scratch,channels,ref['channels'])
        h.need(recomputed_selected==selected and recomputed_rows==rows and exact(metrics,r['selected_channel_phase']),'PHASE_METRIC_RECOMPUTATION')
        h.need(exact(r['within_call'],projection.raw_compare(*rows)),'WITHIN_CALL_RECOMPUTATION')
        key=(rank,lane)
        repeat=None if key not in first else [projection.raw_compare(a,b) for a,b in zip(first[key],rows,strict=True)]
        h.need(exact(r['repeat_selected_rows_vs_first'],repeat),'REPEAT_COMPARISON_RECOMPUTATION');first.setdefault(key,rows)
        h.need(isinstance(r['full_M1024_output_sha256'],str) and re.fullmatch('[0-9a-f]{64}',r['full_M1024_output_sha256']),
               'UNARCHIVED_FULL_OUTPUT_HASH_TYPE')
        special=r['full_output_special_values']
        h.need(set(special)=={'nan','positive_infinity','negative_infinity','positive_zero','negative_zero'}
               and all(type(v) is int and 0<=v<=1024*6416 for v in special.values())
               and sum(special.values())<=1024*6416,'UNARCHIVED_FULL_OUTPUT_SPECIAL_VALUE_TYPES')
    h.need(offset==1316352 and inventory==flat,'FULL_RAW_PHASE_CLOSURE')
    h.need(len(report['dispatches'])==4 and all(type(r['rank']) is int for r in report['dispatches'])
           and [r['rank'] for r in report['dispatches']]==list(range(4)),'FOUR_SHARDS')
    for dispatch,ref in zip(report['dispatches'],references['ranks'],strict=True):
        h.need(all(dispatch[k]==v for k,v in ref['weight_receipt'].items())
               and type(dispatch['calls']) is int and dispatch['calls']==6
               and dispatch['input_shape']==[1024,4096] and dispatch['input_stride']==[4096,1]
               and dispatch['all_input_rows']=='Identical captured row repeated; original temporal GEMM is not reconstructed',
               'ORIGINAL_FUSED_SHARD_LAYOUT')
    for phase in ('startup','current','final'):
        h.need(all(type(report['memory'][phase][key]) is int and 0<=report['memory'][phase][key]<1<<30
               for key in ('allocated_bytes','reserved_bytes','max_allocated_bytes','max_reserved_bytes')),'TORCH_MEMORY_BOUND')


def run(h):
    initial = plan(h); S, O, lease = h.support()
    h.need(h.sha(sys.executable) == h.sha(PYTHON), 'LOCAL_PYTHON_PIN')
    lock = G / 'cluster.lock'; fd = os.open(lock, os.O_RDWR | os.O_NOFOLLOW)
    try:
        h.fcntl.flock(fd, h.fcntl.LOCK_EX | h.fcntl.LOCK_NB); first = lease(fd, lock)
    except BaseException:
        os.close(fd); raise
    child = None; failures = []; results = []; cleanup = None; saved = {}
    try:
        h.need(plan(h) == initial, 'PRELAUNCH_SOURCE_OR_OUTPUT_DRIFT')
        O.enable_subreaper(); root = O.process(os.getpid())
        OUT.mkdir(mode=0o700); owned = OUT / 'owned'; owned.mkdir(mode=0o700)
        S.durable(OUT / 'controller-owner.json', dict(root, source_sha256=initial['source_sha256']))
        S.durable(OUT / 'source-plan.json', initial)
        S.durable(OUT / 'lease-acquired.json', first)
        def cancelled(*_): raise InterruptedError('Independent component parent interrupted')
        saved = {s: signal.signal(s, cancelled) for s in (signal.SIGTERM, signal.SIGINT)}
        output = hashlib.sha256()
        copy_argv = ['nix-copy-closure', '--to', 'strix-3', RUNTIME]
        child = S.Owned(copy_argv, None, owned, 'layout-runtime-copy', O, output.update, inherited_fds=(fd,))
        try:
            end = time.monotonic() + 720
            while (copy_code := child.peek()) is None:
                h.need(time.monotonic() < end, 'RUNTIME_COPY_DEADLINE'); time.sleep(.1)
        finally:
            closing, child = child, None; closing.close()
            S.durable(OUT / 'runtime-copy-output-summary.json', {'sha256': output.hexdigest(), 'raw_text_persisted': False})
        h.zero(h.read(owned / 'layout-runtime-copy-cleanup.json'))
        h.need(copy_code == 0, 'EXACT_RUNTIME_COPY')
        for name, fixture, manifest, parent, label in LANES:
            h.need(h.sha(fixture / 'manifest.json') == manifest and h.sha(fixture / 'parent-arm.py') == parent
                   and h.sha(__file__) == initial['source_sha256'], 'COMPONENT_PREEXEC_PINS')
            argv = [PYTHON, '-B', str(fixture / 'parent-arm.py'), '--campaign-lock-held', '--label', label]
            output = hashlib.sha256()
            def filtered(raw): output.update(raw)
            S.durable(OUT / (name + '-lease.json'), lease(fd, lock))
            child = S.Owned(argv, None, owned, name, O, filtered, inherited_fds=(fd,))
            pid = child.proc.pid
            try:
                end = time.monotonic() + 2100
                while (code := child.peek()) is None:
                    h.need(time.monotonic() < end, 'COMPONENT_PARENT_DEADLINE'); time.sleep(.1)
            finally:
                closing, child = child, None; closing.close()
                S.durable(OUT / (name + '-output-summary.json'), {'sha256': output.hexdigest(), 'raw_text_persisted': False})
            h.zero(h.read(owned / (name + '-cleanup.json')))
            lane = G / 'runs' / label; value = h.read(lane / 'parent-result.json'); remote = h.read(lane / 'remote-result.json')
            h.need(0 == code == value['exit'] == remote['fixture_exit'] and value['failures'] == []
                   and all(v is True for v in value['checks'].values()) and remote['execution_status'] == 'COMPLETED'
                   and remote['cleanup']['status'] == 'PASS' and remote['cleanup']['remaining_owned_descendants'] == [], 'COMPONENT_COMPLETION_AND_HEALTH')
            h.need(all(h.read(lane / n) == h.read(lane / 'before.json') for n in ('after.json', 'after-chat.json')), 'FOUR_PRODUCTION_IDENTITIES_UNCHANGED')
            chat = h.read(lane / 'production-chat.json')['choices']
            h.need(len(chat) == 1 and chat[0]['message']['content'] == '42' and chat[0]['finish_reason'] == 'stop', 'EXACT42_STOP')
            idle = h.read(lane / 'idle-after-chat.json')['loads']
            keys = ('num_running_reqs', 'num_waiting_reqs', 'num_waiting_uncached_tokens', 'num_used_tokens', 'num_total_tokens', 'num_active_tokens', 'num_prealloc_ready_tokens')
            h.need(bool(idle) and all(type(row.get(k)) is int and row[k] == 0 for row in idle for k in keys), 'SEVEN_IDLE_INTEGER_ZERO')
            gpu = h.read(lane / 'gpu.json'); validate_report(h, gpu)
            results.append({'gpu_result_sha256': h.sha(lane / 'gpu.json'), 'lane': name, 'out': str(lane), 'component_exit': code, 'actual_parent_pid': pid,
                            'parent_result_sha256': h.sha(lane / 'parent-result.json'), 'remote_result_sha256': h.sha(lane / 'remote-result.json')})
            S.durable(OUT / (name + '-completion.json'), results[-1])
    except BaseException as error:
        failures.append({'type': type(error).__name__, 'error_sha256': h.digest(str(error).encode())})
    finally:
        if child is not None:
            try: child.close()
            except BaseException as error: failures.append({'phase': 'child-close', 'type': type(error).__name__})
        try:
            aggregate = S.aggregate_cleanup(O); h.zero(aggregate)
            owners = {p.name.removesuffix('-owner.json') for p in (OUT / 'owned').glob('*-owner.json')}
            certs = {p.name.removesuffix('-cleanup.json') for p in (OUT / 'owned').glob('*-cleanup.json')}
            h.need(owners == certs, 'OWNED_CHILD_BIJECTION')
            for name in certs: h.zero(h.read(OUT / 'owned' / (name + '-cleanup.json')))
            cleanup = {'aggregate': aggregate, 'individual_children': sorted(owners), 'lease': lease(fd, lock)}
            S.durable(OUT / 'owned-zero-and-retained-lease.json', cleanup)
        except BaseException as error: failures.append({'phase': 'aggregate', 'type': type(error).__name__})
        finally:
            os.close(fd)
            for sig, handler in saved.items(): signal.signal(sig, handler)
    result = {'status': 'COMPLETE_INDEPENDENT_COMPONENTS' if not failures and len(results) == 1 else 'FAILED_INDEPENDENT_COMPONENTS',
              'results': results, 'failures': failures, 'cleanup': cleanup, 'fd_closed_after_cleanup': True,
              'model_quality': 'UNASSESSED', 'physical_roofline': 'UNASSESSED'}
    if OUT.exists(): S.durable(OUT / 'result.json', result)
    print(json.dumps(result), flush=True)
    return int(bool(failures) or len(results) != 1 or any(r['component_exit'] != 0 for r in results))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__); p.add_argument('--run', action='store_true'); args = p.parse_args(); h = helper()
    if args.run: raise SystemExit(run(h))
    print(json.dumps(plan(h), indent=2))
