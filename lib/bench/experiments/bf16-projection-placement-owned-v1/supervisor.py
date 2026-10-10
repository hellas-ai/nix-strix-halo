#!/usr/bin/env python3
"""Unbound BF16 projection placement diagnostic under the existing EX lifecycle."""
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
OUT = G / 'runs/codex-bf16-projection-placement-v1-supervisor'
RUNTIME = None
LANES = (('projection', None, None, None, 'codex-bf16-projection-placement-v1'),)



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


def validate_report(h, report, *, raw=None, projection=None, expected_weights=None,
                    expected_provider=None, expected_hip=None):
    """Complete collection; raw output differences are recomputed, never gated."""
    fixture=LANES[0][1]
    if projection is None:
        path=fixture/'projection.py'
        spec=importlib.util.spec_from_file_location('placement_numeric_rows',path)
        projection=importlib.util.module_from_spec(spec);spec.loader.exec_module(projection)
    if expected_weights is None:
        expected_weights=json.loads((fixture/'projection-cpu.json').read_text())['checkpoint_shards']
    if expected_provider is None:
        expected_provider=json.loads((fixture/'provider-evidence.json').read_text())
    if expected_hip is None:
        expected_hip=json.loads((fixture/'plan.json').read_text())['bindings']['HIP_library']
    if raw is None:
        path=G/'runs'/LANES[0][4]/'rows.bin'
        h.need(path.is_file() and not path.is_symlink() and path.stat().st_size==615936,'RAW_ROWS_PRIVATE_FILE')
        raw=path.read_bytes()
    h.need(report['schema']=='GLM53_BF16_PROJECTION_PLACEMENT_SOURCE_V1'
           and report['status']=='NUMERICAL_COMPONENT_COLLECTED'
           and report['timing']=='NOT_COLLECTED' and report['model_quality']=='UNASSESSED'
           and report['model_loaded_weight_identity']=='UNOBSERVED'
           and report['model_BLAS_solution_identity']=='UNOBSERVED'
           and report['projection_cause']=='UNASSIGNED','PLACEMENT_COLLECTION_SCOPE')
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
    cases=report['correctness'];expected=[(rank,rep,m) for rank in range(4) for rep,order in enumerate(projection.ORDERS) for m in order]
    h.need(len(cases)==32 and all(type(r[k]) is int for r in cases for k in ('rank','repetition','call_rows'))
           and [(r['rank'],r['repetition'],r['call_rows']) for r in cases]==expected,'EXACT_32_ORDERED_CALLS')
    receipt=report['selected_output_rows_file'];inventory=receipt['inventory']
    h.need(receipt['file']=='rows.bin' and type(receipt['rows']) is int and receipt['rows']==48
           and type(receipt['bytes']) is int and receipt['bytes']==615936
           and receipt['fsynced_before_following_call'] is True and len(raw)==615936
           and receipt['sha256']==hashlib.sha256(raw).hexdigest() and len(inventory)==48,'RAW_ROW_INVENTORY')
    offset=0;first={};selected={};flat=[]
    for r in cases:
        rank,rep,m=r['rank'],r['repetition'],r['call_rows']
        physical=[447,1023] if m==1024 else [447]
        h.need(all(type(p) is int for p in r['physical_rows']) and r['physical_rows']==physical and r['input_row_sha256']==projection.INPUT_SHA
               and r['weight_sha256']==expected_weights[rank]['fused_weight_sha256'],'PLACEMENT_INPUT_WEIGHT_PINS')
        values=[]
        for p,ref in zip(physical,r['saved_output_rows'],strict=True):
            h.need(all(type(ref[k]) is int for k in ('offset','bytes','rank','repetition','call_rows','physical_row'))
                   and ref['file']=='rows.bin' and ref['offset']==offset and ref['bytes']==12832
                   and (ref['rank'],ref['repetition'],ref['call_rows'],ref['physical_row'])==(rank,rep,m,p),'RAW_ROW_ORDER_EXTENT')
            value=raw[offset:offset+12832];values.append(value);flat.append(ref);offset+=12832
            for field,part in [('sha256',value),('QKV_sha256',value[:12288]),('Q_sha256',value[:4096]),
                               ('K_sha256',value[4096:8192]),('V_sha256',value[8192:12288])]:
                h.need(ref[field]==hashlib.sha256(part).hexdigest(),'RAW_ROW_HASH')
        h.need(r['output_rows_sha256']==[hashlib.sha256(v).hexdigest() for v in values],'CALL_ROW_HASH_BINDING')
        h.need(r['within_call']==(projection.raw_compare(*values) if m==1024 else None),'WITHIN_CALL_RECOMPUTATION')
        key=(rank,m)
        h.need(r['repeat_vs_first']==(None if key not in first else [projection.raw_compare(a,b) for a,b in zip(first[key],values,strict=True)]),'REPEAT_COMPARISON_RECOMPUTATION')
        first.setdefault(key,values);selected[(rank,rep,m)]=values
    h.need(offset==615936 and inventory==flat,'FULL_RAW_ROW_CLOSURE')
    comparisons=report['shape_comparisons']
    h.need(len(comparisons)==16 and all(type(r[k]) is int for r in comparisons for k in ('rank','repetition'))
           and [(r['rank'],r['repetition']) for r in comparisons]==[(rank,rep) for rank in range(4) for rep in range(4)],'SIXTEEN_SHAPE_COMPARISONS')
    for r in comparisons:
        rank,rep=r['rank'],r['repetition'];a=selected[(rank,rep,1024)];b=selected[(rank,rep,448)][0]
        h.need(r['order']==list(projection.ORDERS[rep])
               and r['M1024_row447_vs_M448_row447']==projection.raw_compare(a[0],b)
               and r['M1024_row1023_vs_M448_row447']==projection.raw_compare(a[1],b),'SHAPE_COMPARISON_RECOMPUTATION')
    h.need(len(report['dispatches'])==4 and all(type(r['rank']) is int for r in report['dispatches'])
           and [r['rank'] for r in report['dispatches']]==list(range(4)),'FOUR_SHARDS')
    for r,weight in zip(report['dispatches'],expected_weights,strict=True):
        h.need(all(r[k]==v for k,v in weight.items()) and type(r['calls']) is int and r['calls']==8
               and r['output_shape_columns']==6416
               and r['input_shapes']==[[1024,4096],[448,4096]] and r['input_strides']==[[4096,1],[4096,1]]
               and r['output_stride']==[6416,1] and r['selected_output_rows_cloned_before_following_calls'] is True
               and r['all_other_input_rows']=='Identical captured row repeated; original full temporal GEMM inputs are not reconstructed','ORIGINAL_FUSED_SHARD_LAYOUT')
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
