#!/usr/bin/env python3
"""Completed process metadata audit; no collector import, live or GPU calls."""
import argparse, ast, copy, hashlib, importlib.util, json, os, re, sys
from pathlib import Path
sys.dont_write_bytecode = True
BASE = Path(__file__).with_name('audit-startup-observation.py')
BASE_SHA = '88f6cb030ecccbabe1d88942b96909ac38363606e24967685b22050db83a8644'
assert hashlib.sha256(BASE.read_bytes()).hexdigest() == BASE_SHA
s = importlib.util.spec_from_file_location('startup_v13_saved_base', BASE)
F = importlib.util.module_from_spec(s); s.loader.exec_module(F)
G = F.G; R = G/'runs/codex-production-startup-observation-v13'
SOURCE = G/'codex/root-observe-production-startup-v13.py'
SOURCE_SHA = 'ba8e45da2614b889c42b85f627ce5e78ae0aeca3596974767207c6b88832a9fa'
RESULT_SHA = '3c693d070c1e6a41cd0c51dfeeaebefb5ab417fd8a20feac5173d1b9adf8cfb2'
PRIOR = G/'codex/startup-diagnostics-prefill-v12-review-v1.json'
PRIOR_SHA = 'bbbeb32623c7222d2d36081a51caebeca619cfa3700ab031581e162584d29307'
NSR = Path('/nix/store/nsr2b0ff9ddc2zsgkgj0pyrf8i4jmz68-sglang-rocm-gfx1151-0.5.20')
WAIT_SHA = '5b6ddf07289b6a2d72eff060cd5cd7ed3ad3198070c7387fb510d1435a4793bd'

def node_observation(host, records, prior):
    F.need(type(records) is list and len(records) == 2 and set(records[0]) == {'process_observation'} and set(records[1]) == {'remote_cleanup'}, 'Actual process and exported remote cleanup envelopes')
    F.aggregate(records[1]['remote_cleanup'])
    data = records[0]['process_observation']
    F.need(data['host'] == host and data['matches_recovery_final_PID_birth'] is True, 'Host and stable unit identity assertion')
    F.need(all(data[k] is False for k in ('GPU_calls', 'model_requests', 'model_signals', 'raw_args_env_persisted')) and data['read_only'] is True, 'Read-only metadata scope')
    main = data['unit_main']
    F.need(all(main[k] == prior[k] for k in ('pid', 'birth', 'boot')) and data['boot'] == main['boot'], 'Saved recovery main PID/birth/boot match')
    rows = data['processes']; identities = {row['identity']['pid']: row for row in rows}
    F.need(len(identities) == len(rows) and main['pid'] in identities and identities[main['pid']]['identity'] == main, 'Unique service rows containing unit main')
    reached = {main['pid']}
    while True:
        added = {pid for pid, row in identities.items() if row['identity']['ppid'] in reached} - reached
        if not added: break
        reached.update(added)
    F.need(reached == set(identities), 'All sampled processes descend from the sampled unit main')
    for row in rows:
        F.need(row['identity']['boot'] == main['boot'] and all(type(row['identity'][k]) is int and row['identity'][k] > 0 for k in ('pid', 'birth')), 'Typed same-boot process identity')
        F.need(type(row['threads']) is int and row['threads'] > 0 and all(type(v) is int and v > 0 for v in row['thread_states'].values()), 'Typed thread histogram')
        F.need(sum(row['thread_states'].values()) == sum(row['thread_wait_channels'].values()) == row['threads'], 'Complete per-row thread histogram counts')
        F.need(all(re.fullmatch(r'[A-Za-z0-9_]{1,96}', label) and type(v) is int and v > 0 for label, v in row['thread_wait_channels'].items()), 'Allowlisted wait labels and enums')
        unknown = row['unrecognized_wait_channel_sha256_counts']
        F.need(all(re.fullmatch('[0-9a-f]{64}', h) and type(v) is int and v > 0 for h, v in unknown.items())
               and sum(unknown.values()) == row['thread_wait_channels'].get('OTHER_HASHED', 0), 'Unknown wait bytes represented only by hash/count')
        F.need(re.fullmatch('[0-9a-f]{64}', row['argv_sha256']) and type(row['rss_pages']) is int and row['rss_pages'] >= 0, 'Hashed argv and typed RSS pages only')
    launchers = [r for r in rows if r['runtime_paths']]
    F.need(len(launchers) == 1 and launchers[0]['runtime_paths'] == [str(NSR)], 'One argv-advertised NSR Python launcher')
    launcher = launchers[0]; args = launcher['whitelisted_topology_args']
    F.need(args['--nnodes'] == args['--tp-size'] == 4 and args['--node-rank'] == {'strix-1': 3, 'strix-2': 2, 'strix-3': 0, 'strix-4': 1}[host] and args['dist_init']['port'] == 51041, 'Actual whitelisted TP4/rank/dist-port geometry')
    sockets = data['owned_IP_sockets']
    F.need(all(set(r['pids']).issubset(identities) and r['pids'] and r['table'] in ('tcp', 'tcp6') for r in sockets), 'Returned socket holders belong to sampled service tree')
    connections = [r for r in sockets if r['state'] == 'ESTABLISHED' and r['remote']['port'] == 51041]
    F.need(connections, 'Observed established connection to configured distributed port')
    listeners = [r for r in sockets if r['state'] == 'LISTEN']
    F.need(not any(r['local']['port'] == 31041 for r in listeners), 'No returned API31041 listener in this non-atomic TCP scope')
    return {'unit_main': main, 'process_rows': rows, 'process_count': len(rows), 'argv_runtime_path': str(NSR),
            'TCP_connections_to_dist_port': connections, 'returned_TCP_listeners': listeners,
            'API31041_listener_in_returned_records': False,
            'UNAVAILABLE_EMPTY_threads': sum(r['thread_wait_channels'].get('UNAVAILABLE_EMPTY', 0) for r in rows),
            'OTHER_HASHED_threads': sum(r['thread_wait_channels'].get('OTHER_HASHED', 0) for r in rows)}

def nsr_source_context():
    base = NSR/'lib/python3.13/site-packages/sglang'
    files = {'logger': base/'srt/utils/common.py', 'scheduler': base/'srt/managers/scheduler.py',
             'bootstrap': base/'srt/distributed/bootstrap.py', 'model_runner': base/'srt/model_executor/model_runner.py'}
    return {'files': {k: {'path': str(p), 'sha256': F.sha(p)} for k, p in files.items()},
            'citations': {label: F.citation(files[key], name) for label, key, name in [
                ('logger_configuration', 'logger', 'configure_logger'), ('scheduler_configuration', 'scheduler', 'configure_scheduler_process'),
                ('scheduler_process', 'scheduler', 'run_scheduler_process'), ('distributed_begin', 'bootstrap', 'init_torch_distributed'),
                ('device_prewarm', 'bootstrap', '_prewarm_nccl'), ('model_load', 'model_runner', 'ModelRunner.load_model')]},
            'conditional_logging_hypothesis': 'INFO log begins before distributed group initialization in this local NSR source; default basicConfig writes stderr, custom logging configuration can replace it. Actual effective handler/level/fd routing not observed.',
            'conditional_progress_hypothesis': 'Established TCP distributed sockets do not prove the later device one-element all-reduce/synchronize completed or weights loaded.',
            'production_loaded_library_or_state_attestation': False, 'startup_stall_cause': None}

def audit(session, code):
    F.need(type(session) is int and session == 40412 and type(code) is int and code == 0, 'Explicit completed v13 exit0 required')
    F.need(F.sha(SOURCE) == SOURCE_SHA and F.sha(R/'result.json') == RESULT_SHA and F.sha(PRIOR) == PRIOR_SHA, 'Pinned completed v13 source/result and prior v12 receipt')
    F.source_review(); v12 = F.read(PRIOR)
    F.need(F.inventory(G/'runs/codex-production-startup-observation-v12') == v12['inventory'], 'Prior v12 run preserved')
    node, _ = F.definition(SOURCE, 'query')
    F.need(not any(isinstance(n, ast.Attribute) and n.attr in ('diagnostic_known', 'cleanup', 'scan', 'kill', 'killpg', 'signal_exact') for n in ast.walk(node)), 'Service query remains separate from cleanup-known')
    files = F.inventory(R); data = F.read(R/'result.json')
    F.need(data['status'] == 'PASS_READONLY_STARTUP_OBSERVATION' and data['failures'] == [] and set(data['nodes']) == F.HOSTS, 'Completed four-node metadata collection')
    F.need(data['source_sha256'] == SOURCE_SHA and data['production_health_qualified'] is False and data['causal_assignment'] is None and data['GPU_calls'] is False, 'No health/cause/GPU attestation')
    F.aggregate(data['local_cleanup']); owners = F.local_owned(R)
    prior = F.read(G/'codex/production-after-serial-v3-recovery-root-final-v1.json')['after']
    observations = {h: node_observation(h, rows, prior[h]) for h, rows in data['nodes'].items()}
    for host, records in data['nodes'].items():
        F.need([json.loads(l) for l in (R/'owned'/(host+'-output.jsonl')).read_bytes().splitlines()] == records, 'Accepted saved output equals final node records')
    F.need(F.read(R/'controller-owner.json')['source_sha256'] == SOURCE_SHA, 'Observer controller source pin')
    F.need(F.inventory(R) == files, 'Saved v13 inventory unchanged during audit')
    return {'schema': 'GLM53_STARTUP_V13_PREFILL_REVIEW_V1', 'status': 'AUDITED_READONLY_METADATA_NO_PRODUCTION_HEALTH_OR_CAUSE',
            'root_reported_completion': {'session': session, 'exit': code, 'authority': 'Explicit parent completion message'},
            'source_pin': {'path': str(SOURCE), 'sha256': SOURCE_SHA}, 'result_sha256': RESULT_SHA,
            'base_auditor_sha256': BASE_SHA, 'preserved_v12_audit_sha256': PRIOR_SHA, 'source_citations': {n: F.citation(SOURCE, n) for n in ('query', 'node', 'main')},
            'inventory': files, 'inventory_files': len(files), 'local_owner_cleanup_pairs': owners, 'remote_aggregate_zero_exports': 4,
            'observations': observations, 'NSR_local_source_context': nsr_source_context(),
            'source_script_sha256': F.sha(__file__), 'production_health_PASS': False, 'production_runtime_loaded_attestation': False, 'cause_assigned': None,
            'this_audit': {'live_calls': False, 'GPU_initialized': False, 'services_or_signals': False},
            'limits': ['Process/thread/socket collection is non-atomic; no global listener or complete transport claim',
                       'OTHER_HASHED wait labels were nonempty in v13; their raw text and meaning remain unobserved',
                       'Task R/S and KFD wait labels do not establish model progress or GPU work completion',
                       'NSR runtime path comes from argv, not loaded-library maps or a model-state attestation',
                       'Logging handler/level/fd routing remains unknown; no source-supported hypothesis is assigned as a cause']}

def main():
    p = argparse.ArgumentParser(description=__doc__); p.add_argument('--completed-v13-session', type=int)
    p.add_argument('--root-exit', type=int); p.add_argument('--out', type=Path, required=True); args = p.parse_args(); out = args.out
    F.need(out.is_absolute() and '..' not in out.parts and not any(x.is_symlink() for x in (out, *out.parents)), 'Fresh nonsymlink output')
    F.need(not out.is_relative_to(G/'runs') and not any((x/'manifest.json').exists() for x in out.parents), 'No saved/frozen output mutations')
    value = audit(args.completed_v13_session, args.root_exit)
    fd = os.open(out, os.O_WRONLY|os.O_CREAT|os.O_EXCL|os.O_NOFOLLOW, 0o600)
    with os.fdopen(fd, 'w') as stream:
        json.dump(value, stream, sort_keys=True, indent=2, allow_nan=False); stream.write('\n'); stream.flush(); os.fsync(stream.fileno())
    print(json.dumps({'status': value['status'], 'sha256': F.sha(out)}, sort_keys=True))

if __name__ == '__main__': main()
