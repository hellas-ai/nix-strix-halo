#!/usr/bin/env python3
"""Audit completed diagnostic records and source without importing collectors."""
import argparse, ast, datetime, hashlib, json, os, sys
from pathlib import Path
sys.dont_write_bytecode = True
G = Path('/mnt/Home/src/nixos-config/artifacts/glm53-campaign')
B = G/'codex/serial-prefix-control-arm-v3'
V10 = G/'runs/codex-serial-prefix-control-v3-diagnostic-v10'
V11 = G/'runs/codex-production-startup-observation-v11'
HOSTS = {f'strix-{i}' for i in range(1, 5)}
PINS = {
    G/'codex/production-after-serial-v3-recovery-root-final-v1.json': '354066ef86ff747e9f14c7be7449a22663ba62fb864756f1d1f5827c67f6a0cd',
    G/'codex/root-diagnose-serial-v3-v9.py': '7a03c8e1ea2a05b9aab25912c5479637d8f426ffd057fd79c283602efabb78e5',
    G/'codex/root-diagnose-serial-v3-v10.py': 'ab19f5e40645072496812cd48483e697120f4fa456b2701bdcef3bfa5c843191',
    G/'codex/root-observe-production-startup-v11.py': '98b6da7d28a6c26d1f46fe3576373985b155733fe4d502fe7294c42341cd29ec',
    B/'manifest.json': '1d61ecc25d69ee5c81f2c329c0e8f87c944a54da7d0ec35d8bad3e6a06be7549',
}
RESULTS = {V10: 'afaaff7a5d9675be5036109ad6fa3b1b3935bb337ec5c3943ae5309dd44d153c',
           V11: '6b7257ae48a30d0347175e988b2b329b352666edb02d8ca4ad2c853be988f303'}

def need(value, message):
    if not value:
        raise ValueError(message)

def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def read(path):
    return json.loads(Path(path).read_bytes())

def inventory(root):
    need(not any(p.is_symlink() for p in (root, *root.parents, *root.rglob('*'))), 'Nonsymlink evidence')
    return {str(p.relative_to(root)): sha(p) for p in sorted(root.rglob('*')) if p.is_file()}

def definition(path, name):
    text = Path(path).read_text()
    body = ast.parse(text).body
    if '.' in name:
        cls, name = name.split('.')
        classes = [n for n in body if isinstance(n, ast.ClassDef) and n.name == cls]
        need(len(classes) == 1, 'Unique actual source class')
        body = classes[0].body
    nodes = [n for n in body if isinstance(n, (ast.FunctionDef, ast.ClassDef)) and n.name == name]
    need(len(nodes) == 1, 'Unique actual source definition')
    return nodes[0], text

def citation(path, name):
    node, text = definition(path, name)
    return {'path': str(path), 'line': node.lineno, 'last_line': node.end_lineno,
            'sha256': hashlib.sha256(ast.get_source_segment(text, node).encode()).hexdigest()}

def source_review():
    for path, expected in PINS.items():
        need(path.is_file() and not path.is_symlink() and sha(path) == expected, 'Exact collector/support pin')
    manifest = read(B/'manifest.json')
    need(inventory(B) == dict(manifest['files'], **{'manifest.json': PINS[B/'manifest.json']}), 'Exact B3 inventory')
    observer = G/'codex/root-observe-production-startup-v11.py'
    query, _ = definition(observer, 'query')
    need(not any(isinstance(n, ast.Attribute) and n.attr in ('diagnostic_known', 'cleanup', 'scan', 'kill', 'killpg', 'signal_exact') for n in ast.walk(query)), 'Service rows never enter cleanup-known operations')
    process, _ = definition(B/'src/ownership.py', 'process')
    need(not any(isinstance(n, ast.Attribute) and n.attr in ('diagnostic_known', 'update', 'write_text', 'write_bytes') for n in ast.walk(process)), 'Identity reader has no known-map mutation')
    checks = [n for n in ast.walk(query) if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and n.func.attr == 'check_output']
    need(len(checks) == 1 and ast.literal_eval(checks[0].args[0]) == ['systemctl', 'show', 'glm53-serve.service', '-p', 'MainPID', '--value'], 'Only read-only unit metadata subprocess in query')
    return {'pins': {str(p): h for p, h in PINS.items()}, 'B3_source_files': len(manifest['files']),
            'service_rows_feed_cleanup_known': False,
            'citations': {str(p)+':'+n: citation(p, n) for p, names in [
                (observer, ('query', 'node', 'main')),
                (G/'codex/root-diagnose-serial-v3-v9.py', ('owned',)),
                (B/'src/ownership.py', ('process', 'scan', 'cleanup')),
                (B/'src/owned.py', ('Owned', 'aggregate_cleanup'))] for n in names}}

def aggregate(value):
    need(value['status'] == 'PASS' and value['remaining_owned_descendants'] == []
         and value['anchor_reservation_claim'] == 'NOT_ASSERTED'
         and 'leader_reserved_until_cleanup' not in value, 'Typed aggregate zero with no reservation claim')

def installed_startup_context():
    serve = Path('/nix/store/db3l1zh8pdaja9plnlxbrchxa9pzyxhj-glm53-serve/bin/glm53-serve')
    node = Path('/nix/store/sv4cy8imw63axx9s0kw7rkghyfmd3fqp-glm53-node.sh')
    base = Path('/nix/store/96558ww9zkpjw9igr00m6lhabva6xjj2-sglang-rocm-gfx1151-0.5.20/lib/python3.13/site-packages/sglang')
    http = base/'srt/entrypoints/http_server.py'; engine = base/'srt/entrypoints/engine.py'
    text = node.read_text()
    need(text.index('verified = json.loads') < text.index('exec "${GLM_SGLANG_BIN:-sglang}"'), 'Staging read/stat preflight precedes SGLang exec')
    return {'files': {str(p): sha(p) for p in (serve, node, http, engine)},
            'citations': {'HTTP_launch': citation(http, 'launch_server'), 'scheduler_startup': citation(engine, 'Engine._launch_subprocesses'),
                          'scheduler_ready_wait': citation(engine, '_wait_for_scheduler_ready')},
            'conditional_stages': ['Launcher runs standard-Python verified.json and file-size stat checks before execing SGLang',
                                   'HTTP launch waits through engine/scheduler initialization before starting the Python HTTP server',
                                   'Scheduler-ready polling checks child liveness every five seconds with no total deadline in that function while children remain alive'],
            'observed_production_stall_stage': None, 'loaded_production_runtime_attested': False}

def local_owned(root):
    owners = {p.name.removesuffix('-owner.json'): p for p in (root/'owned').glob('*-owner.json')}
    cleanups = {p.name.removesuffix('-cleanup.json'): p for p in (root/'owned').glob('*-cleanup.json')}
    need(set(owners) == set(cleanups) == HOSTS, 'Four local diagnostic-child cleanup pairs')
    result = {}
    for host, p in owners.items():
        owner = read(p)
        need(owner['pid'] == owner['pgid'] == owner['session'] and owner['exec_gate'] == 'Command cannot execute before fsynced ownership receipt', 'Durable new-session diagnostic child')
        need(all(type(owner[k]) is int and owner[k] > 1 for k in ('pid', 'birth')), 'Typed diagnostic child identity')
        need(read(cleanups[host]) == {'status': 'PASS', 'remaining_owned_descendants': [], 'leader_reserved_until_cleanup': True}, 'Diagnostic child cleanup zero')
        descendants = read(root/'owned'/(host+'-descendants.json'))
        need(descendants['no_raw_commands'] is True and descendants['births'][str(owner['pid'])] == owner['birth'], 'Owned descendant birth receipt')
        need(read(root/'owned'/(host+'-stderr-summary.json'))['raw_text_persisted'] is False, 'Hashed stderr only')
        result[host] = {'owner_sha256': sha(p), 'cleanup_sha256': sha(cleanups[host]), 'pid': owner['pid'], 'birth': owner['birth'], 'boot': owner['boot'], 'known_births': descendants['births']}
    return result

def v10_summary(data):
    need(data['status'] == 'PASS_DIAGNOSTIC_COLLECTION' and data['failures'] == [] and set(data['nodes']) == HOSTS, 'Completed v10 collection with four nodes')
    aggregate(data['local_cleanup'])
    need(data['GPU_actions'] is False and data['numerical_control_qualified'] is False and data['causal_assignment'] is None, 'Diagnostic scope only')
    summaries = {}
    for host, records in data['nodes'].items():
        need(len(records) == 2 and set(records[0]) == {'node_diagnostic'} and set(records[1]) == {'remote_cleanup'}, 'Diagnostic and exported cleanup envelopes')
        aggregate(records[1]['remote_cleanup'])
        row = records[0]['node_diagnostic']; journal = row['journal']
        need(row['host'] == host and row['read_only'] is True and row['raw_journal_persisted'] is False and row['partial_cohort_qualified'] is False, 'Node diagnostic identity/scope')
        need(journal['window_utc'] == ['2026-10-10 02:34:00', '2026-10-10 02:46:30'], 'Exact selected journal window')
        events = journal['selected_events']
        need(journal['selected_event_counts'] == {'unit_started': 1, 'unit_stopped': 1, 'unit_stopping': 1}
             and [e['tags'] for e in events] == [['unit_stopping'], ['unit_stopped'], ['unit_started']], 'Actual selected restart chronology')
        need(all(events[i]['timestamp_us'] < events[i+1]['timestamp_us'] for i in (0, 1)), 'Ordered timestamps')
        need(journal['exception_classes'] == journal['main_exit_codes'] == journal['candidate_traceback_locations'] == journal['unbound_production_traceback_locations'] == row['kernel_events'] == [], 'No selected errors/patterns in this bounded projection')
        available = row['memory_kB']['MemAvailable']; need(type(available) is int and available > 0, 'Typed host memory availability')
        summaries[host] = {'MainPID': row['unit']['MainPID'], 'ActiveState': row['unit']['ActiveState'], 'NRestarts': row['unit']['NRestarts'],
            'current_boot': row['current_boot'], 'unit_start_timestamp_us': events[-1]['timestamp_us'],
            'unit_start_UTC': datetime.datetime.fromtimestamp(events[-1]['timestamp_us']/1e6, datetime.timezone.utc).isoformat(),
            'journal_lines': journal['lines_read'], 'journal_bytes': journal['bytes_read'], 'selected_event_counts': journal['selected_event_counts'],
            'MemAvailable_KiB': available, 'MemAvailable_GiB': available/1024**2, 'production_source_files_available': row['production_source_pins_available']}
    return summaries

def v11_summary(data):
    need(data['status'] == 'INCOMPLETE_READONLY_STARTUP_OBSERVATION' and data['nodes'] == {}, 'All v11 process observations missing, not negative evidence')
    need(len(data['failures']) == 4 and {f['host'] for f in data['failures']} == HOSTS
         and all(f['type'] == 'AssertionError' for f in data['failures']), 'Four typed collection failures')
    aggregate(data['local_cleanup'])
    need(data['production_health_qualified'] is False and data['causal_assignment'] is None and data['GPU_calls'] is False, 'No health/cause/GPU qualification')
    return {'status': data['status'], 'observed_service_nodes': 0, 'collection_failures': data['failures'],
            'exported_remote_cleanup_certificates': 0, 'remote_zero_cleanup_proven_by_saved_records': False,
            'missing_process_or_socket_records_are_absence_evidence': False}

def audit(session, code):
    need(type(session) is int and session == 38531 and type(code) is int and code == 0, 'Explicit completed v11 collector exit0 required')
    source = source_review(); inventories = {str(r): inventory(r) for r in RESULTS}
    for root, expected in RESULTS.items():
        need(sha(root/'result.json') == expected, 'Pinned completed result')
    d10 = read(V10/'result.json'); d11 = read(V11/'result.json')
    summaries = v10_summary(d10); incomplete = v11_summary(d11)
    local = {str(r): local_owned(r) for r in RESULTS}
    for host, records in d10['nodes'].items():
        lines = [json.loads(line) for line in (V10/'owned'/(host+'-output.jsonl')).read_bytes().splitlines()]
        need(lines == records, 'Saved accepted node output matches final collection')
    for root in RESULTS:
        controller = read(root/'controller-owner.json')
        source_path = G/'codex'/('root-diagnose-serial-v3-v10.py' if root == V10 else 'root-observe-production-startup-v11.py')
        need(controller['source_sha256'] == PINS[source_path], 'Controller source matches reviewed collector')
    need(d11['source_sha256'] == PINS[G/'codex/root-observe-production-startup-v11.py'], 'Observer result source pin')
    prior_path = G/'codex/production-after-serial-v3-recovery-root-final-v1.json'
    need(d11['prior_recovery_audit_sha256'] == PINS[prior_path], 'Exact prior recovery audit binding')
    prior = read(prior_path)['after']
    need(all(summaries[h]['MainPID'] == prior[h]['pid'] and summaries[h]['current_boot'] == prior[h]['boot'] for h in HOSTS), 'v10 sampled units match saved recovery after identities')
    need(all(inventory(Path(r)) == files for r, files in inventories.items()), 'Inventories unchanged through read-only audit')
    return {'schema': 'GLM53_STARTUP_DIAGNOSTIC_PREFILL_REVIEW_V1', 'status': 'AUDITED_V10_COLLECTION_V11_INCOMPLETE_NO_CAUSE',
            'root_reported_v11_completion': {'session': session, 'exit': code, 'authority': 'Explicit parent completion message'},
            'source_review': source, 'result_pins': {str(r/'result.json'): h for r, h in RESULTS.items()},
            'inventories': inventories, 'inventory_counts': {r: len(files) for r, files in inventories.items()},
            'local_owner_cleanup_pairs': local, 'v10_remote_aggregate_zero_exports': 4, 'v10_observations': summaries, 'v11': incomplete,
            'local_installed_source_context': installed_startup_context(),
            'production_health_PASS': False, 'production_runtime_attested': False, 'causal_assignment': None,
            'this_audit': {'live_calls': False, 'GPU_initialized': False, 'services_or_signals': False}, 'source_script_sha256': sha(__file__),
            'limits': ['Selected journal-pattern absence is not a cause assignment or cause exclusion',
                       'Host MemAvailable is not a GPU allocation or model-loading receipt',
                       'No process/socket metadata or remote cleanup exports were collected by v11',
                       'Local argv runtime paths would not attest loaded libraries or model progress',
                       'Collector exit0 does not qualify the incomplete observations or production health']}

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--completed-v11-session', type=int); parser.add_argument('--root-exit', type=int)
    parser.add_argument('--out', type=Path, required=True); args = parser.parse_args()
    out = args.out
    need(out.is_absolute() and '..' not in out.parts and not any(p.is_symlink() for p in (out, *out.parents)), 'Fresh nonsymlink absolute output')
    need(not out.is_relative_to(G/'runs') and not any((p/'manifest.json').exists() for p in out.parents), 'No evidence/frozen output mutations')
    result = audit(args.completed_v11_session, args.root_exit)
    fd = os.open(out, os.O_WRONLY|os.O_CREAT|os.O_EXCL|os.O_NOFOLLOW, 0o600)
    with os.fdopen(fd, 'w') as stream:
        json.dump(result, stream, sort_keys=True, indent=2, allow_nan=False); stream.write('\n'); stream.flush(); os.fsync(stream.fileno())
    print(json.dumps({'status': result['status'], 'sha256': sha(out)}, sort_keys=True))

if __name__ == '__main__':
    main()
