#!/usr/bin/env python3
"""Match completed milestone journal projections to saved process identities."""
import argparse, ast, hashlib, importlib.util, json, os, sys
from pathlib import Path
sys.dont_write_bytecode = True
BASE = Path(__file__).with_name('audit-startup-observation-v13.py')
BASE_SHA = '8a1bd468d2518f8a83a521fa70b2d8bb98197e70fdb1fb110a936658f9b9f925'
assert hashlib.sha256(BASE.read_bytes()).hexdigest() == BASE_SHA
s = importlib.util.spec_from_file_location('v14_saved_process_binding', BASE)
P = importlib.util.module_from_spec(s); s.loader.exec_module(P)
F = P.F; G = F.G
R = G/'runs/codex-serial-prefix-control-v3-diagnostic-v14'
SOURCE = G/'codex/root-diagnose-serial-v3-v14.py'
SOURCE_SHA = '495b548d4942a13bce2547b816a1a7fd21ff6d84c4d0a92216b62e401b2ae7e3'
RESULT_SHA = 'e13c0998344fad2bb882551f9ef8f07c4d1f33df35adba01458cb05476dfe75e'
PRIOR = G/'codex/startup-diagnostics-prefill-v13-review-v1.json'
PRIOR_SHA = '41514d3d1df4b291a843b210973d36a02cbcdf8eef0b395183135a8021a46165'

def milestone_binding(host, records, observed, expected_stage):
    F.need(len(records) == 2 and set(records[0]) == {'node_diagnostic'} and set(records[1]) == {'remote_cleanup'}, 'Diagnostic plus exported remote cleanup')
    F.aggregate(records[1]['remote_cleanup'])
    row = records[0]['node_diagnostic']; journal = row['journal']
    F.need(row['host'] == host and row['unit']['MainPID'] == observed['unit_main']['pid'] and row['current_boot'] == observed['unit_main']['boot'], 'v14 unit and boot match v13 saved identities')
    F.need(row['read_only'] is True and row['raw_journal_persisted'] is False and row['partial_cohort_qualified'] is False, 'Source-projected diagnostic scope')
    F.need(journal['window_utc'] == ['2026-10-10 02:34:00', '2026-10-10 03:01:20'], 'Fixed completed milestone window')
    expected = {'configuration_logged': 1, 'distributed_begin': 1, 'unit_started': 1, 'unit_stopped': 1, 'unit_stopping': 1}
    F.need(journal['selected_event_counts'] == expected, 'Actual selected counts without later completion milestones')
    F.need(row['production_stage_source_pins'] == expected_stage, 'Node-read NSR stage pins and literal provenance')
    identities = {r['identity']['pid']: r for r in observed['process_rows']}
    milestones = {}
    for tag in ('configuration_logged', 'distributed_begin'):
        events = [e for e in journal['selected_events'] if tag in e['tags']]
        F.need(len(events) == 1 and events[0]['tags'] == [tag] and events[0]['pid'] in identities, 'Milestone PID belongs to stable sampled service ancestry')
        event = events[0]; proc = identities[event['pid']]
        if tag == 'configuration_logged': F.need(proc['runtime_paths'] == [str(P.NSR)], 'Configuration milestone matches NSR argv launcher')
        else: F.need(proc['identity']['ppid'] in identities and identities[proc['identity']['ppid']]['runtime_paths'] == [str(P.NSR)], 'Distributed begin emitted by sampled launcher child')
        milestones[tag] = dict(event, matched_saved_identity=proc['identity'])
    F.need(milestones['configuration_logged']['timestamp_us'] < milestones['distributed_begin']['timestamp_us'], 'Configuration before distributed milestone')
    return {'unit_main': observed['unit_main'], 'milestones': milestones, 'later_completion_milestones_selected': False,
            'journal_lines': journal['lines_read'], 'journal_bytes': journal['bytes_read'], 'selected_event_counts': journal['selected_event_counts'],
            'INFO_journal_routing_observed_for_milestones': True, 'production_loaded_runtime_attested': False}

def audit(session, code):
    F.need(type(session) is int and session == 21603 and type(code) is int and code == 0, 'Explicit completed v14 collector exit0 required')
    F.need(F.sha(SOURCE) == SOURCE_SHA and F.sha(R/'result.json') == RESULT_SHA and F.sha(PRIOR) == PRIOR_SHA, 'Pinned completed milestone source/result/prior')
    prior = F.read(PRIOR); F.need(F.inventory(P.R) == prior['inventory'], 'Completed v13 inventory preserved')
    declarations = {n.targets[0].id: ast.literal_eval(n.value) for n in ast.parse(SOURCE.read_text()).body if isinstance(n, ast.Assign) and len(n.targets) == 1 and isinstance(n.targets[0], ast.Name) and n.targets[0].id in ('STAGE_PINS', 'STAGE_FRAGMENTS')}
    stage_base = P.NSR/'lib/python3.13/site-packages/sglang'
    for rel, value in declarations['STAGE_PINS'].items(): F.need(F.sha(stage_base/rel) == value, 'Exact local NSR stage file pins')
    for rel, fragment in declarations['STAGE_FRAGMENTS'].values(): F.need(fragment in (stage_base/rel).read_text(), 'Literal milestone exists in source-pinned NSR file')
    expected_stage = {'runtime_path': str(P.NSR), 'node_read_pins': declarations['STAGE_PINS'],
                      'literal_log_fragments': {key:list(value) for key,value in declarations['STAGE_FRAGMENTS'].items()}, 'loaded_runtime_attested': False}
    files = F.inventory(R); data = F.read(R/'result.json')
    F.need(data['status'] == 'PASS_DIAGNOSTIC_COLLECTION' and data['failures'] == [] and set(data['nodes']) == F.HOSTS, 'Four completed milestone projections')
    F.aggregate(data['local_cleanup']); owners = F.local_owned(R)
    observations = {h: milestone_binding(h, rows, prior['observations'][h], expected_stage) for h, rows in data['nodes'].items()}
    for host, records in data['nodes'].items():
        F.need([json.loads(l) for l in (R/'owned'/(host+'-output.jsonl')).read_bytes().splitlines()] == records, 'Accepted saved output equals final node records')
    F.need(F.read(R/'controller-owner.json')['source_sha256'] == SOURCE_SHA and F.read(R/'plan.json')['script_sha256'] == SOURCE_SHA, 'Controller/plan exact diagnostic source')
    F.need(F.inventory(R) == files, 'Completed milestone inventory unchanged')
    return {'schema': 'GLM53_STARTUP_V14_PREFILL_MILESTONE_REVIEW_V1', 'status': 'AUDITED_DISTRIBUTED_BEGIN_MILESTONES_COMPLETION_UNOBSERVED_CAUSE_UNASSIGNED',
            'root_reported_completion': {'session': session, 'exit': code, 'authority': 'Explicit parent completion message'},
            'source_pin': {'path': str(SOURCE), 'sha256': SOURCE_SHA}, 'result_sha256': RESULT_SHA, 'v13_audit_sha256': PRIOR_SHA,
            'source_citation': F.citation(SOURCE, 'query'), 'NSR_stage_source_pins': expected_stage,
            'inventory': files, 'inventory_files': len(files), 'local_owner_cleanup_pairs': owners, 'remote_aggregate_zero_exports': 4,
            'observations': observations, 'source_script_sha256': F.sha(__file__), 'production_health_PASS': False, 'production_loaded_runtime_attested': False, 'cause_assigned': None,
            'source_boundary': {'bootstrap': F.citation(stage_base/'srt/distributed/bootstrap.py', 'init_torch_distributed'),
                'included_conditional_operations': ['Backend and available-memory setup', 'Distributed and model-parallel group initialization',
                    'Conditional device collective prewarm and synchronization', 'Optional gated-launch wait', 'Distributed pre-model memory measurement/reduction and balance checks'],
                'completed_operation_inside_boundary_proven': None},
            'limits': ['Milestone INFO journal routing is positively observed; earlier v10 selected patterns omitted these messages',
                       'No later selected milestone through fixed end time does not identify the blocked operation or rule out logging changes',
                       'PID/boot association uses stable saved service ancestry; raw log text, loaded maps and runtime call stacks were not captured',
                       'Established TCP sockets do not establish completion of device collectives, Gloo groups or model loading'],
            'this_audit': {'live_calls': False, 'GPU_initialized': False, 'services_or_signals': False}}

def main():
    p = argparse.ArgumentParser(description=__doc__); p.add_argument('--completed-v14-session', type=int)
    p.add_argument('--root-exit', type=int); p.add_argument('--out', type=Path, required=True); args = p.parse_args(); out = args.out
    F.need(out.is_absolute() and '..' not in out.parts and not any(x.is_symlink() for x in (out,*out.parents)), 'Fresh nonsymlink output')
    F.need(not out.is_relative_to(G/'runs') and not any((x/'manifest.json').exists() for x in out.parents), 'No saved/frozen output mutations')
    value = audit(args.completed_v14_session, args.root_exit)
    fd = os.open(out, os.O_WRONLY|os.O_CREAT|os.O_EXCL|os.O_NOFOLLOW, 0o600)
    with os.fdopen(fd,'w') as stream:
        json.dump(value,stream,sort_keys=True,indent=2,allow_nan=False);stream.write('\n');stream.flush();os.fsync(stream.fileno())
    print(json.dumps({'status':value['status'],'sha256':F.sha(out)},sort_keys=True))

if __name__ == '__main__': main()
