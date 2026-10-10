#!/usr/bin/env python3
"""Read-only follow-up for completed v12 diagnostic validation failures."""
import argparse, ast, hashlib, importlib.util, json, os, sys
from pathlib import Path
sys.dont_write_bytecode = True
BASE = Path(__file__).with_name('audit-startup-observation.py')
BASE_SHA = '88f6cb030ecccbabe1d88942b96909ac38363606e24967685b22050db83a8644'
assert hashlib.sha256(BASE.read_bytes()).hexdigest() == BASE_SHA
s = importlib.util.spec_from_file_location('completed_startup_readonly_audit', BASE)
F = importlib.util.module_from_spec(s); s.loader.exec_module(F)
G = F.G
R = G/'runs/codex-production-startup-observation-v12'
SOURCE = G/'codex/root-observe-production-startup-v12.py'
SOURCE_SHA = '951d5e5ec73de27d7106277f46c0817aca4a683b90d20bbb9115e5a39d576af5'
RESULT_SHA = 'cebba92158c1a2cc4b11e0d9c06ca234817e754777f7107d8e5751b16f58b425'
PRIOR = G/'codex/startup-diagnostics-prefill-review-v1.json'
PRIOR_SHA = '8154b85e6b46d5f082df392c4050d8073449433b75d79cfe6ae01971bf801454'

def failure_envelopes(rows):
    F.need(type(rows) is list and len(rows) == 2, 'Query failure followed by node wrapper failure')
    query, node = [row.get('diagnostic_failure') for row in rows]
    F.need(query == {'type': 'AssertionError', 'error_sha256': hashlib.sha256(b'').hexdigest(),
                    'own_source_locations': [{'function': '<module>', 'line': 110}, {'function': 'query', 'line': 59}]}, 'Actual source-bounded wchan assertion receipt')
    F.need(node == {'type': 'AssertionError', 'error_sha256': '854e980492d073487423d5d1822d0d72b1cd2868e449a7390960bc9a8659715c',
                   'own_source_locations': [{'function': '<module>', 'line': 109}, {'function': 'node', 'line': 82}]}, 'Propagated owned-query child failure receipt')
    F.need(all(set(row) == {'diagnostic_failure'} for row in rows), 'No unapproved failure content')
    return query

def audit(session, code):
    F.need(type(session) is int and session == 42456 and type(code) is int and code == 0, 'Explicit completed v12 collector exit0 required')
    F.need(F.sha(SOURCE) == SOURCE_SHA and F.sha(R/'result.json') == RESULT_SHA and F.sha(PRIOR) == PRIOR_SHA, 'Pinned completed source/result/prior audit')
    source = F.source_review(); prior = F.read(PRIOR)
    for directory, files in prior['inventories'].items():
        F.need(F.inventory(Path(directory)) == files, 'Prior v10/v11 saved inventories preserved')
    previous_query, _ = F.definition(G/'codex/root-observe-production-startup-v11.py', 'query')
    current_query, text = F.definition(SOURCE, 'query')
    F.need(ast.dump(previous_query, include_attributes=False) == ast.dump(current_query, include_attributes=False), 'v12 query subtree unchanged from reviewed v11')
    line = text.splitlines()[58]
    F.need("assert re.fullmatch('[A-Za-z0-9_]{1,96}',wait)" in line, 'Line59 is wchan label assertion')
    files = F.inventory(R); result = F.read(R/'result.json'); observation = F.v11_summary(result)
    F.need(result['source_sha256'] == SOURCE_SHA and result['prior_recovery_audit_sha256'] == F.PINS[G/'codex/production-after-serial-v3-recovery-root-final-v1.json'], 'Source/prior recovery result binding')
    owners = F.local_owned(R); query_failures = {}
    for host in F.HOSTS:
        path = R/'owned'/(host+'-output.jsonl')
        rows = [json.loads(line) for line in path.read_bytes().splitlines()]
        query_failures[host] = {'receipt': failure_envelopes(rows), 'output_sha256': F.sha(path)}
    F.need(F.read(R/'controller-owner.json')['source_sha256'] == SOURCE_SHA, 'Controller exact source pin')
    F.need(F.inventory(R) == files, 'Completed inventory unchanged during audit')
    return {'schema': 'GLM53_STARTUP_V12_PREFILL_FOLLOWUP_V1', 'status': 'AUDITED_INCOMPLETE_V12_WCHAN_VALIDATION_FAILURE_NO_STARTUP_CAUSE',
            'root_reported_completion': {'session': session, 'exit': code, 'authority': 'Explicit parent completion message'},
            'source_pin': {'path': str(SOURCE), 'sha256': SOURCE_SHA}, 'source_citations': {name: F.citation(SOURCE, name) for name in ('query', 'node', 'main')},
            'result_sha256': RESULT_SHA, 'prior_audit_sha256': PRIOR_SHA, 'base_auditor_sha256': BASE_SHA,
            'prior_v10_v11_inventories_preserved': True, 'source_query_AST_equal_v11': True,
            'inventory': files, 'inventory_files': len(files), 'local_owner_cleanup_pairs': owners, 'observation': observation,
            'query_failure_proofs': query_failures, 'rejected_wchan_value_persisted': False,
            'empty_wchan_observed_from_saved_evidence': False, 'fd_cap_failure_observed': False, 'fd_cap_pass_proven': False,
            'production_health_PASS': False, 'production_runtime_attested': False, 'production_stall_cause': None,
            'source_script_sha256': F.sha(__file__), 'this_audit': {'live_calls': False, 'GPU_initialized': False, 'services_or_signals': False},
            'limits': ['Failure location identifies a collector validation rejection, not the production startup cause',
                       'Rejected wchan text was not persisted: empty/unavailable and other nonmatching labels are not independently distinguished',
                       'Failure precedes fd enumeration; no observed fd-cap failure does not establish a future fd-cap pass',
                       'No service observations or remote aggregate cleanup exports were collected']}

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--completed-v12-session', type=int); p.add_argument('--root-exit', type=int); p.add_argument('--out', type=Path, required=True)
    args = p.parse_args(); out = args.out
    F.need(out.is_absolute() and '..' not in out.parts and not any(x.is_symlink() for x in (out, *out.parents)), 'Fresh nonsymlink output')
    F.need(not out.is_relative_to(G/'runs') and not any((x/'manifest.json').exists() for x in out.parents), 'No saved/frozen output mutations')
    value = audit(args.completed_v12_session, args.root_exit)
    fd = os.open(out, os.O_WRONLY|os.O_CREAT|os.O_EXCL|os.O_NOFOLLOW, 0o600)
    with os.fdopen(fd, 'w') as stream:
        json.dump(value, stream, sort_keys=True, indent=2, allow_nan=False); stream.write('\n'); stream.flush(); os.fsync(stream.fileno())
    print(json.dumps({'status': value['status'], 'sha256': F.sha(out)}, sort_keys=True))

if __name__ == '__main__':
    main()
