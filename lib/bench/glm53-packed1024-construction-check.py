#!/usr/bin/env python3
"""Static packed-prefix discriminator; default is a local plan, without HTTP."""
import argparse
import collections
import copy
import hashlib
import importlib.util
import json
from pathlib import Path
import sys

sys.dont_write_bytecode = True
G = Path('/mnt/Home/src/nixos-config/artifacts/glm53-campaign')
BASE = G / 'codex/static-partial-construction-check-v1.py'
BASE_SHA = '1cf7aa22c498e42aedeb1b8bfb4f0e85c00e521c7d323bdb23aa4b04cbeecaca'
DEPTH = G / 'codex/corrected-cache-tail-frozen-v5/src/glm53-cache-depth-check.py'
DEPTH_SHA = '801bdd9f150f896d6ae7e10e0d8c81a3fea1f3b2ca15a2605d2688aff8feb2b2'


def module(name, path, pin):
    assert hashlib.sha256(path.read_bytes()).hexdigest() == pin
    spec = importlib.util.spec_from_file_location(name, path)
    obj = importlib.util.module_from_spec(spec); spec.loader.exec_module(obj)
    return obj


B = module('packed1024_reviewed_construction', BASE, BASE_SHA)
M = B.M
ORIGINAL, PARSER, FORCED = B.ORIGINAL, B.PARSER, B.FORCED
FORCED_SHA, load, coverage = B.FORCED_SHA, B.load, B.coverage
sealed, SEAL_SHA = B.sealed, B.SEAL_SHA
COLD, PACKED, ALIGNED = B.COLD, B.PACKED, B.ALIGNED
NEW_FILLER = 'partial-packed1024-filler'
NEW_SEED = 'partial-packed1024-seed'
NEW_CACHED = 'partial-packed1024-cached'
TARGETS = (*B.TARGETS, NEW_CACHED)
ALIASES = {PACKED:COLD, ALIGNED:COLD, B.ALIGNED_SEED:'partial-seed',
           NEW_FILLER:'partial-filler', NEW_SEED:'partial-seed', NEW_CACHED:COLD}
OLD_PLAN, OLD_BODY, OLD_ASSESS = B.plan, B.body, B.assess


def plan():
    value = OLD_PLAN()
    by_label = {r['label']:r for r in value['requests']}
    filler = copy.deepcopy(by_label['partial-filler'])
    filler['label'] = NEW_FILLER
    filler['payload']['cache_salt'] = 'static-partial-packed1024-filler'
    seed = copy.deepcopy(by_label[B.ALIGNED_SEED]); seed['label'] = NEW_SEED
    seed['payload']['cache_salt'] = 'static-partial-packed1024-prefix'
    tail = copy.deepcopy(by_label[ALIGNED]); tail.update(label=NEW_CACHED, compare_to=COLD)
    tail['payload']['cache_salt'] = seed['payload']['cache_salt']
    assert seed['payload']['input_ids'] == by_label[COLD]['payload']['input_ids'][:1024]
    assert tail['payload']['input_ids'] == by_label[COLD]['payload']['input_ids']
    value['requests'].extend([filler, seed, tail])
    value['groups'].extend([[NEW_FILLER, NEW_SEED], [NEW_CACHED]])
    value.update(aliases=ALIASES, request_rows=dict(static=36), generate_http_calls=dict(static=28),
                 positive_positions_per_pass=dict(scores=124, full=12), full_vector_pass_budget=16,
                 expected_hook_records_per_rank=308, positive_DECODE_per_rank=272,
                 geometry_observer='Existing host-only CACHE_DEPTH_DIAGNOSTIC uniformly enabled; serial GPU geometry observer unsupported for salted RIDs and remains OFF.',
                 scope='Same sealed1277 target under cold, original packed1600, aligned1024 and truncated packed1024 constructions. Interpretation requires actual logged per-request extend/donation metadata; no copied-state or component cause claim.')
    return value


def body(row, kind, phase, adaptive, seal, parser):
    case, value = OLD_BODY(row, kind, phase, adaptive, seal, parser)
    value['rid'] = f'packed1024-construction-v1-{phase}-{kind}-' + row['label']
    value['cache_salt'] = f'packed1024-construction-v1-{phase}-{kind}-' + row['payload']['cache_salt']
    return case, value


def assess(directory, adaptive):
    report = OLD_ASSESS(directory, adaptive)
    parser = M.load('packed1024_assess_parser', PARSER, M.PARSER_SHA)
    for kind in M.COUNTS:
        control = report['controls'][kind]
        for phase in ('A', 'B'):
            trace = json.loads((directory / (phase+'-'+kind+'.json')).read_bytes())
            for reference in (COLD, PACKED, ALIGNED):
                result = M.paired(trace, trace, [(reference, NEW_CACHED)], kind, parser)
                result['chosen_ID_within_static_limits'] = (result['max_abs_delta'] <= control['max_abs_limit']
                    and abs(result['mean_nll_delta']) <= control['abs_mean_nll_limit'])
                report['comparisons'][kind][phase+'-'+reference+'-minus-'+NEW_CACHED] = result
        report.setdefault('truncated_packed_chosen_ID_matches_cold', {})[kind] = all(
            report['comparisons'][kind][phase+'-'+COLD+'-minus-'+NEW_CACHED]['chosen_ID_within_static_limits']
            for phase in ('A','B'))
        report.setdefault('truncated_packed_calibration_valid', {})[kind] = (
            control['max_abs_limit'] <= control['caps']['max_abs']
            and control['abs_mean_nll_limit'] <= control['caps']['abs_mean_nll'])
    if report['status'] != 'INCONCLUSIVE_STATIC_CONTROL':
        passed = all(v['chosen_ID_within_static_limits'] for tests in report['comparisons'].values() for v in tests.values())
        report['status'] = 'PASS_BOUNDED_CHOSEN_ID_CHECK' if passed else 'FAIL_BOUNDED_CHOSEN_ID_CHECK'
    report['geometry_required'] = 'Separate all-rank host-geometry.json must PASS; it describes selected host cache operations, not GPU state equality or executed model tile shapes.'
    report['scope'] = 'Construction discriminator with unchanged chosen-ID limits; original packed reference may fail independently. Neither numerical result assigns KDA, dense, MoE or payload cause.'
    return report


def geometry(journals):
    """Require native logged ranges/depths; fake fixtures are only CPU tests."""
    depth = module('packed1024_reviewed_depth_filter', DEPTH, DEPTH_SHA)
    assert set(journals) == set(depth.RANKS)
    fixture = plan(); seal = sealed(); parser = load('packed1024_geometry_parser', PARSER, M.PARSER_SHA)
    identities = {}
    for phase in ('A','B'):
        for kind in M.COUNTS:
            for row in fixture['requests']:
                _, request = body(row,kind,phase,'0',seal,parser)
                key = hashlib.sha256(request['rid'].encode()).hexdigest()
                assert key not in identities
                identities[key] = dict(label=row['label'], phase=phase, kind=kind)
    expected = {
        'partial-seed':[(0,576,None),(576,1600,1024)],
        B.ALIGNED_SEED:[(0,1024,1024)],
        NEW_SEED:[(0,576,None),(576,1024,1024)],
        'partial-filler':[(0,448,None)], NEW_FILLER:[(0,448,None)]}
    failures=[]; observations={}; signatures={}
    for host, path in journals.items():
        rows=[]; prefill=[]
        for line in path.read_text().splitlines():
            record=json.loads(line)
            if record['kind']=='invalid_depth':failures.append(host+': invalid depth schema');continue
            if record['kind']=='prefill':prefill.append(record);continue
            assert record['kind']=='depth' and record['tp_rank']==depth.RANKS[host]
            row=depth.validate(record['row'])
            if row['rid_sha256'] not in identities:continue
            assert row['page_size']==1024 and row['is_bigram'] is False
            rows.append(dict(**identities[row['rid_sha256']], **row))
        for key, identity in identities.items():
            terminal=[r for r in rows if r['rid_sha256']==key and r['stage'] in ('before_insert','skip_insert')]
            if not terminal:failures.append(host+': missing terminal metadata for '+identity['label']);continue
            for start,end,tracked in expected.get(identity['label'],[]):
                selected=[r for r in terminal if r['extend_start']==start and r['extend_end']==end]
                if len(selected)!=1:failures.append(host+': missing unique geometry '+identity['label']+f' {start}:{end}');continue
                row=selected[0]
                required=('skip_insert',None,0,0) if tracked is None else ('before_insert',tracked,tracked,tracked)
                if (row['stage'],row['raw_tracked_depth'],row['effective_cache_depth'],row['key_floor']) != required:
                    failures.append(host+': incorrect donation '+identity['label']+f' {start}:{end}')
                prior=[r for r in rows if r['rid_sha256']==key and r['stage']=='before_mamba_prepare'
                       and all(r[k]==row[k] for k in ('finished','extend_start','extend_end','raw_tracked_depth','effective_cache_depth'))
                       and r['host_monotonic_ns']<=row['host_monotonic_ns']]
                if not prior:failures.append(host+': missing before-prepare source '+identity['label'])
            chronology=[r['host_monotonic_ns'] for r in terminal if r['extend_end'] in (576,1024,1600)]
            if chronology!=sorted(chronology):failures.append(host+': reversed host chronology')
        observations[host]=dict(rows=rows,prefill_summary_diagnostics=prefill)
        signatures[host]=collections.Counter(tuple((k,r[k]) for k in sorted(depth.FIELDS-{'host_monotonic_ns'})) for r in rows)
    for host, signature in signatures.items():
        if signature!=signatures['strix-3']:failures.append(host+': rank metadata differs')
    return dict(status='PASS' if not failures else 'FAIL',failures=failures,observed=observations,
        expected_seed_geometry=expected,rid_sha256_to_identity=identities,
        scope='Actual logged host per-request extend/donation/key metadata from forced-coverage scheduler PIDs. Batch atomicity, executed GPU row/tile geometry and copied tensor contents are unassessed.',
        full_serial_geometry_observer=False,numerical_equivalence='UNASSESSED',component_cause='UNASSIGNED')


B.TARGETS, M.TARGETS, M.ALIASES = TARGETS, TARGETS, ALIASES
M.plan, M.body, M.assess = plan, body, assess


def main():
    ap=argparse.ArgumentParser(description=__doc__); ap.add_argument('--run',action='store_true')
    ap.add_argument('--adaptive',choices=('0',),default='0'); ap.add_argument('--out',type=Path)
    args=ap.parse_args()
    if not args.run:
        print(json.dumps({k:v for k,v in plan().items() if k!='requests'},indent=2)); return 0
    assert args.out is not None
    return M.main()


if __name__=='__main__':raise SystemExit(main())
