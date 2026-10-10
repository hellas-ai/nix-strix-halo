#!/usr/bin/env python3
"""Static exact1277 cold/packed/aligned-prefix discriminator; local plan by default."""
import argparse
import copy
import hashlib
import json
from pathlib import Path
import sys

sys.dont_write_bytecode = True
G = Path('/mnt/Home/src/nixos-config/artifacts/glm53-campaign')
BASE = G / 'codex/adaptive-numeric-check-v1.py'
BASE_SHA = '81ceddec875da9b043f1dbd2aa48f0aa72409d9db44f42ea481111cd238584aa'
SEAL = G / 'runs/codex-adaptive-numeric-off-v1/numeric/sealed-ids.json'
SEAL_SHA = '3604f9da8192d140aeb88dc16e7bf1717a1191d486e51bbcd1bd3009b9a16b0b'
COLD = 'partial-fresh-a'
PACKED = 'partial-cached-branch'
ALIGNED = 'partial-aligned-cached'
ALIGNED_SEED = 'partial-aligned-seed1024'
TARGETS = (COLD, PACKED, ALIGNED)


def reused():
    import importlib.util
    assert hashlib.sha256(BASE.read_bytes()).hexdigest() == BASE_SHA
    spec = importlib.util.spec_from_file_location('static_partial_numeric_base', BASE)
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    return m


M = reused()
ORIGINAL, PARSER, FORCED = M.ORIGINAL, M.PARSER, M.FORCED
FORCED_SHA = M.FORCED_SHA
load, coverage = M.load, M.coverage
OLD_PLAN, OLD_BODY = M.plan, M.body


def sealed():
    assert M.sha(SEAL) == SEAL_SHA
    value = json.loads(SEAL.read_bytes())
    for kind, count in M.COUNTS.items():
        ids = value['ids'][kind][COLD]
        assert len(ids) == count and all(type(t) is int and 0 <= t < M.VOCAB for t in ids)
    return value


def plan():
    original = OLD_PLAN(); sealed()
    by_label = {r['label']: copy.deepcopy(r) for r in original['requests']}
    rows = [by_label[n] for n in (COLD, 'partial-filler', 'partial-seed', PACKED)]
    cold = rows[0]['payload']['input_ids']
    assert len(cold) == 1277 and cold[:1024] == by_label['partial-seed']['payload']['input_ids'][:1024]
    assert by_label[PACKED]['payload']['input_ids'] == cold
    seed = copy.deepcopy(by_label['partial-seed']); seed.update(label=ALIGNED_SEED, prompt_len=1024,
        sha256=M.digest(cold[:1024]), expected_cached_tokens=0, compare_to=None)
    seed['payload'].update(input_ids=cold[:1024], cache_salt='static-partial-aligned-prefix')
    tail = copy.deepcopy(by_label[PACKED]); tail.update(label=ALIGNED, compare_to=COLD)
    tail['payload'].update(cache_salt='static-partial-aligned-prefix')
    rows.extend([seed, tail])
    assert rows[4]['sha256'] == 'a20175b9ce4a8d3efdc0ee13feddd948d75de638385d83957b41b8a0146ad05a'
    original.update(requests=rows, groups=[[COLD], ['partial-filler', 'partial-seed'], [PACKED],
                    [ALIGNED_SEED], [ALIGNED]], aliases={PACKED:COLD, ALIGNED:COLD, ALIGNED_SEED:'partial-seed'},
                    sealed_ids_sha256=SEAL_SHA, phases=['A', 'B'], adaptive='0',
                    request_rows=dict(static=24), generate_http_calls=dict(static=20),
                    positive_positions_per_pass=dict(scores=93, full=9), full_vector_pass_budget=12,
                    expected_hook_records_per_rank=228, positive_DECODE_per_rank=204,
                    scope='Exact1277 target under cold, original packed448+seed1600 cached1024, and independently seeded1024-prefix cached1024. Source-derived construction, actual cached counts and forced coverage; no copied-state or model-law assertion.')
    return original


def body(row, kind, phase, adaptive, seal, parser):
    assert adaptive == '0' and phase in ('A', 'B')
    case, value = OLD_BODY(row, kind, phase, adaptive, seal, parser)
    value['rid'] = f'static-partial-construction-v1-{phase}-{kind}-' + row['label']
    value['cache_salt'] = f'static-partial-construction-v1-{phase}-{kind}-' + row['payload']['cache_salt']
    return case, value


def assess(directory, adaptive):
    assert adaptive == '0'
    parser = M.load('static_partial_assess', M.PARSER, M.PARSER_SHA)
    read = lambda phase, kind: json.loads((directory / (phase+'-'+kind+'.json')).read_bytes())
    controls, comparisons = {}, {}; passed, valid = True, True
    for kind in M.COUNTS:
        control = M.paired(read('A',kind),read('B',kind),[(v,v) for v in TARGETS],kind,parser)
        maximum = max(.002,2*control['max_abs_delta']+1e-5)
        mean = max(.0005,2*abs(control['mean_nll_delta'])+1e-5)
        valid &= maximum <= .02 and mean <= .005
        controls[kind] = dict(static_A_minus_B=control,max_abs_limit=maximum,abs_mean_nll_limit=mean,
                              caps=dict(max_abs=.02,abs_mean_nll=.005))
        tests = {}
        for phase in ('A','B'):
            trace = read(phase,kind)
            for left,right in [(COLD,PACKED),(COLD,ALIGNED),(PACKED,ALIGNED)]:
                value = M.paired(trace,trace,[(left,right)],kind,parser)
                value['chosen_ID_within_static_limits'] = value['max_abs_delta'] <= maximum and abs(value['mean_nll_delta']) <= mean
                passed &= value['chosen_ID_within_static_limits']; tests[phase+'-'+left+'-minus-'+right]=value
        comparisons[kind] = tests
    return dict(status='INCONCLUSIVE_STATIC_CONTROL' if not valid else ('PASS_BOUNDED_CHOSEN_ID_CHECK' if passed else 'FAIL_BOUNDED_CHOSEN_ID_CHECK'),
        controls=controls,comparisons=comparisons,full_vector_pass=False,sampled_law_pass=False,
        sealed_ids_sha256=SEAL_SHA,positive_mode_coverage='REQUIRES_PARENT_JOURNALS',
        scope='Construction-path discriminator only; positive chosen-ID errors retain original floors/caps. Full vectors and first prefill logprob remain diagnostic; no KDA cause assigned.')


# Preserve the reviewed collection body and error/ID/cache checks. Change only
# seed adoption, the two forced phases, and writing the original seal verbatim.
text = BASE.read_text()
import ast
node = next(n for n in ast.parse(text).body if isinstance(n,ast.FunctionDef) and n.name=='collect')
source = ast.get_source_segment(text,node)
start = source.index("    if args.adaptive == '1':")
end = source.index('    expected, files = {}, {}',start)
source = source[:start]+"    assert args.adaptive == '0'\n    seal = adopted_seal()\n"+source[end:]
old = "for phase in (('NORMAL', 'A', 'B') if args.adaptive == '0' else ('A', 'B')):"
assert source.count(old)==1; source=source.replace(old,"for phase in ('A', 'B'):")
old = "if args.adaptive == '1': write(directory / 'sealed-ids.json', seal)"
assert source.count(old)==1; source=source.replace(old,"write(directory / 'sealed-ids.json', seal)")
M.TARGETS, M.ALIASES = TARGETS, {PACKED:COLD,ALIGNED:COLD,ALIGNED_SEED:'partial-seed'}
M.plan, M.body, M.assess, M.adopted_seal = plan, body, assess, sealed
exec(compile(source,'<reviewed-collector-forced-phases>','exec'),M.__dict__)
COLLECTOR_SHA = hashlib.sha256(source.encode()).hexdigest()


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--run',action='store_true')
    ap.add_argument('--adaptive',choices=('0',),default='0');ap.add_argument('--out',type=Path)
    args=ap.parse_args()
    if not args.run:
        p=plan();print(json.dumps({k:v for k,v in p.items() if k!='requests'},indent=2));return 0
    assert args.out is not None
    return M.main()


if __name__=='__main__':raise SystemExit(main())
