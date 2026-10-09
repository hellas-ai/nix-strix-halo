#!/usr/bin/env python3
"""Read local numeric archives; compare common IDs independently of own control.

No generation, cluster access, cache mutation, causal or sampled-law PASS.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path
import sys

sys.dont_write_bytecode = True
VOCAB = 154880
BASE_HASHES = {'scores.json': '4383ba7aa80b5ed4bc96bb9d5867cfdbf905d8c144b82e73b479386663a4c1ab',
    'full.json': 'fb1c7edefaf4f1a2202993165257d3986dad64657422905564cfdf537848e3ac',
    'score-self-replay.json': '865063396b2bf38f726b3c725eac365ace263a193e2e950f65a43382064f769d',
    'full-self-replay.json': 'b89097b520985c2b47a711bf45b9dea85567da79f5a6e34096659ae1886a8181'}
BUNDLE_HASHES = {'pm4-off': '42caa9c243ee643472ec85ba9eb1b5976a06f918e9eda9de4bff5febf9bd289b',
    'shadow-off': 'e8b54c39dc212652731fdd910956eebd1b2e5227218dbd0b8b5970adac228b6f'}


def require(value, message):
    if not value: raise ValueError(message)


def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(path, inventory, expected=None):
    raw = path.read_bytes(); digest = hashlib.sha256(raw).hexdigest()
    require(expected is None or digest == expected, 'Input SHA mismatch: ' + path.name)
    inventory[str(path.resolve())] = digest
    return json.loads(raw), digest


def rows(value):
    require(isinstance(value.get('groups'), list) and value['groups'], 'Missing archive groups')
    result = [row for group in value['groups'] for row in group]
    labels = [row.get('label') for row in result]
    require(all(isinstance(label, str) and label for label in labels) and len(set(labels)) == len(labels), 'Repeated/missing row label')
    return {row['label']: row for row in result}


def ids(value):
    require(isinstance(value, list) and value and all(type(token) is int and 0 <= token < VOCAB for token in value), 'Invalid token IDs')
    return value


def logs(value):
    require(isinstance(value, list) and value and all(type(item) in (int, float) and math.isfinite(item) and item <= .001 for item in value), 'Invalid/nonfinite logprobs')
    return value


def vector(value):
    logs(value); require(len(value) == VOCAB, 'Wrong full vocabulary length')
    mass = math.fsum(math.exp(item) for item in value)
    require(abs(mass-1) < .001, 'Non-normalized raw vocabulary logprobs')
    return value


def validate_trace(trace, kind):
    require(trace['server'].get('speculative_algorithm') is None, 'Numeric control must be plain')
    widths, count = ([1, 1, 4, 4], 32) if kind == 'scores' else ([1, 1, 4], 4)
    require([len(group) for group in trace['groups']] == widths, 'Wrong original submission groups')
    require(trace['vocab_size'] == (VOCAB if kind == 'full' else 0), 'Wrong trace vocabulary')
    parsed = rows(trace)
    for row in parsed.values():
        ids(row['input_ids']); ids(row['output_ids']); logs(row['output_logprobs'])
        require(len(row['output_ids']) == len(row['output_logprobs']) == count, 'Incomplete output sequence')
        if kind == 'full':
            require(len(row['output_vocab_logprobs']) == count, 'Incomplete generated vectors')
            for token, chosen, raw in zip(row['output_ids'], row['output_logprobs'], row['output_vocab_logprobs'], strict=True):
                vector(raw); require(abs(raw[token]-chosen) < 2e-5, 'Chosen ID/vector logprob misalignment')
    return parsed


def validate_replay(replay, trace, trace_sha, kind):
    require(replay['trace_sha256'] == trace_sha and replay['geometry'] == 'serial', 'Wrong exact trace or replay geometry')
    require(replay['server'].get('speculative_algorithm') is None, 'Replay must be plain')
    require(all(len(group) == 1 for group in replay['groups']), 'Replay is not serial')
    original, replayed = rows(trace), rows(replay)
    require(set(original) == set(replayed), 'Replay label/prefix coverage differs')
    for label, row in original.items():
        replay_row = replayed[label]; values = logs(replay_row['input_logprobs'])
        require(len(values) == len(row['output_ids']), 'Chosen token replay count differs')
        require(replay_row['prompt_tokens'] == len(row['input_ids']) + len(row['output_ids']), 'Replay prefix token count differs')
        # Parsed replay archives bind exact request/response IDs through trace SHA.
        # Revalidate explicit IDs if a future archive retains them too.
        if 'input_ids' in replay_row:
            require(replay_row['input_ids'] == row['input_ids'] + row['output_ids'], 'Explicit replay prefix IDs differ')
        if 'output_ids' in replay_row:
            require(replay_row['output_ids'] == row['output_ids'], 'Explicit chosen IDs differ')
    points = {}
    for point in replay['points']:
        key = point['label'], point['position']
        require(key not in points and key[0] in original and type(key[1]) is int and key[1] in (1, 3), 'Repeated/invalid vector position')
        vector(point['logprobs'])
        if 'input_ids' in point:
            require(point['input_ids'] == original[key[0]]['input_ids'] + original[key[0]]['output_ids'][:key[1]], 'Point prefix IDs differ')
        points[key] = point
    expected = {(label, position) for label in original for position in (1, 3)} if kind == 'full' else set()
    require(set(points) == expected, 'Missing/excess exact full-vector positions')
    return replayed, points


def stats(deltas):
    require(deltas, 'Empty numeric comparison')
    return {'tokens': len(deltas), 'max_abs_logprob_delta': max(abs(value) for value in deltas),
        'mean_logprob_delta': math.fsum(deltas)/len(deltas), 'mean_nll_delta': -math.fsum(deltas)/len(deltas),
        'rms_logprob_delta': math.sqrt(math.fsum(value*value for value in deltas)/len(deltas))}


def chosen_comparison(first, second, trace=None):
    require(set(first) == set(second), 'Chosen comparison labels differ')
    after, initial, report = [], [], []
    original = rows(trace) if trace is not None else None
    for label in first:
        delta = [b-a for a, b in zip(first[label]['input_logprobs'], second[label]['input_logprobs'], strict=True)]
        initial.append(delta[0]); after.extend(delta[1:])
        item = {'label': label, 'after_prefill': stats(delta[1:]), 'first_output_logprob_delta': delta[0]}
        if original is not None:
            tokens = original[label]['output_ids']
            require(len(tokens) == len(delta), 'Chosen-ID position count differs')
            item['positions'] = [{'position': position, 'token_id': token,
                'prefix_tokens': len(original[label]['input_ids'])+position,
                'first_logprob': first[label]['input_logprobs'][position],
                'second_logprob': second[label]['input_logprobs'][position], 'logprob_delta': value}
                for position, (token, value) in enumerate(zip(tokens, delta, strict=True))]
        report.append(item)
    return {'delta_direction': 'Second arm minus first arm; NLL delta reverses logprob sign.',
        'after_prefill': stats(after), 'first_outputs': stats(initial), 'per_request': report}


def own_control(trace, replayed):
    generated = {label: {'input_logprobs': row['output_logprobs']} for label, row in rows(trace).items()}
    result = chosen_comparison(replayed, generated, trace)
    result['delta_direction'] = 'Own generation minus own replay; mean NLL sign matches the frozen control helper.'
    numeric = result['after_prefill']
    absolute = max(.002, 2*numeric['max_abs_logprob_delta']+1e-5)
    mean = max(.0005, 2*abs(numeric['mean_nll_delta'])+1e-5)
    result.update(status='INCONCLUSIVE_CONTROL' if absolute > .02 or mean > .005 else 'PASS_NUMERIC_CONTROL_CALIBRATION',
        thresholds={'max_abs_logprob': absolute, 'absolute_cap': .02, 'abs_mean_nll': mean, 'mean_cap': .005},
        scope='Own generated IDs only; finite replay calibration, not cross-arm causality, full-vector equality or sampled-law PASS.')
    return result


def law(raw):
    weights = [math.exp(item) for item in raw]; mass = math.fsum(weights)
    probabilities = [item/mass for item in weights]
    order = sorted(range(VOCAB), key=lambda token: (-probabilities[token], token))
    cumulative, margin, support = 0., 1., []
    for token in order:
        margin = min(margin, abs(cumulative-.95))
        if cumulative > .95: break
        support.append(token); cumulative += probabilities[token]
    retained = math.fsum(probabilities[token] for token in support)
    filtered = {token: probabilities[token]/retained for token in support}
    boundary = len(support)
    return {'raw': probabilities, 'filtered': filtered, 'top1': order[0],
        'support': set(support), 'cutoff_margin': margin,
        'cutoff_tie': boundary < VOCAB and probabilities[order[boundary-1]] == probabilities[order[boundary]]}


def compare_vectors(first, second):
    p, q = law(first), law(second); a, b = p['support'], q['support']; union = a | b
    return {'raw_tv': .5*math.fsum(abs(x-y) for x,y in zip(p['raw'],q['raw'],strict=True)),
        'top_p_tv': .5*math.fsum(abs(p['filtered'].get(token,0)-q['filtered'].get(token,0)) for token in union),
        'first_top1': p['top1'], 'second_top1': q['top1'], 'top1_equal': p['top1'] == q['top1'],
        'support_equal': a == b, 'support_overlap': {'first':len(a),'second':len(b),'intersection':len(a & b),
            'union':len(union),'added':len(b-a),'removed':len(a-b),'jaccard':len(a & b)/len(union)},
        'first_cutoff_margin':p['cutoff_margin'],'second_cutoff_margin':q['cutoff_margin'],
        'cutoff_margin_delta':q['cutoff_margin']-p['cutoff_margin'],
        'first_cutoff_tie':p['cutoff_tie'],'second_cutoff_tie':q['cutoff_tie']}


def full_points(trace, first, second):
    require(set(first) == set(second), 'Common point coverage differs')
    original = rows(trace); result = []
    for key in sorted(first):
        label, position = key; token = original[label]['output_ids'][position]
        p, q = first[key]['logprobs'], second[key]['logprobs']
        result.append({'label':label,'position':position,'chosen_token_id':token,'exact_prefix_tokens':len(original[label]['input_ids'])+position,
            'chosen_logprob_delta':q[token]-p[token], **compare_vectors(p,q)})
    return {'points':result,'raw_tv_max':max(row['raw_tv'] for row in result),
        'raw_tv_mean':math.fsum(row['raw_tv'] for row in result)/len(result),
        'top_p_tv_max':max(row['top_p_tv'] for row in result),
        'top1_equal_points':sum(row['top1_equal'] for row in result),
        'support_equal_points':sum(row['support_equal'] for row in result),
        'scope':'Float64 reconstructed .95 law; stable token-ID tie order. GPU fp32 cutoff can differ near boundaries; diagnostic only.'}


def compare(args):
    inventory, baseline, available, arms = {}, {}, {}, {}
    base = args.baseline_run.resolve()/'plain'
    for kind, replay_name in (('scores','score-self-replay'),('full','full-self-replay')):
        trace, digest = read(base/(kind+'.json'), inventory, BASE_HASHES[kind+'.json']); validate_trace(trace,kind)
        replay,_ = read(base/(replay_name+'.json'), inventory, BASE_HASHES[replay_name+'.json'])
        replayed,points = validate_replay(replay,trace,digest,kind)
        baseline[kind] = (trace,digest,replayed,points)
    baseline_report = {kind:own_control(value[0],value[2]) for kind,value in baseline.items()}
    full_trace, _, _, base_points = baseline['full']
    baseline_report['full']['full_vectors'] = full_points(full_trace,
        {key:{'logprobs':rows(full_trace)[key[0]]['output_vocab_logprobs'][key[1]]} for key in base_points}, base_points)
    for variant in BUNDLE_HASHES:
        path = getattr(args,variant.replace('-','_')+'_run')
        if path is None or not (path/'numeric-control-receipt.json').is_file():
            arms[variant]={'status':'UNAVAILABLE','reason':'No run supplied or completion receipt absent.'}; continue
        path = path.resolve(); receipt,_ = read(path/'numeric-control-receipt.json',inventory)
        require(receipt['variant'] == variant and receipt['bundle_sha256'] == BUNDLE_HASHES[variant], 'Wrong frozen control identity')
        require(receipt['restored'] is True and receipt['status'] in ('PASS_NUMERIC_CONTROL','INCONCLUSIVE_CONTROL'), 'Completed numeric evidence not valid/restored')
        for name in ('configuration.json','configuration-after.json'):
            value,_ = read(path/'plain-arm'/name,inventory,receipt['files']['plain-arm/'+name])
            if name == 'configuration.json': configuration = value
            else: require(value['nodes'] == configuration['nodes'], 'Scheduler/source readback changed')
        comparison, own, data = {}, {}, {}
        for kind,replay_name in (('scores','score-self-replay'),('full','full-self-replay')):
            trace,trace_sha = read(path/'plain'/(kind+'.json'),inventory,receipt['files']['plain/'+kind+'.json']); parsed=validate_trace(trace,kind)
            common_trace,common_sha,original_replay,original_points = baseline[kind]
            original_rows = rows(common_trace)
            require(set(parsed)==set(original_rows), 'Own control labels differ from frozen prompts')
            for label,row in parsed.items():
                require(row['input_ids']==original_rows[label]['input_ids'] and row['sampling_params']==original_rows[label]['sampling_params'], 'Own control prompt/sampling differs')
            self_replay,_ = read(path/'plain'/(replay_name+'.json'),inventory,receipt['files']['plain/'+replay_name+'.json'])
            self_rows,self_points = validate_replay(self_replay,trace,trace_sha,kind)
            own[kind] = own_control(trace,self_rows)
            common_name='baseline-'+kind+'-replay.json'
            common,_ = read(path/'plain'/common_name,inventory,receipt['files']['plain/'+common_name])
            common_rows,common_points = validate_replay(common,common_trace,common_sha,kind)
            comparison[kind] = {'chosen_id_suffix_prefill':chosen_comparison(original_replay,common_rows,common_trace)}
            if kind=='full':
                comparison[kind]['point_vectors']=full_points(common_trace,original_points,common_points)
                # Own full TV remains separate because own output prefixes vary across arms.
                own[kind]['full_vectors']=full_points(trace,
                    {key:{'logprobs':parsed[key[0]]['output_vocab_logprobs'][key[1]]} for key in self_points},self_points)
            data[kind]=(common_rows,common_points)
        recomputed='PASS_NUMERIC_CONTROL' if all(v['status']=='PASS_NUMERIC_CONTROL_CALIBRATION' for v in own.values()) else 'INCONCLUSIVE_CONTROL'
        require(recomputed==receipt['status'], 'Recomputed own calibration disagrees with completion receipt')
        arms[variant]={'status':'AVAILABLE_COMPLETED_LOCAL_ARCHIVE','recorded_driver_status':receipt['status'],
            'own_trace_control':own,'common_original_vs_baseline_prefill':comparison,
            'sampling_distribution_tested':False,'causality_inferred':False}
        available[variant]=data
    cross={}
    if len(available)==2:
        for kind in baseline:
            a,b=available['pm4-off'][kind],available['shadow-off'][kind]
            cross[kind]={'chosen_id_suffix_prefill':chosen_comparison(a[0],b[0],baseline[kind][0])}
            if kind=='full':cross[kind]['point_vectors']=full_points(baseline[kind][0],a[1],b[1])
    else:cross={'status':'UNAVAILABLE','reason':'Both completed control archives required.'}
    for path,digest in inventory.items():require(sha(path)==digest,'Archive changed while reading')
    return {'status':'LOCAL_COMPARISON_ONLY','tool_sha256':sha(Path(__file__)), 'inputs_sha256':inventory,
        'baseline_own_trace_control':baseline_report,'arms':arms,'pm4_off_vs_shadow_off_common_original':cross,
        'sampling_distribution_tested':False,'causality_inferred':False,'thresholds_widened':False,
        'limitations':['Own unseeded generated prefixes can differ; own control calibrates geometry only.',
            'Common comparisons use identical frozen original chosen IDs and prefixes, comparing suffix-prefill to suffix-prefill and point-prefill to point-prefill.',
            'Parsed replay archives omit raw response ID/null pairs; exact trace SHA, position/count and original collector ID/null validation bind their reconstruction.',
            'Actual C4 is not established by nominal submission groups; full-vector TV/support are diagnostic and not a numeric-control or sampled-law PASS.',
            'This local comparator does not independently qualify live scheduler state, production restoration or the root parent snapshot proof.']}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--baseline-run',type=Path,default=Path('/mnt/Home/src/nixos-config/artifacts/glm53-campaign/runs/codex-nextn-quality-v1'))
    for variant in BUNDLE_HASHES:p.add_argument('--'+variant+'-run',type=Path)
    p.add_argument('--out',type=Path)
    a=p.parse_args()
    if a.out:
        output=a.out.resolve()
        for run in (a.baseline_run,a.pm4_off_run,a.shadow_off_run):
            require(run is None or not output.is_relative_to(run.resolve()), 'Output must be outside all run archives')
        require(not output.exists(), 'Refuse to overwrite comparison output')
    result=compare(a);text=json.dumps(result,sort_keys=True,indent=2,allow_nan=False)+'\n'
    if a.out:
        with a.out.open('x') as stream:stream.write(text)
        print(json.dumps({'status':result['status'],'output_sha256':sha(a.out),'sampling_distribution_tested':False}))
    else:print(text,end='')


if __name__=='__main__':main()
