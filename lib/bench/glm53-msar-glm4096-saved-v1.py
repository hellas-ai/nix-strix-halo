#!/usr/bin/env python3
"""Map completed native timings to the source-verified GLM hidden width."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import statistics

HERE = Path(__file__).resolve().parent
SAVED = HERE / 'results/glm53-msar-native-b61p-saved-independent-v1.json'
SAVED_SHA = 'b36fb4f6c7e297bc5ab1fd03e8cb8af9e640ad72967b0c4e879ca9b6fae4a3b7'
CONFIG = Path('/models/GLM-5.3-Flash-FP8/config.json')
CONFIG_SHA = 'bb8f01c42cb92a52ca72e65afb4d5bd8d11aef083cd210e8de25dfb904f23e9f'
METRICS = ('event_p50_us', 'event_p99_us', 'eager_p50_us', 'graph_p50_us', 'graph_max_us')


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run():
    assert sha(CONFIG) == CONFIG_SHA and sha(SAVED) == SAVED_SHA
    config = json.loads(CONFIG.read_bytes())['text_config']
    assert (config['hidden_size'], config['hc_mult'], config['num_hidden_layers']) == (4096, 4, 45)
    saved = json.loads(SAVED.read_bytes())
    assert saved['status'] == 'SAVED_NATIVE_BITS_TIMING_AND_SUPERVISION_CONSISTENCY_VERIFIED'
    assert saved['source_plan']['native_shapes']['hidden'] == 6144
    shapes = []
    for dtype, width in (('bf16', 2), ('f32', 4)):
        for count in range(1, 5):
            size = config['hidden_size'] * count * width
            pairs = []
            for rank, host in enumerate(saved['source_plan']['rank_hosts']):
                report = saved['reports']['normal-' + host]
                records = report['typed_records']
                selected = [row for row in records if row['phase'] == 'timing'
                            and row['dtype'] == dtype and row['bytes'] == size]
                assert len(selected) == 4
                values = {}
                for row in selected:
                    key = row['algorithm'], row['sample']
                    assert key not in values
                    values[key] = row
                assert set(values) == {(algorithm, sample) for algorithm in ('two-shot', 'one-shot')
                                       for sample in (0, 1)}
                for baseline_sample, candidate_sample in ((0, 1), (1, 0)):
                    baseline = values['two-shot', baseline_sample]
                    candidate = values['one-shot', candidate_sample]
                    def placement(row):
                        point = records[records.index(row) - 1]
                        assert point['phase'] == 'affinity' and point['point'] == 'timing'
                        assert point['bytes'] == size and point['assignment'] == row['core_assignment']
                        return point['baseline_cpu' if row['algorithm'] == 'two-shot' else 'candidate_cpu']
                    cpu = placement(baseline)
                    assert cpu == placement(candidate)
                    metrics = {}
                    for metric in METRICS:
                        a, b = baseline[metric], candidate[metric]
                        assert all(type(v) in (int, float) and math.isfinite(v) and v >= 0 for v in (a, b))
                        metrics[metric] = {'two_shot_us': a, 'one_shot_us': b, 'gain_us': a - b}
                    pairs.append({'rank': rank, 'host': host, 'proxy_cpu': cpu,
                                  'baseline_sample': baseline_sample, 'candidate_sample': candidate_sample,
                                  'metrics': metrics})
            summary = {}
            for metric in METRICS:
                points = [pair['metrics'][metric] for pair in pairs]
                gains = [p['gain_us'] for p in points]
                summary[metric] = {'two_shot_median_us': statistics.median(p['two_shot_us'] for p in points),
                                   'one_shot_median_us': statistics.median(p['one_shot_us'] for p in points),
                                   'same_core_gain_median_us': statistics.median(gains),
                                   'gain_range_us': [min(gains), max(gains)],
                                   'positive_pairs': sum(gain > 0 for gain in gains), 'pairs': len(gains)}
            shapes.append({'dtype': dtype, 'query_rows': count, 'hidden': config['hidden_size'],
                           'bytes': size, 'same_core_pairs': pairs, 'descriptive_summary': summary})
    return {'schema': 'GLM53_MSAR_ACTUAL_HIDDEN4096_SAVED_V1', 'status': 'SAVED_PAYLOAD_MAPPING_VERIFIED',
            'auditor_sha256': sha(Path(__file__)), 'original_archive_sha256': SAVED_SHA,
            'model_config': {'path': str(CONFIG), 'sha256': CONFIG_SHA, 'model_type': config['model_type'],
                             'hidden_size': config['hidden_size'], 'hc_mult': config['hc_mult'],
                             'num_hidden_layers': config['num_hidden_layers']},
            'original_supplemental_hidden': 6144, 'shapes': shapes,
            'limits': ['The original sealed fixture and 6144 supplemental archive are unchanged.',
                       'Payload size maps the linear native C ABI; this does not prove model dispatch or equivalence.',
                       'Source/config correspondence only; current loaded checkpoint tensors were not reattested.',
                       'Same-core pairs retain time/order and peer-straggler effects; ranks are not independent trials.',
                       'HIP events and host eager/graph summaries are separate methods, not physical roofline measurements.',
                       'No new fleet/GPU actions, TC0 comparison, production activation or quality qualification.']}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    result = run()
    with args.out.open('x') as stream:
        json.dump(result, stream, indent=2, sort_keys=True)
        stream.write('\n')
    print(json.dumps({'status': result['status'], 'sha256': sha(args.out), 'shapes': len(result['shapes'])}))
