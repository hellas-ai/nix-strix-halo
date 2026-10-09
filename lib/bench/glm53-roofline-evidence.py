#!/usr/bin/env python3
"""Verify archived audit inputs and summarize completed evidence on CPU only.

This module never imports a GPU runtime, contacts a service or runs a benchmark.
"""
import argparse
import hashlib
import json
import statistics
import struct
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
RESULTS = REPO / 'lib/bench/results'
MANIFEST = RESULTS / 'glm53-roofline-evidence-2026-10-09.json'


def sha256(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024*1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def read_manifest():
    return json.loads(MANIFEST.read_text())


def verify_archive(campaign, manifest, group):
    for relative in manifest['input_groups'][group]:
        path = campaign / relative
        expected = manifest['archive_files'][relative]
        if not path.is_file():
            raise ValueError(f'Missing archived evidence: {path}')
        if sha256(path) != expected['sha256']:
            raise ValueError(f'Archived evidence hash mismatch: {relative}')


def audit_inputs(kind):
    manifest = read_manifest()
    parser = argparse.ArgumentParser(description=f'Reproduce {kind} source audit without torch/GPU/API access.')
    parser.add_argument('--campaign-root', required=True, type=Path,
                        help='Root of the archived glm53-campaign artifacts; model headers are not duplicated in git.')
    parser.add_argument('--runtime-source', type=Path,
                        help='Relocated site-packages/sglang source with the recorded content hashes.')
    parser.add_argument('--output', type=Path,
                        default=RESULTS / manifest['output_names'][kind])
    args = parser.parse_args()
    verify_archive(args.campaign_root, manifest, kind)
    if kind == 'batch':
        for relative, expected in manifest['safetensor_headers'].items():
            with (args.campaign_root / relative).open('rb') as stream:
                length = struct.unpack('<Q', stream.read(8))[0]
                if length > 1024*1024:
                    raise ValueError(f'Unexpected safetensor header length: {relative}')
                digest = hashlib.sha256(stream.read(length)).hexdigest()
            if digest != expected['header_sha256']:
                raise ValueError(f'Safetensor metadata hash mismatch: {relative}')
    source_record = manifest['runtime_sources'][kind]
    source = args.runtime_source or Path(source_record['reference_path'])
    for relative, expected in source_record['sha256'].items():
        path = source / relative
        if not path.is_file() or sha256(path) != expected:
            raise ValueError(f'Runtime source missing or hash mismatch: {path}')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    return args.campaign_root, source, args.output, manifest


def summarize(campaign, output_dir):
    manifest = read_manifest()
    verify_archive(campaign, manifest, 'provenance')
    for relative, expected in manifest['repo_evidence'].items():
        if sha256(REPO / relative) != expected:
            raise ValueError(f'Repository evidence hash mismatch: {relative}')
    hardware_path = 'lib/bench/results/glm53-hardware-2026-09-28.json'
    hardware = json.loads((REPO / hardware_path).read_text())
    streams = [row for row in hardware['tcp'] if row['kind'] == 'stream_add']
    assert len(streams) == 4
    assert all(row['bytes_per_iteration'] == 3*1024**3 for row in streams)
    for row in streams:
        assert abs(row['useful_GB_s'] - row['bytes_per_iteration']/(row['median_ms']*1e6)) < 1e-10
    bandwidth = {
        'reference': 'Previously recorded four-rank streaming-add useful bandwidth, 2026-09-28; no new hardware/model measurement',
        'measurement': {
            'arrays': 3, 'bytes_per_array': 1024**3, 'kernel': 'torch.add(x,y,out=z)',
            'counted_bytes': 'two complete reads plus one complete write',
            'timing': 'HIP events, 5 warmups, 20 individually synchronized repetitions, median',
            'source_correctness': 'sample every 65536 elements compared against 3.75',
            'per_rank': streams,
        },
        'source': {
            'result': hardware_path, 'sha256': manifest['repo_evidence'][hardware_path],
            'harness': 'lib/bench/glm53-hardware.py',
            'harness_sha256': manifest['repo_evidence']['lib/bench/glm53-hardware.py'],
        },
        'limits': [
            'Current DRAM configuration and per-rank clocks were not remeasured.',
            'Contiguous read/read/write throughput does not establish routed-expert gather or tiny-kernel throughput.',
            'These are useful array bytes, not normal-model physical DRAM traffic.',
            '228 GB/s is a conditional streaming reference, not an established full-model resource ceiling.',
        ],
    }
    calibrations = []
    for relative in manifest['calibration_summaries']:
        data = json.loads((campaign / relative).read_text())
        passes = []
        for entry in data['files']:
            medians = []
            for row in entry['medians']:
                samples = [r for r in entry['dispatches'] if
                           (r['stage'], r['size_mib'], r['condition']) ==
                           (row['stage'], row['size_mib'], row['condition'])]
                medians.append(dict(row, median_instrumented_ns=statistics.median(r['instrumented_ns'] for r in samples)))
            passes.append({'counter_csv_basename': Path(entry['path']).name, 'medians': medians})
        calibrations.append({'archive_path': relative,
                             'sha256': manifest['archive_files'][relative]['sha256'],
                             'scope': data['scope'], 'passes': passes})
    counters = {
        'scope': 'Completed standalone calibrations only; no full-model physical DRAM traffic conclusion',
        'counter_units': {
            'FETCH_SIZE': 'KiB of weighted GL2 external read requests; multiply by 1024 for bytes at that boundary',
            'WRITE_SIZE': 'KiB of GL2 external write requests; multiply by 1024',
            'GCEA_RDRAM_SIZE_REQ_sum': '32 bytes/count candidate conversion; validated approximately against known-size standalone reads',
            'GCEA_WDRAM_SIZE_REQ_sum': '32 bytes/count candidate conversion; standalone 512 MiB writes undercount approximately 0.29%',
            'GL2C_EA_RDREQ_DRAM_sum': 'A DRAM-named external-request counter; its name does not prove physical memory-controller bytes',
        },
        'calibrations': calibrations,
        'limitations': [
            'Large-buffer calibration validates a size conversion under that standalone workload, not the cache boundary or full-model traffic.',
            'The pass_2 8 MiB hot/flushed read size counters are nearly equal while instrumented latency differs approximately 4x. Cache service and profiler disturbance remain unresolved.',
            'The 0.5/1/8 MiB cache-control probe also reports nearly complete requested bytes for hot/flushed reads. It does not establish physical DRAM misses.',
            'L2 external requests may be serviced by system/Infinity cache. Do not relabel FETCH_SIZE or DRAM-named GL2/GCEA counters as measured memory-controller traffic without boundary proof.',
            'Dispatch-attributed writes may miss deferred writebacks; the known write undercount prevents exact physical write accounting.',
            'Counter-instrumented latency is not ordinary kernel bandwidth or elapsed full-model latency.',
            'Earlier AWQ expert counters establish traffic at their measured boundary for that checkpoint; they are not FP8 model measurements.',
        ],
        'historical_awq_evidence': {
            'result': 'lib/bench/results/glm53-w4-counters-2026-09-29.json',
            'sha256': manifest['repo_evidence']['lib/bench/results/glm53-w4-counters-2026-09-29.json'],
        },
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    for filename, data in [('glm53-bandwidth-provenance-2026-10-09.json', bandwidth),
                           ('glm53-counter-boundary-2026-10-09.json', counters)]:
        (output_dir / filename).write_text(json.dumps(data, indent=2)+'\n')
    print('Archived bandwidth and counter provenance reproduced; no GPU/API/service access.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--campaign-root', required=True, type=Path)
    parser.add_argument('--output-dir', type=Path, default=RESULTS)
    options = parser.parse_args()
    summarize(options.campaign_root, options.output_dir)
