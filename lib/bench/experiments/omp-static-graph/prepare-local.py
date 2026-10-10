#!/usr/bin/env python3
"""Freeze the existing static OMP parent locally; no execution or cluster lease."""
import hashlib
import json
from pathlib import Path
import sys

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parents[2]
G = Path('/mnt/Home/src/nixos-config/artifacts/glm53-campaign')
ROOT = Path('/mnt/Home/src/nix-strix-halo-glm53-roofline')
FROZEN = G / 'codex/omp-static-graph-fixture-v2'
RUNTIME = Path('/nix/store/ixij0z28hx9j656rk2vw6l71aj4hi94d-sglang-rocm-gfx1151-0.5.20')
SERVE = Path('/nix/store/jf8bjmfcrhx743nf38cphzl0ady67cm7-glm53-serve')
PYTHON = Path('/nix/store/d64q19q1xjdwfhqx6czvrjgrhq0n3lcc-python3-3.14.7/bin/python3')
PINS = {
    'parent': (HERE / 'glm53-omp-session-graph-arm.py', '6251863311218e67601134ce51b107aa1c3f8d40d8229247b88eb774227e57f4'),
    'journal': (HERE / 'glm53-omp-graph-journal.py', '2f3c181063712d29a9679414927db85a95a54a0519c7a4b1f93cd5ab04ff067e'),
    'outer': (G / 'codex/adaptive-session-supervisor-v1.py', '4981e66a3dc3184a1d9dcf135d58f66a3d90c8b8c399c20fe5e71aaf7a62d7b0'),
    'expected-env.json': (G / 'codex/adaptive-numeric-env-v1.json', '9ff7d23887a8ec310ec1f577d042d005f57ef6139fca0472b2eb4bb620bf3899'),
    'code115k.txt': (G / 'codex/code115k.txt', 'ce26cd0ab0d95b7f56f86b272a3bb80f5262f39c925c827e4271e9f7e309b5e4'),
    'numeric-graph-filter.py': (G / 'codex/profile_native_remote.py', 'd61365f1d424817fe1188ac9ca0b16ca70397af05337cf4cd3ac8b1b6204ffbc'),
    'glm53-session-check.py': (ROOT / 'lib/bench/glm53-session-check.py', 'ef8b7476d70c7e9fb42a9d363bd733a1f7a7bc743ec0100041207437182f3925'),
    'glm53-api-check.py': (ROOT / 'lib/bench/glm53-api-check.py', 'a8bbacd654559f83c9770c305cb38ab17bfbeee0c25e94d7df43801a622ea0ef'),
    'glm53-graph-timing-summary.py': (ROOT / 'lib/bench/glm53-graph-timing-summary.py', '0dcead11e4410b886ae963eb7e0b83ac64dca34a421592558fd60a427a7b772f'),
}


def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def replace_once(text, old, new):
    assert text.count(old) == 1, old
    return text.replace(old, new)


def write(path, data):
    with path.open('xb') as stream: stream.write(data)


def json_bytes(value):
    return (json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + '\n').encode()


def prepare():
    assert not FROZEN.exists() and not any(p.is_symlink() for p in (FROZEN, *FROZEN.parents))
    for path, pin in PINS.values(): assert sha(path) == pin, path.name
    original = G / 'codex/corrected-cache-tail-frozen-v5'
    assert sha(original / 'manifest.json') == '8d9dd7b8b43237288d3e2362e613ab0838120d18bae2772057e9b50fa50e6e95'
    external = {str(original / 'manifest.json'): sha(original / 'manifest.json')}
    for name, pin in json.loads((original / 'manifest.json').read_text())['files'].items():
        assert sha(original / name) == pin
        external[str(original / name)] = pin
    external.update({
        str(G / 'prefill/codex/fp8-route-transpose-graph-fixture-v1/parent-arm.py'): '82703f4fc8cd541f39b740bdbddbf5576a303f72209f664d0e3f0e6473c45803',
        str(G / 'codex/serial-prefix-control-v4-supervisor-root-v2.py'): 'd6e2f1b7ea907d8c0d1c4c938082ac7dacbbee0151b1db1d35e41a1baa5bbf95',
    })
    b4 = G / 'codex/serial-prefix-control-arm-v4/src'
    for name, pin in {
        'owned.py': 'da659f581e66a7646e03cb014e5328d0544cb66dc5d1ec359245d74a256cd9a7',
        'ownership.py': '8ce2e63d83d0681d2214a6c2ead9f10c3ecfb9ef72dfa029beeb9b75c9257da4',
        'transport.py': 'caf25feccace2e40a0acd9061893d325e8342bcf04e3b8e39bbfd4a7fe7b5c25',
    }.items(): external[str(b4 / name)] = pin
    for path, pin in external.items(): assert sha(path) == pin, path
    installed = RUNTIME / 'lib/python3.13/site-packages/sglang'
    source_pins = {str(path): sha(path) for path in (
        RUNTIME / 'bin/sglang-python', SERVE / 'bin/glm53-serve', PYTHON,
        installed / 'srt/model_executor/runner/glm53_graph_timing.py',
        installed / 'srt/model_executor/runner/decode_cuda_graph_runner.py',
        installed / 'srt/model_executor/runner_backend/full_cuda_graph_backend.py',
        RUNTIME / 'bin/sglang',
        installed / 'srt/entrypoints/engine.py',
        Path('/nix/store/f7in8lnqwa9rp4xm33gryfplljkgghws-pm4-bootstrap/sitecustomize.py'),
        Path('/nix/store/sv4cy8imw63axx9s0kw7rkghyfmd3fqp-glm53-node.sh'),
    )}
    journal = PINS['journal'][0].read_text()
    journal = replace_once(journal, "FILTER = Path('/mnt/Home/src/nixos-config/artifacts/glm53-campaign/codex/profile_native_remote.py')",
                           'FILTER = Path(' + repr(str(FROZEN / 'numeric-graph-filter.py')) + ')')
    parent = PINS['parent'][0].read_text()
    parent = replace_once(parent, "W = Path('/mnt/Home/src/nix-strix-halo-glm53-roofline')", 'W = Path(__file__).resolve().parent')
    parent = replace_once(parent, "ENV_SOURCE = G / 'codex/adaptive-numeric-env-v1.json'", "ENV_SOURCE = W / 'expected-env.json'")
    assert parent.count("W / 'lib/bench' / name") == 2
    parent = parent.replace("W / 'lib/bench' / name", 'W / name')
    assert parent.count("G / 'codex/code115k.txt'") == 2
    parent = parent.replace("G / 'codex/code115k.txt'", "W / 'code115k.txt'")
    parent = replace_once(parent, PINS['journal'][1], hashlib.sha256(journal.encode()).hexdigest())
    # Only input bindings change. Original base/lock/ownership paths stay exact.
    FROZEN.mkdir(mode=0o700)
    write(FROZEN / 'parent-arm.py', parent.encode())
    write(FROZEN / 'glm53-omp-graph-journal.py', journal.encode())
    for name, (path, _) in PINS.items():
        if name not in ('parent', 'journal', 'outer'): write(FROZEN / name, path.read_bytes())
    plan = dict(schema='GLM53_OMP_STATIC_GRAPH_PLAN_V1', runtime=str(RUNTIME), serve=str(SERVE),
        lane_label='codex-omp-static-graph-v2', supervisor_label='codex-omp-static-graph-v2-supervisor',
        seconds_per_parent=3300, startup_seconds=720, measurement_seconds=900,
        remove_seconds=360, production_chat_seconds=600,
        graph_reads=dict(clock_seconds_per_host=12, harvest_seconds_per_host=45,
                         journal_seconds=35, max_records_per_host=10000, max_bytes_per_host=32 * 1024 * 1024),
        static_only=True, adaptive='0', ref='0', cache_depth_diagnostic='0', geometry_trace='0',
        graph_timing='1', graph_timing_every='32', graph_timing_slots='8', configured_PM4='1',
        cadence=4, graph_buckets=[1, 2, 3, 4], prompt_sha256=PINS['code115k.txt'][1],
        measurement_argv=['--prompt-file', 'code115k.txt', '--subagents', '3', '--turns', '4',
            '--append-context-chars', '12000', '--agent-context-chars', '32000', '--max-tokens', '1024',
            '--agent-max-tokens', '512', '--repeats', '1'],
        retained_PM4_backend='UNATTESTED', numerical_equivalence='UNASSESSED', model_quality='UNASSESSED',
        fleet_exclusive=False, cross_rank_atomic_window=False, summed_rank_timings=False,
        executed=False, GPU_initialized=False)
    write(FROZEN / 'plan.json', json_bytes(plan))
    files = {p.name: sha(p) for p in FROZEN.iterdir() if p.is_file()}
    assert len(files) == 9
    manifest = dict(schema='GLM53_OMP_STATIC_GRAPH_FIXTURE_V1', status='LOCAL_FROZEN_NOT_EXECUTED',
        files=files, external_dependency_pins=external, installed_source_pins=source_pins,
        input_sources={key: dict(path=str(path), sha256=pin) for key, (path, pin) in PINS.items()},
        parent_binding_delta='Only frozen input paths and bound journal hash; original ownership/restoration bodies retained',
        GPU_initialized=False, lease_or_child_opened=False)
    write(FROZEN / 'manifest.json', json_bytes(manifest))
    print(json.dumps(dict(fixture=str(FROZEN), manifest_sha256=sha(FROZEN / 'manifest.json'),
                         parent_sha256=sha(FROZEN / 'parent-arm.py'), files=len(files)), sort_keys=True))


if __name__ == '__main__': prepare()
