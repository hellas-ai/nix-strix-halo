#!/usr/bin/env python3
"""Local source preparation only. Refuse pending/unreviewed runtime binding."""
import argparse
import ast
import hashlib
import importlib.util
import json
from pathlib import Path
import re
import shlex
import shutil
import sys

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
G = Path('/mnt/Home/src/nixos-config/artifacts/glm53-campaign')
BRIDGE = G / 'codex/normal-forced-bridge-arm-v1'
BRIDGE_SHA = '27a96f41aa1ebb6164424efaf82535850c86ea7bf132641ece27c8ab7e9a44b8'
ORIGIN = G / 'runs/codex-normal-forced-bridge-v1/plain/NORMAL'
STORE = re.compile(r'/nix/store/[a-z0-9]{32}-[A-Za-z0-9._+-]+\Z')
HELPERS = ('glm53-quality-arm.py', 'glm53-numeric-control-arm.py', 'glm53-forced-reference-arm-v2.py',
           'glm53-generated-prefix-check.py', 'glm53-indexer-boundary-smoke.py')
SOURCES = ('driver.py', 'geometry.py', 'parent.py', 'transport.py', 'node-query.py', 'wire.py',
           'ownership.py', 'owned.py', 'prepare-adapter.py', 'README.md', 'ADAPTER.md',
           'test-driver.py', 'test-geometry.py', 'test-parent.py', 'test-adapter.py', 'test-wire-two-hop.py',
           'test-server-info.py',
           'qualify-adapter.py')


def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def check(value, code):
    if not value: raise ValueError(code)


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module); return module


def correspondence_valid(correspondence, runtime):
    check(correspondence['schema'] == 'glm53-package-source-correspondence-v1'
        and correspondence['status'] == 'PASS_COMPLETE_SOURCE_CORRESPONDENCE'
        and correspondence['candidate_runtime'] == runtime
        and correspondence['zero_fuzz_patch_reproduces_every_changed_source'] is True
        and correspondence['source_delta']['added'] == ['srt/managers/glm53_prefill_geometry_trace.py']
        and len(correspondence['source_delta']['changed']) == 8 and correspondence['source_delta']['deleted'] == [], 'COMPLETE_SOURCE_CORRESPONDENCE_REQUIRED')
    msar = correspondence['shared_objects']['rebuilt_msar']; levels = msar['levels']
    check(msar['byte_identical'] is False and type(levels) is list and len(levels) == 2
        and {row['level'] for row in levels} == {'host', 'gfx1151'}
        and all(row['text_and_rodata_identical'] is True and row['unexplained_changes'] == [] for row in levels)
        and correspondence['numerical_control_pass'] is False and correspondence['sampled_law_pass'] is False,
        'SCOPED_BINARY_CORRESPONDENCE_REQUIRED')


def binding_valid(binding):
    required = {'status', 'runtime', 'serve', 'revision', 'remote_python', 'local_python',
        'runtime_wrapper_sha256', 'launcher_sha256', 'runtime_source_inventory', 'installed_cpu_receipt',
        'root_review_receipt', 'checker', 'trace_source_receipt', 'source_binary_correspondence'}
    check(set(binding) == required and binding['status'] == 'ROOT_REVIEWED_RUNTIME_SOURCE_BINDING', 'LIVE_BINDING_DISABLED')
    for name in ('runtime', 'serve'):
        check(type(binding[name]) is str and STORE.fullmatch(binding[name]), 'EXACT_STORE_OUTPUT_REQUIRED')
    for name in ('local_python', 'remote_python'):
        p = Path(binding[name]); check(p.name == 'python3' and p.parent.name == 'bin'
            and STORE.fullmatch(str(p.parent.parent)) and p.is_file(), 'EXACT_INTERPRETER_REQUIRED')
    check(re.fullmatch('[0-9a-f]{40}', binding['revision']), 'REVIEWED_REVISION_REQUIRED')
    check(sha(Path(binding['runtime']) / 'bin/sglang-python') == binding['runtime_wrapper_sha256'], 'RUNTIME_WRAPPER_PIN')
    check(sha(Path(binding['serve']) / 'bin/glm53-serve') == binding['launcher_sha256'], 'LAUNCHER_PIN')
    source = Path(binding['runtime']) / 'lib/python3.13/site-packages/sglang'
    check(len(binding['runtime_source_inventory']) >= 15
        and 'srt/managers/glm53_prefill_geometry_trace.py' in binding['runtime_source_inventory'], 'TRACE_SOURCE_INVENTORY')
    for name, digest in binding['runtime_source_inventory'].items():
        p = Path(name); check(not p.is_absolute() and '..' not in p.parts and sha(source / p) == digest, 'INSTALLED_SOURCE_PIN')
    for key in ('installed_cpu_receipt', 'root_review_receipt', 'checker', 'trace_source_receipt', 'source_binary_correspondence'):
        row = binding[key]; check(set(row) == {'path', 'sha256'} and sha(row['path']) == row['sha256'], 'REVIEW_RECEIPT_PIN')
    installed = json.loads(Path(binding['installed_cpu_receipt']['path']).read_text())
    proof = json.loads(Path(binding['trace_source_receipt']['path']).read_text())
    check(proof['status'] == 'PASS_CPU_PREFILL_GEOMETRY_TRACE'
        and proof['source_sha256'] == {k: binding['runtime_source_inventory'][k] for k in proof['source_sha256']}
        and proof['validator_sha256'] == binding['checker']['sha256'], 'TRACE_CPU_SOURCE_CORRESPONDENCE')
    # Receipt layout is package-owned. Require an explicit local root review
    # of its GPU-free status rather than guessing a success field from text.
    root = json.loads(Path(binding['root_review_receipt']['path']).read_text())
    check(root['serial_runtime_source_binding'] == 'PASS_ROOT_INDEPENDENT_REVIEW'
        and root['runtime'] == binding['runtime'] and root['serve'] == binding['serve']
        and root['installed_cpu_receipt_sha256'] == binding['installed_cpu_receipt']['sha256']
        and root['checker_sha256'] == binding['checker']['sha256']
        and root['artifact_correspondence_receipt'] == {**binding['source_binary_correspondence'],
             'status': 'PASS_COMPLETE_SOURCE_CORRESPONDENCE'}
        and root['GPU_initialized'] is False, 'ROOT_BINDING_REVIEW_REQUIRED')
    correspondence = json.loads(Path(binding['source_binary_correspondence']['path']).read_text())
    correspondence_valid(correspondence, binding['runtime'])
    return installed


def prepare(out, binding):
    binding_valid(binding)
    out = out.absolute()
    check(not out.exists() and not any(p.is_symlink() for p in (out, *out.parents))
        and not out.resolve().is_relative_to(Path('/nix/store'))
        and not out.resolve().is_relative_to(BRIDGE) and not out.resolve().is_relative_to(HERE)
        and not out.resolve().is_relative_to(ORIGIN.parent), 'FRESH_PRIVATE_BUNDLE_REQUIRED')
    check(sha(BRIDGE / 'bundle.json') == BRIDGE_SHA, 'IMMUTABLE_BRIDGE_PIN')
    bridge_manifest = json.loads((BRIDGE / 'bundle.json').read_text())
    for name, digest in bridge_manifest['files'].items(): check(sha(BRIDGE / name) == digest, 'BRIDGE_SOURCE_PIN')
    out.mkdir(parents=True); (out / 'src').mkdir(); (out / 'bridge/src/lib/bench').mkdir(parents=True)
    driver = load('serial_prepare_driver', HERE / 'driver.py')
    n = load('serial_prepare_provenance', BRIDGE / 'src/lib/bench/glm53-numeric-control-arm.py')
    for name in SOURCES: shutil.copyfile(HERE / name, out / 'src' / name)
    for name in HELPERS:
        source = BRIDGE / 'src/lib/bench' / name
        shutil.copyfile(source, out / 'bridge/src/lib/bench' / name)
        # Existing q.configuration loads this exact immutable sibling tree.
        target = out / 'src/lib/bench' / name; target.parent.mkdir(parents=True, exist_ok=True); shutil.copyfile(source, target)
    relative = 'src/pkgs/sglang/glm53/tests/spec-graph-http-smoke.py'
    for root in (out, out / 'bridge'):
        target = root / relative; target.parent.mkdir(parents=True, exist_ok=True); shutil.copyfile(BRIDGE / relative, target)
    shutil.copyfile(binding['checker']['path'], out / 'checker.py')
    for name in ('installed_cpu_receipt', 'root_review_receipt', 'trace_source_receipt', 'source_binary_correspondence'):
        shutil.copyfile(binding[name]['path'], out / (name + '.json'))
    provenance = n.launcher_provenance(binding)
    text = (Path(binding['serve']) / 'bin/glm53-serve').read_text()
    check('GLM_SGLANG_BIN=' + binding['runtime'] + '/bin/sglang' in text, 'LAUNCHER_RUNTIME_SOURCE_MATCH')
    shutil.copytree(BRIDGE / 'guards', out / 'guards')
    arm = out / 'guards/glm_arm.sh'; source = arm.read_text()
    old = 'G=' + str(BRIDGE / 'guards'); check(source.count(old) == 1, 'PRIVATE_ARM_PATH_REWRITE')
    arm.write_text(source.replace(old, 'G=' + shlex.quote(str(out / 'guards'))))
    rank = out / 'guards/glm_rank.sh'; source = rank.read_text()
    old_bootstrap = json.loads((BRIDGE / 'launcher-provenance.json').read_text())['bootstrap_directory']
    check(source.count(old_bootstrap) == 1 and 'unset LD_PRELOAD LD_LIBRARY_PATH PYTHONPATH ROCP_TOOL_ATTACH' in source,
          'PRIVATE_BOOTSTRAP_OR_PROFILER_CLEANUP')
    rank.write_text(source.replace(old_bootstrap, provenance['bootstrap_directory']))
    check('copy-$1.log' not in arm.read_text(), 'RAW_COPY_LOG_FORBIDDEN')
    snapshot_source = HERE.parent / 'glm53-native-profile-parent/guards.py'
    text = snapshot_source.read_text(); tree = ast.parse(text)
    node = next(x for x in tree.body if isinstance(x, ast.Assign)
        and any(isinstance(t, ast.Name) and t.id == 'SNAPSHOT' for t in x.targets))
    (out / 'snapshot.py').write_text(ast.get_source_segment(text, node) + '\n')
    expected = json.loads((BRIDGE / 'expected-env.json').read_text())['plain']
    expected.update(GLM_RUNTIME=binding['runtime'], GLM_SERVE_BIN=binding['serve'] + '/bin/glm53-serve',
                    SGLANG_GLM53_PREFILL_GEOMETRY_TRACE='1')
    check(not any(re.search('API_KEY|PASSWORD|SECRET|AUTH|CREDENTIAL', k) for k in expected), 'NO_CREDENTIAL_SETTINGS')
    check(expected['GLM_PM4'] == '1' and expected['SGLANG_GLM53_BF16_SHADOW_MIN_M'] == '16'
        and expected['SGLANG_GLM53_ADAPTIVE_PREFILL'] == expected['SGLANG_GLM53_INDEXER_16K_GRAPH'] == '0', 'FIXED_SERIAL_SETTINGS')
    driver.fresh(out / 'expected-env.json', {'plain': expected})
    plan = driver.source_plan(ORIGIN); plan.update(runtime=binding['runtime'],
        trace_schema_binding={'checker_sha256': binding['checker']['sha256'], 'source_receipt_sha256': binding['trace_source_receipt']['sha256']},
        status='SOURCE_BOUND_FIXED_SERIAL_COHORT_NOT_RUN')
    driver.fresh(out / 'plan.json', plan); driver.fresh(out / 'launcher-provenance.json', provenance)
    source = Path(binding['runtime']) / 'lib/python3.13/site-packages/sglang'
    names = ('srt/environ.py', 'srt/layers/sampler.py', 'srt/utils/async_probe.py',
             'srt/utils/common.py', 'srt/sampling/glm53_forced_decode_reference.py')
    reference = {name: {'path': str(source / name), 'sha256': sha(source / name)} for name in names}
    for flag in plan['required_source_readbacks']:
        check(re.search(r'\b' + flag + r'\s*=\s*EnvBool\(False\)', (source / names[0]).read_text()), 'REFERENCE_DEFAULT_PIN')
    files = {str(p.relative_to(out)): sha(p) for p in out.rglob('*') if p.is_file()}
    manifest = {'status': 'ROOT_REVIEWED_RUNTIME_SOURCE_BOUND_NOT_EXECUTED', 'files': files,
        'binding': binding, 'launcher_provenance': provenance, 'reference_sources': reference,
        'bridge_bundle_sha256': BRIDGE_SHA, 'plan_sha256': sha(out / 'plan.json'),
        'snapshot_source_sha256': sha(snapshot_source),
        'source_binary_correspondence': {'receipt_sha256': binding['source_binary_correspondence']['sha256'],
            'status': 'PASS_COMPLETE_SOURCE_CORRESPONDENCE', 'rebuilt_ELF_byte_identity': False,
            'rebuilt_MSAR_host_and_gfx1151_text_and_rodata_identity': True,
            'scope': 'Exact installed Python source and scoped compiled text/rodata correspondence; no execution or numerical qualification'},
        'interpreters': {key: {'path': binding[key], 'sha256': sha(binding[key])} for key in ('local_python', 'remote_python')},
        'bounds': {'startup': 720, 'configuration_each': 120, 'collect_shared': 600, 'trace': 120,
            'numeric': 180, 'remove': 360, 'ready': 600, 'chat': 600, 'snapshot': 120, 'idle': 30},
        'PM4_backend_attested': False, 'live_operations_performed': False}
    driver.fresh(out / 'manifest.json', manifest)
    return {'status': 'PREPARED_NOT_EXECUTED', 'manifest_sha256': sha(out / 'manifest.json'),
            'plan_sha256': sha(out / 'plan.json')}


def main():
    p = argparse.ArgumentParser(description=__doc__); p.add_argument('--binding', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True); args = p.parse_args()
    print(json.dumps(prepare(args.out, json.loads(args.binding.read_text())), sort_keys=True))


if __name__ == '__main__': main()
