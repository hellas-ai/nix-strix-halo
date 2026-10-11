#!/usr/bin/env python3
"""Small source-bound views of the reviewed bridge; no action on import."""
import ast
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
from types import ModuleType

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
CONTRACT = HERE / 'bridge-plan-unbound.json'


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def check(value, code):
    if not value:
        raise ValueError(code)


def contract(path=CONTRACT, bound=False):
    plan = json.loads(path.read_bytes())
    check(plan['schema'] == 'GLM53_NSR2_DIAGNOSTIC_BRIDGE_REBINDING_V1', 'WRONG_BRIDGE_SCHEMA')
    for row in plan['reviewed_sources'].values():
        check(sha(row['path']) == row['sha256'], 'REVIEWED_BRIDGE_SOURCE_CHANGED')
    historical = json.loads(Path(plan['reviewed_sources']['manifest']['path']).read_bytes())
    for name, pin in historical['files'].items():
        check(sha(Path(plan['historical_bundle']) / name) == pin, 'HISTORICAL_HELPER_CHANGED')
    limits = {'max_abs_logprob': .002, 'absolute_cap': .02, 'abs_mean_nll': .0005, 'mean_cap': .005}
    check(plan['numerical_limits'] == {'scores': limits, 'full': limits}, 'NUMERICAL_LIMITS_CHANGED')
    check(plan['ordinary_sampling'] == {'temperature': 1, 'top_p': .95, 'top_k': 'ALL',
        'seed': None, 'custom_params': None}, 'ORDINARY_SAMPLING_CHANGED')
    check(plan['reference_flag'] == '1 throughout ordinary/no-key and forced A/B', 'REFERENCE_SWITCH_CHANGED')
    if bound:
        binding = plan['bindings']
        check(all(binding.get(name) is not None for name in
            ('runtime', 'launcher', 'build_receipt', 'stage_receipt', 'package_correspondence',
             'bundle_path', 'bundle_sha256')), 'UNBOUND_BEFORE_LEASE_OR_CHILD')
        for name in ('build_receipt', 'stage_receipt', 'package_correspondence'):
            row = binding[name]
            check(sha(row['path']) == row['sha256'], 'BOUND_PACKAGE_RECEIPT_CHANGED')
        package = json.loads(Path(binding['package_correspondence']['path']).read_bytes())
        check(package['status'] == 'PASS_EXACT_STORE_OVERLAY_SOURCE_AND_BYTE_CLOSURE'
              and package['candidate_runtime'] == binding['runtime']
              and package['baseline_runtime'] == plan['production_baseline'], 'WRONG_NSR2_PACKAGE_CLOSURE')
        check(sha(Path(binding['bundle_path']) / 'bundle.json') == binding['bundle_sha256'],
              'FRESH_BRIDGE_BUNDLE_CHANGED')
    return plan


def edited(text, old, new):
    check(text.count(old) == 1, 'BRIDGE_SOURCE_NEEDLE_CHANGED')
    return text.replace(old, new)


def bridge_source(plan):
    text = Path(plan['reviewed_sources']['bridge']['path']).read_text()
    # C4 normal clock records do not exist in this exact production baseline.
    for side in ('before', 'after'):
        if side == 'before':
            old = """                if pass_name == 'NORMAL' and kind == 'scores':
                    run(command('clock-marks', ['--out', str(dest / 'normal-score-clock-before.json')]), 'normal-score-clock-before', min(60, remaining))
"""
        else:
            old = """                if pass_name == 'NORMAL' and kind == 'scores':
                    remaining = deadline - time.monotonic(); check(remaining > 0, 'Normal bridge deadline exhausted')
                    run(command('clock-marks', ['--out', str(dest / 'normal-score-clock-after.json')]), 'normal-score-clock-after', min(60, remaining))
"""
        text = edited(text, old, '')
    old = """        calibration_flags = json.loads((bundle / 'bridge-dependency.json').read_bytes())['calibration_reference_flags']
        check({host: row['reference_flags'] for host, row in initial['nodes'].items()} == calibration_flags,
              'Tracked reference flags differ from calibrated duplicate control')
"""
    text = edited(text, old, """        validate_current_reference_flags(initial)
""")
    old = """        timing = {host: json.loads((dest / (host + '-journal-safe.json')).read_bytes()) for host, _ in q.HOST_RANKS}
        bracket = {side: json.loads((dest / ('normal-score-clock-' + side + '.json')).read_bytes()) for side in ('before', 'after')}
        observed = q.timing_coverage(timing, 'plain', bracket)
        observed.update(scope='Normal score-phase sampled aggregate C4 only; no request/position attribution.', normal_every_position_c4_assessed=False, full_normal_c4_assessed=False)
"""
    text = edited(text, old, """        observed = {'status': 'UNASSESSED_0038_ABSENT_IN_NSR2',
            'normal_every_position_c4_assessed': False, 'full_normal_c4_assessed': False,
            'scope': 'No ordinary graph C4 proof. All-rank forced C4 positions remain mandatory.'}
""")
    text = edited(text,
        "'Normal C4 proof is sampled phase-aggregate timing, without request/position attribution.',",
        "'Normal graph C4 coverage is unassessed: nsr2 has no0038 timing hook.',")
    return text


def outer_source(plan):
    text = Path(plan['reviewed_sources']['outer']['path']).read_text()
    text = edited(text, "G / 'codex/normal-forced-bridge-arm-v1'", "G / 'codex/nsr2-normal-forced-bridge-v1'")
    text = edited(text, "'codex-normal-forced-bridge-v1' if label is None", "'codex-nsr2-normal-forced-bridge-v1' if label is None")
    text = edited(text,
        "        'plain-arm/normal-score-clock-before.json', 'plain-arm/normal-score-clock-after.json',\n", '')
    start = text.index("    normal = json.loads((out / 'normal-c4-coverage.json').read_bytes())")
    end = text.index("    coverage = json.loads((out / 'forced-coverage.json').read_bytes())", start)
    text = text[:start] + """    normal = json.loads((out / 'normal-c4-coverage.json').read_bytes())
    assert normal == {'status': 'UNASSESSED_0038_ABSENT_IN_NSR2',
        'normal_every_position_c4_assessed': False, 'full_normal_c4_assessed': False,
        'scope': 'No ordinary graph C4 proof. All-rank forced C4 positions remain mandatory.'}
""" + text[end:]
    text = edited(text,
        "    limits = json.loads((G / 'codex/normal-forced-bridge-arm-v1/bridge-dependency.json').read_bytes())['calibrated_limits']",
        "    limits = source_contract['numerical_limits']")
    return text


def view(text, path, name):
    module = ModuleType(name)
    module.__file__ = str(path)
    exec(compile(text, str(path), 'exec'), module.__dict__)
    return module


def validate_current_reference_flags(initial):
    # Readbacks use the actual new installed source, not an old control's SHA.
    check(len(initial['nodes']) == 4, 'INCOMPLETE_CURRENT_REFERENCE_ATTESTATION')
    for row in initial['nodes'].values():
        flags = row['reference_flags']['flags']
        check(set(flags) == {'SGLANG_ENABLE_WAR_BARRIER', 'SGLANG_SANITIZE_NAN_LOGITS',
                             'SGLANG_RETURN_ORIGINAL_LOGPROB'}, 'MISSING_REFERENCE_NUMERICS_FLAG')
        check(all(value['pinned_default'] is False and value['effective'] is False
                  for value in flags.values()), 'REFERENCE_NUMERICS_FLAGS_CHANGED')


def verify_bundle(bundle, plan):
    binding = plan['bindings']
    check(str(bundle) == binding['bundle_path'] and sha(bundle / 'bundle.json') == binding['bundle_sha256'],
          'WRONG_FRESH_BRIDGE_BUNDLE')
    manifest = json.loads((bundle / 'bundle.json').read_bytes())
    check(manifest['runtime'] == binding['runtime'] and manifest['serve'] == binding['launcher'], 'PACKAGE_BINDING_CHANGED')
    for key, value in {'startup_seconds':720, 'reference_seconds':2130, 'phase_seconds':300,
                       'cache_reset_seconds':30, 'assessment_seconds':300,
                       'remove_seconds':360, 'chat_seconds':600}.items():
        check(manifest[key] == value, 'REVIEWED_PHASE_BUDGET_CHANGED')
    check(manifest['bridge_protocol'] == prospective_protocol(plan), 'BRIDGE_PROTOCOL_CHANGED')
    # Avoid a manifest/hash self-reference. Only its externally supplied digest
    # is excluded; all runtime/receipt/source/case/config bindings stay sealed.
    sealed = json.loads(json.dumps(plan))
    sealed['bindings']['bundle_sha256'] = None
    check(manifest['source_contract'] == sealed, 'BRIDGE_PLAN_CHANGED')
    files = manifest['files']
    check({str(p.relative_to(bundle)) for p in bundle.rglob('*') if p.is_file() and p != bundle / 'bundle.json'}
          == set(files), 'BUNDLE_FILE_CLOSURE_CHANGED')
    for name, pin in files.items():
        item = bundle / name
        check(not Path(name).is_absolute() and '..' not in Path(name).parts and not item.is_symlink()
              and sha(item) == pin, 'BUNDLE_SOURCE_CHANGED')
    prior = json.loads(Path(plan['reviewed_sources']['manifest']['path']).read_bytes())['files']
    # These helpers contain the transport/ownership, API parser and numerical
    # policy bodies. The adapter changes none of them.
    for name, pin in prior.items():
        if ((name.startswith('support/') or name.startswith('src/lib/bench/'))
                and name != 'src/lib/bench/glm53-normal-forced-bridge-arm.py'):
            check(sha(bundle / name) == pin, 'INHERITED_BODY_CHANGED')
    # Preserve original request IDs, warmup bodies, grouping and all logprob rows.
    for kind in ('scores', 'full'):
        historical = Path(plan['historical_bundle']) / 'fixtures' / (kind + '-requests.json')
        check((bundle / 'fixtures' / (kind + '-requests.json')).read_bytes() == historical.read_bytes(),
              'ORIGINAL_FIXTURE_CHANGED')
        check((bundle / 'normal' / (kind + '-ids.json')).read_bytes() ==
              (Path(plan['historical_bundle']) / 'normal' / (kind + '-ids.json')).read_bytes(),
              'ORDINARY_INPUTS_OR_SAMPLING_CHANGED')
    dependency = json.loads((bundle / 'bridge-dependency.json').read_bytes())
    check(dependency['calibrated_limits'] == plan['numerical_limits'], 'LIMITS_WIDENED')
    check(dependency['scope'] == 'Prospective fixed limits; old control is provenance, not nsr2 calibration.',
          'HISTORICAL_CONTROL_RECLASSIFIED')
    for path in ('launcher-provenance.json', 'reference-source.json', 'cache-reset-source.json'):
        for row in json.loads((bundle / path).read_bytes()).values():
            if isinstance(row, dict) and 'path' in row and 'sha256' in row:
                check(sha(row['path']) == row['sha256'], 'PACKAGE_OR_LAUNCH_PROVENANCE_CHANGED')
    return manifest


def driver(bundle, plan):
    reference = view(Path(plan['reviewed_sources']['reference']['path']).read_text(),
        bundle / 'src/lib/bench/glm53-forced-reference-arm-v2.py', 'nsr2_reference_view')
    reference.RUNTIME = plan['bindings']['runtime']
    reference.SERVE = plan['bindings']['launcher']
    reference.verify = lambda actual: verify_bundle(actual, plan)
    bridge = view(bridge_source(plan), bundle / 'src/lib/bench/glm53-normal-forced-bridge-arm.py',
                  'nsr2_diagnostic_bridge_view')
    bridge.base = lambda _: reference
    bridge.verify = lambda actual: verify_bundle(actual, plan)
    bridge.validate_current_reference_flags = validate_current_reference_flags
    bridge.protocol = lambda: prospective_protocol(plan)
    return bridge


def prospective_protocol(plan):
    source = view(Path(plan['reviewed_sources']['bridge']['path']).read_text(),
                  Path(plan['reviewed_sources']['bridge']['path']), 'nsr2_protocol_source_view')
    protocol = source.protocol()
    protocol.update(runtime_changed=True,
        normal_c4_coverage='UNASSESSED: exact nsr2 has no0038 timing hook; forced coverage remains mandatory.',
        threshold_policy='Fixed .002/.0005 limits with unchanged .02/.005 caps; historical control is provenance only.')
    return protocol


def outer(bundle, plan):
    source = view(outer_source(plan), HERE / 'bridge-outer.py', 'nsr2_bridge_health_view')
    source.source_contract = plan
    source.BUNDLE_SHA = plan['bindings']['bundle_sha256']
    original_load = source.load
    def load(path, name):
        if name == 'frozen_normal_forced_bridge_driver':
            return driver(bundle, plan)
        return original_load(path, name)
    source.load = load
    return source
