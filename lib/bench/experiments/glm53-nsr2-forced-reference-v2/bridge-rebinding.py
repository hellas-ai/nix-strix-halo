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
RESET_HELPER = 'src/lib/bench/glm53-forced-reference-arm-v2.py'
RESET_BASELINE_SHA = '77ece94d155cdd1ba53eb9566403562f07551ef54b1d9e8cc7131605cf1df951'
RESET_HELPER_SHA = '96bbf7582d32b617b452262264ad34a9c377bfe3e9a3137aca7e59ce092347f1'
RESET_POLICY = {'server_idle_wait_seconds': 10.0, 'minimum_client_seconds': 15,
                'error_body_read_limit': 257, 'retries': 0}
CACHE_DEPTH_PARSER_SHA = '801bdd9f150f896d6ae7e10e0d8c81a3fea1f3b2ca15a2605d2688aff8feb2b2'
CACHE_DEPTH_PROOF = {
    'enabled': True,
    'patch_sha256': '71f92514318697b95b2480110e3356947c1c8e1220e5f9147e0bc52f1269f08e',
    'baseline_sources_sha256': {
        'sglang/srt/mem_cache/unified_cache/components/mamba.py':
            '1235889c687b8ca6fce95992e5f5ac4bb25dcaa7610f168ae21e6ffb9371d095',
        'sglang/srt/mem_cache/unified_radix_cache.py':
            'df8b72f0382c452d58497d3020c9f666f03ec1d6e5979ec4ea6efc3dbafc9b41'},
    'patched_sources_sha256': {
        'sglang/srt/mem_cache/unified_cache/components/mamba.py':
            'ae6410f0a801537ed912f0da7744bf9820b97a003022e7e2945f8c885608191e',
        'sglang/srt/mem_cache/unified_radix_cache.py':
            '92744ae4876479c3bf7838cb6c55888d2416629f9ea1b3b37a8d0c5288a3214b',
        'sglang/srt/mem_cache/glm53_cache_depth_diagnostic.py':
            'df27aff75590bd629d92ae1af68c76fe53635e9326e94e36dbe1b8aa0f73ad07'}}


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
    validate_reset_cache_asset(plan)
    validate_diagnostic_assets(plan)
    return plan


def validate_reset_cache_asset(plan):
    baseline = {'path': str(Path(plan['historical_bundle']) / RESET_HELPER),
                'sha256': RESET_BASELINE_SHA}
    policy = plan.get('cache_reset_policy')
    if policy is None:
        check(plan['reviewed_sources']['reference'] == baseline, 'UNBOUND_CACHE_RESET_SOURCE')
        return False
    check(policy == RESET_POLICY, 'CACHE_RESET_POLICY_CHANGED')
    bundle = plan['bindings'].get('bundle_path')
    check(isinstance(bundle, str), 'UNBOUND_CACHE_RESET_SOURCE')
    reference = {'path': str(Path(bundle) / RESET_HELPER), 'sha256': RESET_HELPER_SHA}
    check(plan['reviewed_sources']['reference'] == reference
          and sha(reference['path']) == RESET_HELPER_SHA, 'CACHE_RESET_SOURCE_CHANGED')
    return True


def prepare_reset_cache_asset(bundle, plan):
    """Select the reviewed reset fix only while assembling a fresh bundle."""
    check(str(bundle) == plan['bindings']['bundle_path']
          and not (bundle / 'bundle.json').exists(), 'RESET_REQUIRES_UNSEALED_BUNDLE')
    check(validate_reset_cache_asset(plan) is False, 'CACHE_RESET_ALREADY_SELECTED')
    target = bundle / RESET_HELPER
    source = HERE.parents[1] / 'glm53-forced-reference-arm-v2.py'
    check(sha(target) == RESET_BASELINE_SHA and sha(source) == RESET_HELPER_SHA,
          'CACHE_RESET_SOURCE_CHANGED')
    target.write_bytes(source.read_bytes())
    plan['reviewed_sources']['reference'] = {'path': str(target), 'sha256': RESET_HELPER_SHA}
    plan['cache_reset_policy'] = dict(RESET_POLICY)


def diagnostic_package(plan):
    pin = plan['bindings'].get('package_correspondence')
    if pin is None:
        return None
    check(sha(pin['path']) == pin['sha256'], 'BOUND_PACKAGE_RECEIPT_CHANGED')
    package = json.loads(Path(pin['path']).read_bytes())
    proof = package.get('cache_depth_diagnostic')
    if proof is None:
        return None
    check(package['status'] == 'PASS_EXACT_STORE_OVERLAY_SOURCE_AND_BYTE_CLOSURE'
          and package['candidate_runtime'] == plan['bindings']['runtime']
          and package['baseline_runtime'] == plan['production_baseline'], 'WRONG_DIAGNOSTIC_PACKAGE')
    check(proof == CACHE_DEPTH_PROOF and proof['enabled'] is True, 'WRONG_CACHE_DEPTH_SOURCE_PROOF')
    return proof


def prepare_diagnostic_assets(bundle, plan):
    """Copy one existing parser only for the exact installed diagnostic proof."""
    proof = diagnostic_package(plan)
    if proof is None:
        check('cache_depth_journal' not in plan and 'cache_depth_parser' not in plan['reviewed_sources'],
              'UNPROVEN_CACHE_DEPTH_COLLECTOR')
        return
    check(str(bundle) == plan['bindings']['bundle_path'], 'WRONG_DIAGNOSTIC_BUNDLE')
    source = HERE.parents[1] / 'glm53-cache-depth-check.py'
    check(sha(source) == CACHE_DEPTH_PARSER_SHA, 'CACHE_DEPTH_PARSER_CHANGED')
    target = bundle / 'src/lib/bench/glm53-cache-depth-check.py'
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open('xb') as stream:
        stream.write(source.read_bytes())
    parser = {'path': str(target), 'sha256': CACHE_DEPTH_PARSER_SHA}
    plan['reviewed_sources']['cache_depth_parser'] = parser
    plan['cache_depth_journal'] = {'parser': parser, 'package_diagnostic': proof}


def validate_diagnostic_assets(plan):
    proof = diagnostic_package(plan)
    marker = plan.get('cache_depth_journal')
    if proof is None:
        check(marker is None and 'cache_depth_parser' not in plan['reviewed_sources'],
              'UNPROVEN_CACHE_DEPTH_COLLECTOR')
        return
    parser = {'path': str(Path(plan['bindings']['bundle_path']) /
                         'src/lib/bench/glm53-cache-depth-check.py'),
              'sha256': CACHE_DEPTH_PARSER_SHA}
    check(marker == {'parser': parser, 'package_diagnostic': proof}
          and plan['reviewed_sources'].get('cache_depth_parser') == parser,
          'MISSING_OR_WRONG_CACHE_DEPTH_COLLECTOR')
    check(sha(parser['path']) == parser['sha256'], 'CACHE_DEPTH_PARSER_CHANGED')


def diagnostic_journal_source(original, parser_source):
    """Augment the same query with typed metadata; retain the numerical rows."""
    check(hashlib.sha256(parser_source.encode()).hexdigest() == CACHE_DEPTH_PARSER_SHA,
          'CACHE_DEPTH_PARSER_CHANGED')
    names = {'FIELDS', 'OPTIONAL_INTS', 'INTS', 'validate', 'journal_record'}
    selected = []
    found = set()
    for node in ast.parse(parser_source).body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            name = node.targets[0].id
        elif isinstance(node, ast.FunctionDef):
            name = node.name
        else:
            continue
        if name in names:
            selected.append(node); found.add(name)
    check(found == names and len(selected) == len(names), 'CACHE_DEPTH_PARSER_BODY_CHANGED')
    query = [node.value for node in ast.parse(original).body if isinstance(node, ast.Assign)
             and any(isinstance(target, ast.Name) and target.id == 'raw' for target in node.targets)]
    check(len(query) == 1 and isinstance(query[0], ast.Call), 'JOURNAL_QUERY_CHANGED')
    argv = ast.literal_eval(query[0].args[0])
    check(argv[:-1] == ['journalctl','-u','glm53-serve','--no-pager','-o','json','--since']
          and isinstance(argv[-1], str) and argv[-1].startswith('@') and argv[-1][1:].isdigit(),
          'JOURNAL_QUERY_CHANGED')
    since = int(argv[-1][1:])
    definitions = ast.unparse(ast.Module(body=selected, type_ignores=[])) + '''
def journal_identity(entry,index):
 result={'journal_index':index,'boot_id':None,'journal_realtime_us':None,'journal_monotonic_us':None}
 boot=entry.get('_BOOT_ID')
 if isinstance(boot,str) and re.fullmatch('[0-9a-f]{32}',boot):result['boot_id']=boot
 for target,source in (('journal_realtime_us','__REALTIME_TIMESTAMP'),('journal_monotonic_us','__MONOTONIC_TIMESTAMP')):
  value=entry.get(source)
  if str(value).isdigit() and int(value)>0:result[target]=int(value)
 return result
'''
    text = edited(original, 'rows=[];invalid=[];warnings=errors=0\n', definitions +
        'rows=[];invalid=[];warnings=errors=0\ncache_depth_records=[];forced_journal_identity=[]\n'
        f'journal_since_utc_seconds={since}\n')
    text = edited(text, 'for line in raw.splitlines():\n',
                  'for journal_index,line in enumerate(raw.splitlines(),1):\n')
    text = edited(text, " if 'GLM53_FORCED_DECODE ' not in message: continue\n", """ if 'GLM53_CACHE_DEPTH ' in message:
  depth=journal_record(message)
  pid=entry.get('_PID');identity=journal_identity(entry,journal_index)
  if (depth.get('kind')!='depth' or type(depth.get('tp_rank')) is not int or not 0<=depth['tp_rank']<4
      or not str(pid).isdigit() or int(pid)<=0 or any(value is None for value in identity.values())):
   depth={'kind':'invalid_depth','line_sha256':hashlib.sha256(message.encode()).hexdigest()}
  else:
   depth.update(pid=int(pid),**identity)
  depth['journal_index']=journal_index
  cache_depth_records.append(depth)
 if 'GLM53_FORCED_DECODE ' not in message: continue
""")
    text = edited(text, '  rows.append(row)\n', """  rows.append(row)
  forced_journal_identity.append(journal_identity(entry,journal_index))
""")
    text = edited(text,
        "print(json.dumps({'records':rows,'invalid_hook_sha256':invalid,'warning_lines':warnings,'error_lines':errors}))",
        "print(json.dumps({'records':rows,'invalid_hook_sha256':invalid,'warning_lines':warnings,'error_lines':errors,"
        "'cache_depth_records':cache_depth_records,'forced_journal_identity':forced_journal_identity,"
        "'journal_since_utc_seconds':journal_since_utc_seconds}))")
    return text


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
    reset_selected = validate_reset_cache_asset(plan)
    validate_diagnostic_assets(plan)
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
    # Preserve every inherited helper except the explicitly pinned reset fix.
    # Its complete source is reviewed; no numerical or ownership body changes.
    for name, pin in prior.items():
        if ((name.startswith('support/') or name.startswith('src/lib/bench/'))
                and name != 'src/lib/bench/glm53-normal-forced-bridge-arm.py'):
            expected = RESET_HELPER_SHA if reset_selected and name == RESET_HELPER else pin
            check(sha(bundle / name) == expected, 'INHERITED_BODY_CHANGED')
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
    validate_reset_cache_asset(plan)
    reference = view(Path(plan['reviewed_sources']['reference']['path']).read_text(),
        bundle / 'src/lib/bench/glm53-forced-reference-arm-v2.py', 'nsr2_reference_view')
    reference.RUNTIME = plan['bindings']['runtime']
    reference.SERVE = plan['bindings']['launcher']
    reference.verify = lambda actual: verify_bundle(actual, plan)
    validate_diagnostic_assets(plan)
    if 'cache_depth_journal' in plan:
        original_journal = reference.journal_source
        parser_source = Path(plan['cache_depth_journal']['parser']['path']).read_text()
        reference.journal_source = lambda since: diagnostic_journal_source(original_journal(since), parser_source)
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
