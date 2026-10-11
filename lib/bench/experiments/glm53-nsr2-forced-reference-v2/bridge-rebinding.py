#!/usr/bin/env python3
"""Small source-bound views of the reviewed bridge; no action on import."""
import ast
import hashlib
import importlib.util
import inspect
import json
import os
from pathlib import Path
import shlex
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
OBSERVER_GATE_SHA = '5cb415c9adedc7d60ca6796ab92485d39fc5f78c8620195cdcafe075fd895e89'
OBSERVER_SOURCES = {
    'gate': ('experiments/glm53-nsr2-diagnostic-launcher-v1/launcher-source.py', OBSERVER_GATE_SHA),
    'reader': ('experiments/glm53-kda-cache-boundary-reader-v1/read.py',
               '52a6d7ad824e7f57c1c58cf2ab6591e2f079c24530cd56932e21ee7710b0e38b'),
    'identity_parent': ('experiments/glm53-kda-cache-boundary-parent-v1/parent.py',
                        'd2c14ceecaf527dd1c964fd84af71580433ab033dd5e1ff6f151f311326d3cc5'),
    'identity_query': ('glm53-moe-operand-capture-arm-v2.py',
                       '93a8a199074d025669cc504de4d363efd5117c3b84a70040a73f3a5d47044799'),
    'fetch': ('glm53-layer-input-capture-arm.py',
              'd048b98f080327b057a1e0baf836c27aa8d7777568d5d5e472a21d6c243409d4')}
OBSERVER_ENV = 'SGLANG_GLM53_KDA_CACHE_BOUNDARY_PLAN'
CURRENT_QUALITY_ENV = {
    'GLM_CONTEXT_LENGTH': '131072', 'GLM_MAX_TOTAL_TOKENS': '131072',
    'GLM_MEMORY_FRACTION': '0.75', 'GLM_PREFILL_CHUNK': '1024',
    'GLM_MAX_REQUESTS': '4', 'GLM_RADIX_CACHE': '1', 'GLM_CUDA_GRAPH': '1',
    'GLM_EXTRA_ARGS': '--prefill-decode-interval 0 --cuda-graph-bs-decode 1 2 4'}
CURRENT_QUALITY_SERVER = {
    'chunked_prefill_size': 1024, 'context_length': 131072, 'max_running_requests': 4,
    'max_total_tokens': 131072, 'mem_fraction_static': .75, 'prefill_decode_interval': 0,
    'launch_prefill_decode_interval': 0, 'page_size': 64, 'tp_size': 4, 'pp_size': 1,
    'dp_size': 1, 'nnodes': 4, 'disable_overlap_schedule': False,
    'enable_mixed_chunk': False, 'disable_cuda_graph': False,
    'disable_decode_cuda_graph': False, 'disable_cuda_graph_padding': False,
    'disable_radix_cache': False, 'speculative_algorithm': None,
    'speculative_adaptive': False,
    'cuda_graph_config': {'prefill': {'backend': 'disabled'},
                          'decode': {'backend': 'full', 'bs': [1, 2, 4]}}}
QUALITY_VIEW_PINS = {
    'glm53-quality-arm.py': '2e3e18967151a820e8088d6e9f88ea3d5a65b9d0fa187790ce02bd4c24d4c59d',
    'glm53-generated-prefix-check.py': '33f2b302d9dace617df1600131e2d7e89ac7eb756a58d9b3c43426a05ecaec5a',
    'glm53-indexer-boundary-smoke.py': '5835ba9d1bef7d601d7cbed0864317dac90367a182695511d6f256305fefd6ef'}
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
              and package['candidate_runtime'] == package_runtime(plan)
              and package['baseline_runtime'] == plan['production_baseline'], 'WRONG_NSR2_PACKAGE_CLOSURE')
        check(sha(Path(binding['bundle_path']) / 'bundle.json') == binding['bundle_sha256'],
              'FRESH_BRIDGE_BUNDLE_CHANGED')
    validate_reset_cache_asset(plan)
    validate_observer_assets(plan)
    validate_diagnostic_assets(plan)
    validate_quality_envelope(plan)
    return plan


def quality_envelope_selection(plan, name):
    check(name is None or (type(name) is str and name == 'current-nsr2'), 'QUALITY_ENVELOPE_SELECTION')
    if name is None:
        return None
    sources = {name: {'path': str(Path(plan['historical_bundle']) / 'src/lib/bench' / name),
                      'sha256': pin} for name, pin in QUALITY_VIEW_PINS.items()}
    for row in sources.values():
        check(sha(row['path']) == row['sha256'], 'QUALITY_ENVELOPE_SOURCE_CHANGED')
    return {'schema': 'GLM53_NSR2_QUALITY_ENVELOPE_V1', 'name': name,
            'launch_environment': dict(CURRENT_QUALITY_ENV),
            'resolved_server': json.loads(json.dumps(CURRENT_QUALITY_SERVER)), 'source_views': sources}


def validate_quality_envelope(plan):
    marker = plan.get('quality_envelope')
    if 'quality_envelope' not in plan:
        return None
    expected = quality_envelope_selection(plan, 'current-nsr2')
    # JSON comparison retains nested integer/boolean distinctions (True != 1).
    check(type(marker) is dict and json.dumps(marker, sort_keys=True, allow_nan=False)
          == json.dumps(expected, sort_keys=True, allow_nan=False), 'QUALITY_ENVELOPE_CHANGED')
    return marker


def current_quality_snapshot(info, snapshot):
    """Retain only typed resolved settings; never infer graphs from launch argv."""
    check(type(info) is dict, 'QUALITY_SERVER_READBACK')
    result = snapshot(info)
    for name in CURRENT_QUALITY_SERVER.keys() - result.keys() - {'cuda_graph_config'}:
        result[name] = info.get(name)
    graph = info.get('cuda_graph_config')
    check(type(graph) is dict and type(graph.get('prefill')) is dict
          and type(graph.get('decode')) is dict, 'QUALITY_GRAPH_READBACK')
    decode = graph['decode']
    check(type(decode.get('bs')) is list and all(type(x) is int for x in decode['bs']),
          'QUALITY_GRAPH_READBACK')
    result['cuda_graph_config'] = {'prefill': {'backend': graph['prefill'].get('backend')},
        'decode': {'backend': decode.get('backend'), 'bs': list(decode['bs'])}}
    for name, wanted in CURRENT_QUALITY_SERVER.items():
        observed = result.get(name)
        check(type(observed) is type(wanted) and observed == wanted,
              'QUALITY_RESOLVED_CONFIGURATION: ' + name)
    # A scheduler alias, if exposed, must agree with the resolved pool too.
    if info.get('max_total_num_tokens') is not None:
        check(type(info['max_total_num_tokens']) is int and info['max_total_num_tokens'] == 131072,
              'QUALITY_RESOLVED_CONFIGURATION: max_total_num_tokens')
    return result


def quality_configuration_source(source):
    old = """    wanted = {'chunked_prefill_size': 1024, 'context_length': 131072, 'max_running_requests': 4,
        'max_total_num_tokens': 196608, 'mem_fraction_static': .83, 'prefill_decode_interval': 1,
        'tp_size': 4, 'nnodes': 4}
"""
    source = edited(source, old, '    wanted = ' + repr(CURRENT_QUALITY_SERVER) + '\n')
    return edited(source, "check(server.get(key) == value, 'Resolved server configuration mismatch: ' + key)",
        "check(type(server.get(key)) is type(value) and server.get(key) == value, 'Resolved server configuration mismatch: ' + key)")


def quality_envelope_modules(plan, bundle, modules):
    marker = validate_quality_envelope(plan)
    q, n, owner_run, owner = modules(bundle)
    if marker is None:
        return q, n, owner_run, owner
    rows = marker['source_views']
    for name, row in rows.items():
        check(str(bundle / 'src/lib/bench' / name) == str(Path(q.__file__).with_name(name))
              and sha(bundle / 'src/lib/bench' / name) == row['sha256'], 'QUALITY_ENVELOPE_SOURCE_CHANGED')
    q = view(quality_configuration_source(Path(rows['glm53-quality-arm.py']['path']).read_text()),
             bundle / 'src/lib/bench/glm53-quality-arm.py', 'nsr2_current_quality_view')
    original_load = q.load_module
    def load(path, name):
        if Path(path).name != 'glm53-generated-prefix-check.py':
            return original_load(path, name)
        check(Path(path) == bundle / 'src/lib/bench/glm53-generated-prefix-check.py'
              and sha(path) == rows['glm53-generated-prefix-check.py']['sha256'], 'QUALITY_ENVELOPE_SOURCE_CHANGED')
        quality = original_load(path, name)
        boundary = original_load(bundle / 'src/lib/bench/glm53-indexer-boundary-smoke.py',
                                 'nsr2_current_resolved_snapshot')
        quality.snapshot = lambda info: current_quality_snapshot(info, boundary.server_snapshot)
        return quality
    q.load_module = load
    return q, n, owner_run, owner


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


def package_runtime(plan):
    marker = plan.get('kda_observer')
    return marker['runtime_marker']['immediate_base'] if marker else plan['bindings']['runtime']


def load_pinned(row, name):
    check(set(row) == {'path', 'sha256'} and sha(row['path']) == row['sha256'], 'OBSERVER_ASSET_CHANGED')
    return view(Path(row['path']).read_text(), Path(row['path']), name)


def observer_execution_plan(plan, source):
    binding = plan['bindings']
    root = Path(plan['historical_bundle']).parents[1] / 'runs' / ('codex-' + Path(binding['bundle_path']).name) / 'raw-capture'
    return dict(source, capture_root=str(root), runtime=binding['runtime'], launcher=binding['launcher'],
                build=binding['build_receipt'], stage=binding['stage_receipt'])


def prepare_observer_assets(bundle, plan, stage):
    """Bind the built observer to the existing bridge, only in a fresh bundle."""
    check(str(bundle) == plan['bindings']['bundle_path'] and not (bundle / 'bundle.json').exists(),
          'OBSERVER_REQUIRES_UNSEALED_BUNDLE')
    marker = stage['kda_observer']
    check(plan['kda_observer'] == marker, 'OBSERVER_STAGE_MARKER_CHANGED')
    gate_path, gate_sha = OBSERVER_SOURCES['gate']
    gate = load_pinned({'path': str(HERE.parents[1] / gate_path), 'sha256': gate_sha}, 'observer_package_gate')
    gate.runtime_evidence(Path(plan['bindings']['runtime']), stage)
    build_ref = plan['bindings']['build_receipt']
    check(sha(build_ref['path']) == build_ref['sha256'], 'OBSERVER_BUILD_CHANGED')
    build = json.loads(Path(build_ref['path']).read_bytes())
    check(build['schema'] == 'GLM53_NSR2_KDA_PACKED_SOURCE_BUILD_ACTUAL_V1'
          and build['status'] == 'PASS_NIX_BUILD_INSTALLED_SOURCE_AND_BOUND_PACKED_CPU_CONTROLS_ONLY'
          and type(build['actual_build']['exit']) is int and build['actual_build']['exit'] == 0
          and build['runtime'] == plan['bindings']['runtime']
          and build['immediate_observer_base'] == marker['immediate_base']
          and build['artifacts']['nsr2-kda-packed-plan-v1.json'] == marker['plan']
          and build['artifacts']['nsr2-kda-packed-installed-cpu-v1.json'] == marker['installed_cpu'],
          'OBSERVER_BUILD_NOT_ACTUAL')
    def copy(row, relative):
        source = Path(row['path']); target = bundle / relative
        check(not source.is_symlink() and sha(source) == row['sha256'], 'OBSERVER_ASSET_CHANGED')
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open('xb') as stream: stream.write(source.read_bytes())
        return {'path': str(target), 'sha256': row['sha256']}
    selected = {}
    for name, (relative, pin) in OBSERVER_SOURCES.items():
        selected[name] = copy({'path': str(HERE.parents[1] / relative), 'sha256': pin}, 'src/lib/bench/' + relative)
    source_ref = copy(marker['plan'], 'kda-observer-source-plan.json')
    cpu_ref = copy(marker['installed_cpu'], 'kda-observer-installed-cpu.json')
    runtime_marker = dict(marker, plan=source_ref, installed_cpu=cpu_ref)
    source = json.loads(Path(source_ref['path']).read_bytes())
    bound = observer_execution_plan(plan, source)
    target = bundle / 'kda-observer-capture-plan.json'
    with target.open('x') as stream: json.dump(bound, stream, sort_keys=True, indent=2, allow_nan=False); stream.write('\n')
    selected.update(runtime_marker=runtime_marker, source_plan=source_ref, installed_cpu=cpu_ref,
                    capture_plan={'path': str(target), 'sha256': sha(target)})
    plan['kda_observer'] = selected
    for name in OBSERVER_SOURCES:
        plan['reviewed_sources']['kda_observer_' + name] = selected[name]
    validate_observer_assets(plan)


def validate_observer_assets(plan):
    marker = plan.get('kda_observer')
    if marker is None:
        check(not any(k.startswith('kda_observer_') for k in plan['reviewed_sources']), 'UNMARKED_OBSERVER_SOURCE')
        return None
    check(set(marker) == set(OBSERVER_SOURCES) | {'runtime_marker', 'source_plan', 'installed_cpu', 'capture_plan'},
          'OBSERVER_BRIDGE_MARKER_SCHEMA')
    bundle = Path(plan['bindings']['bundle_path'])
    for name, (relative, pin) in OBSERVER_SOURCES.items():
        expected = {'path': str(bundle / 'src/lib/bench' / relative), 'sha256': pin}
        check(marker[name] == expected and plan['reviewed_sources']['kda_observer_' + name] == expected
              and sha(expected['path']) == pin, 'OBSERVER_SOURCE_PIN_CHANGED')
    for name, filename in (('source_plan', 'kda-observer-source-plan.json'),
                           ('installed_cpu', 'kda-observer-installed-cpu.json'),
                           ('capture_plan', 'kda-observer-capture-plan.json')):
        row = marker[name]
        check(set(row) == {'path', 'sha256'} and row['path'] == str(bundle / filename)
              and sha(row['path']) == row['sha256'], 'OBSERVER_BOUND_PLAN_CHANGED')
    check(marker['runtime_marker']['plan'] == marker['source_plan']
          and marker['runtime_marker']['installed_cpu'] == marker['installed_cpu'], 'OBSERVER_RUNTIME_ASSET_BINDING_CHANGED')
    source = json.loads(Path(marker['source_plan']['path']).read_bytes())
    capture = json.loads(Path(marker['capture_plan']['path']).read_bytes())
    check(capture == observer_execution_plan(plan, source), 'OBSERVER_EXECUTION_BINDING_CHANGED')
    gate = load_pinned(marker['gate'], 'observer_bound_package_gate')
    stage = {'schema': 'GLM53_NSR2_DIAGNOSTIC_LAUNCHER_STAGE_PLAN_V1',
             'production_baseline': plan['production_baseline'], 'kda_observer': marker['runtime_marker']}
    evidence = gate.runtime_evidence(Path(plan['bindings']['runtime']), stage)
    check(evidence['proof_runtime'] == package_runtime(plan)
          and evidence['correspondence_sha256'] == plan['bindings']['package_correspondence']['sha256'],
          'OBSERVER_UPSTREAM_PROOF_CHANGED')
    return marker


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
          and package['candidate_runtime'] == package_runtime(plan)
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


def observer_setup(plan, out, dest, manifest, q, run):
    """Reuse pinned identity/fetch functions through the bridge's owned runner."""
    marker = validate_observer_assets(plan)
    check(marker is not None, 'OBSERVER_NOT_SELECTED')
    capture = json.loads(Path(marker['capture_plan']['path']).read_bytes())
    root = Path(capture['capture_root'])
    check(root == out / 'raw-capture' and not os.path.lexists(root), 'FRESH_OBSERVER_CAPTURE_NAMESPACE_REQUIRED')
    root.mkdir(mode=0o700); (out / 'captures').mkdir(mode=0o700)
    parent = load_pinned(marker['identity_parent'], 'nsr2_observer_identity_validator')
    identity = load_pinned(marker['identity_query'], 'nsr2_observer_identity_query')
    fetch = load_pinned(marker['fetch'], 'nsr2_observer_bounded_fetch')
    expected = {'GLM_RUNTIME': plan['bindings']['runtime'], OBSERVER_ENV: marker['capture_plan']['path'],
                'SGLANG_GLM53_LAYER_INPUT_CAPTURE_PLAN': None, 'SGLANG_GLM53_MOE_DECODE_OPERAND_PLAN': None}
    query = inspect.getsource(parent.selected_environment) + '\n' + inspect.getsource(identity.identity_query)
    copy = inspect.getsource(fetch.copy_capture)
    def snapshot(side, configuration):
        rows, errors = {}, []
        for host, rank in parent.RANKS.items():
            target = dest / ('kda-candidate-' + side + '-' + host + '.json')
            code = query + '\nidentity_query(' + repr(str(target)) + ',' + repr(rank) + ',' + repr(expected) + ')\n'
            try:
                run([*q.SSH, host, shlex.join(['sudo', '-n', manifest['remote_python'], '-B', '-c', code])],
                    'kda-candidate-' + side + '-' + host, 15)
                value = json.loads(target.read_bytes()); rows[host] = value
                if configuration is not None:
                    selected = configuration['nodes'][host]
                    check(value['scheduler'] == {k: selected[k] for k in ('pid', 'birth')},
                          'OBSERVER_BRIDGE_SCHEDULER_IDENTITY_MISMATCH')
            except Exception as error:
                errors.append({'phase': 'identity-' + side + '-' + host, 'error_type': type(error).__name__})
        try: parent.identities(rows, expected)
        except Exception as error: errors.append({'phase': 'identity-' + side + '-closure', 'error_type': type(error).__name__})
        result = {'nodes': rows, 'errors': errors}
        with (dest / ('kda-candidate-' + side + '.json')).open('x') as stream:
            json.dump(result, stream, sort_keys=True, allow_nan=False); stream.write('\n')
        return result
    return dict(marker=marker, root=root, parent=parent, expected=expected, snapshot=snapshot,
                copy_source=copy, q=q, remote_python=manifest['remote_python'], before=None)


def observer_before(state, initial):
    state['before'] = state['snapshot']('before', initial)
    check(not state['before']['errors'], 'OBSERVER_INITIAL_IDENTITIES_NOT_PROVEN')


def observer_collect(state, out, dest, run, initial):
    """Attempt every fetch before restore; retain partials and numeric losses."""
    errors, analysis_ref = [], None
    try:
        after = state['snapshot']('after', initial)
        errors.extend(after['errors'])
        check(state['before'] is not None and not state['before']['errors']
              and not after['errors'] and after == state['before'], 'OBSERVER_CANDIDATE_IDENTITY_CHANGED')
        proof = state['parent'].identities(after['nodes'], state['expected'])
        with (out / 'producer-identities.json').open('x') as stream:
            json.dump(proof, stream, sort_keys=True, allow_nan=False); stream.write('\n')
    except Exception as error:
        errors.append({'phase': 'identity-closure', 'error_type': type(error).__name__})
    for host, rank in state['parent'].RANKS.items():
        code = state['copy_source'] + '\ncopy_capture(' + repr(str(state['root'] / ('rank-' + str(rank)))) + ','
        code += repr(str(out / 'captures' / host)) + ',' + repr(rank) + ',binary_limit=134217728)\n'
        try:
            run([*state['q'].SSH, host, shlex.join(['sudo', '-n', state['remote_python'], '-B', '-c', code])],
                'kda-fetch-' + host, 90)
        except Exception as error:
            errors.append({'phase': 'fetch-' + host, 'error_type': type(error).__name__})
    target = out / 'capture-localization.json'
    if not errors:
        try:
            plan_ref = state['marker']['capture_plan']; identity_path = out / 'producer-identities.json'
            run([sys.executable, state['marker']['reader']['path'], '--plan', plan_ref['path'],
                 '--plan-sha256', plan_ref['sha256'], '--capture', str(out / 'captures'),
                 '--identities', str(identity_path), '--identities-sha256', sha(identity_path), '--out', str(target)],
                'kda-saved-reader', 180)
        except Exception as error:
            errors.append({'phase': 'saved-reader', 'error_type': type(error).__name__})
        if target.is_file():
            analysis_ref = {'path': str(target), 'sha256': sha(target)}
            try:
                result = json.loads(target.read_bytes())
                check(result['schema'] == 'GLM53_KDA_PACKED_RANGE_SAVED_ANALYSIS_V1'
                      and result['status'] == 'COMPLETE_PACKED_RANGE_COLLECTION_AND_EXACT_STATE_CHAIN'
                      and result['collection_complete'] is True and result['required_state_chain_joins_exact'] is True,
                      'OBSERVER_COLLECTION_OR_STATE_CHAIN_FAILED')
            except Exception as error:
                errors.append({'phase': 'saved-collection-gate', 'error_type': type(error).__name__})
        else:
            errors.append({'phase': 'saved-reader-output', 'error_type': 'MissingAnalysis'})
    receipt = {'status': 'FAIL' if errors else 'PASS', 'errors': errors, 'analysis': analysis_ref,
               'numeric_quality_or_performance_qualification': False,
               'partials_retained': True, 'collection_before_restoration': True}
    with (out / 'capture-collection.json').open('x') as stream:
        json.dump(receipt, stream, sort_keys=True, indent=2, allow_nan=False); stream.write('\n')
    return receipt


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
    if 'kda_observer' in plan:
        text = edited(text, "    before, initial, collected, start_epoch = None, None, False, int(time.time())\n",
                      "    before, initial, collected, start_epoch = None, None, False, int(time.time())\n    observer_state = None\n")
        text = edited(text, "        verify(bundle)\n        launch = [",
                      "        verify(bundle)\n        observer_state = observer_setup(out, dest, manifest, q, run)\n        launch = [")
        text = edited(text, "        validate_current_reference_flags(initial)\n",
                      "        validate_current_reference_flags(initial)\n        observer_before(observer_state, initial)\n")
        text = edited(text, "            if changed:\n                if not collected:\n", """            if changed:
                try: observer_collect(observer_state, out, dest, run, initial)
                except Exception as error:
                    write(out / 'capture-collection.json', {'status': 'FAIL', 'errors': [{'phase': 'collector', 'error_type': type(error).__name__}],
                        'partials_retained': True, 'numeric_quality_or_performance_qualification': False})
                if not collected:
""")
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
    if 'kda_observer' in plan:
        text = edited(text, "    assert cleanup_zero(out / 'plain-arm'), 'Exact inner owner/cleanup bijection failed'\n",
                      "    assert cleanup_zero(out / 'plain-arm'), 'Exact inner owner/cleanup bijection failed'\n"
                      "    capture = json.loads((out / 'capture-collection.json').read_bytes())\n"
                      "    assert capture['status'] == 'PASS' and capture['numeric_quality_or_performance_qualification'] is False\n"
                      "    assert sha(Path(capture['analysis']['path'])) == capture['analysis']['sha256']\n")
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
    validate_observer_assets(plan)
    envelope = validate_quality_envelope(plan)
    binding = plan['bindings']
    check(str(bundle) == binding['bundle_path'] and sha(bundle / 'bundle.json') == binding['bundle_sha256'],
          'WRONG_FRESH_BRIDGE_BUNDLE')
    manifest = json.loads((bundle / 'bundle.json').read_bytes())
    if envelope is not None:
        expected = json.loads((bundle / 'expected-env.json').read_bytes())['plain']
        check(all(expected.get(k) == v for k, v in envelope['launch_environment'].items()),
              'QUALITY_ENVELOPE_ENV_CHANGED')
        check(manifest['experimental_changes'].get('quality_envelope') == envelope,
              'QUALITY_ENVELOPE_MANIFEST_CHANGED')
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
    if validate_quality_envelope(plan) is not None:
        original_modules = reference.modules
        reference.modules = lambda actual: quality_envelope_modules(plan, actual, original_modules)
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
    if 'kda_observer' in plan:
        bridge.observer_setup = lambda out, dest, manifest, q, run: observer_setup(plan, out, dest, manifest, q, run)
        bridge.observer_before = observer_before
        bridge.observer_collect = observer_collect
    return bridge


def prospective_protocol(plan):
    source = view(Path(plan['reviewed_sources']['bridge']['path']).read_text(),
                  Path(plan['reviewed_sources']['bridge']['path']), 'nsr2_protocol_source_view')
    protocol = source.protocol()
    protocol.update(runtime_changed=True,
        normal_c4_coverage='UNASSESSED: exact nsr2 has no0038 timing hook; forced coverage remains mandatory.',
        threshold_policy='Fixed .002/.0005 limits with unchanged .02/.005 caps; historical control is provenance only.')
    if 'kda_observer' in plan:
        protocol['kda_observer'] = {'identity_seconds_per_rank_each': 15, 'identity_snapshots': 2,
            'fetch_seconds_per_rank': 90, 'reader_seconds': 180, 'binary_cap_bytes': 134217728,
            'additional_primary_seconds': 660, 'additional_owned_cleanup_upper_seconds': 247,
            'root_caller_seconds': 7200, 'numeric_and_performance_qualification': False}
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
