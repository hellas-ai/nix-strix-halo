#!/usr/bin/env python3
"""Local preparation only. Root supplies an actual completed stage receipt."""
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import re
import shutil
import sys

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
G = Path('/mnt/Home/src/nixos-config/artifacts/glm53-campaign')
BUNDLE = G / 'codex/nsr2-normal-forced-bridge-v2'
BINDING = BUNDLE.with_name(BUNDLE.name + '-bindings.json')
REFERENCE = HERE.parent / 'glm53-nsr2-forced-reference-v2'
LAUNCH = HERE.parent / 'glm53-nsr2-diagnostic-launcher-v1'
PLAN = HERE / 'stage-plan-proposal.json'
HOSTS = {'strix-1', 'strix-2', 'strix-3', 'strix-4'}
# Later campaign flags with no consumer in the exact NSR2 +0061 +0053
# closure. Strip only from a freshly proven admission variant, never history.
UNSUPPORTED_NSR2_ENV = frozenset('SGLANG_GLM53_' + suffix for suffix in (
    'ADAPTIVE_PREFILL', 'CACHE_DEPTH_DIAGNOSTIC',
    'GRAPH_TIMING', 'GRAPH_TIMING_EVERY', 'GRAPH_TIMING_SLOTS',
    'HIP_PARALLEL_SPEC_SAMPLING', 'HIP_SPEC_SAMPLING', 'INDEXER_16K_GRAPH',
    'LIVE_ROWS', 'MHC_COMBINE_NORM', 'MHC_PREFILL', 'MHC_SINGLE_PART',
    'MOE_GROUPED', 'MOE_SKIP_ZERO_ROUTES', 'MOE_WMMA', 'MTP_VERIFY_WIDTHS',
    'ROUTER_GEMV_MAX_ROWS', 'SPARSE_MLA_RDNA', 'WMMA_GEMV_MAX_ROWS',
    'WMMA_GEMV_MIN_ROWS', 'WMMA_GEMV_TUNED', 'WMMA_PAD_WEIGHTS'))


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(path):
    return json.loads(Path(path).read_bytes())


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    return module


def check(value, code):
    if not value:
        raise ValueError(code)


def save(path, value):
    with Path(path).open('x') as stream:
        json.dump(value, stream, sort_keys=True, indent=2, allow_nan=False); stream.write('\n')


def pinned(row):
    check(type(row) is dict and set(row) == {'path', 'sha256'}
          and re.fullmatch('[0-9a-f]{64}', row['sha256'])
          and sha(row['path']) == row['sha256'], 'RECEIPT_PIN_CHANGED')
    return read(row['path'])


def observer_build(runtime, stage, reader):
    """Bind the immediate observer build; retain upstream policy provenance."""
    marker = stage.get('kda_observer')
    check(type(marker) is dict and marker.get('enabled') is True, 'KDA_OBSERVER_NOT_BOUND')
    chain = reader.runtime_evidence(Path(stage['bindings']['runtime']), stage)
    check(runtime['schema'] == 'GLM53_NSR2_KDA_PACKED_SOURCE_BUILD_ACTUAL_V1'
          and runtime['status'] == 'PASS_NIX_BUILD_INSTALLED_SOURCE_AND_BOUND_PACKED_CPU_CONTROLS_ONLY'
          and type(runtime['actual_build']['exit']) is int and runtime['actual_build']['exit'] == 0
          and runtime['runtime'] == stage['bindings']['runtime']
          and runtime['immediate_observer_base'] == marker['immediate_base']
          and runtime['artifacts']['nsr2-kda-packed-plan-v1.json'] == marker['plan']
          and runtime['artifacts']['nsr2-kda-packed-installed-cpu-v1.json'] == marker['installed_cpu'],
          'KDA_OBSERVER_BUILD_NOT_ACTUAL_PASS')
    upstream = runtime['upstream_package_correspondence']
    proof = chain['proof']
    check(pinned({'path': upstream['path'], 'sha256': upstream['sha256']}) == proof
          and upstream['candidate_runtime'] == chain['proof_runtime'] == marker['immediate_base']
          and upstream['baseline_runtime'] == stage['production_baseline'] == proof['baseline_runtime']
          and upstream['status'] == proof['status'] == 'PASS_EXACT_STORE_OVERLAY_SOURCE_AND_BYTE_CLOSURE',
          'KDA_OBSERVER_UPSTREAM_NOT_BOUND')
    # This scope describes the proven upstream package, not a loaded object or
    # a fictitious direct NSR2 proof for the subsequently hooked observer.
    policy = {'runtime': chain['proof_runtime'], 'construction_correspondence':
              {'path': upstream['path'], 'sha256': upstream['sha256']}}
    policy.update({name: proof[name] for name in ('admission_fix','checkpoint_grid_fix','cache_depth_diagnostic') if name in proof})
    return proof, policy, chain


def checkpoint_binding(runtime, proof):
    checkpoint = proof.get('checkpoint_grid_fix')
    check(runtime.get('checkpoint_grid_fix') == checkpoint, 'CHECKPOINT_GRID_VARIANT_NOT_BOUND')
    if checkpoint is not None:
        profile = read(REFERENCE / 'profile.json')
        selected = profile['checkpoint_grid_fix']
        expected = {'enabled': True, **{name: selected[name] for name in
            ('source', 'baseline_source_sha256', 'patched_source_sha256', 'patch_sha256',
             'original0039_intent_sha256')}}
        check(type(checkpoint) is dict and checkpoint.get('enabled') is True
              and checkpoint == expected
              and proof.get('schema') == 'GLM53_NSR2_FORCED_REFERENCE_PACKAGE_CORRESPONDENCE_V1'
              and proof.get('status') == 'PASS_EXACT_STORE_OVERLAY_SOURCE_AND_BYTE_CLOSURE'
              and proof.get('candidate_runtime') == runtime['runtime']
              and proof.get('baseline_runtime') == profile['baseline_runtime'],
              'CHECKPOINT_GRID_VARIANT_NOT_BOUND')
    return checkpoint


def cache_depth_binding(runtime, proof):
    diagnostic = proof.get('cache_depth_diagnostic')
    check(runtime.get('cache_depth_diagnostic') == diagnostic, 'CACHE_DEPTH_VARIANT_NOT_BOUND')
    if diagnostic is not None:
        profile = read(REFERENCE / 'profile.json')
        selected = profile['cache_depth_diagnostic']
        expected = {'enabled': True, **{name: selected[name] for name in
            ('patch_sha256', 'baseline_sources_sha256', 'patched_sources_sha256')}}
        check(type(diagnostic) is dict and diagnostic.get('enabled') is True
              and diagnostic == expected
              and proof.get('schema') == 'GLM53_NSR2_FORCED_REFERENCE_PACKAGE_CORRESPONDENCE_V1'
              and proof.get('status') == 'PASS_EXACT_STORE_OVERLAY_SOURCE_AND_BYTE_CLOSURE'
              and proof.get('candidate_runtime') == runtime['runtime']
              and proof.get('baseline_runtime') == profile['baseline_runtime'],
              'CACHE_DEPTH_VARIANT_NOT_BOUND')
    return diagnostic


def moe_wmma_binding(runtime, proof):
    selected = proof.get('moe_wmma')
    check(runtime.get('moe_wmma') == selected, 'MOE_WMMA_VARIANT_NOT_BOUND')
    if selected is not None:
        profile = read(REFERENCE / 'profile.json')
        expected = {'enabled': True, **{name: profile['moe_wmma'][name] for name in
            ('patch_sha256', 'baseline_sources_sha256', 'patched_sources_sha256')}}
        check(selected == expected and selected['enabled'] is True
              and proof.get('schema') == 'GLM53_NSR2_FORCED_REFERENCE_PACKAGE_CORRESPONDENCE_V1'
              and proof.get('status') == 'PASS_EXACT_STORE_OVERLAY_SOURCE_AND_BYTE_CLOSURE'
              and proof.get('candidate_runtime') == runtime['runtime']
              and proof.get('baseline_runtime') == profile['baseline_runtime'], 'MOE_WMMA_VARIANT_NOT_BOUND')
    return selected


def mhc_prefill_binding(runtime, proof):
    selected = proof.get('mhc_prefill')
    check(runtime.get('mhc_prefill') == selected, 'MHC_PREFILL_VARIANT_NOT_BOUND')
    if selected is not None:
        profile = read(REFERENCE / 'profile.json')
        expected = {'enabled': True, **{name: profile['mhc_prefill'][name] for name in
            ('source','baseline_source_sha256','patched_source_sha256','patch_sha256')}}
        check(selected == expected and selected['enabled'] is True
            and proof.get('schema') == 'GLM53_NSR2_FORCED_REFERENCE_PACKAGE_CORRESPONDENCE_V1'
            and proof.get('status') == 'PASS_EXACT_STORE_OVERLAY_SOURCE_AND_BYTE_CLOSURE'
            and proof.get('candidate_runtime') == runtime['runtime']
            and proof.get('baseline_runtime') == profile['baseline_runtime'], 'MHC_PREFILL_VARIANT_NOT_BOUND')
    return selected


def mhc_prefill_preparation(runtime, stage, flag):
    """Fresh flag selection; fixed0017 tiles, immutable completed stage plan."""
    check(flag is None or (type(flag) is str and flag in ('0','1')), 'MHC_PREFILL_RUNTIME_FLAG')
    if flag is None:
        return None
    check(type(stage) is dict and stage.get('bindings',{}).get('runtime') == runtime['runtime']
        and stage.get('kda_observer') is None, 'MHC_PREFILL_PREPARATION_RUNTIME_CHANGED')
    proof = pinned(runtime['construction_correspondence'])
    check(mhc_prefill_binding(runtime,proof) is not None, 'MHC_PREFILL_VARIANT_NOT_BOUND')
    marker = stage.get('mhc_prefill')
    if marker is not None:
        check(type(marker) is dict and set(marker) == {'runtime_flag','tiles'}
            and type(marker['runtime_flag']) is str and marker['runtime_flag'] in ('0','1')
            and marker['tiles'] == '32,32,64,4', 'MHC_PREFILL_RUNTIME_FLAG_OR_TILES')
        check(marker['runtime_flag'] == flag, 'MHC_PREFILL_PREPARATION_CONFLICT')
    return {'schema':'GLM53_NSR2_MHC_PREFILL_PREPARATION_SELECTION_V1','runtime_flag':flag,
        'tiles':'32,32,64,4','runtime':runtime['runtime'],
        'construction_correspondence':dict(runtime['construction_correspondence']),
        'stage_plan_sha256':sha(PLAN)}


def sources():
    adapter = load(REFERENCE / 'bridge-rebinding.py', 'nsr2_prepare_reviewed_bridge')
    check(sha(REFERENCE / 'bridge-rebinding.py') ==
          '029b88e251881f6ea82f54b257753a2a9a771114c66d7c925539bbe8b8e5d6b7', 'BRIDGE_ADAPTER_CHANGED')
    plan = adapter.contract()
    stage = read(PLAN); binding = stage['bindings']
    check(binding['stage_receipt'] is None, 'PROPOSAL_STAGE_MUST_REMAIN_NULL')
    runtime = pinned(binding['runtime_build_receipt'])
    launcher = pinned(binding['launcher_build_receipt'])
    observer = stage.get('kda_observer') is not None
    if not observer and runtime.get('schema') == 'GLM53_NSR2_MHC_PREFILL_ROOT_BUILD_ACTUAL_V1':
        proof_ref = runtime['construction_correspondence']
        proof = pinned(proof_ref)
        check(type(runtime['runtime']) is str and runtime['runtime'] == binding['runtime']
            and runtime['status'] == 'PASS_CPU_NIX_BUILD_AND_EXACT_NSR2_PACKAGE_CLOSURE'
            and type(runtime['actual_tool_exit']) is int and runtime['actual_tool_exit'] == 0
            and proof_ref == {'path':str(Path(binding['runtime'])/'share/nsr2-forced-reference/correspondence.json'),
                'sha256':'83a0f18aa0451525b34d66848df58615c62976c6a0b78fbd59a474fd0fa4631c'}
            and proof['schema'] == 'GLM53_NSR2_FORCED_REFERENCE_PACKAGE_CORRESPONDENCE_V1'
            and proof['status'] == 'PASS_EXACT_STORE_OVERLAY_SOURCE_AND_BYTE_CLOSURE'
            and proof['candidate_runtime'] == binding['runtime']
            and proof['baseline_runtime'] == plan['production_baseline']
                == '/nix/store/nsr2b0ff9ddc2zsgkgj0pyrf8i4jmz68-sglang-rocm-gfx1151-0.5.20'
            and runtime.get('mhc_prefill') == proof.get('mhc_prefill')
            and type(proof.get('mhc_prefill')) is dict and proof['mhc_prefill'].get('enabled') is True,
            'RUNTIME_BUILD_NOT_ACTUAL_PASS')
    else:
        check(observer or (runtime['schema'] == 'GLM53_NSR2_FORCED_REFERENCE_ROOT_BUILD_ACTUAL_V1'
              and runtime['status'] == 'PASS_CPU_NIX_BUILD_AND_EXACT_NSR2_PACKAGE_CLOSURE'
              and type(runtime['actual_tool_exit']) is int and runtime['actual_tool_exit'] == 0
              and runtime['runtime'] == binding['runtime']
              and runtime['production_baseline'] == plan['production_baseline']), 'RUNTIME_BUILD_NOT_ACTUAL_PASS')
    check(launcher['schema'] == 'GLM53_NSR2_DIAGNOSTIC_LAUNCHER_ROOT_BUILD_ACTUAL_V1'
          and launcher['status'] == 'PASS_CPU_NIX_LAUNCHER_BUILD_AND_SOURCE_GATE'
          and type(launcher['actual_tool_exit']) is int and launcher['actual_tool_exit'] == 0
          and launcher['runtime'] == binding['runtime'] and launcher['launcher'] == binding['launcher']
          and launcher['runtime_build_receipt'] == binding['runtime_build_receipt'], 'LAUNCHER_BUILD_NOT_ACTUAL_PASS')
    reader = load(LAUNCH / 'launcher-source.py', 'nsr2_prepare_launcher_source')
    check(sha(LAUNCH / 'launcher-source.py') ==
          '68b3392c8ea496d1c5cff9ebb380615c7b0728c4db569285d8b2d6b0da4c3aa5', 'LAUNCHER_GATE_CHANGED')
    evidence = reader.qualify(Path(binding['runtime']), Path(binding['launcher']), stage)
    stored = pinned(launcher['launcher_source'])
    check(stored['file_pins'] == evidence['file_pins'] and stored['status'] == evidence['status'],
          'BUILT_LAUNCHER_SOURCE_CHANGED')
    if observer:
        check(stage['production_baseline'] == plan['production_baseline'], 'KDA_OBSERVER_UPSTREAM_NOT_BOUND')
        proof, policy, chain = observer_build(runtime, stage, reader)
    else:
        proof = pinned(runtime['construction_correspondence']); policy = runtime
    check(proof['status'] == 'PASS_EXACT_STORE_OVERLAY_SOURCE_AND_BYTE_CLOSURE', 'PACKAGE_CLOSURE_CHANGED')
    admission = proof.get('admission_fix')
    check(policy.get('admission_fix') == admission, 'ADMISSION_VARIANT_NOT_BOUND')
    if admission is not None:
        check(type(admission) is dict and admission.get('enabled') is True, 'ADMISSION_VARIANT_NOT_BOUND')
    checkpoint = checkpoint_binding(policy, proof)
    diagnostic = cache_depth_binding(policy, proof)
    wmma = moe_wmma_binding(policy, proof)
    mhc = mhc_prefill_binding(policy, proof)
    pins = dict(evidence['file_pins'])
    pins[launcher['launcher_source']['path']] = launcher['launcher_source']['sha256']
    if observer:
        exact = dict(chain['runtime_file_pins'])
        exact.update({row['path']: row['sha256'] for name,row in evidence['original_sources'].items()
                      if name not in ('builder','node_source')})
        for row in (evidence['launcher_script'], evidence['observer_source_plan'],
                    evidence['observer_installed_CPU'], launcher['launcher_source']):
            exact[row['path']] = row['sha256']
        check(pins == exact, 'WRONG_OBSERVER_STAGE_PIN_UNION')
    else:
        check(len(pins) == 36 + int(admission is not None) + int(checkpoint is not None)
              + 3 * int(diagnostic is not None) + 3 * int(wmma is not None)
              + int(mhc is not None), 'WRONG_STAGE_PIN_COUNT')
    return adapter, plan, stage, pins, runtime


def moe_wmma_preparation(runtime, stage, flag):
    """Select a fresh arm's flag without changing the completed stage plan."""
    check(flag is None or (type(flag) is str and flag in ('0', '1')), 'MOE_WMMA_RUNTIME_FLAG')
    if flag is None:
        return None
    check(type(stage) is dict and stage.get('bindings', {}).get('runtime') == runtime['runtime']
          and stage.get('kda_observer') is None, 'MOE_WMMA_PREPARATION_RUNTIME_CHANGED')
    proof = pinned(runtime['construction_correspondence'])
    check(moe_wmma_binding(runtime, proof) is not None, 'MOE_WMMA_VARIANT_NOT_BOUND')
    marker = stage.get('moe_wmma')
    if marker is not None:
        check(type(marker) is dict and set(marker) == {'runtime_flag'}
              and type(marker['runtime_flag']) is str and marker['runtime_flag'] in ('0', '1'),
              'MOE_WMMA_RUNTIME_FLAG')
        check(marker['runtime_flag'] == flag, 'MOE_WMMA_PREPARATION_CONFLICT')
    return {'schema': 'GLM53_NSR2_MOE_WMMA_PREPARATION_SELECTION_V1',
            'runtime_flag': flag, 'runtime': runtime['runtime'],
            'construction_correspondence': dict(runtime['construction_correspondence']),
            'stage_plan_sha256': sha(PLAN)}


def launch_environment(expected, runtime, stage=None, *, moe_wmma=None, quality_envelope=None, mhc_prefill=None):
    check(quality_envelope is None or (type(quality_envelope) is str
          and quality_envelope == 'current-nsr2'), 'QUALITY_ENVELOPE_SELECTION')
    selection = moe_wmma_preparation(runtime, stage, moe_wmma)
    mhc_selection = mhc_prefill_preparation(runtime, stage, mhc_prefill)
    if stage is not None and stage.get('kda_observer') is not None:
        reader = load(LAUNCH / 'launcher-source.py', 'nsr2_prepare_policy_chain')
        _, runtime, _ = observer_build(runtime, stage, reader)
    proof = pinned(runtime['construction_correspondence'])
    admission = proof.get('admission_fix')
    check(runtime.get('admission_fix') == admission, 'ADMISSION_VARIANT_NOT_BOUND')
    checkpoint_binding(runtime, proof)
    diagnostic = cache_depth_binding(runtime, proof)
    wmma = moe_wmma_binding(runtime, proof)
    mhc = mhc_prefill_binding(runtime, proof)
    result = dict(expected)
    if quality_envelope is not None:
        adapter = load(REFERENCE / 'bridge-rebinding.py', 'nsr2_prepare_envelope_source')
        result.update(adapter.CURRENT_QUALITY_ENV)
    if diagnostic is not None:
        result['SGLANG_GLM53_CACHE_DEPTH_DIAGNOSTIC'] = '1'
    if wmma is not None:
        # Historical expected-env contains WMMA1. Do not inherit that opt-in:
        # absent fresh selection means OFF even when0016 is installed.
        marker = ({'runtime_flag': selection['runtime_flag']} if selection is not None else
                  (stage or {}).get('moe_wmma', {'runtime_flag': '0'}))
        check(type(marker) is dict and set(marker) == {'runtime_flag'} and
              type(marker['runtime_flag']) is str and marker['runtime_flag'] in ('0', '1'),
              'MOE_WMMA_RUNTIME_FLAG')
        result['SGLANG_GLM53_MOE_WMMA'] = marker['runtime_flag']
    else:
        check('moe_wmma' not in (stage or {}), 'MOE_WMMA_VARIANT_NOT_BOUND')
    if mhc is not None:
        marker = ({'runtime_flag':mhc_selection['runtime_flag'],'tiles':mhc_selection['tiles']}
                  if mhc_selection is not None else (stage or {}).get('mhc_prefill',
                    {'runtime_flag':'0','tiles':'32,32,64,4'}))
        check(type(marker) is dict and set(marker) == {'runtime_flag','tiles'}
            and type(marker['runtime_flag']) is str and marker['runtime_flag'] in ('0','1')
            and marker['tiles'] == '32,32,64,4', 'MHC_PREFILL_RUNTIME_FLAG_OR_TILES')
        result['SGLANG_GLM53_MHC_PREFILL'] = marker['runtime_flag']
        result['SGLANG_GLM53_MHC_TILES'] = marker['tiles']
    else:
        check('mhc_prefill' not in (stage or {}), 'MHC_PREFILL_VARIANT_NOT_BOUND')
    if admission is None:
        return result, {}
    profile = read(REFERENCE / 'profile.json')
    selected = profile['admission_fix']
    exact_admission = {'enabled': True, **{name: selected[name] for name in
        ('source', 'baseline_source_sha256', 'patched_source_sha256', 'patch_sha256')}}
    check(type(admission) is dict and admission.get('enabled') is True
          and admission == exact_admission
          and proof.get('schema') == 'GLM53_NSR2_FORCED_REFERENCE_PACKAGE_CORRESPONDENCE_V1'
          and proof.get('status') == 'PASS_EXACT_STORE_OVERLAY_SOURCE_AND_BYTE_CLOSURE'
          and proof.get('candidate_runtime') == runtime['runtime']
          and proof.get('baseline_runtime') == profile['baseline_runtime'], 'ADMISSION_VARIANT_NOT_BOUND')
    check(UNSUPPORTED_NSR2_ENV <= expected.keys(), 'UNSUPPORTED_ENV_SET_CHANGED')
    unsupported = UNSUPPORTED_NSR2_ENV - ({'SGLANG_GLM53_CACHE_DEPTH_DIAGNOSTIC'}
                                        if diagnostic is not None else set()) - \
        ({'SGLANG_GLM53_MOE_WMMA'} if wmma is not None else set()) - \
        ({'SGLANG_GLM53_MHC_PREFILL'} if mhc is not None else set())
    removed = {name: result.pop(name) for name in sorted(unsupported)}
    return result, removed


def stage_receipt(path, digest, stage, pins):
    check(path is not None and digest is not None, 'ACTUAL_STAGE_REQUIRED_BEFORE_PREPARATION')
    result = pinned({'path': str(path), 'sha256': digest})
    check(result['schema'] == 'GLM53_NSR2_DIAGNOSTIC_RUNTIME_STAGE_RESULT_V1'
          and result['status'] == 'PINNED_NSR2_DIAGNOSTIC_RUNTIME_STAGED'
          and result['failures'] == [] and result['same_four_production_identities'] is True
          and result['changes_to_serving'] is False and result['GPU_or_RDMA_initialization'] is False
          and result['copy_store_path'] == stage['bindings']['launcher']
          and result['binding_plan_sha256'] == sha(PLAN), 'ACTUAL_STAGE_NOT_QUALIFIED')
    check(set(result['verified_hosts']) == HOSTS, 'INCOMPLETE_STAGE_HOSTS')
    for row in result['verified_hosts'].values():
        check(row == {'schema': 'GLM53_NSR2_DIAGNOSTIC_RUNTIME_STAGE_VERIFY_V1',
                      'files': {name: True for name in pins}, 'GPU_or_RDMA_initialization': False,
                      'serving_mutations': False}, 'STAGE_HASH_READBACK_CHANGED')
    saved = read(path.parent / 'source-plan.json')
    # Retain the authenticated historical wrapper for completed old stages;
    # its bytes/hash are not reclassified as the changed current source.
    stage_sources = {sha(HERE / 'stage.py'),
        '98e6ebd515501f701e475531d86e8db4e8c4a6a75defa84764b3e8080fee123a'}
    if stage.get('kda_observer') is not None:
        direct_source = 'e47c58752242148025d0bbb4eadbef405fe9ea018672b46f5e45d7a99ef4f7d4'
        check(sha(LAUNCH / 'stage.py') == direct_source, 'STAGE_SOURCE_BINDING_CHANGED')
        stage_sources.update({direct_source,
            '09e4cfdecea4706bf458d98110e9b80a6ee950caf6106a16ac824e1fed5fbee3'})
    check(saved['source_sha256'] in stage_sources and saved['binding_plan_sha256'] == sha(PLAN)
          and saved['file_pins'] == pins and saved['runtime'] == stage['bindings']['runtime']
          and saved['copy_store_path'] == stage['bindings']['launcher'], 'STAGE_SOURCE_BINDING_CHANGED')
    closure = result['owned_closure']
    check(closure['cleanup']['status'] == 'PASS' and closure['cleanup']['remaining_owned_descendants'] == [],
          'STAGE_OWNED_NOT_ZERO')
    initial = read(path.parent / 'lease-acquired.json')
    for lease in (initial, closure['lease']):
        check(lease['same_open_description_EX'] is True
              and lease['separate_shared_and_exclusive_opens_blocked'] is True
              and all(type(lease[k]) is int and lease[k] > 0 for k in ('device', 'inode', 'inherited_fd')),
              'STAGE_ACTUAL_EX_PROOF_MISSING')
    check(initial == closure['lease'], 'STAGE_LEASE_CHANGED')
    return {'path': str(path), 'sha256': digest}


def entry_source(name):
    text = (REFERENCE / name).read_text()
    old = 'adapter.contract(bound=True)' if name == 'bridge-driver.py' else 'adapter.contract(bound=args.run)'
    new = "adapter.contract(Path(__file__).resolve().parents[4] / " + repr(BINDING.name) + ", "
    new += 'bound=True)' if name == 'bridge-driver.py' else 'bound=args.run)'
    check(text.count(old) == 1, 'ENTRYPOINT_SOURCE_CHANGED')
    return text.replace(old, new)


def rebinding_source():
    # Only the existing outer's fixed bundle path/default output label change.
    # Never substitute a version substring across unrelated source or hashes.
    text = (REFERENCE / 'bridge-rebinding.py').read_text()
    for old, new in (
        ("G / 'codex/nsr2-normal-forced-bridge-v1'", "G / " + repr('codex/' + BUNDLE.name)),
        ("'codex-nsr2-normal-forced-bridge-v1' if label is None",
         repr('codex-' + BUNDLE.name) + ' if label is None')):
        check(text.count(old) == 1, 'REBINDING_LABEL_NEEDLE_CHANGED')
        text = text.replace(old, new)
    return text


def prepare(stage_path, stage_sha, *, moe_wmma=None, quality_envelope=None,
            ordinary_prefix_reference=None, ordinary_prefix_reference_sha256=None, mhc_prefill=None):
    check((ordinary_prefix_reference is None) == (ordinary_prefix_reference_sha256 is None),
          'SHARED_REFERENCE_ALL_OR_NONE')
    check(quality_envelope is None or (type(quality_envelope) is str
          and quality_envelope == 'current-nsr2'), 'QUALITY_ENVELOPE_SELECTION')
    check(moe_wmma is None or (type(moe_wmma) is str and moe_wmma in ('0', '1')),
          'MOE_WMMA_RUNTIME_FLAG')
    check(mhc_prefill is None or (type(mhc_prefill) is str and mhc_prefill in ('0','1')),
          'MHC_PREFILL_RUNTIME_FLAG')
    adapter, plan, stage, pins, runtime = sources()
    reference = None
    if ordinary_prefix_reference is not None:
        check(quality_envelope == 'current-nsr2', 'SHARED_REFERENCE_CURRENT_ENVELOPE_REQUIRED')
        reference = {'path': str(ordinary_prefix_reference), 'sha256': ordinary_prefix_reference_sha256}
        shared = adapter.shared_reference(reference)
    envelope = adapter.quality_envelope_selection(plan, quality_envelope)
    selection = moe_wmma_preparation(runtime, stage, moe_wmma)
    mhc_selection = mhc_prefill_preparation(runtime, stage, mhc_prefill)
    receipt = stage_receipt(stage_path, stage_sha, stage, pins)
    check(not os.path.lexists(BUNDLE) and not os.path.lexists(BINDING), 'FRESH_NAMESPACE_REQUIRED')
    old = Path(plan['historical_bundle']); manifest = read(old / 'bundle.json')
    observer = stage.get('kda_observer') is not None
    if observer:
        plan['kda_observer'] = stage['kda_observer']
        correspondence = runtime['upstream_package_correspondence']
        correspondence = {'path': correspondence['path'], 'sha256': correspondence['sha256']}
    else:
        correspondence = runtime['construction_correspondence']
    plan['bindings'].update(runtime=stage['bindings']['runtime'], launcher=stage['bindings']['launcher'],
        build_receipt=stage['bindings']['runtime_build_receipt'], stage_receipt=receipt,
        package_correspondence=correspondence, bundle_path=str(BUNDLE))
    plan['status'] = 'ROOT_PREPARED_NOT_LIVE_ACTUAL_BUILD_AND_STAGE_BOUND'
    if selection is not None:
        plan['moe_wmma_preparation'] = selection
    if mhc_selection is not None:
        plan['mhc_prefill_preparation'] = mhc_selection
    if envelope is not None:
        plan['quality_envelope'] = envelope
        plan['configuration'].update(control_geometry='Current NSR2 131072/.75/chunk1024/cadence0; live qualification pending.',
                                     graph_bs_decode=[1, 2, 4])
    # No fixture generation: copy precisely the existing reviewed manifest files.
    BUNDLE.mkdir()
    for name in manifest['files']:
        target = BUNDLE / name; target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(old / name, target)
    if observer:
        adapter.prepare_observer_assets(BUNDLE, plan, stage)
    adapter.prepare_reset_cache_asset(BUNDLE, plan)
    adapter.prepare_diagnostic_assets(BUNDLE, plan)
    if reference is not None:
        adapter.prepare_shared_reference_assets(BUNDLE, plan, reference, shared)
        plan['reference_flag'] = adapter.SHARED_REFERENCE_SWITCH
    arm = BUNDLE / 'guards/glm_arm.sh'
    needle = 'G=' + str(old / 'guards')
    check(arm.read_text().count(needle) == 1, 'PRIVATE_GUARD_NEEDLE_CHANGED')
    arm.write_text(arm.read_text().replace(needle, 'G=' + str(BUNDLE / 'guards')))
    expected = read(old / 'expected-env.json')
    expected['plain'], removed_environment = launch_environment(expected['plain'], runtime, stage,
        moe_wmma=moe_wmma, quality_envelope=quality_envelope, mhc_prefill=mhc_prefill)
    expected['plain'].update(GLM_RUNTIME=plan['bindings']['runtime'],
                             GLM_SERVE_BIN=plan['bindings']['launcher'] + '/bin/glm53-serve')
    if observer:
        expected['plain']['SGLANG_GLM53_KDA_CACHE_BOUNDARY_PLAN'] = plan['kda_observer']['capture_plan']['path']
    def replace_json(name, value):
        (BUNDLE / name).write_text(json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + '\n')
    replace_json('expected-env.json', expected)
    manifest.update(runtime=plan['bindings']['runtime'], serve=plan['bindings']['launcher'],
                    source_contract=plan, bridge_protocol=adapter.prospective_protocol(plan))
    manifest['experimental_changes'].update(runtime=manifest['runtime'], serve=manifest['serve'])
    if selection is not None:
        manifest['experimental_changes']['SGLANG_GLM53_MOE_WMMA'] = selection['runtime_flag']
    if mhc_selection is not None:
        manifest['experimental_changes'].update(SGLANG_GLM53_MHC_PREFILL=mhc_selection['runtime_flag'],
                                              SGLANG_GLM53_MHC_TILES=mhc_selection['tiles'])
    if envelope is not None:
        manifest['experimental_changes']['quality_envelope'] = envelope
    if reference is not None:
        manifest['experimental_changes']['ordinary_prefix_reference'] = reference
    if runtime.get('cache_depth_diagnostic') is not None or (observer and
            expected['plain'].get('SGLANG_GLM53_CACHE_DEPTH_DIAGNOSTIC') == '1'):
        manifest['experimental_changes']['SGLANG_GLM53_CACHE_DEPTH_DIAGNOSTIC'] = '1'
    if observer:
        manifest['experimental_changes']['SGLANG_GLM53_KDA_CACHE_BOUNDARY_PLAN'] = expected['plain']['SGLANG_GLM53_KDA_CACHE_BOUNDARY_PLAN']
    if removed_environment:
        manifest['launch_policy_cleanup'] = {
            'scope': 'Remove only fixed unsupported NSR2 flags in a fresh proven admission variant.',
            'removed_values': removed_environment,
            'package_correspondence': correspondence,
            'running_environment_assessed_by_preparation': False}
    numeric = load(old / 'src/lib/bench/glm53-numeric-control-arm.py', 'nsr2_prepare_unchanged_provenance')
    provenance = numeric.launcher_provenance(manifest)
    replace_json('launcher-provenance.json', provenance)
    site = Path(manifest['runtime']) / 'lib/python3.13/site-packages/sglang'
    for name in ('reference-source.json', 'cache-reset-source.json'):
        replace_json(name, {relative: {'path': str(site / relative), 'sha256': sha(site / relative)}
                           for relative in read(old / name)})
    shutil.copyfile(provenance['launcher']['path'], BUNDLE / 'nix-source/launcher')
    dependency = read(old / 'bridge-dependency.json')
    dependency.update(calibrated_limits=plan['numerical_limits'],
                      scope='Prospective fixed limits; old control is provenance, not nsr2 calibration.')
    replace_json('bridge-dependency.json', dependency)
    destination = BUNDLE / 'src/lib/bench'
    for name in ('bridge-rebinding.py', 'bridge-plan-unbound.json'):
        if name == 'bridge-plan-unbound.json':
            (destination / name).write_text(json.dumps(plan, sort_keys=True, indent=2) + '\n')
        else: (destination / name).write_text(rebinding_source())
    for name in ('bridge-driver.py', 'bridge-outer.py'):
        (destination / name).write_text(entry_source(name))
    (destination / 'glm53-normal-forced-bridge-arm.py').write_text(entry_source('bridge-driver.py'))
    manifest['files'] = {str(p.relative_to(BUNDLE)): sha(p) for p in sorted(BUNDLE.rglob('*')) if p.is_file()}
    save(BUNDLE / 'bundle.json', manifest)
    # The binding is external: sealing a manifest's own digest inside its file
    # inventory would be a hash cycle. No existing bridge body is changed.
    plan['bindings']['bundle_sha256'] = sha(BUNDLE / 'bundle.json')
    save(BINDING, plan)
    adapter.contract(BINDING, bound=True); adapter.verify_bundle(BUNDLE, plan)
    for item in BUNDLE.rglob('*'):
        item.chmod(0o555 if item.is_dir() else 0o444)
    BUNDLE.chmod(0o555); BINDING.chmod(0o444)
    return {'status': 'ROOT_PREPARED_NOT_LIVE', 'bundle': str(BUNDLE),
            'bundle_sha256': sha(BUNDLE / 'bundle.json'), 'binding': str(BINDING),
            'binding_sha256': sha(BINDING), 'file_count': len(manifest['files']),
            'lease_child_network_model_actions': 0}


def main():
    global PLAN, BUNDLE, BINDING
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prepare', action='store_true')
    parser.add_argument('--stage-receipt', type=Path)
    parser.add_argument('--stage-receipt-sha256')
    parser.add_argument('--stage-plan', type=Path, help='Fresh plan bound to actual runtime and launcher builds')
    parser.add_argument('--bundle-name', help='Fresh nsr2- bundle and matched output names')
    parser.add_argument('--moe-wmma', choices=('0', '1'),
                        help='Fresh preparation flag; requires the exact0016 package proof, default OFF')
    parser.add_argument('--mhc-prefill', choices=('0','1'),
                        help='Fresh0017 flag with fixed32,32,64,4 tiles; exact same-package proof required, default OFF')
    parser.add_argument('--quality-envelope', choices=('current-nsr2',),
                        help='Fresh current-production envelope; default retains historical controls')
    parser.add_argument('--ordinary-prefix-reference', type=Path,
                        help='Actual closed original ordinary NSR2 root packet; requires current-nsr2 envelope')
    parser.add_argument('--ordinary-prefix-reference-sha256')
    args = parser.parse_args()
    check((args.ordinary_prefix_reference is None) == (args.ordinary_prefix_reference_sha256 is None),
          'SHARED_REFERENCE_ALL_OR_NONE')
    if args.bundle_name is not None:
        if re.fullmatch(r'nsr2-[a-z0-9][a-z0-9_-]{0,55}', args.bundle_name) is None:
            raise ValueError('INVALID_BRIDGE_BUNDLE_NAME')
        BUNDLE = G / 'codex' / args.bundle_name
        BINDING = BUNDLE.with_name(BUNDLE.name + '-bindings.json')
    if args.stage_plan is not None:
        PLAN = args.stage_plan.resolve()
    if args.prepare:
        value = prepare(args.stage_receipt, args.stage_receipt_sha256, moe_wmma=args.moe_wmma,
                        quality_envelope=args.quality_envelope, ordinary_prefix_reference=args.ordinary_prefix_reference,
                        ordinary_prefix_reference_sha256=args.ordinary_prefix_reference_sha256, mhc_prefill=args.mhc_prefill)
    else:
        adapter, plan, stage, pins, runtime = sources()
        value = {'status': 'SOURCE_ONLY_ACTUAL_BUILDS_BOUND_STAGE_PENDING',
                 'stage_plan_sha256': sha(PLAN), 'file_pins': len(pins),
                 'stage_receipt': stage['bindings']['stage_receipt'],
                 'bundle_target': str(BUNDLE), 'binding_target': str(BINDING),
                 'runtime': stage['bindings']['runtime'], 'launcher': stage['bindings']['launcher'],
                 'numerical_limits': plan['numerical_limits'], 'lease_child_network_model_actions': 0}
        selection = moe_wmma_preparation(runtime, stage, args.moe_wmma)
        if selection is not None:
            value['moe_wmma_preparation'] = selection
        mhc_selection = mhc_prefill_preparation(runtime, stage, args.mhc_prefill)
        if mhc_selection is not None:
            value['mhc_prefill_preparation'] = mhc_selection
        envelope = adapter.quality_envelope_selection(plan, args.quality_envelope)
        if envelope is not None:
            value['quality_envelope'] = envelope
        if args.ordinary_prefix_reference is not None:
            check(args.quality_envelope == 'current-nsr2', 'SHARED_REFERENCE_CURRENT_ENVELOPE_REQUIRED')
            reference = {'path': str(args.ordinary_prefix_reference), 'sha256': args.ordinary_prefix_reference_sha256}
            adapter.shared_reference(reference)
            value['ordinary_prefix_reference'] = reference
    print(json.dumps(value, sort_keys=True, indent=2))


if __name__ == '__main__':
    main()
