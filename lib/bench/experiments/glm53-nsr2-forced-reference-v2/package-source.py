#!/usr/bin/env python3
"""Exact nsr2 store overlay and byte/source correspondence. No runtime imports."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

sys.dont_write_bytecode = True
SITE = 'lib/python3.13/site-packages'
ADDED = 'sglang/srt/sampling/glm53_forced_decode_reference.py'
CHANGED = ('sglang/srt/layers/sampler.py',
           'sglang/srt/model_executor/model_runner.py',
           'sglang/srt/sampling/sampling_batch_info.py')
ADMISSION_SOURCE = 'sglang/srt/managers/scheduler.py'
CHECKPOINT_SOURCE = 'sglang/srt/managers/schedule_batch.py'
DIAGNOSTIC_SOURCES = ('sglang/srt/mem_cache/unified_cache/components/mamba.py',
                      'sglang/srt/mem_cache/unified_radix_cache.py')
DIAGNOSTIC_ADDED = 'sglang/srt/mem_cache/glm53_cache_depth_diagnostic.py'
WMMA_SOURCES = ('sglang/kernels/ops/moe/fused_moe_triton_kernels.py',
                'sglang/srt/layers/moe/moe_runner/triton_utils/fused_moe.py')
WMMA_ADDED = 'sglang/kernels/ops/moe/glm53_moe_wmma.py'
MHC_SOURCE = 'sglang/kernels/ops/layernorm/mhc.py'
RECEIPTS = {'share/nsr2-forced-reference/correspondence.json',
            'share/nsr2-forced-reference/installed-cpu.json'}


def check(value, code):
    if not value:
        raise ValueError(code)


def digest(value):
    return hashlib.sha256(value).hexdigest()


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()


def inventory(root):
    rows = {}
    for item in sorted(root.rglob('*')):
        name = str(item.relative_to(root))
        if item.is_symlink():
            rows[name] = {'kind': 'symlink', 'target': os.readlink(item)}
        elif item.is_file():
            rows[name] = {'kind': 'file', 'sha256': digest(item.read_bytes()),
                          'executable': bool(item.stat().st_mode & 0o111)}
        else:
            check(item.is_dir(), 'UNEXPECTED_SPECIAL_FILE')
    return rows


def changed_sources(admission_fix=False, checkpoint_grid_fix=False, cache_depth_diagnostic=False, moe_wmma=False, mhc_prefill=False):
    check(type(admission_fix) is bool, 'ADMISSION_OPTION_NOT_BOOLEAN')
    check(type(checkpoint_grid_fix) is bool, 'CHECKPOINT_OPTION_NOT_BOOLEAN')
    check(type(cache_depth_diagnostic) is bool, 'DIAGNOSTIC_OPTION_NOT_BOOLEAN')
    check(type(moe_wmma) is bool, 'WMMA_OPTION_NOT_BOOLEAN')
    check(type(mhc_prefill) is bool, 'MHC_OPTION_NOT_BOOLEAN')
    return CHANGED + ((ADMISSION_SOURCE,) if admission_fix else ()) + \
        ((CHECKPOINT_SOURCE,) if checkpoint_grid_fix else ()) + \
        (DIAGNOSTIC_SOURCES if cache_depth_diagnostic else ()) + (WMMA_SOURCES if moe_wmma else ()) + ((MHC_SOURCE,) if mhc_prefill else ())


def added_sources(cache_depth_diagnostic=False, moe_wmma=False):
    changed_sources(False, False, cache_depth_diagnostic, moe_wmma)
    return (ADDED,) + ((DIAGNOSTIC_ADDED,) if cache_depth_diagnostic else ()) + ((WMMA_ADDED,) if moe_wmma else ())


def stale_bytecode(rows, admission_fix=False, checkpoint_grid_fix=False, cache_depth_diagnostic=False, moe_wmma=False, mhc_prefill=False):
    result = set()
    for changed in changed_sources(admission_fix, checkpoint_grid_fix, cache_depth_diagnostic, moe_wmma, mhc_prefill):
        source = Path(SITE) / changed
        prefix = str(source.parent / '__pycache__' / (source.stem + '.'))
        result.update(name for name in rows if name.startswith(prefix) and name.endswith('.pyc'))
    return result


def baseline(root, profile, admission_fix=False, checkpoint_grid_fix=False, cache_depth_diagnostic=False, moe_wmma=False, mhc_prefill=False):
    changed_sources(admission_fix, checkpoint_grid_fix, cache_depth_diagnostic, moe_wmma, mhc_prefill)
    check(str(root) == profile['baseline_runtime'], 'NOT_EXACT_NSR2_STORE_BASE')
    rows = inventory(root)
    check(len(rows) == profile['baseline_files'] and
          digest(canonical(rows)) == profile['baseline_tree_sha256'], 'BASELINE_TREE_CHANGED')
    check(sorted(stale_bytecode(rows)) == profile['stale_hook_bytecode'], 'BASELINE_BYTECODE_CHANGED')
    if admission_fix:
        selected = profile['admission_fix']
        check(rows[SITE + '/' + ADMISSION_SOURCE]['sha256'] == selected['baseline_source_sha256'],
              'ADMISSION_BASELINE_SOURCE_CHANGED')
        check(sorted(stale_bytecode(rows, True) - stale_bytecode(rows)) == selected['stale_bytecode'],
              'ADMISSION_BASELINE_BYTECODE_CHANGED')
    if checkpoint_grid_fix:
        selected = profile['checkpoint_grid_fix']
        check(rows[SITE + '/' + CHECKPOINT_SOURCE]['sha256'] == selected['baseline_source_sha256'],
              'CHECKPOINT_BASELINE_SOURCE_CHANGED')
        check(sorted(stale_bytecode(rows, False, True) - stale_bytecode(rows)) == selected['stale_bytecode'],
              'CHECKPOINT_BASELINE_BYTECODE_CHANGED')
    if cache_depth_diagnostic:
        selected = profile['cache_depth_diagnostic']
        check(set(selected['baseline_sources_sha256']) == set(DIAGNOSTIC_SOURCES),
              'DIAGNOSTIC_BASELINE_SCOPE_CHANGED')
        for name, pin in selected['baseline_sources_sha256'].items():
            check(rows[SITE + '/' + name]['sha256'] == pin, 'DIAGNOSTIC_BASELINE_SOURCE_CHANGED')
        check(sorted(stale_bytecode(rows, False, False, True) - stale_bytecode(rows)) == selected['stale_bytecode'],
              'DIAGNOSTIC_BASELINE_BYTECODE_CHANGED')
        check(SITE + '/' + DIAGNOSTIC_ADDED not in rows, 'DIAGNOSTIC_HELPER_ALREADY_PRESENT')
    if moe_wmma:
        selected = profile['moe_wmma']
        check(set(selected['baseline_sources_sha256']) == set(WMMA_SOURCES), 'WMMA_BASELINE_SCOPE_CHANGED')
        for name, pin in selected['baseline_sources_sha256'].items():
            check(rows[SITE + '/' + name]['sha256'] == pin, 'WMMA_BASELINE_SOURCE_CHANGED')
        check(sorted(stale_bytecode(rows, False, False, False, True) - stale_bytecode(rows)) ==
              selected['stale_bytecode'], 'WMMA_BASELINE_BYTECODE_CHANGED')
        check(SITE + '/' + WMMA_ADDED not in rows, 'WMMA_MODULE_ALREADY_PRESENT')
    if mhc_prefill:
        selected = profile['mhc_prefill']
        check(rows[SITE + '/' + MHC_SOURCE]['sha256'] == selected['baseline_source_sha256'],
              'MHC_BASELINE_SOURCE_CHANGED')
        check(sorted(stale_bytecode(rows, False, False, False, False, True) - stale_bytecode(rows)) ==
              selected['stale_bytecode'], 'MHC_BASELINE_BYTECODE_CHANGED')
    check(set(profile['wrappers']) == {name for name in rows if name.startswith('bin/')},
          'WRAPPER_CLOSURE_CHANGED')
    for name, pin in profile['wrappers'].items():
        check(rows[name]['kind'] == 'file' and rows[name]['sha256'] == pin['sha256'] and
              (root / name).read_bytes().count(str(root).encode()) == pin['old_root_occurrences'],
              'BASELINE_WRAPPER_CHANGED')
    return rows


def exact_patch(root, patch, reverse=False):
    result = subprocess.run(['patch', '--batch', '--fuzz=0', *(['--reverse'] if reverse else []),
        '-p1', '--input', str(patch)], cwd=root / SITE, capture_output=True, text=True)
    expected = ''.join('patching file ' + name + '\n' for name in
        (ADDED, CHANGED[2], CHANGED[1], CHANGED[0]))
    check(result.returncode == 0 and result.stdout == expected and result.stderr == '',
          'PATCH_NOT_ZERO_FUZZ_ZERO_OFFSET')


def exact_admission_patch(root, patch, profile, reverse=False):
    check(patch is not None and digest(patch.read_bytes()) == profile['admission_fix']['patch_sha256'],
          'ADMISSION_PATCH_CHANGED_OR_MISSING')
    source = root / SITE / ADMISSION_SOURCE
    pins = profile['admission_fix']
    before, after = ('patched_source_sha256', 'baseline_source_sha256') if reverse else \
                    ('baseline_source_sha256', 'patched_source_sha256')
    check(digest(source.read_bytes()) == pins[before], 'ADMISSION_PATCH_INPUT_CHANGED')
    result = subprocess.run(['patch', '--batch', '--fuzz=0', *(['--reverse'] if reverse else []),
        '-p1', '--input', str(patch)], cwd=root / SITE, capture_output=True, text=True)
    check(result.returncode == 0 and result.stdout == 'patching file ' + ADMISSION_SOURCE + '\n'
          and result.stderr == '', 'ADMISSION_PATCH_NOT_ZERO_FUZZ_ZERO_OFFSET')
    check(digest(source.read_bytes()) == pins[after], 'ADMISSION_PATCH_OUTPUT_CHANGED')


def admission_inputs(profile, admission_fix=False, admission_patch=None):
    changed_sources(admission_fix)
    if admission_fix:
        check(profile['admission_fix']['default_enabled'] is False and
              profile['admission_fix']['source'] == ADMISSION_SOURCE,
              'ADMISSION_PROFILE_SCOPE_CHANGED')
        check(admission_patch is not None
              and digest(admission_patch.read_bytes()) == profile['admission_fix']['patch_sha256'],
              'ADMISSION_PATCH_CHANGED_OR_MISSING')
    else:
        check(admission_patch is None, 'ADMISSION_PATCH_WITH_OPTION_OFF')


def checkpoint_inputs(profile, checkpoint_grid_fix=False, checkpoint_patch=None):
    changed_sources(False, checkpoint_grid_fix)
    if checkpoint_grid_fix:
        selected = profile['checkpoint_grid_fix']
        check(selected['default_enabled'] is False and selected['source'] == CHECKPOINT_SOURCE,
              'CHECKPOINT_PROFILE_SCOPE_CHANGED')
        check(checkpoint_patch is not None and digest(checkpoint_patch.read_bytes()) == selected['patch_sha256'],
              'CHECKPOINT_PATCH_CHANGED_OR_MISSING')
    else:
        check(checkpoint_patch is None, 'CHECKPOINT_PATCH_WITH_OPTION_OFF')


def exact_checkpoint_patch(root, patch, profile, reverse=False):
    checkpoint_inputs(profile, True, patch)
    source = root / SITE / CHECKPOINT_SOURCE
    pins = profile['checkpoint_grid_fix']
    before, after = ('patched_source_sha256', 'baseline_source_sha256') if reverse else \
                    ('baseline_source_sha256', 'patched_source_sha256')
    check(digest(source.read_bytes()) == pins[before], 'CHECKPOINT_PATCH_INPUT_CHANGED')
    result = subprocess.run(['patch', '--batch', '--fuzz=0', *(['--reverse'] if reverse else []),
        '-p1', '--input', str(patch)], cwd=root / SITE, capture_output=True, text=True)
    check(result.returncode == 0 and result.stdout == 'patching file ' + CHECKPOINT_SOURCE + '\n'
          and result.stderr == '', 'CHECKPOINT_PATCH_NOT_ZERO_FUZZ_ZERO_OFFSET')
    check(digest(source.read_bytes()) == pins[after], 'CHECKPOINT_PATCH_OUTPUT_CHANGED')


def diagnostic_inputs(profile, cache_depth_diagnostic=False, diagnostic_patch=None):
    changed_sources(False, False, cache_depth_diagnostic)
    if cache_depth_diagnostic:
        selected = profile['cache_depth_diagnostic']
        check(selected['default_enabled'] is False and
              set(selected['baseline_sources_sha256']) == set(DIAGNOSTIC_SOURCES) and
              set(selected['patched_sources_sha256']) == set((*DIAGNOSTIC_SOURCES, DIAGNOSTIC_ADDED)),
              'DIAGNOSTIC_PROFILE_SCOPE_CHANGED')
        check(diagnostic_patch is not None and digest(diagnostic_patch.read_bytes()) == selected['patch_sha256'],
              'DIAGNOSTIC_PATCH_CHANGED_OR_MISSING')
    else:
        check(diagnostic_patch is None, 'DIAGNOSTIC_PATCH_WITH_OPTION_OFF')


def exact_diagnostic_patch(root, patch, profile, reverse=False):
    diagnostic_inputs(profile, True, patch)
    selected = profile['cache_depth_diagnostic']
    before, after = ('patched_sources_sha256', 'baseline_sources_sha256') if reverse else \
                    ('baseline_sources_sha256', 'patched_sources_sha256')
    for name, pin in selected[before].items():
        check(digest((root / SITE / name).read_bytes()) == pin, 'DIAGNOSTIC_PATCH_INPUT_CHANGED')
    if not reverse:
        check(not (root / SITE / DIAGNOSTIC_ADDED).exists(), 'DIAGNOSTIC_HELPER_ALREADY_PRESENT')
    result = subprocess.run(['patch', '--batch', '--fuzz=0', *(['--reverse'] if reverse else []),
        '-p1', '--input', str(patch)], cwd=root / SITE, capture_output=True, text=True)
    check(result.returncode == 0 and result.stdout == ''.join('patching file ' + name + '\n'
          for name in (DIAGNOSTIC_ADDED, *DIAGNOSTIC_SOURCES)) and result.stderr == '',
          'DIAGNOSTIC_PATCH_NOT_ZERO_FUZZ_ZERO_OFFSET')
    for name, pin in selected[after].items():
        check(digest((root / SITE / name).read_bytes()) == pin, 'DIAGNOSTIC_PATCH_OUTPUT_CHANGED')
    if reverse:
        check(not (root / SITE / DIAGNOSTIC_ADDED).exists(), 'DIAGNOSTIC_HELPER_NOT_REVERSED')


def wmma_inputs(profile, moe_wmma=False, wmma_patch=None):
    changed_sources(False, False, False, moe_wmma)
    if moe_wmma:
        selected = profile['moe_wmma']
        check(selected['default_enabled'] is False and
              set(selected['baseline_sources_sha256']) == set(WMMA_SOURCES) and
              set(selected['patched_sources_sha256']) == set((*WMMA_SOURCES, WMMA_ADDED)),
              'WMMA_PROFILE_SCOPE_CHANGED')
        check(wmma_patch is not None and digest(wmma_patch.read_bytes()) == selected['patch_sha256'],
              'WMMA_PATCH_CHANGED_OR_MISSING')
    else:
        check(wmma_patch is None, 'WMMA_PATCH_WITH_OPTION_OFF')


def exact_wmma_patch(root, patch, profile, reverse=False):
    wmma_inputs(profile, True, patch)
    selected = profile['moe_wmma']
    before, after = ('patched_sources_sha256', 'baseline_sources_sha256') if reverse else \
                    ('baseline_sources_sha256', 'patched_sources_sha256')
    for name, pin in selected[before].items():
        check(digest((root / SITE / name).read_bytes()) == pin, 'WMMA_PATCH_INPUT_CHANGED')
    if not reverse:
        check(not (root / SITE / WMMA_ADDED).exists(), 'WMMA_MODULE_ALREADY_PRESENT')
    result = subprocess.run(['patch', '--batch', '--fuzz=0', *(['--reverse'] if reverse else []),
        '-p1', '--input', str(patch)], cwd=root / SITE, capture_output=True, text=True)
    check(result.returncode == 0 and result.stdout == ''.join('patching file ' + name + '\n'
          for name in (WMMA_ADDED, *WMMA_SOURCES)) and result.stderr == '',
          'WMMA_PATCH_NOT_ZERO_FUZZ_ZERO_OFFSET')
    for name, pin in selected[after].items():
        check(digest((root / SITE / name).read_bytes()) == pin, 'WMMA_PATCH_OUTPUT_CHANGED')
    if reverse:
        check(not (root / SITE / WMMA_ADDED).exists(), 'WMMA_MODULE_NOT_REVERSED')


def mhc_inputs(profile, mhc_prefill=False, mhc_patch=None):
    changed_sources(False, False, False, False, mhc_prefill)
    if mhc_prefill:
        selected = profile['mhc_prefill']
        check(selected['default_enabled'] is False and selected['source'] == MHC_SOURCE,
              'MHC_PROFILE_SCOPE_CHANGED')
        check(mhc_patch is not None and digest(mhc_patch.read_bytes()) == selected['patch_sha256'],
              'MHC_PATCH_CHANGED_OR_MISSING')
    else:
        check(mhc_patch is None, 'MHC_PATCH_WITH_OPTION_OFF')


def exact_mhc_patch(root, patch, profile, reverse=False):
    mhc_inputs(profile, True, patch)
    source = root / SITE / MHC_SOURCE
    pins = profile['mhc_prefill']
    before, after = ('patched_source_sha256', 'baseline_source_sha256') if reverse else \
                    ('baseline_source_sha256', 'patched_source_sha256')
    check(digest(source.read_bytes()) == pins[before], 'MHC_PATCH_INPUT_CHANGED')
    result = subprocess.run(['patch', '--batch', '--fuzz=0', *(['--reverse'] if reverse else []),
        '-p1', '--input', str(patch)], cwd=root / SITE, capture_output=True, text=True)
    expected = 'patching file ' + MHC_SOURCE + '\n'
    check(result.returncode == 0 and result.stdout == expected and result.stderr == '',
          'MHC_PATCH_NOT_ZERO_FUZZ_ZERO_OFFSET')
    check(digest(source.read_bytes()) == pins[after], 'MHC_PATCH_OUTPUT_CHANGED')


def construct(base, candidate, patch, profile, admission_fix=False, admission_patch=None,
              checkpoint_grid_fix=False, checkpoint_patch=None,
              cache_depth_diagnostic=False, diagnostic_patch=None, moe_wmma=False, wmma_patch=None,
              mhc_prefill=False, mhc_patch=None):
    """Called by the Nix builder only. The installed store base is never modified."""
    baseline(base, profile, admission_fix, checkpoint_grid_fix, cache_depth_diagnostic, moe_wmma, mhc_prefill)
    admission_inputs(profile, admission_fix, admission_patch)
    checkpoint_inputs(profile, checkpoint_grid_fix, checkpoint_patch)
    diagnostic_inputs(profile, cache_depth_diagnostic, diagnostic_patch)
    wmma_inputs(profile, moe_wmma, wmma_patch)
    mhc_inputs(profile, mhc_prefill, mhc_patch)
    check(digest(patch.read_bytes()) == profile['patch_sha256'], 'PATCH_CHANGED')
    check(not candidate.exists(), 'CANDIDATE_EXISTS')
    shutil.copytree(base, candidate, symlinks=True)
    for directory in [candidate, *[p for p in candidate.rglob('*') if p.is_dir() and not p.is_symlink()]]:
        directory.chmod(directory.stat().st_mode | 0o200)
    for name in profile['wrappers']:
        target = candidate / name
        old = (base / name).read_bytes()
        target.chmod(target.stat().st_mode | 0o200)
        target.write_bytes(old.replace(str(base).encode(), str(candidate).encode()))
    for name in changed_sources(admission_fix, checkpoint_grid_fix, cache_depth_diagnostic, moe_wmma, mhc_prefill):
        path = candidate / SITE / name
        path.chmod(path.stat().st_mode | 0o200)
    exact_patch(candidate, patch)
    if admission_fix:
        exact_admission_patch(candidate, admission_patch, profile)
    if checkpoint_grid_fix:
        exact_checkpoint_patch(candidate, checkpoint_patch, profile)
    if cache_depth_diagnostic:
        exact_diagnostic_patch(candidate, diagnostic_patch, profile)
    if moe_wmma:
        exact_wmma_patch(candidate, wmma_patch, profile)
    if mhc_prefill:
        exact_mhc_patch(candidate, mhc_patch, profile)
    removed = profile['stale_hook_bytecode'] + (profile['admission_fix']['stale_bytecode'] if admission_fix else [])
    if checkpoint_grid_fix:
        removed += profile['checkpoint_grid_fix']['stale_bytecode']
    if cache_depth_diagnostic:
        removed += profile['cache_depth_diagnostic']['stale_bytecode']
    if moe_wmma:
        removed += profile['moe_wmma']['stale_bytecode']
    if mhc_prefill:
        removed += profile['mhc_prefill']['stale_bytecode']
    for name in removed:
        (candidate / name).unlink()
    return correspondence(base, candidate, profile, admission_fix, checkpoint_grid_fix, cache_depth_diagnostic, moe_wmma, mhc_prefill)


def correspondence(base, candidate, profile, admission_fix=False, checkpoint_grid_fix=False, cache_depth_diagnostic=False, moe_wmma=False, mhc_prefill=False):
    changed_sources(admission_fix, checkpoint_grid_fix, cache_depth_diagnostic, moe_wmma, mhc_prefill)
    old = baseline(base, profile, admission_fix, checkpoint_grid_fix, cache_depth_diagnostic, moe_wmma, mhc_prefill)
    new = inventory(candidate)
    removed = set(profile['stale_hook_bytecode'])
    if admission_fix:
        removed.update(profile['admission_fix']['stale_bytecode'])
    if checkpoint_grid_fix:
        removed.update(profile['checkpoint_grid_fix']['stale_bytecode'])
    if cache_depth_diagnostic:
        removed.update(profile['cache_depth_diagnostic']['stale_bytecode'])
    if moe_wmma:
        removed.update(profile['moe_wmma']['stale_bytecode'])
    if mhc_prefill:
        removed.update(profile['mhc_prefill']['stale_bytecode'])
    allowed_extra = RECEIPTS & new.keys()
    check(new.keys() - old.keys() == {SITE + '/' + name for name in added_sources(cache_depth_diagnostic, moe_wmma)} | allowed_extra,
          'UNEXPECTED_ADDED_PACKAGE_FILE')
    check(old.keys() - new.keys() == removed, 'UNEXPECTED_DELETED_PACKAGE_FILE')
    changed = {name for name in old.keys() & new.keys() if old[name] != new[name]}
    selected_sources = changed_sources(admission_fix, checkpoint_grid_fix, cache_depth_diagnostic, moe_wmma, mhc_prefill)
    expected = {SITE + '/' + name for name in selected_sources} | set(profile['wrappers'])
    check(changed == expected, 'UNEXPECTED_PACKAGE_BYTE_CHANGE')
    for name, pin in profile['patched_sources'].items():
        check(new[SITE + '/sglang/' + name]['sha256'] == pin, 'PATCHED_SOURCE_CHANGED')
    if admission_fix:
        check(new[SITE + '/' + ADMISSION_SOURCE]['sha256'] == profile['admission_fix']['patched_source_sha256'],
              'ADMISSION_PATCHED_SOURCE_CHANGED')
    if checkpoint_grid_fix:
        check(new[SITE + '/' + CHECKPOINT_SOURCE]['sha256'] == profile['checkpoint_grid_fix']['patched_source_sha256'],
              'CHECKPOINT_PATCHED_SOURCE_CHANGED')
    if cache_depth_diagnostic:
        for name, pin in profile['cache_depth_diagnostic']['patched_sources_sha256'].items():
            check(new[SITE + '/' + name]['sha256'] == pin, 'DIAGNOSTIC_PATCHED_SOURCE_CHANGED')
    if moe_wmma:
        for name, pin in profile['moe_wmma']['patched_sources_sha256'].items():
            check(new[SITE + '/' + name]['sha256'] == pin, 'WMMA_PATCHED_SOURCE_CHANGED')
    if mhc_prefill:
        check(new[SITE + '/' + MHC_SOURCE]['sha256'] == profile['mhc_prefill']['patched_source_sha256'],
              'MHC_PATCHED_SOURCE_CHANGED')
    for name in profile['wrappers']:
        raw = (base / name).read_bytes()
        check((candidate / name).read_bytes() == raw.replace(str(base).encode(), str(candidate).encode()),
              'WRAPPER_NOT_EXACT_SELF_PATH_REBASE')
        check(str(base).encode() not in (candidate / name).read_bytes(), 'OLD_MODULE_WRAPPER_REDIRECTION')
    python = [name for name in old if name.endswith('.py')]
    kernels = [name for name in old if '/kernels/' in name and not name.endswith('.pyc')]
    libraries = [name for name in old if name.endswith('.so')]
    check(all(old[name] == new[name] for name in python if name not in expected),
          'OTHER_MODEL_KERNEL_PYTHON_CHANGED')
    changed_kernels = {SITE + '/' + WMMA_SOURCES[0]} if moe_wmma else set()
    if mhc_prefill:
        changed_kernels.add(SITE + '/' + MHC_SOURCE)
    check(all(old[name] == new[name] for name in kernels + libraries if name not in changed_kernels),
          'KERNEL_OR_ELF_CHANGED')
    result = {'schema': 'GLM53_NSR2_FORCED_REFERENCE_PACKAGE_CORRESPONDENCE_V1',
        'status': 'PASS_EXACT_STORE_OVERLAY_SOURCE_AND_BYTE_CLOSURE',
        'baseline_runtime': str(base), 'candidate_runtime': str(candidate),
        'baseline_tree_sha256': profile['baseline_tree_sha256'],
        'candidate_tree_sha256': digest(canonical(new)),
        'baseline_files': len(old), 'candidate_files': len(new),
        'changed_python_files': sorted(SITE + '/' + name for name in selected_sources),
        'added_python_files': [SITE + '/' + name for name in added_sources(cache_depth_diagnostic, moe_wmma)],
        'other_python_files_byte_identical': len(python) - len(selected_sources),
        'kernel_source_files_byte_identical': len(kernels) - len(changed_kernels),
        'library_bytes_identical': {name: old[name]['sha256'] for name in libraries},
        'wrapper_rebase_only': {name: {'old_sha256': old[name]['sha256'],
            'new_sha256': new[name]['sha256'], **profile['wrappers'][name]} for name in profile['wrappers']},
        'removed_stale_hook_bytecode': sorted(removed),
        'unchanged_other_bytecode_retains_historical_co_filename': True,
        'additional_receipts': sorted(allowed_extra),
        'loaded_runtime_model_numerical_equivalence_assessed': False}
    if admission_fix:
        result['admission_fix'] = {'enabled': True, 'source': ADMISSION_SOURCE,
            'baseline_source_sha256': profile['admission_fix']['baseline_source_sha256'],
            'patched_source_sha256': profile['admission_fix']['patched_source_sha256'],
            'patch_sha256': profile['admission_fix']['patch_sha256']}
    if checkpoint_grid_fix:
        selected = profile['checkpoint_grid_fix']
        result['checkpoint_grid_fix'] = {'enabled': True, 'source': CHECKPOINT_SOURCE,
            'baseline_source_sha256': selected['baseline_source_sha256'],
            'patched_source_sha256': selected['patched_source_sha256'],
            'patch_sha256': selected['patch_sha256'],
            'original0039_intent_sha256': selected['original0039_intent_sha256']}
    if cache_depth_diagnostic:
        selected = profile['cache_depth_diagnostic']
        result['cache_depth_diagnostic'] = {'enabled': True, 'patch_sha256': selected['patch_sha256'],
            'baseline_sources_sha256': selected['baseline_sources_sha256'],
            'patched_sources_sha256': selected['patched_sources_sha256']}
    if moe_wmma:
        selected = profile['moe_wmma']
        result['moe_wmma'] = {'enabled': True, 'patch_sha256': selected['patch_sha256'],
            'baseline_sources_sha256': selected['baseline_sources_sha256'],
            'patched_sources_sha256': selected['patched_sources_sha256']}
    if mhc_prefill:
        selected = profile['mhc_prefill']
        result['mhc_prefill'] = {'enabled': True, 'source': MHC_SOURCE,
            'patch_sha256': selected['patch_sha256'],
            'baseline_source_sha256': selected['baseline_source_sha256'],
            'patched_source_sha256': selected['patched_source_sha256']}
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('baseline', 'construct', 'installed'))
    parser.add_argument('--baseline', type=Path, required=True)
    parser.add_argument('--profile', type=Path, required=True)
    parser.add_argument('--candidate', type=Path)
    parser.add_argument('--patch', type=Path)
    parser.add_argument('--admission-fix', action='store_true')
    parser.add_argument('--admission-patch', type=Path)
    parser.add_argument('--checkpoint-grid-fix', action='store_true')
    parser.add_argument('--checkpoint-grid-patch', type=Path)
    parser.add_argument('--cache-depth-diagnostic', action='store_true')
    parser.add_argument('--cache-depth-patch', type=Path)
    parser.add_argument('--moe-wmma', action='store_true')
    parser.add_argument('--moe-wmma-patch', type=Path)
    parser.add_argument('--mhc-prefill', action='store_true')
    parser.add_argument('--mhc-prefill-patch', type=Path)
    parser.add_argument('--out', type=Path)
    args = parser.parse_args()
    profile = json.loads(args.profile.read_bytes())
    admission_inputs(profile, args.admission_fix, args.admission_patch)
    checkpoint_inputs(profile, args.checkpoint_grid_fix, args.checkpoint_grid_patch)
    diagnostic_inputs(profile, args.cache_depth_diagnostic, args.cache_depth_patch)
    wmma_inputs(profile, args.moe_wmma, args.moe_wmma_patch)
    mhc_inputs(profile, args.mhc_prefill, args.mhc_prefill_patch)
    if args.mode == 'baseline':
        rows = baseline(args.baseline, profile, args.admission_fix, args.checkpoint_grid_fix, args.cache_depth_diagnostic, args.moe_wmma, args.mhc_prefill)
        result = {'status': 'PASS_BASELINE_BYTE_INVENTORY', 'files': len(rows),
                  'sha256': digest(canonical(rows))}
    else:
        check(args.candidate is not None, 'CANDIDATE_REQUIRED')
        result = construct(args.baseline, args.candidate, args.patch, profile, args.admission_fix, args.admission_patch,
                           args.checkpoint_grid_fix, args.checkpoint_grid_patch,
                           args.cache_depth_diagnostic, args.cache_depth_patch, args.moe_wmma, args.moe_wmma_patch,
                           args.mhc_prefill, args.mhc_prefill_patch) if args.mode == 'construct' \
            else correspondence(args.baseline, args.candidate, profile, args.admission_fix, args.checkpoint_grid_fix,
                                args.cache_depth_diagnostic, args.moe_wmma, args.mhc_prefill)
    data = json.dumps(result, sort_keys=True, indent=2, allow_nan=False) + '\n'
    if args.out:
        with args.out.open('x') as stream:
            stream.write(data)
    else:
        print(data, end='')


if __name__ == '__main__':
    main()
