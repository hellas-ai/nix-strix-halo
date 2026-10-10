"""Pinned MoE wrapper/import resolution audit: run with Python 3.13 -S -B.

Uses explicit PathFinder paths and SourceFileLoader.get_code, never executes a
package initializer, observer, PM4 bootstrap, .pth import or model function.
"""
import argparse
import ast
import hashlib
import importlib.machinery as machinery
import importlib.util as util
import json
import re
import struct
import sys
import types
from pathlib import Path

RUNTIME = Path('/nix/store/9dwlgp9bzb16p1xz0jp3bw3x59ya1v8z-sglang-rocm-gfx1151-moe-operands-0.5.20')
SERVE = Path('/nix/store/vibfqh6226242gcipjqr2jqzqn81xc39-glm53-serve/bin/glm53-serve')
PYTHON = Path('/nix/store/wj1f56qky4pmjc7l0r6b6l7whnnw7hp6-python3-3.13.15')
G = Path('/mnt/Home/src/nixos-config/artifacts/glm53-campaign')
RUN = G / 'runs/codex-moe-operand-capture-v1'
BUILD = RUN / 'src/build-result.json'
MODULES = ('sglang', 'sglang.srt.models.glm5_next',
           'sglang.srt.managers.glm53_moe_decode_operands',
           'sglang.srt.layers.moe.moe_runner.triton_utils.fused_moe',
           'sglang.kernels.ops.moe.fused_moe_triton_kernels')


def need(value, code):
    if not value:
        raise ValueError(code)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def exported_path(source, name):
    value = re.search(r'^\s*export ' + re.escape(name) + r'=(/nix/store/[^\s]+)$', source, re.M)
    need(value is not None, 'LITERAL_EXPORT_' + name)
    return Path(value[1])


def wrapper_chain(name):
    paths, row = [], RUNTIME / 'bin' / name
    while True:
        need(row not in paths and row.parent == RUNTIME / 'bin', 'WRAPPER_CHAIN')
        paths.append(row)
        text = row.read_text()
        if text.startswith('#!' + str(PYTHON / 'bin/python3.13')):
            break
        need('PYTHONPATH' not in text, 'WRAPPER_PYTHON_PATH_MUTATION')
        target = re.findall(r'^exec -a "\$0" "([^"\n]+)"\s+"\$@"\s*$', text, re.M)
        need(len(target) == 1, 'WRAPPER_EXEC_EDGE')
        row = Path(target[0])
    tree = ast.parse(text)
    calls = [n for n in ast.walk(tree) if isinstance(n, ast.Call)
             and isinstance(n.func, ast.Attribute) and n.func.attr == 'reduce']
    need(len(calls) == 2, 'LEAF_SITE_PREAMBLE')
    sites = ast.literal_eval(calls[0].args[1])
    need(ast.literal_eval(calls[1].args[1]) == sites, 'REPEATED_SITE_PREAMBLE_PARITY')
    need(type(sites) is list and len(sites) == 166 and sites[0] == str(RUNTIME / 'lib/python3.13/site-packages'), 'LEAF_SITE_INVENTORY')
    return paths, sites


def pth_inventory(directories):
    """Account for path lines without executing any .pth import line."""
    rows, additions = [], {}
    for directory in dict.fromkeys(directories):
        added = []
        for path in sorted(Path(directory).glob('*.pth')):
            lines = [line.strip() for line in path.read_text().splitlines()
                     if line.strip() and not line.startswith('#')]
            imports = [line for line in lines if line.startswith(('import ', 'import\t'))]
            plain = [line for line in lines if line not in imports]
            if imports:
                need(path.name == 'distutils-precedence.pth' and imports == [
                    "import os; var = 'SETUPTOOLS_USE_DISTUTILS'; enabled = os.environ.get(var, 'local') == 'local'; enabled and __import__('_distutils_hack').add_shim();"], 'UNKNOWN_PTH_IMPORT')
                hook = path.parent / '_distutils_hack/__init__.py'
                source = hook.read_text()
                need('def spec_for_sglang' not in source and
                     "method_name = 'spec_for_{fullname}'.format(**locals())" in source and
                     'method = getattr(self, method_name, lambda: None)' in source, 'DISTUTILS_HOOK_SCOPE')
                rows.append(dict(path=str(hook), sha256=sha(hook), role='DISTUTILS_META_FINDER_NO_SGLANG_HANDLER'))
            for value in plain:
                candidate = (path.parent / value).resolve()
                if candidate.exists():
                    added.append(str(candidate))
            rows.append(dict(path=str(path), sha256=sha(path), import_lines=len(imports), added_paths=added.copy()))
        additions[directory] = added
    return rows, additions


def append_sites(paths, directories, pth_additions):
    for directory in directories:
        for value in (directory, *pth_additions.get(directory, ())):
            value = str(Path(value).absolute())
            if value not in paths:
                paths.append(value)
    return paths


def resolve(name, paths):
    prefix, search, stubs = [], paths, []
    try:
        for part in name.split('.'):
            prefix.append(part)
            fullname = '.'.join(prefix)
            need(fullname not in sys.modules, 'PACKAGE_ALREADY_LOADED')
            spec = machinery.PathFinder.find_spec(fullname, search)
            need(spec is not None, 'MISSING_SPEC_' + name)
            search = spec.submodule_search_locations
            if search is not None:
                # NamespacePath needs a parent __path__; this temporary CPU
                # stub supplies only discovered paths, executing no initializer.
                stub = types.ModuleType(fullname)
                stub.__path__ = list(search)
                sys.modules[fullname] = stub
                stubs.append(fullname)
                search = stub.__path__
        need(spec.origin is not None, 'NON_FILE_FINAL_SPEC')
        return dict(path=spec.origin, sha256=sha(spec.origin))
    finally:
        for fullname in reversed(stubs):
            sys.modules.pop(fullname)


def code_names(code):
    result = set(code.co_names)
    for value in code.co_consts:
        if isinstance(value, type(code)):
            result.update(code_names(value))
    return result


def audit():
    need(sys.flags.no_site and sys.dont_write_bytecode and sys.version_info[:2] == (3, 13), 'USE_PINNED_PYTHON_313_S_B')
    need(Path(sys.base_prefix) == PYTHON, 'PINNED_INTERPRETER')
    before = set(sys.modules)
    build = json.loads(BUILD.read_bytes())
    need(build['status'] == 'PASS_CPU_PACKAGE_BUILD_AND_SOURCE_PINS' and
         build['runtime'] == str(RUNTIME) and build['launcher'] == str(SERVE.parent.parent) and
         build['launcher_script']['sha256'] == sha(SERVE), 'BUILD_BINDING')
    serve = SERVE.read_text()
    need(exported_path(serve, 'GLM_SGLANG_BIN') == RUNTIME / 'bin/sglang', 'SERVE_RUNTIME')
    node = Path(re.search(r'^exec bash (/nix/store/[^\s]+)', serve, re.M)[1])
    need('exec "${GLM_SGLANG_BIN:-sglang}" serve "${options[@]}" "$@"' in node.read_text()
         and 'PYTHONPATH' not in node.read_text(), 'NODE_FORWARDS_SELECTED_RUNTIME')
    bootstrap = Path(re.search(r'export PYTHONPATH=(/nix/store/[^$\s]+)', serve)[1])
    wheel_site = exported_path(serve, 'DS41_PM4_SITE')
    expected = json.loads((RUN / 'expected-env.json').read_bytes())
    rank_bootstrap = Path(expected['GLM_PM4_BOOTSTRAP'])
    rank = RUN / 'src/glm_rank.sh'
    need('unset LD_PRELOAD LD_LIBRARY_PATH PYTHONPATH ' in rank.read_text(), 'RANK_PATH_RESET')
    need('unset NIX_PYTHONPATH' not in rank.read_text(), 'UNEXPECTED_NIX_RESET_DELTA')
    chain, leaf_sites = wrapper_chain('sglang')
    py_chain, py_sites = wrapper_chain('sglang-python')
    need(py_sites == leaf_sites, 'PYTHON_SCRIPT_PATH_PARITY')
    base_site = PYTHON / 'lib/python3.13/site-packages'
    directories = [str(base_site), str(wheel_site), *leaf_sites]
    pths, additions = pth_inventory(directories)
    # Interpreter script/PYTHONPATH/default site entries precede the leaf's
    # site.addsitedir calls. PM4 calls Nix sitecustomize, then adds wheel_site.
    initial = [str(RUNTIME / 'bin'), str(bootstrap), str(rank_bootstrap), str(base_site)]
    clean = append_sites(initial.copy(), [str(wheel_site), *leaf_sites], additions)
    origins = {name: resolve(name, clean) for name in MODULES}
    need(all(Path(row['path']).is_relative_to(RUNTIME) for row in origins.values()), 'CLEAN_PATH_RUNTIME')
    for relative, pin in build['source_correspondence']['installed_source_pins'].items():
        need(sha(RUNTIME / 'lib/python3.13/site-packages/sglang' / relative) == pin, 'INSTALLED_SOURCE_PIN')
    # Actual conditional counterexample: Nix sitecustomize processes an
    # inherited old-runtime NIX_PYTHONPATH before the leaf adds new_runtime.
    old_site = str(Path(build['source_correspondence']['baseline']).parent)
    shadow = append_sites(initial.copy(), [old_site, str(wheel_site), *leaf_sites], additions)
    old_origin = resolve('sglang.srt.models.glm5_next', shadow)
    need(Path(old_origin['path']).is_relative_to(Path(old_site)) and
         machinery.PathFinder.find_spec('sglang.srt.managers.glm53_moe_decode_operands',
             [str(Path(old_site) / 'sglang/srt/managers')]) is None, 'NIX_SHADOW_NEGATIVE')
    model = Path(origins['sglang.srt.models.glm5_next']['path'])
    code = machinery.SourceFileLoader('sglang.srt.models.glm5_next', str(model)).get_code('sglang.srt.models.glm5_next')
    need('glm53_moe_decode_operands' in code_names(code), 'EFFECTIVE_CODE_HOOK')
    caches = []
    for path in sorted(model.parent.joinpath('__pycache__').glob('glm5_next.cpython-313*.pyc')):
        raw = path.read_bytes()
        need(raw[:4] == util.MAGIC_NUMBER, 'CACHE_MAGIC')
        flags = struct.unpack('<I', raw[4:8])[0]
        need(flags == 3 and raw[8:16] != util.source_hash(model.read_bytes()), 'EXPECTED_CHECKED_INVALID_CACHE')
        caches.append(dict(path=str(path), sha256=sha(path), flags=flags,
                           source_hash_matches=False, runtime_loader_recompiles_source=True))
    need(len(caches) == 2, 'CACHE_INVENTORY')
    used = [Path(__file__), BUILD, RUN / 'expected-env.json', rank, SERVE, node, *chain, *py_chain,
            base_site / 'sitecustomize.py', bootstrap / 'sitecustomize.py',
            rank_bootstrap / 'sitecustomize.py', PYTHON / 'lib/python3.13/site.py',
            PYTHON / 'lib/python3.13/multiprocessing/spawn.py',
            RUNTIME / 'lib/python3.13/site-packages/sglang/cli/serve.py']
    need(not any(name == root or name.startswith(root + '.') for name in set(sys.modules) - before
                 for root in ('sglang', 'torch', 'triton', 'rocm_sdk', 'ctypes')), 'FORBIDDEN_IMPORT')
    return dict(schema='GLM53_MOE_OBSERVER_IMPORT_RESOLUTION_CPU_V1', status='PASS_CLEAN_SOURCE_RESOLUTION_CAUSE_UNASSIGNED',
        runtime=str(RUNTIME), launcher=str(SERVE), wrapper_chain=[str(p) for p in chain],
        script_wrapper_chain=[str(p) for p in py_chain], leaf_site_count=len(leaf_sites),
        identical_site_preambles_per_leaf=2,
        leaf_sites_sha256=hashlib.sha256(json.dumps(leaf_sites, separators=(',', ':')).encode()).hexdigest(),
        site_directories_containing_sglang=[p for p in directories if (Path(p) / 'sglang').exists()],
        clean_resolution=origins, pth_inventory=pths, checked_model_caches=caches,
        effective_SourceFileLoader_code_contains_observer=True,
        source_pins={str(p): sha(p) for p in dict.fromkeys(used)},
        conditional_NIX_PYTHONPATH_negative=dict(path=old_origin['path'], sha256=old_origin['sha256'],
            old_package_has_observer=False, observed_in_model_process=False),
        saved_NIX_PYTHONPATH_attestation=False,
        interpretation='No stale-wrapper or checked-bytecode bypass on the clean source path. Inherited NIX_PYTHONPATH can shadow it; actual scheduler package/flag/context origin requires startup attestation.',
        next_attestation=['same_scheduler_PID_birth_boot', 'loaded_sglang_model_helper_realpaths_and_SHA256',
            'effective_model_callback_code_origin_hash', 'helper_ENABLED_and_plan_presence_bool_or_hash',
            'actual_NIX_PYTHONPATH_absence_or_hash_only_inventory', 'selected_layer_context_and_callback_entry_fixed_counts'],
        scope=dict(package_initializers_or_model_functions_executed=False, PM4_bootstrap_executed=False,
            pth_imports_executed=False, Torch_Triton_HIP_native_library_loaded=False,
            fleet_network_GPU_lease_service_actions=False, actual_serving_package_or_missing_capture_cause_proved=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path)
    args = parser.parse_args()
    report = audit()
    encoded = json.dumps(report, sort_keys=True, indent=2, allow_nan=False) + '\n'
    if args.out is None:
        print(encoded, end='')
    else:
        path = args.out
        need(path.is_absolute() and '..' not in path.parts and not path.exists() and
             not any(p.is_symlink() for p in (path, *path.parents)) and
             not path.resolve().is_relative_to(RUNTIME) and not path.resolve().is_relative_to(RUN), 'FRESH_OUTPUT')
        with path.open('x') as stream:
            stream.write(encoded)


if __name__ == '__main__':
    main()
