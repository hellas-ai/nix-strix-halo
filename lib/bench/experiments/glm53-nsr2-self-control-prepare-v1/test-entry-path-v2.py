#!/usr/bin/env python3
"""Actual fresh entrypoint path and label binding; CPU fake handles only."""
import argparse
import ast
import contextlib
import importlib.util
import io
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace as N
from unittest.mock import patch

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__); parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    spec = importlib.util.spec_from_file_location('nsr2_path_CPU', HERE / 'prepare.py')
    prepare = importlib.util.module_from_spec(spec); spec.loader.exec_module(prepare)
    calls = []
    def contract(path, bound=False):
        assert path == prepare.BINDING and path.parent == prepare.BUNDLE.parent
        calls.append(('contract', str(path), bound))
        return {'bindings': {'bundle_path': str(prepare.BUNDLE)}}
    fake = N(contract=contract, check=prepare.check,
             driver=lambda bundle, plan: N(main=lambda: calls.append(('driver', str(bundle)))))
    loader = N(exec_module=lambda module: None)
    import subprocess, urllib.request, fcntl
    def forbidden(*args, **kwargs):
        raise AssertionError('NETWORK_CHILD_LEASE_FORBIDDEN')
    with patch.object(subprocess, 'Popen', forbidden), patch.object(urllib.request, 'urlopen', forbidden), \
         patch.object(fcntl, 'flock', forbidden):
        for name in ('bridge-driver.py', 'bridge-outer.py'):
            source = prepare.entry_source(name)
            path = prepare.BUNDLE / 'src/lib/bench' / name
            with patch.object(importlib.util, 'spec_from_file_location', lambda *a: N(loader=loader)), \
                 patch.object(importlib.util, 'module_from_spec', lambda *a: fake), \
                 patch.object(sys, 'argv', [str(path)]), contextlib.redirect_stdout(io.StringIO()):
                scope = {'__file__': str(path), '__name__': 'CPU_entry'}
                exec(compile(source, str(path), 'exec'), scope)
                scope['main']()
        assert calls == [('contract', str(prepare.BINDING), True), ('driver', str(prepare.BUNDLE)),
                         ('contract', str(prepare.BINDING), False)]
        old_path = prepare.BUNDLE / 'src/lib/bench/bridge-outer.py'
        assert old_path.parents[3] / prepare.BINDING.name != prepare.BINDING
        assert old_path.parents[4] / prepare.BINDING.name == prepare.BINDING
        # Exact metadata-only delta in the source view; all other bytes retained.
        old = (prepare.REFERENCE / 'bridge-rebinding.py').read_text()
        fresh = prepare.rebinding_source()
        normalized = fresh.replace("G / 'codex/nsr2-normal-forced-bridge-v2'",
                                   "G / 'codex/nsr2-normal-forced-bridge-v1'")
        normalized = normalized.replace("'codex-nsr2-normal-forced-bridge-v2' if label is None",
                                        "'codex-nsr2-normal-forced-bridge-v1' if label is None")
        assert normalized == old
        module = N(__file__=str(prepare.BUNDLE / 'src/lib/bench/bridge-rebinding.py'))
        scope = {'__file__': module.__file__, '__name__': 'CPU_rebinding'}
        exec(compile(fresh, module.__file__, 'exec'), scope)
        plan = scope['contract'](prepare.REFERENCE / 'bridge-plan-unbound.json')
        outer = scope['outer_source'](plan)
        assert "G / 'codex/nsr2-normal-forced-bridge-v2'" in outer
        assert "'codex-nsr2-normal-forced-bridge-v2' if label is None" in outer
        prior = scope['view'](scope['outer_source'](plan), Path(module.__file__), 'CPU_outer')
        with tempfile.TemporaryDirectory(prefix='nsr2-entry-CPU-') as temporary:
            prior.G = Path(temporary)
            out, checks = prior.output_paths()
        assert out == prior.G / 'runs/codex-nsr2-normal-forced-bridge-v2'
        assert checks == out.with_name(out.name + '-root-checks')
        original_ast = ast.parse(old); actual_ast = ast.parse(fresh)
        for node in ast.walk(actual_ast):
            if isinstance(node, ast.Constant) and isinstance(node.value, str):
                node.value = node.value.replace('nsr2-normal-forced-bridge-v2', 'nsr2-normal-forced-bridge-v1')
        assert ast.dump(original_ast) == ast.dump(actual_ast)
        # A new package uses the same entrypoints and owned lifecycle. Resolve
        # its sibling binding and matched bundle/output paths independently.
        fresh_bundle = prepare.G / 'codex/nsr2-admission-bridge-cpu'
        fresh_binding = fresh_bundle.with_name(fresh_bundle.name + '-bindings.json')
        calls.clear()
        with patch.object(prepare, 'BUNDLE', fresh_bundle), patch.object(prepare, 'BINDING', fresh_binding):
            for name in ('bridge-driver.py', 'bridge-outer.py'):
                path = fresh_bundle / 'src/lib/bench' / name
                with patch.object(importlib.util, 'spec_from_file_location', lambda *a: N(loader=loader)), \
                     patch.object(importlib.util, 'module_from_spec', lambda *a: fake), \
                     patch.object(sys, 'argv', [str(path)]), contextlib.redirect_stdout(io.StringIO()):
                    entry = {'__file__': str(path), '__name__': 'CPU_fresh_entry'}
                    exec(compile(prepare.entry_source(name), str(path), 'exec'), entry)
                    entry['main']()
            assert calls == [('contract', str(fresh_binding), True), ('driver', str(fresh_bundle)),
                             ('contract', str(fresh_binding), False)]
            scope = {'__file__': str(fresh_bundle / 'src/lib/bench/bridge-rebinding.py'), '__name__': 'CPU_fresh_rebinding'}
            exec(compile(prepare.rebinding_source(), scope['__file__'], 'exec'), scope)
            fresh_outer = scope['view'](scope['outer_source'](plan), Path(scope['__file__']), 'CPU_fresh_outer')
            with tempfile.TemporaryDirectory(prefix='nsr2-fresh-entry-CPU-') as temporary:
                fresh_outer.G = Path(temporary)
                out, checks = fresh_outer.output_paths()
            assert out == fresh_outer.G / 'runs/codex-nsr2-admission-bridge-cpu'
            assert checks == out.with_name(out.name + '-root-checks')
    result = {'schema': 'GLM53_NSR2_FRESH_BRIDGE_PATH_CPU_V2',
              'status': 'PASS_ACTUAL_ENTRY_PATH_AND_MATCHED_NAMESPACE',
              'groups': ['actual driver and default outer bodies resolve sibling binding with fake handles',
                         'original path mistake reproduced; corrected path exact',
                         'exact two metadata substitutions and actual fresh outer output/checks paths',
                         'new package resolves its own sibling binding and matched bundle/output paths'],
              'source_sha256': {name: prepare.sha(HERE/name) for name in ('prepare.py','test-entry-path-v2.py')},
              'no_bundle_generation_or_child_lease_network_model_calls': True}
    with args.out.open('x') as stream:
        json.dump(result, stream, sort_keys=True, indent=2); stream.write('\n')
    print(json.dumps({'status': result['status'], 'sha256': prepare.sha(args.out)}))


if __name__ == '__main__':
    main()
