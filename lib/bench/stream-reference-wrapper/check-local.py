#!/usr/bin/env python3
"""One focused stream CLI/reference/reuse/report check; no prepare, GPU or fleet calls."""
import argparse
import ast
import contextlib
import copy
import hashlib
import importlib.util
import io
import json
from pathlib import Path
import sys
import tempfile

sys.dont_write_bytecode = True
ROOT = Path(__file__).parent
SOURCE = ROOT.parent / 'glm53-stream-only.py'
ORIGIN = Path('/mnt/Home/src/nixos-config/artifacts/glm53-campaign/codex/bf16-layout-fixture-v1')


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m); return m


def rejects(job):
    try: job()
    except (ValueError, RuntimeError, AssertionError, KeyError): return
    raise AssertionError('Negative control was accepted')


def main():
    s = load('stream_check_source', SOURCE); v = load('stream_check_validator', ROOT / 'supervisor.py')
    args = argparse.Namespace(array_mib=256, read_mib=512, repetitions=20, variants=3)
    plan = s.source_plan(args); cpu = s.cpu_reference(plan); refs = cpu['references']
    assert cpu['GPU_initialized'] is False and cpu['native_status'] == 'NOT_RUN'
    assert [r['alternating_tile_checksums'] for r in refs] == [[.5, -1.5], [-1.25, 1.0], [1.25, -.75]]
    default = io.StringIO()
    with contextlib.redirect_stdout(default): assert s.main([]) == 0
    assert json.loads(default.getvalue())['status'] == 'LOCAL_PLAN_ONLY'
    assert not {'torch', 'triton'} & set(sys.modules)

    # Execute the actual inherited guardian argv expression, then the real helper
    # parser/plan guard. Only the final GPU run body is stubbed; no guardian runs.
    tree = ast.parse((ROOT / 'remote-guardian.py').read_text())
    guard = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'guard')
    call = next(
        n.value for n in ast.walk(guard) if isinstance(n, ast.Assign) and any(
            isinstance(t, ast.Name) and t.id == 'argv' for t in n.targets))
    invoked = []
    with tempfile.TemporaryDirectory(prefix='stream-cli-cpu-') as directory:
        out = Path(directory); (out / 'fixture').mkdir()
        (out / 'fixture/plan.json').write_text(json.dumps(plan))
        argv = eval(compile(ast.Expression(call), '<actual BF16 guardian argv>', 'eval'), {'RUNTIME': s.RUNTIME, 'out': out})
        assert argv[:3] == [s.RUNTIME + '/bin/sglang-python', str(out / 'fixture/remote-helper.py'), 'run']
        original = s.run
        try:
            s.run = lambda a, p: invoked.append((a.out, p))
            assert s.main(argv[2:]) == 0 and invoked == [(out / 'gpu.json', plan)]
            rejects(lambda: s.main([a for a in argv[2:] if a != '--campaign-lock-held']))
            bad = dict(plan, remote_helper_sha256='0' * 64)
            (out / 'fixture/plan.json').write_text(json.dumps(bad))
            rejects(lambda: s.main(argv[2:]))
        finally: s.run = original

    # Synthetic validator test data is never archived as native evidence.
    report = dict(plan, status='COMPLETE_USEFUL_STREAM_REFERENCE', device_arch='gfx1151',
                  torch='TEST_ONLY', hip='TEST_ONLY', host='TEST_ONLY', samples=[],
                  peak_allocated_bytes=900000000, peak_reserved_bytes=950000000,
                  startup_allocated_bytes=0, startup_reserved_bytes=0)
    for variant in range(3):
        for kind in ('read_read_write', 'read_heavy'):
            add = kind == 'read_read_write'; n = plan['array_bytes'] // 4
            count = 16384 + len(range(16384, n, 65536)) + 1 if add else plan['read_bytes'] // 4 // 8192
            useful = 3 * plan['array_bytes'] if add else plan['read_bytes'] + 4 * count
            times = [1 + .001 * i for i in range(20)]; median = v.statistics.median(times)
            row = dict(kind=kind, variant=variant, counted_useful_bytes=useful, checked_output_elements=count,
                       input_pattern_sha256=refs[variant]['add_input_sha256' if add else 'read_input_sha256'],
                       output_exact=True, exact_validation_passes=2, raw_event_ms=times, median_ms=median,
                       useful_GB_s=useful / (median * 1e6))
            if not add: row.update(source_read_bytes=plan['read_bytes'], checksum_write_bytes=count * 4,
                                   alternating_tile_checksums=refs[variant]['alternating_tile_checksums'])
            report['samples'].append(row)
    h = argparse.Namespace(need=lambda value, label: value or (_ for _ in ()).throw(ValueError(label)))
    assert v.validate_report(h, report, plan, refs)['raw_times'] == 120
    for edit in (lambda r: r['samples'][0]['raw_event_ms'].pop(),
                 lambda r: r['samples'][0]['raw_event_ms'].__setitem__(0, float('nan')),
                 lambda r: r['samples'][0].__setitem__('output_exact', False),
                 lambda r: r['samples'][0].__setitem__('input_pattern_sha256', refs[1]['add_input_sha256']),
                 lambda r: r.__setitem__('peak_reserved_bytes', 1 << 30),
                 lambda r: r.__setitem__('peak_allocated_bytes', 1 << 30),
                 lambda r: r['samples'][0].__setitem__('median_ms', .1),
                 lambda r: r['samples'].__setitem__(0, copy.deepcopy(r['samples'][1]))):
        bad = copy.deepcopy(report); edit(bad); rejects(lambda: v.validate_report(h, bad, plan, refs))

    def functions(path):
        return {n.name: ast.get_source_segment(path.read_text(), n) for n in ast.parse(path.read_text()).body
                if isinstance(n, (ast.FunctionDef, ast.ClassDef))}
    before = functions(ORIGIN / 'parent-arm.py'); after = functions(ROOT / 'parent-arm.py')
    assert before.keys() == after.keys()
    changed = [name for name in before if before[name] != after[name]]
    assert changed == ['verify_manifest', 'main']
    assert (ROOT / 'remote-guardian.py').read_bytes() == (ORIGIN / 'remote-guardian.py').read_bytes()
    parent = ast.parse((ROOT / 'parent-arm.py').read_text())
    pm = next(n for n in parent.body if isinstance(n, ast.FunctionDef) and n.name == 'main')
    remote = [n for n in ast.walk(pm) if isinstance(n, ast.List) and n.elts and isinstance(n.elts[0], ast.Starred)
              and isinstance(n.elts[0].value, ast.Name) and n.elts[0].value.id == 'SSH']
    assert len(remote) == 4 and all(ast.unparse(n.elts[1]) == 'args.host' for n in remote)
    assert len(s.inputs(0)[0]) == 16384 and cpu['configuration']['maximum_primary_live_payload_bytes'] < 1 << 30
    assert not {'torch', 'triton'} & set(sys.modules)
    for path in (SOURCE, ROOT / 'parent-arm.py', ROOT / 'remote-guardian.py', ROOT / 'supervisor.py'):
        compile(path.read_text(), str(path), 'exec')
    print(json.dumps(dict(status='PASS_LOCAL_STREAM_CLI_REFERENCE_REUSE_VALIDATOR',
        source_sha256=hashlib.sha256(SOURCE.read_bytes()).hexdigest(),
        parent_sha256=hashlib.sha256((ROOT / 'parent-arm.py').read_bytes()).hexdigest(),
        supervisor_sha256=hashlib.sha256((ROOT / 'supervisor.py').read_bytes()).hexdigest(),
        guardian_sha256=s.GUARDIAN_SHA, parent_functions_byte_identical=sorted(set(before) - set(changed)),
        permitted_parent_function_changes=changed, actual_guardian_cli_parse=True,
        three_CPU_references=refs, validator_negative_controls=8, test_report_is_synthetic=True,
        prepare_staging_or_live_calls=False, GPU_initialized=False, native_qualification='NOT_RUN'), indent=2))


if __name__ == '__main__': main()
