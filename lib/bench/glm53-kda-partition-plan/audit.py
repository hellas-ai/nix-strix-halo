#!/usr/bin/env python3
"""Pin local KDA sources and exercise the actual admission method on CPU only."""
import argparse
import ast
from dataclasses import dataclass
from enum import Enum, auto
import hashlib
import json
import math
from pathlib import Path
from types import SimpleNamespace as NS

R = Path('/nix/store/zm7d3v2fi4wn4xswc0b5pxsj8wy896gx-sglang-rocm-gfx1151-0.5.20/lib/python3.13/site-packages/sglang')
F = Path('/mnt/Home/src/nixos-config/artifacts/glm53-campaign/prefill/codex/safe-gate-fixture-v4')
F_SHA = 'e4201d9f5f2f9c82f388568797045c4c672dba397cb4af3b35da34ef7d4b7399'
EXTRA = ('srt/managers/schedule_policy.py', 'srt/managers/scheduler.py', 'srt/runtime_context.py',
         'srt/arg_groups/overrides.py', 'srt/arg_groups/fields/exec_.py')


def sha(path): return hashlib.sha256(path.read_bytes()).hexdigest()


def fresh_output(path):
    """Reject writes to frozen inputs and symlink traversal before any mutation."""
    requested = Path(path).absolute()
    if any(p.is_symlink() for p in (requested, *requested.parents)):
        raise ValueError('Audit output must not use a symlink')
    if requested.exists():
        raise FileExistsError('Audit output must be fresh')
    resolved = requested.resolve()
    if any(resolved.is_relative_to(root.resolve()) for root in (R, F)):
        raise ValueError('Audit output is inside a protected input tree')
    return resolved


def create_output(path, value):
    path = fresh_output(path)
    encoded = json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + '\n'
    path.parent.mkdir(parents=True, exist_ok=True)
    # O_CREAT|O_EXCL also refuses a last-component symlink/racing file. Recheck
    # ancestors after mkdir so existing symlinks cannot be traversed silently.
    path = fresh_output(path)
    with path.open('x') as file:
        file.write(encoded)
    return path


def actual_admission():
    tree = ast.parse((R / EXTRA[0]).read_text())
    classes = [n for n in tree.body if isinstance(n, ast.ClassDef)
               and n.name in ('AddReqResult', '_PrefillAdmission')]
    adder = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == 'PrefillAdder')
    method = next(n for n in adder.body if isinstance(n, ast.FunctionDef) and n.name == '_select_prefill_admission')
    module = ast.Module(body=[ast.ImportFrom(module='__future__', names=[ast.alias(name='annotations')], level=0),
                             *classes, method], type_ignores=[])
    namespace = dict(__name__=__name__, dataclass=dataclass, Enum=Enum, auto=auto, CLIP_MAX_NEW_TOKENS=4096)
    exec(compile(ast.fix_missing_locations(module), str(R / EXTRA[0]), 'exec'), namespace)
    return namespace['_select_prefill_admission'], namespace['AddReqResult'], method.lineno


def admission_receipt():
    method, verdict, line = actual_admission()
    rows = []
    for page in (128, 1024):
        for suffix, budget in ((797, 1024), (716, 1024), (612, 1024), (72, 1024), (716, 227)):
            prefix = 1024
            req = NS(prefix_indices=range(prefix), full_untruncated_fill_ids=range(prefix + suffix),
                     sampling_params=NS(max_new_tokens=1))
            self = NS(rem_total_tokens=100000, exact_chunk_fill=False, rem_chunk_tokens=budget,
                      is_hybrid_swa=False, can_run_list=[], rem_input_tokens=100000, dllm_config=None,
                      page_size=page, ceil_paged_tokens=lambda x, p=page: math.ceil(x / p) * p,
                      _merge_tail=lambda *_: False, _check_prefill_tile_budget=lambda _: None)
            got = method(self, req, total_tokens=3000, host_hit_length=0, swa_host_hit_length=0, truncation_align_size=4)
            if isinstance(got, verdict):
                assert page == 1024 and suffix == 716 and budget == 227 and got is verdict.OTHER
                result = {'verdict': got.name}
            else:
                expected = 128 if (suffix, budget) == (716, 227) else suffix
                assert got.extend_len == expected and got.prefix_len == prefix
                assert got.is_chunked is ((suffix, budget) == (716, 227))
                result = {'extend_len': got.extend_len, 'is_chunked': got.is_chunked}
            rows.append(dict(page_size_assumption=page, remaining_budget=budget, suffix_length=suffix, **result))
    return {'actual_method_line': line, 'cases': rows, 'case_count': len(rows),
            'scope': 'Actual installed method with bounded fake budgets/requests; page assumptions are not deployed attestation.'}


def reference_receipt():
    tree = ast.parse((F / 'remote-helper.py').read_text())
    fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'fp64_delta_step')
    namespace = {'math': math}
    exec(compile(ast.Module(body=[fn], type_ignores=[]), str(F / 'remote-helper.py'), 'exec'), namespace)
    step = namespace['fp64_delta_step']
    tokens = [( [math.sin(t + k) for k in range(3)], [math.cos(t + k) for k in range(3)],
               [math.sin(t), math.cos(t)], [0., -1., 1.], 0.) for t in range(192)]
    initial = [[3., -1., 2.], [-4., 2., 1.]]  # Nonsquare state[V,K].
    def run(parts):
        state = initial; outputs = []; pos = 0
        for size in parts:
            for q, k, v, a, beta in tokens[pos:pos + size]:
                state, output = step(state, q, k, v, a, beta, 0., [0., 0., 0.])
                outputs.append(output)
            pos += size
        assert pos == len(tokens)
        return state, outputs
    expected = run((192,))
    parts = ((128, 64), (64, 128), (65, 127), (68, 124))
    assert all(run(p) == expected for p in parts)
    return {'frozen_reference_line': fn.lineno, 'reference_source_sha256': sha(F / 'remote-helper.py'),
            'partition_oracle_cases': [list(p) for p in parts], 'FP64_sequential_partition_carry_exact': True,
            'scope': 'Oracle scheduling/axis control only; no GPU arithmetic or deployed partition claim.'}


def selector_receipt():
    """Execute only the installed selector assignments with declared fake shapes."""
    name = 'kernels/ops/attention/fla/kda.py'
    tree = ast.parse((R / name).read_text())
    original = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'chunk_kda_fwd')
    wanted = ('chunk_size', '_NT_pr', '_H_pr', '_B', '_small_grid')
    selected = [n for n in original.body if isinstance(n, ast.Assign)
                and any(isinstance(t, ast.Name) and t.id in wanted for t in n.targets)]
    assert tuple(n.targets[0].id for n in selected) == wanted
    fn = ast.parse('def selector(q, cu_seqlens, chunk_indices):\n    pass\n').body[0]
    fn.body = [*selected, ast.Return(value=ast.Name(id='_small_grid', ctx=ast.Load()))]
    namespace = {'triton': NS(cdiv=lambda a, b: math.ceil(a / b))}
    exec(compile(ast.fix_missing_locations(ast.Module(body=[fn], type_ignores=[])), str(R / name), 'exec'), namespace)
    rows = []
    cases = [(n,) for n in (797, 716, 612, 72)]
    cases += [(797, 192), (797, 193), (716, 256), (716, 257),
              (612, 384), (612, 385), (72, 895), (72, 896), (72, 897)]
    cases += [(192,) * 4, (128,) * 4, (64,) * 4, (65,) * 4, (127,) * 4]
    for lengths in cases:
        chunks = sum(math.ceil(n / 64) for n in lengths)
        q = NS(shape=(1, sum(lengths), 16, 128))
        result = namespace['selector'](q, object(), NS(shape=(chunks, 2)))
        assert result is (chunks <= 16)
        rows.append(dict(sequence_lengths=list(lengths), physical_batch_dimension=1,
                         aggregate_tokens=sum(lengths), rank_heads=16,
                         declared_chunk_index_rows=chunks, selector_CTAs=chunks * 16,
                         fuse_diagonal=result, fuse_recompute=result))
    assert rows[-6]['sequence_lengths'] == [72, 897] and not rows[-6]['fuse_diagonal']
    return {'actual_selector_assignment_lines': {n.targets[0].id: n.lineno for n in selected},
            'case_count': len(rows), 'cases': rows,
            'scope': 'Actual installed selector; chunk-index row counts and input shapes are synthetic declared assumptions, not observed live dispatch.'}


def main():
    p = argparse.ArgumentParser(description=__doc__); p.add_argument('--out', type=Path, required=True); a = p.parse_args()
    output = fresh_output(a.out)
    assert sha(F / 'manifest.json') == F_SHA
    manifest = json.loads((F / 'manifest.json').read_bytes())
    for name, digest in manifest['files'].items(): assert sha(F / name) == digest
    plan = json.loads((F / 'plan.json').read_bytes())
    matches = {name: sha(R / name) == pin['sha256'] for name, pin in plan['source_inventory'].items()}
    assert all(matches.values()) and len(matches) == 20
    files = {name: sha(R / name) for name in (*plan['source_inventory'], *EXTRA)}
    receipts = {'status': 'SOURCE_ONLY_SYNTHETIC_PARTITION_PROPOSAL', 'safe_v4_manifest_sha256': F_SHA,
        'auditor_source_sha256': sha(Path(__file__)),
        'output_policy': {'fresh_exclusive_creation': True, 'symlinks_rejected': True,
                          'protected_input_trees': [str(R.resolve()), str(F.resolve())]},
        'safe_v4_files_verified': len(manifest['files']), 'all_20_safe_v4_source_pins_match_current_zm7': matches,
        'runtime_source_root': str(R), 'current_source_pins': files, 'admission_CPU': admission_receipt(),
        'reference_CPU': reference_receipt(), 'selector_CPU': selector_receipt(),
        'kernel_chunk_tokens': 64, 'small_grid_CTA_limit': 256,
        'rank_heads': 16, 'key_dim': 128, 'value_dim': 128, 'sequence_schedule_budget': 1024,
        'state_dtype': 'FP32', 'QKV_and_output_dtype': 'BF16', 'safe_lower_bound': -5.,
        'deployed_page_or_track_interval_attested': False, 'kernel_or_model_cause_assigned': False,
        'live_or_GPU_execution': False, 'frozen_existing_fixture_mutated': False}
    output = create_output(output, receipts)
    print(json.dumps({'status': receipts['status'], 'report_sha256': sha(a.out),
                      'actual_admission_cases': 10, 'actual_selector_cases': 18,
                      'FP64_oracle_partition_cases': 4}))


if __name__ == '__main__': main()
