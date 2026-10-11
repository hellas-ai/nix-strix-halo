#!/usr/bin/env python3
"""Source-only nsr2 diagnostic rebase; default prints an unbound local plan."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
NSR2 = Path('/nix/store/nsr2b0ff9ddc2zsgkgj0pyrf8i4jmz68-sglang-rocm-gfx1151-0.5.20')
SOURCE = NSR2 / 'lib/python3.13/site-packages/sglang'
PATCH_SHA = '12902655f08310796b28583a1e1ac2f8c89cefbd5cb9da6aa9b3eb5db9646350'
TEST_SHA = 'c3e0dc61d3a898b88d42da6264e4d128e668a98b3b7eebc1945dcf1c1ea15597'
BASE = {
    'srt/layers/sampler.py': '7fbd8ee623b472d0b11a31854e123229fb984fd11ffdd87a7724c44a57178d92',
    'srt/sampling/sampling_batch_info.py': '67813f6b76a31768c8530904a0b58c987d21532751ba734c53099b0fee920b72',
    'srt/model_executor/model_runner.py': 'df38e26ace5deae708f2353b56962afab7f92fac35d1bd4f274b7d6d62356372',
}
CONTEXT = {
    'srt/sampling/sampling_params.py': '7295f275a1a286ae5a4414bcedd1d48a3a9824a0c2a5c915e091ed06b6f74730',
    'kernels/ops/moe/fused_moe_triton_kernels.py': '49b7240ac02e75fb2cd353615ea7400928f4e592d8c8d027f4b12206cdef1ef7',
    'srt/environ.py': '06e9fc8d2a3290bebc64b1567ba991735d4945078c5e6e6797e84bcfc26c7ac8',
    'srt/model_executor/forward_batch_info.py': '6da11b9fda45d2589e409de77707562b744be60a6092e5dc05cfd2db7ab41f6d',
    'srt/model_executor/runner/decode_cuda_graph_runner.py': '55892739b9c577ae43a60d5d31eac53f81e2b4aeca57ef5368b9c881117889d8',
}
ADDED = 'srt/sampling/glm53_forced_decode_reference.py'
PATCHED = {
    'srt/layers/sampler.py': '5ac36528a7de48a5796c376d3ee307e9ce1bb57d306eff70827f6fb169b58e5e',
    'srt/sampling/sampling_batch_info.py': '0818cb0896222bd062f1f227eebc83ec1fcb0c00f188469e4a7a620309130d3d',
    'srt/model_executor/model_runner.py': '60f0b1a1f85f76d2d1fb1ef5e6ae179f4a62c08da94e75f110b7bfc41a9eda54',
    ADDED: 'd7c98eef773093a5f97175b0523d24cd7687dfa28c5c903c92cd9fa084b4d8d5',
}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def check(value, code):
    if not value:
        raise ValueError(code)


def contract(source=SOURCE):
    check(sha(HERE / 'assets/0061.patch') == PATCH_SHA, 'PATCH_CHANGED')
    check(sha(HERE / 'assets/reviewed-test.py') == TEST_SHA, 'REVIEWED_TEST_CHANGED')
    check(not (source / ADDED).exists(), 'BASELINE_ALREADY_HAS_REFERENCE')
    for name, pin in {**BASE, **CONTEXT}.items():
        check(sha(source / name) == pin, 'WRONG_NSR2_SOURCE:' + name)
    return {name: {'path': str(source / name), 'sha256': pin}
            for name, pin in {**BASE, **CONTEXT}.items()}


def rebase(source, scratch):
    """Only temporary local source mutation; caller owns the scratch directory."""
    contract(source)
    target = scratch / 'sglang'
    for name in BASE:
        path = target / name
        path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source / name, path)
    result = subprocess.run(['patch', '--batch', '--fuzz=0', '-p1', '--input',
                             str(HERE / 'assets/0061.patch')], cwd=scratch,
                            capture_output=True, text=True, check=False)
    expected = ''.join('patching file sglang/' + name + '\n'
                       for name in (ADDED, 'srt/sampling/sampling_batch_info.py',
                                    'srt/model_executor/model_runner.py', 'srt/layers/sampler.py'))
    check(result.returncode == 0 and result.stdout == expected and result.stderr == '',
          'PATCH_NOT_EXACT_ZERO_FUZZ_OFFSET')
    expected_files = set(BASE) | {ADDED}
    check({str(p.relative_to(target)) for p in target.rglob('*') if p.is_file()}
          == expected_files, 'PATCH_FILE_CLOSURE')
    pins = {name: sha(target / name) for name in sorted(expected_files)}
    check(pins == PATCHED, 'EXACT_PATCHED_SOURCE_MISMATCH')
    # This checks whole source bytes, not merely a selected AST region.
    reverse = scratch / 'reverse'
    shutil.copytree(target, reverse / 'sglang')
    undo = subprocess.run(['patch', '--batch', '--fuzz=0', '--reverse', '-p1', '--input',
                           str(HERE / 'assets/0061.patch')], cwd=reverse,
                          capture_output=True, text=True, check=False)
    check(undo.returncode == 0 and undo.stdout == expected and undo.stderr == '',
          'REVERSE_NOT_EXACT_ZERO_FUZZ_OFFSET')
    check(not (reverse / 'sglang' / ADDED).exists(), 'REVERSE_RETAINED_HELPER')
    for name, pin in BASE.items():
        check(sha(reverse / 'sglang' / name) == pin, 'REVERSE_BASELINE_CHANGED')
    return target, pins


def plan():
    return dict(schema='GLM53_NSR2_FORCED_REFERENCE_SOURCE_PLAN_V1',
        status='SOURCE_ONLY_DIAGNOSTIC_REBASE_NOT_RUNNABLE', baseline_runtime=str(NSR2),
        source_pins=contract(), patch_sha256=PATCH_SHA, reviewed_CPU_test_sha256=TEST_SHA,
        expected_patched_source_sha256=PATCHED,
        added_source=ADDED, changed_source=list(BASE),
        all_other_package_sources_kernels_and_library_changes_allowed=False,
        bindings=dict.fromkeys(('diagnostic_runtime', 'diagnostic_launcher', 'full_package_correspondence',
            'build_installed_CPU_receipt', 'stage_receipt', 'same_runtime_normal_and_forced_control',
            'production_ordinary_and_common_OFF_compatibility', 'whole_owned_arm_and_health_manifest')),
        numerical=dict(score_outputs=320, positive_score_positions=310, full_outputs=24,
            positive_full_positions=18, full_vector_points=12, positions=[1, 3], vocabulary=154880,
            maximum_floor=.002, mean_floor=.0005, maximum_cap=.02, mean_cap=.005,
            historical_bridge_errors_cannot_widen_limits=True,
            first_EXTEND_output_is_diagnostic=True, suffix_prefill_reference_allowed=False),
        ordinary_sampling=dict(temperature=1, top_p=.95, top_k='ALL', seed=None,
            forced_custom_key=None, greedy_controls_separate=True),
        reference=dict(flag='SGLANG_GLM53_FORCE_DECODE_REFERENCE', default='0',
            numerical_stages_flag='1 throughout; ordinary no-key then prescribed-key',
            ordinary_RNG_runs_before_forced_commit=True, flag0_equivalence='UNASSESSED'),
        quality_order=['Untouched nsr2 ordinary collection sealed before any reference',
            'nsr2 diagnostic same-runtime normal -> two actual forced DECODE passes; preserve baseline failure',
            'Replay production sealed IDs on qualified common OFF at exactly matched prefixes and cache/prefill geometry',
            'Only after compatibility, paired common OFF/ON DECODE control plus real C3 physicalM4 padding',
            'Only after numerical gates, bounded ordinary sampling-law and natural-EOS/tool/OMP checks'],
        fleet_GPU_build_lease_or_runtime_execution=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path)
    args = parser.parse_args()
    value = plan()
    if args.out:
        with args.out.open('x') as stream:
            json.dump(value, stream, sort_keys=True, indent=2, allow_nan=False)
            stream.write('\n')
    else:
        print(json.dumps(value, sort_keys=True, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
