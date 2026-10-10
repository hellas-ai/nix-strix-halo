#!/usr/bin/env python3
"""Counter-free stream reference; local plan by default, --run for an owned GPU slot.

Useful array bytes and HIP-event elapsed are reported, never physical DRAM bytes.
This process's peak Torch allocated AND reserved memory must remain below 1 GiB.
"""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import socket
import statistics
import sys

sys.dont_write_bytecode = True

LIMIT = 1024**3
TILE = 8192
PATTERN = 2 * TILE
RUNTIME = '/nix/store/ixij0z28hx9j656rk2vw6l71aj4hi94d-sglang-rocm-gfx1151-0.5.20'
GUARDIAN_SHA = 'aafb91568ee50c9eeb85e084f64187c595a4c6b02353b526c75d13ec30c7f549'


def inputs(variant):
    # Exact binary fractions, changing both values and positions between variants.
    a = [((i * 13 + variant * 7) % 17 - 8) / 8 for i in range(PATTERN)]
    b = [((i * 11 + variant * 5) % 19 - 9) / 8 for i in range(PATTERN)]
    return a, b


def checked(actual, expected):
    if len(actual) != len(expected) or any(not math.isfinite(x) or x != y
                                          for x, y in zip(actual, expected)):
        raise ValueError('STREAM_OUTPUT_OR_SENTINEL_CHECK_FAILED')


def configuration(args):
    if not (1 <= args.repetitions <= 100 and 1 <= args.variants <= 4):
        raise ValueError('BOUNDED_SAMPLES_REQUIRED')
    if args.array_mib not in (64, 128, 256) or args.read_mib not in (128, 256, 512):
        raise ValueError('BOUNDED_STREAM_GEOMETRY_REQUIRED')
    return dict(schema='GLM53_STREAM_REFERENCE_V1', array_bytes=args.array_mib * 1024**2,
                read_bytes=args.read_mib * 1024**2, variants=args.variants,
                repetitions=args.repetitions, warmups=5, tile_elements=TILE,
                input_pattern_elements=PATTERN,
                torch_memory_limit_exclusive_bytes=LIMIT,
                expected_add_payload_bytes=3 * args.array_mib * 1024**2,
                expected_read_payload_bytes=args.read_mib * 1024**2,
                maximum_primary_live_payload_bytes=3 * args.array_mib * 1024**2,
                source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())


def source_plan(args):
    return dict(configuration(args), runtime=RUNTIME,
                remote_helper_sha256=configuration(args)['source_sha256'],
                bounds=dict(fixture_seconds=600, guardian_seconds=630,
                            max_allocated_bytes_exclusive=LIMIT,
                            max_reserved_bytes_exclusive=LIMIT),
                model_requests=False, hardware_counters=False)


def cpu_reference(plan):
    rows = []
    for variant in range(plan['variants']):
        a, b = inputs(variant)
        # Every input and every reduction partial is an exactly represented
        # integer multiple of 1/8. This bound covers any FP32 sum association.
        if any(x * 8 != int(x * 8) for x in a + b) or TILE * max(abs(x * 8) for x in a) >= 2**24:
            raise ValueError('REFERENCE_EXACTNESS_PROOF_FAILED')
        sums = [math.fsum(a[:TILE]), math.fsum(a[TILE:])]
        if not all(math.isfinite(x) and x != 0 for x in sums) or sums[0] == sums[1]:
            raise ValueError('DISTINCT_NONZERO_CHECKSUMS_REQUIRED')
        rows.append(dict(variant=variant, add_input_sha256=hashlib.sha256(json.dumps([a, b]).encode()).hexdigest(),
                         read_input_sha256=hashlib.sha256(json.dumps(a).encode()).hexdigest(),
                         alternating_tile_checksums=sums))
    return dict(status='CPU_SOURCE_AND_REFERENCE_PASS', GPU_initialized=False,
                source_sha256=plan['source_sha256'], configuration=plan,
                references=rows, native_status='NOT_RUN',
                scope='Exact CPU binary-fraction references and bounds; GPU correctness, timings and measured memory unqualified')


def fresh_json(path, value):
    with path.open('x') as stream:
        json.dump(value, stream, indent=2, allow_nan=False); stream.write('\n')
        stream.flush(); os.fsync(stream.fileno())


def prepare(args, plan):
    """Root may create the fresh five-source fixture after source review."""
    if (args.array_mib, args.read_mib, args.repetitions, args.variants) != (256, 512, 20, 3):
        raise ValueError('FIXED_SIX_GROUP_STREAM_FIXTURE_REQUIRED')
    out = args.out.absolute()
    if out.exists() or '..' in args.out.parts or any(p.is_symlink() for p in (out, *out.parents)):
        raise ValueError('FRESH_NON_SYMLINK_FIXTURE_REQUIRED')
    if not out.parent.is_dir() or any((p / 'manifest.json').is_file() for p in out.parents):
        raise ValueError('FRESH_EXISTING_PARENT_OUTSIDE_SEALED_BUNDLES_REQUIRED')
    if Path('/nix/store') in out.parents or Path(__file__).resolve().parent in out.parents:
        raise ValueError('SOURCE_OR_RUNTIME_OUTPUT_FORBIDDEN')
    support = Path(__file__).with_name('stream-reference-wrapper')
    guardian = support / 'remote-guardian.py'
    if hashlib.sha256(guardian.read_bytes()).hexdigest() != GUARDIAN_SHA:
        raise ValueError('ORIGINAL_BF16_GUARDIAN_PIN')
    # Only root's explicit prepare creates source files; no GPU imports here.
    receipt = cpu_reference(plan)
    out.mkdir(mode=0o700)
    shutil.copyfile(__file__, out / 'remote-helper.py')
    shutil.copyfile(guardian, out / 'remote-guardian.py')
    fresh_json(out / 'plan.json', plan); fresh_json(out / 'cpu.json', receipt)
    plan_sha = hashlib.sha256((out / 'plan.json').read_bytes()).hexdigest()
    parent = (support / 'parent-arm.py').read_text()
    for old, new in [("BUNDLE=G/'codex/stream-reference-fixture-v1'", 'BUNDLE=Path(' + repr(str(out)) + ')'),
                     ("HELPER_SHA='UNSEALED_HELPER'", 'HELPER_SHA=' + repr(plan['remote_helper_sha256'])),
                     ("PLAN_SHA='UNSEALED_PLAN'", 'PLAN_SHA=' + repr(plan_sha))]:
        if parent.count(old) != 1: raise ValueError('EXACT_PARENT_BINDING_REQUIRED')
        parent = parent.replace(old, new)
    (out / 'parent-arm.py').write_text(parent)
    files = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(out.iterdir())}
    manifest = dict(schema='GLM53_STREAM_REFERENCE_BUNDLE_V1', status='FROZEN_CPU_PASS_GPU_NOT_RUN',
                    runtime=RUNTIME, helper_sha256=plan['remote_helper_sha256'], plan_sha256=plan_sha,
                    files=files, no_live_actions=True)
    fresh_json(out / 'manifest.json', manifest)
    return dict(status='PREPARED_CPU_REFERENCES_NATIVE_NOT_RUN', fixture=str(out),
                manifest_sha256=hashlib.sha256((out / 'manifest.json').read_bytes()).hexdigest(),
                parent_sha256=files['parent-arm.py'], GPU_initialized=False)


def read_kernel():
    # Imports/compilation/device initialization happen only in explicit --run.
    import triton
    global tl
    import triton.language as tl

    @triton.jit
    def kernel(X, Y, N: tl.constexpr, B: tl.constexpr):
        offsets = tl.program_id(0).to(tl.int64) * B + tl.arange(0, B)
        values = tl.load(X + offsets, mask=offsets < N, other=0)
        tl.store(Y + tl.program_id(0), tl.sum(values, 0))

    return kernel


def run(args, plan):
    path = args.out
    if path is None or '..' in path.parts or any(p.is_symlink() for p in (path, *path.parents)):
        raise ValueError('FRESH_NON_SYMLINK_OUTPUT_REQUIRED')
    path = path.absolute()
    if Path('/nix/store') in path.parents or Path(__file__).resolve().parent in path.parents or any(
            (p / 'manifest.json').is_file() for p in path.parents):
        raise ValueError('SOURCE_RUNTIME_OR_SEALED_BUNDLE_OUTPUT_FORBIDDEN')
    # Reserve the output before importing Torch or touching the GPU.
    with path.open('x') as stream:
        result = dict(plan, status='INCOMPLETE', host=socket.gethostname(), samples=[])
        torch = None
        try:
            import torch
            torch.cuda.init()
            torch.cuda.set_device(0)
            device = torch.cuda.get_device_properties(0)
            arch = device.gcnArchName.split(':')[0]
            if arch != 'gfx1151': raise ValueError('GFX1151_REQUIRED')
            torch.cuda.reset_peak_memory_stats(0)
            result.update(device=str(device), device_arch=arch, torch=torch.__version__, hip=torch.version.hip,
                          startup_allocated_bytes=torch.cuda.memory_allocated(0),
                          startup_reserved_bytes=torch.cuda.memory_reserved(0))

            def memory():
                a, r = torch.cuda.max_memory_allocated(0), torch.cuda.max_memory_reserved(0)
                result.update(peak_allocated_bytes=a, peak_reserved_bytes=r)
                if max(a, r) >= LIMIT:
                    raise ValueError('TORCH_MEMORY_BOUND_EXCEEDED')

            def measure(job, validate, row):
                memory()
                job()
                torch.cuda.synchronize()
                validate()  # A finite result must overwrite the NaN sentinel.
                for _ in range(5):
                    job()
                torch.cuda.synchronize()
                start, end = (torch.cuda.Event(enable_timing=True),
                              torch.cuda.Event(enable_timing=True))
                start.record(); end.record(); end.synchronize()
                times = []
                for _ in range(args.repetitions):
                    start.record(); job(); end.record(); end.synchronize()
                    elapsed = start.elapsed_time(end)
                    if not math.isfinite(elapsed) or elapsed <= 0:
                        raise ValueError('INVALID_EVENT_ELAPSED')
                    times.append(elapsed)
                validate()
                memory()
                result['samples'].append(dict(row, raw_event_ms=times,
                    median_ms=statistics.median(times), output_exact=True,
                    exact_validation_passes=2,
                    useful_GB_s=row['counted_useful_bytes'] / (statistics.median(times) * 1e6)))

            kernel = read_kernel()
            for variant in range(args.variants):
                a, b = inputs(variant)
                n = plan['array_bytes'] // 4
                x = torch.tensor(a, dtype=torch.float32, device='cuda').repeat(n // PATTERN)
                y = torch.tensor(b, dtype=torch.float32, device='cuda').repeat(n // PATTERN)
                z = torch.full_like(x, float('nan'))
                indices = list(range(PATTERN)) + list(range(PATTERN, n, 65536)) + [n - 1]
                sample = torch.tensor(indices, dtype=torch.int64, device='cuda')
                reference = [a[i % PATTERN] + b[i % PATTERN] for i in indices]
                measure(lambda: torch.add(x, y, out=z),
                        lambda: checked(z[sample].cpu().tolist(), reference),
                        dict(kind='read_read_write', variant=variant,
                             checked_output_elements=len(indices),
                             counted_useful_bytes=3 * n * 4, input_pattern_sha256=
                             hashlib.sha256(json.dumps([a, b]).encode()).hexdigest()))
                del x, y, z, sample
                torch.cuda.empty_cache()
                n = plan['read_bytes'] // 4
                x = torch.tensor(a, dtype=torch.float32, device='cuda').repeat(n // PATTERN)
                sums = torch.full((n // TILE,), float('nan'), dtype=torch.float32, device='cuda')
                reference_sums = [math.fsum(a[:TILE]), math.fsum(a[TILE:])]
                measure(lambda: kernel[(n // TILE,)](x, sums, n, TILE, num_warps=4),
                        lambda: checked(sums.cpu().tolist(), [reference_sums[i % 2] for i in range(n // TILE)]),
                        dict(kind='read_heavy', variant=variant, counted_useful_bytes=n * 4 + sums.numel() * 4,
                             checked_output_elements=n // TILE,
                             source_read_bytes=n * 4, checksum_write_bytes=sums.numel() * 4,
                             alternating_tile_checksums=reference_sums,
                             input_pattern_sha256=hashlib.sha256(json.dumps(a).encode()).hexdigest()))
                del x, sums
                torch.cuda.empty_cache()
            result['status'] = 'COMPLETE_USEFUL_STREAM_REFERENCE'
        except BaseException as exc:
            result['failure_type'] = type(exc).__name__
            raise
        finally:
            if torch is not None and torch.cuda.is_initialized():
                try:
                    result.update(peak_allocated_bytes=torch.cuda.max_memory_allocated(0),
                                  peak_reserved_bytes=torch.cuda.max_memory_reserved(0))
                except BaseException as exc:
                    result.update(status='INCOMPLETE', memory_receipt_error_type=type(exc).__name__)
            result['limits'] = [
                'Useful array bytes; no physical memory counter or hardware ceiling.',
                'Eager HIP events can include host enqueue gaps, GPU scheduling and event overhead.',
                'Per-sample completion waits and validation alter cache state; no warm-cache proof.',
                'Read-heavy reduction adds arithmetic; ISA/cache modifiers are not qualified here.',
                'Torch memory excludes context/driver allocations and the resident model in other processes.',
                'Parent owns idle, lease, deadlines, all-rank coordination and production health.']
            json.dump(result, stream, indent=2); stream.write('\n'); stream.flush(); os.fsync(stream.fileno())


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', nargs='?', choices=('localplan', 'cpu', 'prepare', 'run'), default='localplan')
    parser.add_argument('--run', action='store_true')
    parser.add_argument('--campaign-lock-held', action='store_true')
    parser.add_argument('--plan', type=Path)
    parser.add_argument('--out', type=Path)
    parser.add_argument('--array-mib', type=int, default=256)
    parser.add_argument('--read-mib', type=int, default=512)
    parser.add_argument('--repetitions', type=int, default=20)
    parser.add_argument('--variants', type=int, default=3)
    args = parser.parse_args(argv)
    if args.run: args.action = 'run'
    plan = source_plan(args)
    if args.plan:
        if json.loads(args.plan.read_text()) != plan:
            raise ValueError('EXACT_HELPER_CONFIGURATION_PLAN_PIN_REQUIRED')
    if args.action == 'run':
        if not args.campaign_lock_held or args.plan is None:
            raise ValueError('OWNED_GUARDIAN_AND_PLAN_REQUIRED')
        run(args, plan)
    elif args.action == 'prepare':
        if args.out is None: raise ValueError('FRESH_FIXTURE_OUTPUT_REQUIRED')
        print(json.dumps(prepare(args, plan), indent=2))
    elif args.action == 'cpu':
        print(json.dumps(cpu_reference(plan), indent=2))
    else:
        print(json.dumps(dict(plan, status='LOCAL_PLAN_ONLY', GPU_initialized=False), indent=2))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
