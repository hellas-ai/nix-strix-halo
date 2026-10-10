#!/usr/bin/env python3
"""Counter-free stream reference; local plan by default, --run for an owned GPU slot.

Useful array bytes and HIP-event elapsed are reported, never physical DRAM bytes.
This process's peak Torch allocated AND reserved memory must remain below 1 GiB.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path
import socket
import statistics

LIMIT = 1024**3
TILE = 8192
PATTERN = 2 * TILE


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
    if path is None or any(p.is_symlink() for p in (path, *path.parents)):
        raise ValueError('FRESH_NON_SYMLINK_OUTPUT_REQUIRED')
    # Reserve the output before importing Torch or touching the GPU.
    with path.open('x') as stream:
        result = dict(plan, status='INCOMPLETE', host=socket.gethostname(), samples=[])
        torch = None
        try:
            import torch
            torch.cuda.init()
            torch.cuda.set_device(0)
            device = torch.cuda.get_device_properties(0)
            torch.cuda.reset_peak_memory_stats(0)
            result.update(device=str(device), torch=torch.__version__, hip=torch.version.hip,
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
            json.dump(result, stream, indent=2); stream.write('\n'); stream.flush()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', action='store_true')
    parser.add_argument('--out', type=Path)
    parser.add_argument('--array-mib', type=int, default=256)
    parser.add_argument('--read-mib', type=int, default=512)
    parser.add_argument('--repetitions', type=int, default=20)
    parser.add_argument('--variants', type=int, default=3)
    args = parser.parse_args()
    plan = configuration(args)
    if args.run:
        run(args, plan)
    else:
        print(json.dumps(dict(plan, status='LOCAL_PLAN_ONLY', GPU_initialized=False), indent=2))
