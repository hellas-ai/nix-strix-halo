#!/usr/bin/env python3
"""Capture one identical C4 tensor set and time the current Navi baseline.

Run this with the same Python environment used by SGLang on a Strix host.  It
imports the landed Navi Triton logits implementation and the current exact
top-512 transform; an import failure is fatal rather than falling back to an
invented baseline.  Artifacts are raw little-endian buffers consumed by
``c4_score_xrt`` plus a provenance/timing manifest.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shlex
import statistics
import sys
import time
from pathlib import Path

import numpy as np
import torch


PAGES = 128
BLOCK = 64
HEAD_DIM = 128
HEADS = 64
TOKENS = PAGES * BLOCK
TOPK = 512


def _measure(fn, warmup: int, iterations: int) -> dict[str, float]:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    event_ms: list[float] = []
    wall_ms: list[float] = []
    start_event = torch.cuda.Event(enable_timing=True)
    stop_event = torch.cuda.Event(enable_timing=True)
    for _ in range(iterations):
        torch.cuda.synchronize()
        wall_start = time.perf_counter()
        start_event.record()
        fn()
        stop_event.record()
        stop_event.synchronize()
        wall_ms.append((time.perf_counter() - wall_start) * 1e3)
        event_ms.append(start_event.elapsed_time(stop_event))
    return {
        "cuda_event_median_ms": statistics.median(event_ms),
        "synchronized_wall_median_ms": statistics.median(wall_ms),
        "cuda_event_min_ms": min(event_ms),
        "cuda_event_max_ms": max(event_ms),
    }


def _write_raw(path: Path, array: np.ndarray) -> dict[str, object]:
    payload = np.ascontiguousarray(array).tobytes(order="C")
    path.write_bytes(payload)
    return {
        "file": path.name,
        "bytes": len(payload),
        "sha256": hashlib.sha256(payload).hexdigest(),
    }


def _bf16_bits(tensor: torch.Tensor) -> np.ndarray:
    return (
        tensor.detach()
        .to(device="cpu", dtype=torch.bfloat16)
        .contiguous()
        .view(torch.uint16)
        .numpy()
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--iterations", type=int, default=50)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument(
        "--pressure-seconds",
        type=float,
        default=0.0,
        help="After capture, replay the exact logits+top512 CUDA graph for this long",
    )
    parser.add_argument(
        "--ready-marker",
        type=Path,
        help="Required with --pressure-seconds; retained JSON readiness proof",
    )
    parser.add_argument(
        "--pressure-report",
        type=Path,
        help="Required with --pressure-seconds; retained completion JSON",
    )
    parser.add_argument(
        "--sglang-python-root",
        type=Path,
        help="Optional checkout/package root to prepend before importing SGLang",
    )
    args = parser.parse_args()
    output_dir = args.output_dir.resolve()
    if output_dir == Path("/tmp") or Path("/tmp") in output_dir.parents:
        parser.error("never write probe artifacts under /tmp")
    if args.warmup < 1 or args.iterations < 1:
        parser.error("--warmup and --iterations must be positive")
    if args.pressure_seconds < 0:
        parser.error("--pressure-seconds must be nonnegative")
    if args.pressure_seconds > 0 and (
        args.ready_marker is None or args.pressure_report is None
    ):
        parser.error(
            "--pressure-seconds requires --ready-marker and --pressure-report"
        )
    for artifact in (args.ready_marker, args.pressure_report):
        if artifact is not None:
            resolved = artifact.resolve()
            if resolved == Path("/tmp") or Path("/tmp") in resolved.parents:
                parser.error("never write probe artifacts under /tmp")
    output_dir.mkdir(parents=True, exist_ok=True)
    if args.sglang_python_root:
        sys.path.insert(0, str(args.sglang_python_root.resolve()))

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA/HIP device is required; CPU fixtures are rejected")

    import sglang.srt.layers.attention.dsv4.triton_paged_mqa_logits as tpml
    from sglang.srt.layers.attention.dsv4.indexer import (
        topk_transform_512_pytorch_vectorized,
    )

    device = torch.device("cuda", 0)
    generator = torch.Generator(device=device).manual_seed(args.seed)
    q = (
        torch.rand((1, 1, HEADS, HEAD_DIM), generator=generator, device=device)
        - 0.5
    ).to(torch.float8_e4m3fn)
    values = (
        torch.rand((PAGES, BLOCK, HEAD_DIM), generator=generator, device=device)
        - 0.5
    ).to(torch.float8_e4m3fn)
    scales = (
        torch.rand((PAGES, BLOCK), generator=generator, device=device) * 0.5
        + 0.5
    )
    weight = torch.rand((1, HEADS), generator=generator, device=device)

    # Non-identity pages catch accidental confusion between logical top-k raw
    # indexes and the physical cache indexes returned to the consumer.
    page_table = torch.randperm(PAGES, generator=generator, device=device).to(
        torch.int32
    )[None, :]
    seq_lens = torch.tensor([TOKENS], device=device, dtype=torch.int32)

    cache = torch.empty(
        (PAGES, BLOCK * HEAD_DIM + BLOCK * 4),
        device=device,
        dtype=torch.uint8,
    )
    cache[:, : BLOCK * HEAD_DIM] = values.reshape(PAGES, -1).view(torch.uint8)
    cache[:, BLOCK * HEAD_DIM :] = scales.reshape(PAGES, -1).view(torch.uint8)
    cache = cache.view(PAGES, BLOCK, 1, HEAD_DIM + 4).contiguous()

    admission = tpml.navi_indexer_admission(
        q,
        cache,
        weight,
        seq_lens,
        page_table,
        clean_logits=False,
        single_request_prefill=False,
    )
    if not admission.admitted:
        raise RuntimeError(
            f"current Navi kernel rejected exact fixture: {admission.reason}"
        )

    def logits_fn() -> torch.Tensor:
        return tpml.navi_fp8_paged_mqa_logits(
            q,
            cache,
            weight,
            seq_lens,
            page_table,
            None,
            TOKENS,
            clean_logits=False,
        )

    logits = logits_fn()
    out_physical = torch.empty((1, TOPK), device=device, dtype=torch.int32)
    out_raw = torch.empty_like(out_physical)

    def topk_fn() -> None:
        topk_transform_512_pytorch_vectorized(
            logits, seq_lens, page_table, out_physical, BLOCK, out_raw
        )

    def component_fn() -> None:
        current = logits_fn()
        topk_transform_512_pytorch_vectorized(
            current, seq_lens, page_table, out_physical, BLOCK, out_raw
        )

    topk_fn()
    torch.cuda.synchronize()
    timings = {
        "logits": _measure(logits_fn, args.warmup, args.iterations),
        "top512": _measure(topk_fn, args.warmup, args.iterations),
        "component": _measure(component_fn, args.warmup, args.iterations),
    }

    # Try a production-relevant captured replay.  Failure remains explicit in
    # the manifest and never gets replaced with the eager timing.
    graph_record: dict[str, object]
    component_graph: torch.cuda.CUDAGraph | None = None
    try:
        logits_graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(logits_graph):
            logits_graph_output = logits_fn()
        timings["logits_graph_replay"] = {
            "captured": True,
            **_measure(logits_graph.replay, args.warmup, args.iterations),
        }

        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            graph_logits = logits_fn()
            topk_transform_512_pytorch_vectorized(
                graph_logits,
                seq_lens,
                page_table,
                out_physical,
                BLOCK,
                out_raw,
            )
        graph_record = {
            "captured": True,
            **_measure(graph.replay, args.warmup, args.iterations),
        }
        component_graph = graph
    except Exception as error:
        graph_record = {
            "captured": False,
            "error": f"{type(error).__name__}: {error}",
        }
        timings.setdefault("logits_graph_replay", graph_record.copy())
    timings["component_graph_replay"] = graph_record

    # Build the two-input AIE layout.  Query and cache are converted to BF16
    # because the actual AIE2P compiler target rejects native float8 vectors.
    q_kh_bits = _bf16_bits(q.reshape(HEADS, HEAD_DIM).T)
    q_packed = q_kh_bits.reshape(16, 8, 8, 8).transpose(0, 2, 1, 3).reshape(-1)
    weight_bits = (
        weight.detach().cpu().contiguous().numpy().view(np.uint16).reshape(-1)
    )
    meta = np.concatenate((q_packed, weight_bits)).astype(np.uint16, copy=False)

    page_table_cpu = page_table[0].cpu().to(torch.int64)
    logical_values = values.index_select(0, page_table_cpu.to(device)).reshape(
        TOKENS, HEAD_DIM
    )
    logical_scales = scales.index_select(0, page_table_cpu.to(device)).reshape(
        TOKENS
    )
    cache_bits = _bf16_bits(logical_values)
    cache_packed = (
        cache_bits.reshape(TOKENS // 8, 8, 16, 8)
        .transpose(0, 2, 1, 3)
        .reshape(TOKENS // 8, 1024)
    )
    scale_bits = (
        logical_scales.detach()
        .cpu()
        .contiguous()
        .numpy()
        .view(np.uint16)
        .reshape(TOKENS // 8, 16)
    )
    cache_scale = np.concatenate((cache_packed, scale_bits), axis=1).reshape(-1)

    # Refresh outputs after timing/capture before copying them to the fixture.
    logits = logits_fn()
    topk_transform_512_pytorch_vectorized(
        logits, seq_lens, page_table, out_physical, BLOCK, out_raw
    )
    torch.cuda.synchronize()
    scores_cpu = logits.detach().cpu().numpy().astype(np.float32, copy=False)
    raw_cpu = out_raw.detach().cpu().numpy().astype(np.uint32, copy=False)
    physical_cpu = out_physical.detach().cpu().numpy().astype(np.uint32, copy=False)
    page_table_np = page_table.detach().cpu().numpy().astype(np.uint32, copy=False)
    sorted_scores = np.sort(scores_cpu.reshape(-1))[::-1]

    files = {
        "meta_u16": _write_raw(output_dir / "meta.u16.bin", meta),
        "cache_scale_u16": _write_raw(
            output_dir / "cache-scale.u16.bin", cache_scale
        ),
        "expected_scores_f32": _write_raw(
            output_dir / "expected-scores.f32.bin", scores_cpu
        ),
        "expected_top512_raw_u32": _write_raw(
            output_dir / "expected-top512-raw.u32.bin", raw_cpu
        ),
        "expected_top512_physical_u32": _write_raw(
            output_dir / "expected-top512-physical.u32.bin", physical_cpu
        ),
        "page_table_u32": _write_raw(
            output_dir / "page-table.u32.bin", page_table_np
        ),
    }
    manifest = {
        "schema": "c4-npu-fixture/v1",
        "real_gpu_capture": True,
        "seed": args.seed,
        "device": torch.cuda.get_device_name(0),
        "torch_version": torch.__version__,
        "arch": admission.arch,
        "contract": {
            "tokens": TOKENS,
            "heads": HEADS,
            "head_dim": HEAD_DIM,
            "cache_block": BLOCK,
            "topk": TOPK,
            "q_dtype": "float8_e4m3fn",
            "cache_dtype": "uint8(fp8 values + fp32 scales)",
            "page_table": "deterministic non-identity permutation",
            "npu_mirror_dtype": "bfloat16",
            "npu_layout": "8x8 MMUL pre-tiled",
        },
        "gpu_baseline": timings,
        "top512_boundary_margin": float(sorted_scores[511] - sorted_scores[512]),
        "files": files,
        "limitations": [
            "NPU BF16 conversion and MMUL pre-tiling are not timed",
            "persistent NPU cache-mirror update is not timed",
            "NPU probe stops before top-512",
        ],
    }
    manifest_path = output_dir / "fixture.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    print(json.dumps(manifest, indent=2, sort_keys=True), flush=True)

    if args.pressure_seconds > 0:
        if component_graph is None:
            raise RuntimeError(
                "component CUDA graph capture failed; refusing non-identical pressure fallback"
            )
        assert args.ready_marker is not None
        assert args.pressure_report is not None
        ready_marker = args.ready_marker.resolve()
        pressure_report = args.pressure_report.resolve()
        ready_marker.parent.mkdir(parents=True, exist_ok=True)
        pressure_report.parent.mkdir(parents=True, exist_ok=True)
        command = shlex.join([sys.executable, *sys.argv])
        ready = {
            "schema": "c4-gpu-pressure-ready/v1",
            "status": "READY",
            "pid": os.getpid(),
            "command": command,
            "python_executable": sys.executable,
            "device": torch.cuda.get_device_name(0),
            "fixture_manifest": str(manifest_path),
            "fixture_manifest_sha256": hashlib.sha256(
                manifest_path.read_bytes()
            ).hexdigest(),
            "pressure_graph": "identical_c4_navi_logits_plus_current_top512",
            "requested_seconds": args.pressure_seconds,
            "started_unix_seconds": time.time(),
        }
        ready_marker.write_text(json.dumps(ready, indent=2, sort_keys=True) + "\n")
        print(json.dumps(ready, indent=2, sort_keys=True), flush=True)

        pressure_start = time.monotonic()
        replays = 0
        pressure_error: str | None = None
        try:
            while time.monotonic() - pressure_start < args.pressure_seconds:
                component_graph.replay()
                replays += 1
                # Bound the queued work so readiness means work is actually
                # executing, not merely accumulated in a host-side launch queue.
                if replays % 32 == 0:
                    torch.cuda.synchronize()
            torch.cuda.synchronize()
        except Exception as error:
            pressure_error = f"{type(error).__name__}: {error}"
        elapsed = time.monotonic() - pressure_start
        pressure_result = {
            "schema": "c4-gpu-pressure-result/v1",
            "status": "COMPLETED" if pressure_error is None else "ERROR",
            "pid": os.getpid(),
            "command": command,
            "elapsed_seconds": elapsed,
            "graph_replays": replays,
            "replays_per_second": replays / elapsed if elapsed > 0 else 0.0,
            "ready_marker": str(ready_marker),
            "error": pressure_error,
        }
        pressure_report.write_text(
            json.dumps(pressure_result, indent=2, sort_keys=True) + "\n"
        )
        print(json.dumps(pressure_result, indent=2, sort_keys=True), flush=True)
        if pressure_error is not None:
            raise RuntimeError(pressure_error)


if __name__ == "__main__":
    main()
