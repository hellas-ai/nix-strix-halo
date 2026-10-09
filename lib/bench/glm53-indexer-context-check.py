#!/usr/bin/env python3
"""Standalone HIP full/16K pooled-indexer probe; caller must hold campaign cluster.lock.

Never starts/stops services. Run only after parent grants a GPU slot, with an
outer timeout90 and production/chat restoration inside the same lock.
"""
import argparse
import json
import time
from pathlib import Path

import torch
from sglang.kernels.ops.attention.dsa import rocm_kpool_mqa as mqa
from sglang.srt.layers.attention.dsa.kpool_fp8_index import (
    _topk_from_pooled_history_logits_hip as topk,
)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--iterations", type=int, default=20)
    parser.add_argument("--seconds", type=float, default=70)
    args = parser.parse_args()
    assert torch.version.hip is not None
    deadline = time.monotonic() + args.seconds
    device = "cuda:0"
    torch.manual_seed(53)
    rows, pages_n, heads = 4, 513, 32
    cache = torch.empty(pages_n, 64, 1, 132, dtype=torch.uint8, device=device)
    keys = torch.randn(pages_n, 64, 128, device=device).to(torch.float8_e4m3fn)
    cache.view(pages_n, -1)[:, :64 * 128].copy_(keys.view(torch.uint8).reshape(pages_n, -1))
    cache.view(torch.float32).view(pages_n, -1)[:, 64 * 32:].fill_(1)
    q = torch.randn(rows, 1, heads, 128, device=device).to(torch.float8_e4m3fn)
    weights = torch.randn(rows, heads, dtype=torch.float32, device=device)
    page_table = torch.arange(pages_n, dtype=torch.int32, device=device)[None, :].expand(rows, -1).contiguous()

    def measure(fn):
        for _ in range(3):
            fn()
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            result = fn()
        graph.replay()
        torch.cuda.synchronize()
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(args.iterations):
            graph.replay()
        end.record()
        end.synchronize()
        elapsed = start.elapsed_time(end) / args.iterations
        return elapsed, result

    checks, timings = [], []
    for bs in (1, 4):
        for context in (7000, 14500):
            assert time.monotonic() < deadline, "probe time budget exceeded"
            lens = torch.full((bs,), context, dtype=torch.int32, device=device)
            groups = lens // 4
            ends = groups[:, None].contiguous()
            pages = page_table[:bs]

            def logits(short):
                cols = 64 if short else pages_n
                return mqa.fp8_paged_mqa_logits(q[:bs], cache, weights[:bs], ends,
                    pages[:, :cols], None, cols * 64, clean_logits=False)

            full_logits, short_logits = logits(False), logits(True)
            # Grid bound changes no arithmetic in a valid column.
            assert torch.equal(full_logits[:, :4096], short_logits)
            full = topk(full_logits, groups, 4, 2048, seq_lens=lens)
            short = topk(short_logits, groups, 4, 2048, seq_lens=lens)
            assert torch.equal(full, short)
            assert full.shape == (bs, 2051)
            checks.append({"bs": bs, "context": context, "logits_bitwise": True, "ids_bitwise": True})
            row = {"bs": bs, "context": context, "stages": {}}
            for short_flag, label in ((False, "full32832"), (True, "short4096")):
                fixed_logits = short_logits if short_flag else full_logits
                stage = {}
                stage["mqa_graph_ms"], _ = measure(lambda: logits(short_flag))
                stage["topk_graph_ms"], _ = measure(lambda: topk(fixed_logits, groups, 4, 2048, seq_lens=lens))
                stage["combined_graph_ms"], _ = measure(lambda: topk(logits(short_flag), groups, 4, 2048, seq_lens=lens))
                row["stages"][label] = stage
            full_ms = row["stages"]["full32832"]["combined_graph_ms"]
            short_ms = row["stages"]["short4096"]["combined_graph_ms"]
            row["saved_ms_per_layer"] = full_ms - short_ms
            row["optimistic_saved_ms_11_layers"] = 11 * (full_ms - short_ms)
            row["warning"] = "Standalone graph estimate; model dispatch, contention and memory peak need a later full-model arm."
            timings.append(row)

    # Stable ties/exceptional logits and future poison on actual HIP sort.
    for value in (0.0, float("nan"), float("inf"), -float("inf")):
        x = torch.full((1, 32832), 9e20, dtype=torch.float32, device=device)
        x[:, :3500] = value
        groups = torch.tensor([3500], device=device)
        lens = torch.tensor([14003], device=device)
        assert torch.equal(topk(x, groups, 4, 2048, seq_lens=lens),
                           topk(x[:, :4096], groups, 4, 2048, seq_lens=lens))
    report = {"result": "PASS", "runtime": __import__("sglang").__file__,
        "device": torch.cuda.get_device_properties(0).gcnArchName,
        "measure": "CUDA-graph HIP event timing, allocations captured, complete MQA/topk included",
        "checks": checks, "nan_inf_ties": "PASS", "timings": timings,
        "elapsed_seconds": args.seconds - (deadline - time.monotonic())}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
