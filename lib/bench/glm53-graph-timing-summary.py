#!/usr/bin/env python3
"""Summarize sampled graph events without treating asynchronous spans as additive."""
import argparse
import hashlib
import json
import math
import statistics
from collections import defaultdict
from pathlib import Path

MARKER = "GLM53_GRAPH_TIMING "


def percentile(values, fraction):
    ordered = sorted(values)
    index = (len(ordered) - 1) * fraction
    left = int(index)
    right = min(left + 1, len(ordered) - 1)
    return ordered[left] + (ordered[right] - ordered[left]) * (index - left)


def distribution(values):
    return {"min": min(values), "median": statistics.median(values),
            "p95": percentile(values, .95), "max": max(values)}


def positive_integer(row, key, *, zero=False):
    value = row[key]
    if type(value) is not int or value < (0 if zero else 1):
        raise ValueError(f"Invalid {key}: {value!r}")
    return value


def validate(row):
    if row["diagnostic"] != "full_model_graph_replay_span":
        raise ValueError("Unexpected timing diagnostic")
    for key in ("pid", "sampled_step", "raw_batch_size", "raw_num_tokens",
                "captured_key_size", "captured_num_tokens", "captured_tokens_per_request"):
        positive_integer(row, key)
    for key in ("rank", "samples_dropped_busy_ring"):
        positive_integer(row, key, zero=True)
    if positive_integer(row, "collected_on_step") < row["sampled_step"]:
        raise ValueError("Sample collected before its replay")
    if row["worker"] not in ("target", "draft"):
        raise ValueError("Unexpected worker")
    if type(row["ragged_verify"]) is not bool:
        raise ValueError("ragged_verify must be boolean")
    expected = row["captured_key_size"] * (1 if row["ragged_verify"] else row["captured_tokens_per_request"])
    if row["captured_num_tokens"] != expected or row["raw_num_tokens"] > expected:
        raise ValueError("Inconsistent captured token geometry")
    for key in ("graph_gpu_elapsed_ms", "host_graph_submit_ms", "host_runner_submit_ms"):
        value = row[key]
        if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
            raise ValueError(f"Invalid {key}: {value!r}")
    if row["graph_gpu_elapsed_ms"] == 0:
        raise ValueError("Zero GPU elapsed interval")
    lengths = row["live_context_lengths"]
    if lengths is not None:
        if len(lengths) != row["raw_batch_size"] or any(type(n) is not int or n < 1 for n in lengths):
            raise ValueError("Invalid live context lengths")
        if row["live_context_max"] != max(lengths):
            raise ValueError("Context maximum disagrees with lengths")
    elif row["live_context_max"] is not None:
        raise ValueError("Context maximum without a CPU context mirror")
    return row


def context_band(length):
    if length is None:
        return "unknown"
    for edge, label in ((16384, "<=16K"), (65536, "16K..64K"), (131072, "64K..128K")):
        if length <= edge:
            return label
    return ">128K"


def summarize(paths):
    groups, workers, seen = defaultdict(list), {}, set()
    sources = []
    for path in paths:
        data = path.read_bytes()
        count = 0
        for line_number, line in enumerate(data.decode().splitlines(), 1):
            if MARKER not in line:
                continue
            try:
                row = validate(json.loads(line.split(MARKER, 1)[1]))
            except (ValueError, KeyError, TypeError) as exc:
                raise ValueError(f"{path}:{line_number}: {exc}") from exc
            worker = (row["rank"], row["worker"], row["pid"])
            identity = (*worker, row["sampled_step"])
            if identity in seen:
                raise ValueError(f"Duplicate timing sample: {identity}")
            seen.add(identity)
            workers[worker] = max(workers.get(worker, 0), row["samples_dropped_busy_ring"])
            key = (row["rank"], row["worker"], row["forward_mode"], row["raw_batch_size"],
                   row["captured_key_size"], row["captured_tokens_per_request"],
                   row["attention_variant"], row["ragged_verify"], context_band(row["live_context_max"]))
            groups[key].append(row)
            count += 1
        sources.append({"path": str(path), "sha256": hashlib.sha256(data).hexdigest(), "samples": count})
    if not seen:
        raise ValueError("No completed GLM53 graph timing records")
    dimensions = ("rank", "worker", "forward_mode", "raw_batch_size", "captured_key_size",
                  "captured_tokens_per_request", "attention_variant", "ragged_verify", "context_band")
    output = []
    for key, rows in sorted(groups.items(), key=lambda item: repr(item[0])):
        output.append(dict(zip(dimensions, key), samples=len(rows),
            gpu_graph_span_ms=distribution([r["graph_gpu_elapsed_ms"] for r in rows]),
            host_graph_submit_ms=distribution([r["host_graph_submit_ms"] for r in rows]),
            host_runner_submit_ms=distribution([r["host_runner_submit_ms"] for r in rows]),
            context_max_range=[min(r["live_context_max"] for r in rows), max(r["live_context_max"] for r in rows)]
                if all(r["live_context_max"] is not None for r in rows) else None))
    return {"scope": "Full graph replay on the launch stream, including device dependency and TP waits; excludes metadata preparation and sampling outside the graph.",
            "limits": ["GPU spans and CPU submission times overlap; do not add them.",
                       "Different hosts' monotonic clocks are not synchronized; do not join samples by timestamps.",
                       "Per-rank distributions are not a cross-rank critical path or kernel busy-time union.",
                       "This is sampled data across the input journals; workload phase boundaries are not inferred.",
                       "Only completed samples emitted on later replays are included; pending samples at idle are not drained.",
                       "GPU elapsed time does not measure physical memory traffic."],
            "total_samples": len(seen), "sources": sources,
            "workers": [{"rank": k[0], "worker": k[1], "pid": k[2], "dropped_busy_ring": v}
                        for k, v in sorted(workers.items())], "groups": output}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("journals", nargs="+", type=Path)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    result = json.dumps(summarize(args.journals), indent=2) + "\n"
    if args.out:
        args.out.write_text(result)
    else:
        print(result, end="")
