#!/usr/bin/env python3
"""Measure sampled decode at C1/C4 from actual streamed token usage.

Warm the shared prompt first, then report a common output window across every
request in the batch. Run only under the campaign lock on an idle server.
Use the session check for independent subagent prompts and prefill contention.
"""
import argparse
import concurrent.futures
import importlib.util
import json
from pathlib import Path
import time
import uuid

spec = importlib.util.spec_from_file_location(
    "glm53_session_check", Path(__file__).with_name("glm53-session-check.py"))
session = importlib.util.module_from_spec(spec)
spec.loader.exec_module(session)


def common_decode_window(rows):
    if not rows or any(not row["ok"] or len(row["token_progress"]) < 2 for row in rows):
        raise RuntimeError("Missing successful token progress for common decode window")
    progress = [[(row["started_s"] + item["at_s"], item["completion_tokens"])
                 for item in row["token_progress"]] for row in rows]
    start, end = max(items[0][0] for items in progress), min(items[-1][0] for items in progress)
    if end <= start:
        raise RuntimeError("Concurrent output windows do not overlap")
    def count_at(items, at):
        return max((count for when, count in items if when <= at), default=0)
    tokens = sum(count_at(items, end) - count_at(items, start) for items in progress)
    return {"start_s": start, "end_s": end, "seconds": end - start,
            "tokens": tokens, "aggregate_decode_tok_s": tokens / (end - start)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://strix-3:31041/v1")
    parser.add_argument("--model", default="glm-5.3-flash")
    parser.add_argument("--prompt-file", type=Path)
    parser.add_argument("--concurrency", nargs="+", type=int, choices=range(1, 5), default=[1, 4])
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--max-tokens", type=int, default=256)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--top-p", type=float, default=.95)
    parser.add_argument("--reasoning-effort", default="low")
    parser.add_argument("--timeout", type=float, default=300)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    if args.repeats < 1 or args.max_tokens < 32:
        parser.error("Need at least one repeat and 32 output tokens")
    base = args.base_url.rstrip("/")
    if session.server_busy(session.get_json(base + "/loads?include=core,spec")["loads"]):
        raise SystemExit("Server is busy or load counters unavailable")
    context = args.prompt_file.read_text() if args.prompt_file else "Review a distributed inference service."
    report = {"config": {**vars(args), "prompt_file": str(args.prompt_file), "report": str(args.report)},
              "server": session.server_snapshot(session.get_json(base.removesuffix("/v1") + "/server_info")),
              "batches": [], "errors": []}
    args.report.parent.mkdir(parents=True, exist_ok=True)
    epoch = time.monotonic()
    try:
        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
            for concurrency in args.concurrency:
                for repeat in range(args.repeats + 1):
                    rows = list(pool.map(lambda index: session.request(base, [
                        {"role": "system", "content": "Explain concrete inference improvements and how to verify them."},
                        {"role": "user", "content": context + "\n\nReview " + uuid.uuid4().hex},
                    ], f"c{concurrency}-r{repeat}-{index}", args, epoch,
                        tools=[], tool_choice="none", ignore_eos=True), range(concurrency)))
                    batch = {"concurrency": concurrency, "repeat": repeat, "warmup": repeat == 0, "rows": rows}
                    report["batches"].append(batch)
                    if any(not row["ok"] or row["usage"]["completion_tokens"] != args.max_tokens for row in rows):
                        raise RuntimeError("Request failed or produced an unexpected output token count")
                    batch["decode"] = common_decode_window(rows)
                    print(json.dumps({key: value for key, value in batch.items() if key != "rows"}), flush=True)
                    args.report.write_text(json.dumps(report, indent=2) + "\n")
    except Exception as exc:
        report["errors"].append(f"{type(exc).__name__}: {exc}")
    finally:
        args.report.write_text(json.dumps(report, indent=2) + "\n")
    if report["errors"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
