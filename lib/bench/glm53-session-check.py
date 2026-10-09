#!/usr/bin/env python3
"""Measure sampled coding chat with prefix reuse and staggered subagent requests.

Uses a deterministic file-tool fixture; it never executes generated tool calls.
Reports end-to-end token throughput, TTFT and stream gaps. SSE event counts are
not token counts: speculative decoding can send several tokens in one event.
Run under the campaign cluster lock, on a healthy, initially idle server.
"""

import argparse
import concurrent.futures
import importlib.util
import json
import math
import threading
import time
import urllib.error
import urllib.request
import uuid
from pathlib import Path


spec = importlib.util.spec_from_file_location(
    "glm53_api_check", Path(__file__).with_name("glm53-api-check.py")
)
api = importlib.util.module_from_spec(spec)
spec.loader.exec_module(api)

TOOLS = [{"type": "function", "function": {
    "name": "read_file", "description": "Read the text of a file.",
    "parameters": {"type": "object", "properties": {"path": {"type": "string"}},
                   "required": ["path"], "additionalProperties": False},
}}]


def get_json(url, timeout=10):
    with urllib.request.urlopen(url, timeout=timeout) as response:
        return json.load(response)


def server_busy(loads):
    # Chunked prefill is parked outside running_batch and waiting_queue.
    # Its active KV and uncached prompt counters still show that it is busy.
    keys = ("num_running_reqs", "num_waiting_reqs",
            "num_waiting_uncached_tokens", "num_active_tokens")
    return not loads or any(any(type(load.get(key)) is not int or load[key] != 0
                               for key in keys) for load in loads)


def server_snapshot(info):
    fields = ("model_path", "context_length", "max_running_requests", "max_total_tokens",
              "max_total_num_tokens", "chunked_prefill_size", "mem_fraction_static",
              "tp_size", "nnodes", "speculative_algorithm", "speculative_num_steps",
              "speculative_num_draft_tokens", "speculative_use_rejection_sampling",
              "speculative_draft_model_path", "disable_overlap_schedule",
              "enable_mixed_chunk", "prefill_decode_interval", "version", "startup_time")
    result = {key: info.get(key) for key in fields}
    # The frontend keeps its launch config. Runtime overrides live in the
    # scheduler processes, exposed separately by /server_info.
    result["launch_prefill_decode_interval"] = info.get("prefill_decode_interval")
    states = info.get("internal_states")
    if not isinstance(states, list) or not states:
        raise RuntimeError("Scheduler configuration readback unavailable")
    intervals = [state.get("prefill_decode_interval") for state in states]
    if any(type(value) is not int or value < 0 for value in intervals) or len(set(intervals)) != 1:
        raise RuntimeError(f"Scheduler cadence readbacks disagree: {intervals}")
    result["prefill_decode_interval"] = intervals[0]
    result["scheduler_memory_usage"] = [state.get("memory_usage") for state in states]
    return result


def observed_lines(response, events, progress, started):
    for line in response:
        if line.startswith(b"data:") and line[5:].strip() != b"[DONE]":
            event = json.loads(line[5:])
            at = time.monotonic() - started
            count = (event.get("usage") or {}).get("completion_tokens")
            if type(count) is int and count > 0 and (
                not progress or count > progress[-1]["completion_tokens"]
            ):
                progress.append({"at_s": at, "completion_tokens": count})
            if any(any(choice.get("delta", {}).get(key)
                       for key in ("content", "reasoning_content", "tool_calls"))
                   for choice in event.get("choices", [])):
                events.append(at)
        yield line


def request(base, messages, label, args, epoch, **options):
    started = time.monotonic()
    payload = {
        "model": args.model, "messages": messages, "tools": TOOLS,
        "tool_choice": "auto", "temperature": args.temperature,
        "top_p": args.top_p, "reasoning_effort": args.reasoning_effort,
        "max_tokens": args.max_tokens, "stream": True,
        "stream_options": {"include_usage": True, "continuous_usage_stats": True}, **options,
    }
    row = {"label": label, "started_s": started - epoch, "ok": False}
    events = []
    progress = []
    try:
        req = urllib.request.Request(
            base + "/chat/completions", json.dumps(payload).encode(),
            {"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=args.timeout) as response:
            message, finish, usage, first = api.parse_stream(
                observed_lines(response, events, progress, started), started
            )
        if not usage or not all(type(usage.get(key)) is int and usage[key] >= 0
                                for key in ("prompt_tokens", "completion_tokens")):
            raise api.StreamError("Missing measured token usage")
        for call in message.get("tool_calls", []):
            if not call.get("id") or call["function"]["name"] != "read_file":
                raise api.StreamError("Unexpected tool call")
            if json.loads(call["function"]["arguments"]) != {"path": "marker.txt"}:
                raise api.StreamError("Unexpected file-tool arguments")
        row.update(ok=True, message=message, finish_reason=finish, usage=usage,
                   ttft_s=first, productive_sse_events=len(events),
                   productive_event_times_s=events, token_progress=progress)
    except urllib.error.HTTPError as exc:
        row["error"] = f"HTTP {exc.code}: {exc.read().decode(errors='replace')[:500]}"
    except Exception as exc:
        row["error"] = f"{type(exc).__name__}: {exc}"
    finally:
        row["finished_s"] = time.monotonic() - epoch
        row["wall_s"] = row["finished_s"] - row["started_s"]
    if row["ok"]:
        row["end_to_end_tok_s"] = row["usage"]["completion_tokens"] / row["wall_s"]
        row["max_stream_gap_s"] = max(
            (b - a for a, b in zip(events, events[1:])), default=None
        )
        gaps = [b - a for a, b in zip(events, events[1:])]
        row["stream_gap_p95_s"] = percentile(gaps, .95)
        # Usage increments can contain a speculative block or control tokens.
        # Measure their token counts directly, including any prefill pauses
        # after the first output block; never equate SSE events with tokens.
        row["decode_tok_s"] = (
            (progress[-1]["completion_tokens"] - progress[0]["completion_tokens"])
            / (progress[-1]["at_s"] - progress[0]["at_s"])
            if len(progress) > 1 and progress[-1]["at_s"] > progress[0]["at_s"] else None
        )
    return row


def continuation(messages, row, marker):
    if not row["ok"]:
        raise RuntimeError(row["error"])
    message = row["message"]
    messages.append(message)
    for call in message.get("tool_calls", []):
        messages.append({"role": "tool", "tool_call_id": call["id"], "content": marker})


def percentile(values, q):
    values = sorted(value for value in values if value is not None)
    return values[max(0, math.ceil(q * len(values)) - 1)] if values else None


def summarize(rows):
    good = [row for row in rows if row["ok"]]
    total = sum(row["usage"]["completion_tokens"] for row in good)
    span = max((row["finished_s"] for row in rows), default=0) - min(
        (row["started_s"] for row in rows), default=0
    )
    changes = [(row["started_s"], 1) for row in rows]
    changes += [(row["finished_s"], -1) for row in rows]
    running = peak = 0
    for _, change in sorted(changes):
        running += change
        peak = max(peak, running)
    return {
        "requests": len(rows), "failed": len(rows) - len(good),
        "completion_tokens": total, "wall_s": span,
        "aggregate_end_to_end_tok_s": total / span if span else None,
        "ttft_p50_s": percentile([row.get("ttft_s") for row in good], .5),
        "ttft_p95_s": percentile([row.get("ttft_s") for row in good], .95),
        "max_stream_gap_s": max((row.get("max_stream_gap_s") or 0 for row in good), default=None),
        "client_requests_peak": peak,
    }


def metrics_sampler(base, stop, output, epoch):
    while not stop.is_set():
        try:
            loads = get_json(base + "/loads?include=core,spec", timeout=5)
            output.append({"at_s": time.monotonic() - epoch, "loads": loads["loads"]})
        except Exception as exc:
            output.append({"at_s": time.monotonic() - epoch, "error": str(exc)})
        stop.wait(.5)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://strix-3:31041/v1")
    parser.add_argument("--model", default="glm-5.3-flash")
    parser.add_argument("--prompt-file", type=Path, required=True,
                        help="Coding context; either plaintext or a messages JSON fixture")
    parser.add_argument("--subagents", type=int, choices=range(5), default=0)
    parser.add_argument("--turns", type=int, default=3)
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--max-tokens", type=int, default=256)
    parser.add_argument("--agent-max-tokens", type=int, default=128)
    parser.add_argument("--agent-context-chars", type=int, default=18000)
    parser.add_argument("--append-context-chars", type=int, default=0,
                        help="Append this many code-context characters on every main turn after the tool reply")
    parser.add_argument("--stagger-seconds", type=float, default=.5)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--top-p", type=float, default=.95)
    parser.add_argument("--reasoning-effort", default="low")
    parser.add_argument("--timeout", type=float, default=600)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    if args.turns < 3 or args.repeats < 1:
        parser.error("Need at least three turns and one repeat")
    base = args.base_url.rstrip("/")
    raw = args.prompt_file.read_text()
    if args.prompt_file.suffix == ".json":
        fixture = json.loads(raw)
        if isinstance(fixture, dict):
            fixture = fixture["messages"]
        context = "\n".join(message["content"] for message in fixture if message["role"] == "user")
    else:
        context = raw
    initial_loads = get_json(base + "/loads?include=core,spec")
    loads = initial_loads["loads"]
    if server_busy(loads):
        raise SystemExit("Server is busy or its running-request count is unavailable")
    info = get_json(base.removesuffix("/v1") + "/server_info")
    server = server_snapshot(info)
    report = {"config": vars(args).copy(), "server": server,
              "rows": [], "metrics": [], "initial_loads": initial_loads, "errors": []}
    report["config"].update(prompt_file=str(args.prompt_file), report=str(args.report))
    args.report.parent.mkdir(parents=True, exist_ok=True)
    epoch = time.monotonic()
    stop = threading.Event()
    monitor = threading.Thread(target=metrics_sampler, args=(base, stop, report["metrics"], epoch), daemon=True)
    monitor.start()
    try:
        with concurrent.futures.ThreadPoolExecutor(max_workers=5) as pool:
            for repeat in range(args.repeats):
                nonce = uuid.uuid4().hex
                marker = "GLM_SESSION_MARKER_" + nonce
                messages = [{"role": "system", "content":
                             "You are a coding agent. Use the supplied code context and the file tool. "
                             "The only readable file is marker.txt. Keep replies concise."},
                            {"role": "user", "content": f"Session {nonce}.\n{context}\n\n"
                             "First use read_file to read marker.txt. Do not summarize the code yet."}]
                for turn in range(args.turns):
                    if turn == 1:
                        messages.append({"role": "user", "content":
                                         "Reply with the exact marker returned by the tool, and nothing else."})
                    elif turn >= 2:
                        update = (
                            f"\n\nNew code context for turn {turn}:\n{context[:args.append_context_chars]}\n"
                            if args.append_context_chars > 0 else ""
                        )
                        messages.append({"role": "user", "content":
                                         "Explain two concrete ways to improve inference performance in the "
                                         "supplied code. Include one correctness check for each. Do not use tools." + update})
                    pending = []
                    future = pool.submit(request, base, list(messages), f"r{repeat}-main-t{turn}", args, epoch)
                    if turn == 2:
                        for agent in range(args.subagents):
                            time.sleep(args.stagger_seconds)
                            agent_messages = [{"role": "system", "content":
                                               "Review the supplied code for a performance issue. Do not use tools."},
                                              {"role": "user", "content":
                                               f"Independent review {nonce}/{agent}.\n{context[:args.agent_context_chars]}\n"
                                               "Explain one improvement and how to check it. Do not call tools."}]
                            pending.append(pool.submit(request, base, agent_messages,
                                                       f"r{repeat}-agent{agent}", args, epoch,
                                                       max_tokens=args.agent_max_tokens))
                    row = future.result()
                    report["rows"].append(row)
                    report["rows"].extend(job.result() for job in pending)
                    continuation(messages, row, marker)
                    if turn == 0 and not row["message"].get("tool_calls"):
                        raise RuntimeError("Initial turn did not call the file tool")
                    if turn == 1 and row["message"]["content"].strip() != marker:
                        raise RuntimeError("Tool-result continuation did not reproduce the marker")
                    args.report.write_text(json.dumps(report, indent=2) + "\n")
    except Exception as exc:
        report["errors"].append(f"{type(exc).__name__}: {exc}")
    finally:
        stop.set()
        monitor.join(timeout=6)
        try:
            report["final_loads"] = get_json(base + "/loads?include=core,spec")
        except Exception as exc:
            report["errors"].append(f"Final load snapshot unavailable: {exc}")
        report["summary"] = summarize(report["rows"])
        report["summary"]["protocol_errors"] = len(report["errors"])
        report["summary"]["groups"] = {
            key: summarize([row for row in report["rows"] if ("-agent" in row["label"]) == (key == "agents")])
            for key in ("main", "agents")
        }
        args.report.write_text(json.dumps(report, indent=2) + "\n")
        print(json.dumps(report["summary"], indent=2), flush=True)
    if report["errors"] or report["summary"]["failed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
