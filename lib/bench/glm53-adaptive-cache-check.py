#!/usr/bin/env python3
"""Prepare, explicitly run, and analyze a bounded adaptive checkpoint check.

Prepare/analyze are offline. Run uses only /generate HTTP requests. The parent
must execute run only in an authorized, locked model arm with the
same adaptive configuration throughout. Source/geometry evidence is separate
from numerical comparison and must not be inferred from token IDs alone.
"""
import argparse
import hashlib
import json
import math
import time
import urllib.request
import uuid
from pathlib import Path


PROBES = [97, 351, 752, 875, 1000, 1001, 1024, 1103, 1247, 1729, 4096, 8192, 16384, 32768, 65536, 100000]


def digest(ids):
    return hashlib.sha256(json.dumps(ids, separators=(",", ":")).encode()).hexdigest()


def prepare(output):
    ids = [1000 + i % 251 for i in range(7580)]
    partial_final = ids[:1024] + [1729 + i % 197 for i in range(253)]
    long_branch = ids[:7168] + [1999 + i % 193 for i in range(413)]
    long_append = ids + [2111 + i % 181 for i in range(127)]
    namespace = "adaptive-check-" + uuid.uuid4().hex[:12]
    requests = []

    def add(label, tokens, salt, expected_cached=None, compare_to=None):
        requests.append({"label": label, "sha256": digest(tokens), "prompt_len": len(tokens),
                         "expected_cached_tokens": expected_cached, "compare_to": compare_to,
                         "payload": {"rid": namespace + "-" + label, "input_ids": tokens,
                                     "cache_salt": namespace + "-" + salt,
                                     "sampling_params": {"temperature": 0, "max_new_tokens": 1, "ignore_eos": True},
                                     "return_logprob": True, "logprob_start_len": len(tokens)-1,
                                     "top_logprobs_num": 32, "token_ids_logprob": PROBES,
                                     "return_text_in_logprobs": False}})

    add("partial-fresh-a", partial_final, "partial-fresh-a", 0)
    add("partial-fresh-b", partial_final, "partial-fresh-b", 0, "partial-fresh-a")
    # Submit these two in one batched request, preserving this order. Two
    # pending requests choose 1024, with 448+576 rows in the first prefill.
    add("partial-filler", [3000+i % 173 for i in range(448)], "filler", 0)
    add("partial-seed", ids[:1600], "partial-warm", 0)
    add("partial-cached-branch", partial_final, "partial-warm", 1024, "partial-fresh-a")
    add("long-fresh-a", long_branch, "long-fresh-a", 0)
    add("long-fresh-b", long_branch, "long-fresh-b", 0, "long-fresh-a")
    add("long-seed", ids, "long-warm", 0)
    add("long-cached-branch", long_branch, "long-warm", 7168, "long-fresh-a")
    add("append-fresh", long_append, "append-fresh", 0)
    add("append-cached", long_append, "long-warm", 7168, "append-fresh")
    plan = {"schema": 1, "executed": False, "rid_prefix": namespace, "vocab_size": 154880,
            "configuration": {"SGLANG_GLM53_ADAPTIVE_PREFILL": "1", "chunked_prefill_size": 1024,
                              "mamba_cache_chunk_size": 64, "radix_checkpoint_grid": 1024,
                              "cold_budget": 4096, "peer_budget": 1024},
            "requests": requests,
            "execution_groups": [[r["label"]] for r in requests[:2]] +
                                [["partial-filler", "partial-seed"]] +
                                [[r["label"]] for r in requests[4:]],
            "expected_seed_geometry": {
                "partial-seed": [{"prefix": 0, "extend": 576, "tracked_depth": None},
                                 {"prefix": 576, "extend": 1024, "tracked_depth": 1024,
                                  "marker": 1025, "snapshot_chunk": 7, "conv_relative_last3": [445,446,447]}],
                "long-seed": [{"prefix": 0, "extend": 4096, "tracked_depth": 4096,
                               "marker": 4096, "source": "final_state"},
                              {"prefix": 4096, "extend": 3484, "tracked_depth": 7168,
                               "marker": 7169, "snapshot_chunk": 48, "conv_relative_last3": [3069,3070,3071]}]},
            "source_proof": "adaptive-prefill-cpu.py installed-method tests + spec-adaptive-cpu.py for a speculative arm",
            "geometry_note": "Expected CPU/source geometry is not an observation of GPU state. Require actual seed batch receipt/journal or diagnostic proof before calling an interior checkpoint exercised.",
            "numerical_note": "Report logprob deltas against identical final IDs and fresh-repeat deltas; no zero-delta or automatic precision-equality assumption."}
    output.write_text(json.dumps(plan, indent=2) + "\n")
    return {"plan": str(output), "request_count": len(requests),
            "http_groups": len(plan["execution_groups"]), "prompt_tokens_total": sum(r["prompt_len"] for r in requests),
            "max_prompt_len": max(r["prompt_len"] for r in requests), "executed": False}


def analyze(plan_path, responses_path, output):
    plan = json.loads(plan_path.read_text())
    responses = json.loads(responses_path.read_text())
    raw = responses["responses"]
    records, failures, comparisons = {}, [], {}
    for item in plan["requests"]:
        label = item["label"]
        assert digest(item["payload"]["input_ids"]) == item["sha256"]
        if label not in raw:
            failures.append(label + ": missing response")
            continue
        response = raw[label]
        meta = response.get("meta_info", {})
        rows = meta.get("output_token_ids_logprobs", [])
        entries = rows[0] if len(rows) == 1 else []
        typed_entries = isinstance(entries, list) and all(
            isinstance(x, list) and len(x) >= 2 and type(x[1]) is int
            and type(x[0]) in (int, float) for x in entries
        )
        values = {x[1]: float(x[0]) for x in entries} if typed_entries else {}
        valid_vector = typed_entries and len(entries) == len(PROBES) and set(values) == set(PROBES) and all(math.isfinite(v) for v in values.values())
        if not valid_vector:
            failures.append(label + ": invalid forced-token logprob vector")
        if meta.get("cached_tokens") != item["expected_cached_tokens"]:
            failures.append(label + ": unexpected cached prefix")
        if meta.get("prompt_tokens") != item["prompt_len"]:
            failures.append(label + ": unexpected prompt token count")
        if meta.get("id") != item["payload"]["rid"]:
            failures.append(label + ": response request ID mismatch")
        output_ids = response.get("output_ids")
        valid_output = (isinstance(output_ids, list) and len(output_ids) == 1
                        and type(output_ids[0]) is int and 0 <= output_ids[0] < plan["vocab_size"]
                        and type(meta.get("completion_tokens")) is int
                        and meta.get("completion_tokens") == 1)
        if not valid_output:
            failures.append(label + ": expected exactly one committed output token")
        records[label] = {"prompt_sha256": item["sha256"], "cached_tokens": meta.get("cached_tokens"),
                          "valid_forced_logprob_vector": valid_vector,
                          "forced_logprobs": {k: v if math.isfinite(v) else None for k, v in values.items()},
                          "output_ids": output_ids if valid_output else None,
                          "output_top_logprobs": meta.get("output_top_logprobs")}
        reference = item.get("compare_to")
        if reference:
            ref_item = next(r for r in plan["requests"] if r["label"] == reference)
            assert item["payload"]["input_ids"] == ref_item["payload"]["input_ids"]
            ref = records.get(reference)
            aligned = valid_vector and ref is not None and ref["valid_forced_logprob_vector"]
            comparisons[label] = {"reference": reference,
                                  "max_abs_forced_logprob_delta": max(abs(values[k]-ref["forced_logprobs"][k]) for k in PROBES) if aligned else None,
                                  "same_greedy_next_token": (records[label]["output_ids"] == ref["output_ids"])
                                      if ref and records[label]["output_ids"] is not None and ref["output_ids"] is not None else None}
    receipts = responses.get("seed_geometry", {})
    geometry = {}
    for label, expected in plan["expected_seed_geometry"].items():
        observed = receipts.get(label)
        geometry[label] = {"expected_source_geometry": expected, "observed": observed,
                           "status": "not_exercised_without_receipt" if observed is None else "receipt_requires_source_review"}
    duplicate_noise = {"partial": comparisons.get("partial-fresh-b"), "long": comparisons.get("long-fresh-b")}
    report = {"schema": 1, "configuration_evidence": responses.get("configuration_evidence"),
              "structural_cache_status": "PASS" if not failures else "FAIL",
              "numerical_equivalence_status": "UNASSESSED",
              "duplicate_control_noise": duplicate_noise,
              "structural_failures": failures, "comparisons": comparisons, "records": records,
              "seed_geometry": geometry,
              "qualification": "Numerical deltas require review against fresh controls and same-configuration evidence. No precision-equality pass is inferred."}
    output.write_text(json.dumps(report, indent=2) + "\n")
    return {"report": str(output), "structural_cache_status": report["structural_cache_status"],
            "numerical_equivalence_status": "UNASSESSED", "structural_failures": failures,
            "duplicate_control_noise": duplicate_noise, "comparisons": comparisons}


def batch_payload(items):
    if len(items) == 1:
        return items[0]["payload"]
    keys = set(items[0]["payload"])
    assert all(set(item["payload"]) == keys for item in items)
    # This field is scalar in GenerateReqInput; all other fields used here
    # support per-request values, including nested token_ids_logprob lists.
    return {key: (False if key == "return_text_in_logprobs" else [item["payload"][key] for item in items]) for key in keys}


def run(plan_path, base_url, output, evidence, deadline_seconds):
    if not math.isfinite(deadline_seconds) or deadline_seconds <= 0:
        raise ValueError("deadline must be finite and positive")
    plan = json.loads(plan_path.read_text())
    items = {item["label"]: item for item in plan["requests"]}
    result = {"schema": 1, "base_url": base_url, "responses": {}, "requests": {},
              "configuration_evidence": {"path": str(evidence), "text": evidence.read_text()},
              "expected_source_seed_geometry": plan["expected_seed_geometry"],
              "observed_gpu_snapshot_values": False}
    started = time.monotonic()
    deadline = started + deadline_seconds
    for labels in plan["execution_groups"]:
        selected = [items[label] for label in labels]
        body = batch_payload(selected)
        for item in selected:
            assert digest(item["payload"]["input_ids"]) == item["sha256"]
            result["requests"][item["label"]] = {"rid": item["payload"]["rid"],
                "prompt_len": item["prompt_len"], "prompt_sha256": item["sha256"],
                "input_ids": item["payload"]["input_ids"], "cache_salt": item["payload"]["cache_salt"]}
        remaining = deadline-time.monotonic()
        try:
            if remaining <= 0:
                raise TimeoutError("overall request deadline exceeded")
            request = urllib.request.Request(base_url.rstrip("/")+"/generate",
                json.dumps(body).encode(), {"Content-Type": "application/json"}, method="POST")
            with urllib.request.urlopen(request, timeout=remaining) as handle:
                response = json.load(handle)
            values = response if isinstance(response, list) else [response]
            if len(values) != len(labels):
                raise ValueError("batched response count does not match request count")
            for label, value in zip(labels, values, strict=True):
                result["responses"][label] = value
        except Exception as exc:
            result["error"] = {"labels": labels, "type": type(exc).__name__, "message": str(exc)}
            break
        finally:
            result["wall_seconds"] = time.monotonic()-started
            output.write_text(json.dumps(result, indent=2)+"\n")
    result["completed_requests"] = len(result["responses"])
    output.write_text(json.dumps(result, indent=2)+"\n")
    return {"responses": str(output), "completed_requests": result["completed_requests"],
            "expected_requests": len(items), "wall_seconds": result["wall_seconds"], "error": result.get("error")}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    p = sub.add_parser("prepare")
    p.add_argument("output", type=Path)
    a = sub.add_parser("analyze")
    a.add_argument("plan", type=Path)
    a.add_argument("responses", type=Path)
    a.add_argument("output", type=Path)
    r = sub.add_parser("run", help="Execute the prepared requests inside the parent's authorized model arm")
    r.add_argument("plan", type=Path)
    r.add_argument("--base-url", required=True)
    r.add_argument("--output", type=Path, required=True)
    r.add_argument("--configuration-evidence", type=Path, required=True)
    r.add_argument("--deadline-seconds", type=float, default=120)
    args = parser.parse_args()
    if args.action == "prepare":
        summary = prepare(args.output)
    elif args.action == "analyze":
        summary = analyze(args.plan, args.responses, args.output)
    else:
        summary = run(args.plan, args.base_url, args.output, args.configuration_evidence, args.deadline_seconds)
    print(json.dumps(summary, indent=2))
    if args.action == "analyze" and summary["structural_cache_status"] != "PASS":
        raise SystemExit(1)
    if args.action == "run" and (summary["error"] or summary["completed_requests"] != summary["expected_requests"]):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
