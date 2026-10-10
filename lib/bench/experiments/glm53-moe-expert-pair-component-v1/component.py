#!/usr/bin/env python3
"""Saved-only CPU preflight; importing this file never imports Torch/Triton."""
import argparse
import ast
import copy
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import struct
import sys
sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent


def sha(data):
    return hashlib.sha256(data).hexdigest()


def digest(value):
    return sha(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode())


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    return mod


def read(ref, cap=131072):
    assert isinstance(ref, dict) and set(ref) == {"path", "sha256"}, "UNBOUND_OR_BAD_REFERENCE"
    assert isinstance(ref["path"], str) and Path(ref["path"]).is_absolute()
    p = Path(ref["path"])
    assert p.is_file() and not p.is_symlink() and p.stat().st_size <= cap, "REFERENCE_FILE"
    raw = p.read_bytes(); assert sha(raw) == ref["sha256"], "REFERENCE_HASH"
    return raw


def parse(raw):
    def pairs(values):
        d = {}
        for k, v in values:
            assert k not in d, "DUPLICATE_JSON_KEY"
            d[k] = v
        return d
    def reject(value):
        raise ValueError("NONFINITE_JSON")
    return json.loads(raw, object_pairs_hook=pairs, parse_constant=reject)


def sources(plan):
    checked = parse((HERE / "plan-unbound.json").read_bytes())
    assert set(plan) == set(checked), "PLAN_SCHEMA"
    assert {k: v for k, v in plan.items() if k != "bindings"} == {k: v for k, v in checked.items() if k != "bindings"}, "SOURCE_OR_POLICY_CHANGED"
    assert set(plan["bindings"]) == set(checked["bindings"]), "BINDING_SCHEMA"
    dependencies = {}
    for key, ref in plan["dependencies"].items():
        path = HERE.parent / ref["path"]
        assert sha(path.read_bytes()) == ref["sha256"], "DEPENDENCY_SOURCE_CHANGED"
        dependencies[key] = path
    package = Path(plan["runtime"]) / "lib/python3.13/site-packages/sglang"
    for name, pin in plan["installed_sources"].items():
        assert sha((package / name).read_bytes()) == pin, "INSTALLED_KERNEL_CHANGED"
    for name, pin in plan["kernel_modules"].items():
        assert sha((HERE / name).read_bytes()) == pin, "KERNEL_MODULE_CHANGED"
    for name, pin in plan["component_sources"].items():
        assert sha((HERE / name).read_bytes()) == pin, "COMPONENT_SOURCE_CHANGED"
    for ref in plan["graph_api_sources"]:
        read(ref, 128 * 1024 * 1024)
    return dependencies


def stride(m, steps):
    assert isinstance(steps, list) and len(steps) == 2 and all(type(v) is int and v > 0 for v in steps), "AS_STRIDE_DOMAIN"
    offsets = [row * steps[0] + col * steps[1] for row in range(m) for col in range(32)]
    assert len(set(offsets)) == m * 32, "AS_STRIDE_ALIAS"
    assert max(offsets) < 4096, "AS_STRIDE_SPAN"
    return max(offsets) + 1


def slots(ids, weights):
    assert len(ids) == len(weights) and all(type(e) is int and -1 <= e < 288 for e in ids)
    assert all(math.isfinite(w) and w >= 0 for w in weights)
    return sorted({e for e, w in zip(ids, weights, strict=True) if e >= 0 and w != 0})


def weight_copy_map(experts):
    assert experts == sorted(set(experts)) and len(experts) <= 32 and all(type(e) is int and 0 <= e < 288 for e in experts), "EXPERT_SLOT_MAP"
    # Source is compact, destination is the original 288-expert slot space.
    return [{"source_compact_row": i, "destination_original_expert": expert} for i, expert in enumerate(experts)]


def validate_copy_map(experts, entries):
    expected = weight_copy_map(experts)
    assert isinstance(entries, list) and len(entries) == len(expected), "INCORRECT_ID_MAP"
    assert all(set(a) == set(b) and all(type(a[k]) is int and a[k] == b[k] for k in b)
               for a, b in zip(entries, expected, strict=True)), "INCORRECT_ID_MAP"


def packet_table(root, capture_plan, rank, reader, expected_hashes):
    path = root / f"rank-{rank}"
    raw = reader.regular(path / "operands.bin")
    encoded = reader.regular(path / "records.jsonl")
    assert sha(raw) == expected_hashes["operands.bin"] and sha(encoded) == expected_hashes["records.jsonl"], "CAPTURE_CHANGED_DURING_PREFLIGHT"
    records = [reader.parse(line) for line in encoded.splitlines()]
    batches = {(r["cohort"], r["step"]): r for r in records if r["kind"] == "step"}
    dispatch = {(r["cohort"], r["step"], r["layer"]): r for r in records if r["kind"] == "dispatch"}
    packets = {}
    for r in records:
        if r["kind"] not in ("operand_routes", "operand_quantized", "operand_baseline") or r["layer"] not in (3, 24, 44):
            continue
        key = (r["cohort"], r["step"], r["layer"])
        packet = packets.setdefault(key, {"rank": rank, "key": list(key), "fields": {}})
        for f in r["fields"]:
            start = r["offset"] + f["offset"]
            assert f["name"] not in packet["fields"], "DUPLICATE_OPERAND"
            packet["fields"][f["name"]] = {"description": f, "raw": raw[start:start + f["bytes"]]}
    expected = {(c["label"], s, layer) for c in capture_plan["cohorts"] for s in range(4) for layer in (3, 24, 44)}
    assert set(packets) == expected and len(packets) == 48, "MISSING_SELECTED_PACKET"
    ordered = []
    for c in capture_plan["cohorts"]:
        for step in range(4):
            for layer in (3, 24, 44):
                key = (c["label"], step, layer); p = packets[key]; m = c["actual_M"]
                assert set(p["fields"]) == {"topk_ids", "topk_weights", "BF16_input", "FP8_input", "activation_scales", "baseline_gate_up"}
                p["M"] = m; p["peers"] = batches[key[:2]]["peers"]; p["dispatch"] = dispatch[key]
                p["ids"] = [x[0] for x in struct.iter_unpack("<i", p["fields"]["topk_ids"]["raw"])]
                weights = [x[0] for x in struct.iter_unpack("<f", p["fields"]["topk_weights"]["raw"])]
                p["expert_ids"] = slots(p["ids"], weights)
                p["weight_copy_map"] = weight_copy_map(p["expert_ids"])
                active = [e for e, w in zip(p["ids"], weights, strict=True) if e >= 0 and w != 0]
                p["route_geometry"] = {"active_slots": len(active), "unique_experts": len(p["expert_ids"]),
                    "expert_multiplicity": [[e, active.count(e)] for e in p["expert_ids"]]}
                p["scale_span"] = stride(m, p["dispatch"]["A_scale_stride"])
                assert p["dispatch"]["branch"] == "gfx1151_fp8_moe_gemv_BN2_KG16" and p["dispatch"]["output_shape"] == [m * 8, 1024]
                ordered.append(p)
    return ordered


def baseline_gate(ref, input_id, all_packets):
    gate = parse(read(ref))
    assert set(gate) == {"schema", "status", "reports"} and gate["schema"] == "GLM53_MOE_BASELINE_ALL_RANKS_V2"
    assert gate["status"] == "PASS_ALL_CAPTURED_BASELINES" and set(gate["reports"]) == {"0", "1", "2", "3"}
    for rank in range(4):
        report = parse(read(gate["reports"][str(rank)], 512 * 1024))
        assert report["schema"] == "GLM53_MOE_CAPTURED_BASELINE_REPLAY_V2" and report["status"] == "PASS_CAPTURED_GATE_UP_BITWISE"
        assert type(report["rank"]) is int and report["rank"] == rank and report["input_id"] == input_id
        expected = {tuple(p["key"]): sha(p["fields"]["baseline_gate_up"]["raw"]) for p in all_packets[rank]}
        geometries = {tuple(p["key"]): p["route_geometry"] for p in all_packets[rank]}
        rows = report["packets"]
        assert all(isinstance(p["key"], list) and len(p["key"]) == 3 and type(p["key"][0]) is str
                   and type(p["key"][1]) is int and type(p["key"][2]) is int for p in rows), "BASELINE_KEY_DOMAIN"
        assert len(rows) == 48 and {tuple(p["key"]) for p in rows} == set(expected), "BASELINE_COHORT_INCOMPLETE"
        assert all(set(p) == {"key", "route_geometry", "bitwise_equal", "mismatched_elements", "nonfinite_elements",
                             "first_differences", "captured_sha256", "actual_sha256"} for p in rows), "BASELINE_PACKET_SCHEMA"
        assert all(p["bitwise_equal"] is True and type(p["mismatched_elements"]) is int and p["mismatched_elements"] == 0
                   and type(p["nonfinite_elements"]) is int and p["nonfinite_elements"] == 0 and p["first_differences"] == []
                   and p["route_geometry"] == geometries[tuple(p["key"])]
                   and p["captured_sha256"] == p["actual_sha256"] == expected[tuple(p["key"])] for p in rows), "BASELINE_REPLAY_FAILED"
        rows = report["graph_baseline_packets"]
        assert all(isinstance(p["key"], list) and len(p["key"]) == 3 and type(p["key"][0]) is str
                   and type(p["key"][1]) is int and type(p["key"][2]) is int for p in rows), "GRAPH_BASELINE_KEY_DOMAIN"
        assert len(rows) == 48 and {tuple(p["key"]) for p in rows} == set(expected), "GRAPH_BASELINE_COHORT_INCOMPLETE"
        assert all(set(p) == {"key", "route_geometry", "bitwise_equal", "mismatched_elements", "nonfinite_elements",
            "first_differences", "captured_sha256", "actual_sha256", "graph_microseconds", "repeat_count",
            "kernel_average_microseconds", "topology", "output_sentinel_overwritten"} for p in rows), "GRAPH_BASELINE_PACKET_SCHEMA"
        topology = {"node_count": 18, "event_record_nodes": 2, "kernel_nodes": 16, "edges": 17,
                    "retained_event_handles_match": True, "linear_event_kernel_event_chain": True}
        assert all(type(p["repeat_count"]) is int and p["repeat_count"] == 16
            and p["topology"] == topology and all(type(p["topology"][k]) is type(v) for k, v in topology.items())
            and p["output_sentinel_overwritten"] is True
            and type(p["graph_microseconds"]) in (int, float) and math.isfinite(p["graph_microseconds"]) and p["graph_microseconds"] > 0
            and type(p["kernel_average_microseconds"]) in (int, float) and p["kernel_average_microseconds"] == p["graph_microseconds"] / 16
            and p["bitwise_equal"] is True and type(p["mismatched_elements"]) is int and p["mismatched_elements"] == 0
            and type(p["nonfinite_elements"]) is int and p["nonfinite_elements"] == 0 and p["first_differences"] == []
            and p["route_geometry"] == geometries[tuple(p["key"])]
            and p["captured_sha256"] == p["actual_sha256"] == expected[tuple(p["key"])] for p in rows), "GRAPH_BASELINE_REPLAY_FAILED"
    return gate


def preflight(plan, *, candidate=False):
    # Refuse unbound BEFORE any native/GPU module import.
    for key in ("capture_plan", "identities", "scope_attestation", "native_environment"):
        assert plan.get("bindings", {}).get(key) is not None, "UNBOUND_" + key
    if candidate:
        assert plan["bindings"].get("baseline_all_ranks") is not None, "UNBOUND_baseline_all_ranks"
    deps = sources(plan)
    reader = load(deps["reader"], "strict_saved_operands")
    weights = load(deps["weight_loader"], "strict_checkpoint_ranges")
    cp = parse(read(plan["bindings"]["capture_plan"]))
    identities = parse(read(plan["bindings"]["identities"]))
    scope = parse(read(plan["bindings"]["scope_attestation"]))
    native = parse(read(plan["bindings"]["native_environment"]))
    wplan = parse(deps["weight_plan"].read_bytes())
    assert wplan["runtime"] == plan["runtime"] and wplan["observer_rebase"]["build_receipt_sha256"] == "57681128f9c3cda58fe3ae47147fa410e21b66a7de8f2e3e08d0ed567d036c32"
    weights.validate(wplan, "/models/GLM-5.3-Flash-FP8")
    package = Path(plan["runtime"]) / "lib/python3.13/site-packages/sglang"
    assert all(sha((package / name).read_bytes()) == pin for name, pin in cp["source_sha256"].items()), "CAPTURE_SOURCE_NOT_INSTALLED"
    assert scope["schema"] == "GLM53_MOE_ROOT_CONDITIONAL_SCOPE_V2" and scope["status"] == "CONDITIONAL_CAPTURE_AND_SOURCE_CONTRACT", "CONDITIONAL_SCOPE_SCHEMA"
    assert scope["unattested"] == ["online_reload", "loaded_object_state"], "UNATTESTED_SCOPE_OMITTED"
    assert scope["runtime"] == plan["runtime"] and scope["capture_plan_sha256"] == plan["bindings"]["capture_plan"]["sha256"]
    assert scope["identities_sha256"] == plan["bindings"]["identities"]["sha256"] and set(scope["ranks"]) == {"0", "1", "2", "3"}
    for rank in range(4):
        r = scope["ranks"][str(rank)]
        assert set(r) == {"identity", "scope", "evidence", "provenance"} and r["identity"] == identities["ranks"][str(rank)]
        assert weights.exact(r["scope"], weights.SCOPE), "CAPTURE_SOURCE_CONTRACT_MISMATCH"
        assert weights.exact(r["provenance"], weights.SCOPE_PROVENANCE), "SCOPE_PROVENANCE_MISMATCH"
        read(r["evidence"], 4 * 1024 * 1024)  # Root publisher binds saved observations and source derivations, never an object readback.
    assert native["schema"] == "GLM53_MOE_NATIVE_ENVIRONMENT_V1" and native["architecture"] == "gfx1151"
    assert set(native["modules"]) == {"torch", "triton"}
    read(native["python"], 64 * 1024 * 1024)
    for ref in native["modules"].values():
        read(ref, 4 * 1024 * 1024)
    structure = reader.capture(Path(cp["capture_root"]), cp, identities)
    all_packets = [packet_table(Path(cp["capture_root"]), cp, rank, reader, structure["ranks"][rank]["file_sha256"]) for rank in range(4)]
    input_id = digest({"source_policy": {k: v for k, v in plan.items() if k != "bindings"},
        "bindings": {k: v for k, v in plan["bindings"].items() if k != "baseline_all_ranks"}, "capture_structure": structure})
    for packets in all_packets:
        for p in packets:
            validate_copy_map(p["expert_ids"], p["weight_copy_map"])
    if candidate:
        baseline_gate(plan["bindings"]["baseline_all_ranks"], input_id, all_packets)
    working = 288 * 1024 * 4096 + 288 * 8 * 32 * 4 + 4194304 + 4096 * 4 + 3 * 4 * 8 * 1024 * 2 + 4 * 4096 + 4 * 8 * 8 + plan["timing"]["flush_bytes"] + 256
    assert working < plan["device_working_bytes_limit"]
    return {"packets": all_packets, "weights": weights, "weight_plan": wplan, "input_id": input_id,
            "native_environment": native, "structure": structure, "working_tensor_upper_bound": working}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--plan", type=Path, default=HERE / "plan-unbound.json")
    p.add_argument("--plan-sha256")
    p.add_argument("--rank", type=int, choices=range(4), default=0)
    p.add_argument("--mode", choices=("baseline", "candidate"), default="baseline")
    p.add_argument("--out", type=Path)
    p.add_argument("--run", action="store_true")
    args = p.parse_args()
    raw = args.plan.read_bytes()
    if args.run:
        assert args.plan_sha256 and sha(raw) == args.plan_sha256, "BOUND_PLAN_HASH_REQUIRED"
        assert args.out is not None and args.out.is_absolute() and not args.out.exists(), "FRESH_OUTPUT_REQUIRED"
    plan = parse(raw); prepared = preflight(plan, candidate=args.mode == "candidate")
    if not args.run:
        print(json.dumps({"status": "PASS_CPU_PREFLIGHT_ONLY", "input_id": prepared["input_id"],
            "packets_per_rank": [len(p) for p in prepared["packets"]], "working_tensor_upper_bound": prepared["working_tensor_upper_bound"],
            "numerical_equivalence": "UNASSESSED", "GPU_imported": False}, sort_keys=True))
        return
    runner = load(HERE / "native.py", "captured_operand_native")
    if runner.run(args, plan, prepared) is not True:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
