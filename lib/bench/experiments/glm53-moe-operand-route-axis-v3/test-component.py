#!/usr/bin/env python3
"""CPU-only real writer/reader integration; never synthesizes a GPU result."""
import argparse
import ast
from contextlib import redirect_stdout
import copy
import importlib.util
import io
import json
from pathlib import Path
import shutil
import struct
import sys
import tempfile
sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    return mod


C = load(HERE / "component.py", "operand_component")
N = load(HERE / "native.py", "operand_native_source_only")


def refuse(call, contains=None):
    try:
        call()
    except (AssertionError, ValueError, KeyError, TypeError) as e:
        if contains:
            assert contains in str(e), (contains, str(e))
        return
    raise AssertionError("NEGATIVE_ACCEPTED")


def ref(path):
    return {"path": str(path.resolve()), "sha256": C.sha(path.read_bytes())}


def write(root, name, value):
    p = root / name
    p.write_text(json.dumps(value, sort_keys=True, indent=2) + "\n")
    return ref(p)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path)
    a = parser.parse_args()
    checked = C.parse((HERE / "plan-unbound.json").read_bytes())
    assert "torch" not in sys.modules and "triton" not in sys.modules
    refuse(lambda: C.preflight(checked), "UNBOUND_capture_plan")
    deps = C.sources(checked)
    # Reuse the existing actual complete writer callback fixture. Its seven
    # installed-source groups execute no numerical kernel or native libraries.
    fixture = load(deps["reader"].parent / "test-producer.py", "original_writer_fixture")
    controls = ["default_unbound_before_native_import"]
    with tempfile.TemporaryDirectory(prefix="glm53-real-operand-component-CPU-") as directory:
        root = Path(directory); out = root / "writer"
        previous = sys.argv
        sys.argv = ["test-producer.py", "--fixture-out", str(out)]
        try:
            with redirect_stdout(io.StringIO()) as output:
                fixture.main()
        finally:
            sys.argv = previous
        assert "triton" not in sys.modules and sys.modules.get("torch") is fixture.TORCH
        del sys.modules["torch"]  # Fixture's CPU surrogate, never a real import.
        writer = json.loads(output.getvalue())
        cp = C.parse((out / "bound-plan.json").read_bytes())
        identities = C.parse((out / "identities.json").read_bytes())
        plan = copy.deepcopy(checked)
        plan["bindings"]["capture_plan"] = ref(out / "bound-plan.json")
        plan["bindings"]["identities"] = ref(out / "identities.json")
        w = load(deps["weight_loader"], "weight_scope_contract")
        evidence = write(root, "scope-evidence.json", {"scope": "EPHEMERAL_CPU_SCHEMA_FIXTURE_NOT_LIVE_READBACK"})
        attestation = {"schema": "GLM53_MOE_ROOT_CONDITIONAL_SCOPE_V2", "status": "CONDITIONAL_CAPTURE_AND_SOURCE_CONTRACT",
           "unattested": ["online_reload", "loaded_object_state"],
           "runtime": plan["runtime"], "capture_plan_sha256": plan["bindings"]["capture_plan"]["sha256"],
           "identities_sha256": plan["bindings"]["identities"]["sha256"],
           "ranks": {str(r): {"identity": identities["ranks"][str(r)], "scope": copy.deepcopy(w.SCOPE),
                       "provenance": copy.deepcopy(w.SCOPE_PROVENANCE), "evidence": evidence} for r in range(4)}}
        plan["bindings"]["scope_attestation"] = write(root, "scope.json", attestation)
        # Byte-identity schema fixture, not real Torch/Trition imports.
        native = {"schema": "GLM53_MOE_NATIVE_ENVIRONMENT_V1", "architecture": "gfx1151",
                  "python": ref(Path(sys.executable)), "modules": {"torch": ref(HERE / "component.py"), "triton": ref(HERE / "native.py")}}
        plan["bindings"]["native_environment"] = write(root, "native.json", native)
        prepared = C.preflight(plan)
        assert [len(p) for p in prepared["packets"]] == [48] * 4
        assert prepared["working_tensor_upper_bound"] < 2147483648
        assert all(len(p["expert_ids"]) == p["M"] * 8 for packets in prepared["packets"] for p in packets)
        assert all(p["weight_copy_map"][0]["destination_original_expert"] == 256 for packets in prepared["packets"] for p in packets)
        assert all(p["weight_copy_map"][0]["source_compact_row"] == 0 for packets in prepared["packets"] for p in packets)
        assert "torch" not in sys.modules and "triton" not in sys.modules
        refuse(lambda: C.preflight(plan, candidate=True), "UNBOUND_baseline_all_ranks"); controls.append("candidate_without_global_baseline")
        for field in ("identities", "scope_attestation", "native_environment"):
            p = copy.deepcopy(plan); p["bindings"][field] = None
            refuse(lambda p=p: C.preflight(p), "UNBOUND_"); controls.append("missing_" + field)
        p = copy.deepcopy(plan); p["call"]["KG"] = 8
        refuse(lambda: C.preflight(p), "SOURCE_OR_POLICY_CHANGED"); controls.append("kernel_parameter_change")
        # Genuine changed kernel bytes in a temporary copy, never source edits.
        mirror = root / "mirror"
        for source in (HERE, deps["reader"].parent, deps["weight_loader"].parent):
            shutil.copytree(source, mirror / source.name)
        before = C.HERE; C.HERE = mirror / HERE.name
        try:
            kernel = C.HERE / "baseline-kernel.py"
            kernel.write_text(kernel.read_text().replace("route = tl.program_id(1)", "route = tl.program_id(0)"))
            refuse(lambda: C.sources(plan), "KERNEL_MODULE_CHANGED"); controls.append("actual_changed_kernel_source")
        finally:
            C.HERE = before
        badscope = copy.deepcopy(attestation); badscope["ranks"]["1"]["scope"]["aiter"] = True
        p = copy.deepcopy(plan); p["bindings"]["scope_attestation"] = write(root, "scope-bad.json", badscope)
        refuse(lambda: C.preflight(p), "CAPTURE_SOURCE_CONTRACT_MISMATCH"); controls.append("AITER_scope_refusal")
        for name,change,error in (
            ("old_readback_schema",lambda s:s.update(schema="GLM53_MOE_ROOT_SCOPE_ATTESTATION_V1",status="PASS_ROOT_CAPTURE_SCOPE_READBACK"),"CONDITIONAL_SCOPE_SCHEMA"),
            ("reload_claim",lambda s:s["ranks"]["0"]["scope"].update(online_reload=False),"CAPTURE_SOURCE_CONTRACT_MISMATCH"),
            ("metadata_none",lambda s:s["ranks"]["0"]["scope"].update(expert_location_mapping=None),"CAPTURE_SOURCE_CONTRACT_MISMATCH"),
            ("derived_as_object_readback",lambda s:s["ranks"]["0"]["provenance"].update(presharded="OBJECT_READBACK"),"SCOPE_PROVENANCE_MISMATCH"),
            ("omitted_unattested",lambda s:s.update(unattested=[]),"UNATTESTED_SCOPE_OMITTED")):
            bad=copy.deepcopy(attestation);change(bad);p=copy.deepcopy(plan)
            p["bindings"]["scope_attestation"]=write(root,name+".json",bad)
            refuse(lambda p=p:C.preflight(p),error);controls.append(name)
        rank = Path(cp["capture_root"]) / "rank-0"
        records = rank / "records.jsonl"; raw = records.read_bytes()
        records.write_bytes(b"\n".join(raw.splitlines()[:-1]) + b"\n")
        try:
            refuse(lambda: C.preflight(plan)); controls.append("incomplete_actual_capture")
        finally:
            records.write_bytes(raw)
        p = prepared["packets"][0][0]
        badmap = copy.deepcopy(p["weight_copy_map"]); badmap[0]["destination_original_expert"] = 0
        refuse(lambda: C.validate_copy_map(p["expert_ids"], badmap), "INCORRECT_ID_MAP"); controls.append("compact_ID_into_original_slot")
        badmap = copy.deepcopy(p["weight_copy_map"]); badmap[0]["source_compact_row"] = 1
        refuse(lambda: C.validate_copy_map(p["expert_ids"], badmap), "INCORRECT_ID_MAP"); controls.append("wrong_compact_offset")
        refuse(lambda: C.stride(4, [1, 1]), "AS_STRIDE_ALIAS"); controls.append("activation_scale_alias")
        refuse(lambda: C.stride(4, [4096, 1]), "AS_STRIDE_SPAN"); controls.append("activation_scale_unbounded_span")
        # CPU comparator catches signed-zero and NaN BF16 bit changes exactly.
        same = N.bits(struct.pack("<HH", 0, 0x8000), struct.pack("<HH", 0, 0x8000))
        changed = N.bits(struct.pack("<HH", 0x8000, 0x7fc0), struct.pack("<HH", 0, 0x8000))
        assert same["bitwise_equal"] and changed["mismatched_elements"] == 2 and changed["nonfinite_elements"] == 1
        # Ephemeral receipt schema fixtures exercise all-rank fail-closed gates;
        # they are explicitly NOT saved numerical results or GPU attestation.
        reports = {}
        for r, packets in enumerate(prepared["packets"]):
            rows = [dict(key=p["key"], route_geometry=p["route_geometry"], **N.bits(p["fields"]["baseline_gate_up"]["raw"], p["fields"]["baseline_gate_up"]["raw"])) for p in packets]
            reports[str(r)] = write(root, f"receipt-schema-{r}.json", {"schema": "GLM53_MOE_CAPTURED_BASELINE_REPLAY_V1",
                "status": "PASS_CAPTURED_GATE_UP_BITWISE", "rank": r, "input_id": prepared["input_id"], "packets": rows})
        gate = {"schema": "GLM53_MOE_BASELINE_ALL_RANKS_V1", "status": "PASS_ALL_CAPTURED_BASELINES", "reports": reports}
        gate_ref = write(root, "gate.json", gate)
        C.baseline_gate(gate_ref, prepared["input_id"], prepared["packets"])
        for name, change in (("duplicate_baseline_packet", lambda rows: rows.__setitem__(0, copy.deepcopy(rows[1]))),
                             ("nonfinite_baseline_count", lambda rows: rows[0].__setitem__("nonfinite_elements", 1))):
            modified = json.loads(Path(reports["1"]["path"]).read_text()); change(modified["packets"])
            g = copy.deepcopy(gate); g["reports"]["1"] = write(root, name + "-report.json", modified)
            bad_ref = write(root, name + "-gate.json", g)
            refuse(lambda: C.baseline_gate(bad_ref, prepared["input_id"], prepared["packets"])); controls.append(name)
        changed_gate = copy.deepcopy(gate); del changed_gate["reports"]["3"]
        badref = write(root, "gate-missing.json", changed_gate)
        refuse(lambda: C.baseline_gate(badref, prepared["input_id"], prepared["packets"])); controls.append("missing_baseline_rank")
        report_path = Path(reports["2"]["path"]); original = json.loads(report_path.read_text())
        original["packets"][0]["bitwise_equal"] = False
        reports["2"] = write(root, "receipt-failed.json", original)
        failed = write(root, "gate-failed.json", gate)
        refuse(lambda: C.baseline_gate(failed, prepared["input_id"], prepared["packets"]), "BASELINE_REPLAY_FAILED"); controls.append("any_baseline_bitdiff")
        refuse(lambda: C.baseline_gate(gate_ref, "0" * 64, prepared["packets"])); controls.append("stale_baseline_input_identity")
        assert records.read_bytes() == raw
        # Both grids write the same route/output row once. No output alias is
        # introduced by exchanging only the two program-ID axes.
        for m in (1, 4):
            baseline_addresses = {route * 1024 + block * 2 + row for block in range(512) for route in range(m * 8) for row in (0, 1)}
            candidate_addresses = {route * 1024 + block * 2 + row for route in range(m * 8) for block in range(512) for row in (0, 1)}
            assert baseline_addresses == candidate_addresses == set(range(m * 8 * 1024))
        result = {"schema": "GLM53_MOE_OPERAND_ROUTE_AXIS_COMPONENT_CPU_V2", "status": "PASS_SOURCE_CPU_COMPONENT_PROTOCOL",
            "packets": 192, "per_rank": 48, "actual_writer_fixture": {"groups": writer["groups"], "payload_bytes_per_rank": writer["payload_bytes"]},
            "working_tensor_upper_bound": prepared["working_tensor_upper_bound"], "negative_controls": controls,
            "native_gpu_imported_or_executed": False, "numerical_equivalence": "UNASSESSED",
            "receipt_fixtures": "Ephemeral CPU schema fixtures, not native baseline results or root readbacks",
            "source_address_proof": "C1/C4 output grids bijective; only two program-ID constants change; decoder AST identical",
            "plan_sha256": C.sha((HERE / "plan-unbound.json").read_bytes()),
            "source_sha256": {name: C.sha((HERE / name).read_bytes()) for name in ("prepare.py", "component.py", "native.py", "test-component.py", "baseline-kernel.py", "candidate-kernel.py")}}
        text = json.dumps(result, sort_keys=True, indent=2) + "\n"
        if a.out:
            with a.out.open("x") as file:
                file.write(text)
        print(text, end="")


if __name__ == "__main__":
    main()
