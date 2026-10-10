"""Native execution is reachable only after complete component CPU preflight."""
import hashlib
import importlib.util
import json
from pathlib import Path
import struct
import sys
import time


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def bits(actual, expected):
    assert len(actual) == len(expected) and len(actual) % 2 == 0
    a = [x[0] for x in struct.iter_unpack("<H", actual)]
    b = [x[0] for x in struct.iter_unpack("<H", expected)]
    differing = [i for i, pair in enumerate(zip(a, b, strict=True)) if pair[0] != pair[1]]
    return {"bitwise_equal": not differing, "mismatched_elements": len(differing),
            "nonfinite_elements": sum((v & 0x7f80) == 0x7f80 for v in a),
            "first_differences": [{"element": i, "actual_bits": a[i], "captured_bits": b[i]} for i in differing[:16]],
            "captured_sha256": sha(expected), "actual_sha256": sha(actual)}


def run(args, plan, prepared):
    # Neither module is imported by default or by CPU qualification.
    import torch
    import triton
    env = prepared["native_environment"]
    assert Path(sys.executable).resolve() == Path(env["python"]["path"]).resolve()
    for name, module in (("torch", torch), ("triton", triton)):
        path = Path(module.__file__).resolve()
        assert path == Path(env["modules"][name]["path"]) and sha(path.read_bytes()) == env["modules"][name]["sha256"]
    assert "gfx1151" in torch.cuda.get_device_properties(0).gcnArchName and torch.version.hip
    torch.cuda.set_device(0)
    assert not torch.cuda.is_current_stream_capturing()
    args.out.mkdir(parents=True, exist_ok=False)
    trace = (args.out / "progress.jsonl").open("x")
    started = time.monotonic(); deadline = started + plan["timing"]["native_seconds_limit"]
    def publish(row):
        trace.write(json.dumps(row, sort_keys=True, allow_nan=False) + "\n"); trace.flush()
    def bound():
        assert time.monotonic() < deadline, "NATIVE_TIME_BOUND"
        assert torch.cuda.max_memory_allocated() <= plan["device_working_bytes_limit"], "DEVICE_WORKING_BUDGET"
    def module(name):
        path = Path(__file__).parent / (name + "-kernel.py")
        assert sha(path.read_bytes()) == plan["kernel_modules"][path.name]
        spec = importlib.util.spec_from_file_location("captured_" + name, path)
        loaded = importlib.util.module_from_spec(spec); spec.loader.exec_module(loaded)
        return loaded._gfx1151_fp8_moe_gemv
    compiler_path = Path(__file__).parent / "compiler-evidence.py"
    assert sha(compiler_path.read_bytes()) == plan["component_sources"][compiler_path.name]
    spec = importlib.util.spec_from_file_location("compiled_host_evidence", compiler_path)
    compiler_module = importlib.util.module_from_spec(spec); spec.loader.exec_module(compiler_module)
    compiler = compiler_module.CompiledEvidence()
    baseline = compiler.wrap("baseline", module("baseline"))
    call_path = Path(__file__).parent / "call-adapter.py"
    assert sha(call_path.read_bytes()) == plan["component_sources"][call_path.name]
    spec = importlib.util.spec_from_file_location("pair_call_adapter", call_path)
    calls = importlib.util.module_from_spec(spec); spec.loader.exec_module(calls)
    candidate = None
    if args.mode == "candidate":
        pair_path = Path(__file__).parent / "pair-kernel.py"
        assert sha(pair_path.read_bytes()) == plan["kernel_modules"][pair_path.name]
        spec = importlib.util.spec_from_file_location("captured_pair_kernels", pair_path)
        pair_module = importlib.util.module_from_spec(spec); spec.loader.exec_module(pair_module)
        launch_path = Path(__file__).parent / "launch.py"
        assert sha(launch_path.read_bytes()) == plan["component_sources"][launch_path.name]
        spec = importlib.util.spec_from_file_location("captured_pair_launch", launch_path)
        launcher = importlib.util.module_from_spec(spec); spec.loader.exec_module(launcher)
        candidate = calls.CandidateCall(launcher.launch, baseline, compiler.wrap("metadata", pair_module.pair_original_routes32),
            compiler.wrap("paired", pair_module._gfx1151_fp8_moe_gemv_pair2))
    tensor_base = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    packets = prepared["packets"][args.rank]
    def cpu(raw, dtype, shape):
        # Reinterpret bytes; never numerically cast UINT8 into FP8/BF16.
        return torch.frombuffer(bytearray(raw), dtype=torch.uint8).view(dtype).reshape(shape)
    def operands(p):
        bound()
        experts = p["expert_ids"]
        if experts:
            w, s, receipt = prepared["weights"].reconstruct("/models/GLM-5.3-Flash-FP8", prepared["weight_plan"], p["key"][2], args.rank, experts)
            assert receipt["expert_ids"] == experts and receipt["weight"]["strides"] == [4194304, 4096, 1]
            for entry in p["weight_copy_map"]:
                i, e = entry["source_compact_row"], entry["destination_original_expert"]
                assert experts[i] == e  # Full original slots; original route IDs remain unchanged.
                B[e].copy_(cpu(w[i * 4194304:(i + 1) * 4194304], torch.float8_e4m3fn, (1024, 4096)).to("cuda"))
                Bs[e].copy_(cpu(s[i * 1024:(i + 1) * 1024], torch.float32, (8, 32)).to("cuda"))
            del w, s
        fields = p["fields"]; m = p["M"]
        A = cpu(fields["FP8_input"]["raw"], torch.float8_e4m3fn, (m, 4096)).to("cuda")
        As = torch.empty_strided((m, 32), tuple(p["dispatch"]["A_scale_stride"]), dtype=torch.float32, device="cuda")
        As.copy_(cpu(fields["activation_scales"]["raw"], torch.float32, (m, 32)))
        ids = cpu(fields["topk_ids"]["raw"], torch.int32, (m, 8)).to("cuda")
        route = cpu(fields["topk_weights"]["raw"], torch.float32, (m, 8)).to("cuda")
        C = torch.empty((m * 8, 1024), dtype=torch.bfloat16, device="cuda")
        bound()
        pairs = torch.full((32, 2), -2, dtype=torch.int32, device="cuda") if args.mode == "candidate" and m == 4 else None
        bound()
        return A, As, ids, route, pairs, C
    def launch(kernel, p, tensors, paired=False):
        if paired:
            kernel(p, tensors, B, Bs)
            return
        A, As, ids, route, pairs, C = tensors
        grid = (512, p["M"] * 8)
        kernel[grid](A, B, C, As, Bs, ids, route, 1024, 4096,
            As.stride(0), As.stride(1), 8, False, 2, 16, True, num_warps=4, num_stages=1)
    def output(tensors):
        return tensors[-1].detach().cpu().view(torch.uint8).numpy().tobytes()
    graph_path = Path(__file__).parent / "graph-timer.py"
    assert sha(graph_path.read_bytes()) == plan["component_sources"][graph_path.name]
    spec = importlib.util.spec_from_file_location("captured_repeat16_timer", graph_path)
    timers = importlib.util.module_from_spec(spec); spec.loader.exec_module(timers)
    hip_ref = plan["graph_api_sources"][-1]
    assert sha(Path(hip_ref["path"]).read_bytes()) == hip_ref["sha256"]
    api = None
    def graph(kernel, p, tensors, paired=False, empty=False):
        bound()
        return timers.RepetitionGraph(torch, api,
            (lambda: None) if empty else (lambda: launch(kernel, p, tensors, paired)),
            lambda: flush.zero_(), 0 if empty else plan["timing"]["graph_repeat_count"],
            kernels_per_call=calls.CandidateCall.kernel_nodes_per_call(p) if paired and not empty else 1)
    def checked_metadata(p, tensors, comparison):
        try:
            return candidate.readback(p, tensors, torch)
        except BaseException as exc:
            # Preserve any already-read C difference even when map validation
            # fails. This incomplete record can never satisfy the PASS parser.
            publish(dict(phase="pair_metadata_failure", key=p["key"], **comparison,
                error_class=type(exc).__name__, error_sha256=sha(str(exc).encode())))
            raise
    def graph_check(timer, p, tensors, paired=False):
        # A replay must overwrite sentinel output; capture-time output alone
        # cannot satisfy the graph numerical gate. All 16 use fixed read-only operands.
        tensors[-1].fill_(float("nan"))
        if paired and tensors[-2] is not None:
            tensors[-2].fill_(-2)
        sample = timer.sample()
        if paired:
            sample = calls.candidate_sample(sample)
        comparison = bits(output(tensors), p["fields"]["baseline_gate_up"]["raw"])
        row = dict(key=p["key"], route_geometry=p["route_geometry"], **sample,
            **comparison, topology=timer.topology,
            output_sentinel_overwritten=comparison["bitwise_equal"])
        if paired:
            row["metadata_evidence"] = checked_metadata(p, tensors, comparison)
            row["metadata_sentinel_overwritten"] = True if p["M"] == 4 else None
        return row
    report = {"schema": "GLM53_MOE_CAPTURED_BASELINE_REPLAY_V2" if args.mode == "baseline" else "GLM53_MOE_CAPTURED_EXPERT_PAIR_REPLAY_V1",
       "status": "RUNNING", "rank": args.rank, "input_id": prepared["input_id"], "packets": [],
       "scope": plan["scope"], "weights_scope": "Checkpoint reconstruction; validated against captured C below",
       "device_working_bytes_limit": plan["device_working_bytes_limit"], "model_graph_physical_roofline_equivalence": "UNASSESSED", "graph_events": plan["graph_events"],
       "timing_contract": plan["timing"], "graph_api_sources": plan["graph_api_sources"]}
    try:
        api = timers.HIPGraphAPI(hip_ref["path"])
        B = torch.zeros((288, 1024, 4096), dtype=torch.float8_e4m3fn, device="cuda")
        Bs = torch.zeros((288, 8, 32), dtype=torch.float32, device="cuda")
        # Entire local 48-packet baseline cohort before any candidate timing.
        for p in packets:
            tensors = operands(p); launch(baseline, p, tensors)
            row = dict(key=p["key"], route_geometry=p["route_geometry"], **bits(output(tensors), p["fields"]["baseline_gate_up"]["raw"]))
            report["packets"].append(row); publish(dict(phase="baseline", **row))
            del tensors
        if not all(p["bitwise_equal"] for p in report["packets"]):
            report["status"] = "FAIL_CAPTURED_GATE_UP_BITWISE"
            return False
        flush = torch.empty(plan["timing"]["flush_bytes"], dtype=torch.uint8, device="cuda")
        report["graph_baseline_packets"] = []
        for p in packets:
            tensors = operands(p); timer = graph(baseline, p, tensors)
            try:
                row = graph_check(timer, p, tensors)
                report["graph_baseline_packets"].append(row); publish(dict(phase="graph_baseline", **row))
                assert row["bitwise_equal"], "GRAPH_BASELINE_FRESH_OUTPUT_BITDIFF"
            finally:
                timer.reset()
            del tensors
        report["compiled_kernels"] = compiler.publish(args.out)
        report["status"] = "PASS_CAPTURED_GATE_UP_BITWISE"
        bound()
        if args.mode == "baseline":
            return True
        # Candidate correctness cohort also completes before timing. The CPU
        # preflight separately required all FOUR baseline receipts to pass.
        report["candidate_packets"] = []
        for p in packets:
            tensors = operands(p); launch(candidate, p, tensors, True)
            comparison = bits(output(tensors), p["fields"]["baseline_gate_up"]["raw"])
            row = dict(key=p["key"], **comparison, metadata_evidence=checked_metadata(p, tensors, comparison))
            report["candidate_packets"].append(row); publish(dict(phase="candidate_correctness", **row))
            del tensors
        if not all(p["bitwise_equal"] for p in report["candidate_packets"]):
            report["status"] = "FAIL_CANDIDATE_GATE_UP_BITWISE"
            return False
        report["graph_candidate_packets"] = []
        for p in packets:
            tensors = operands(p); timer = graph(candidate, p, tensors, True)
            try:
                row = graph_check(timer, p, tensors, True)
                report["graph_candidate_packets"].append(row); publish(dict(phase="graph_candidate_correctness", **row))
                assert row["bitwise_equal"], "GRAPH_CANDIDATE_FRESH_OUTPUT_BITDIFF"
            finally:
                timer.reset()
            del tensors
        controls_path = Path(__file__).parent / "route-controls.py"
        assert sha(controls_path.read_bytes()) == plan["component_sources"][controls_path.name]
        spec = importlib.util.spec_from_file_location("cloned_route_controls", controls_path)
        controls = importlib.util.module_from_spec(spec); spec.loader.exec_module(controls)
        report["route_controls"] = []
        control_origin = next(p for p in packets if p["M"] == 4)
        # Extra routes use resident reconstructed expert slots. This cohort is
        # NOT compared to captured C and is never a performance sample.
        for p in controls.make(control_origin):
            tensors = operands(p)
            tensors[-1].fill_(float("nan")); launch(baseline, p, tensors)
            reference = output(tensors)
            reference_zeros = controls.zero_slots(reference, p)
            tensors[-1].fill_(float("nan")); tensors[-2].fill_(-2)
            launch(candidate, p, tensors, True)
            actual = output(tensors)
            comparison = bits(actual, reference)
            comparison["baseline_reference_sha256"] = comparison.pop("captured_sha256")
            if not comparison["bitwise_equal"] or comparison["nonfinite_elements"]:
                publish(dict(phase="synthetic_route_control_bitdiff", case=p["control_case"], key=p["key"], **comparison))
                raise AssertionError("SYNTHETIC_BASELINE_REFERENCE_BITDIFF")
            row = dict(schema="GLM53_MOE_PAIR_SYNTHETIC_CONTROL_V1", case=p["control_case"], key=p["key"],
                reference_scope="ORIGINAL_BASELINE_ON_CLONED_ROUTES", input_sha256=controls.input_hash(p),
                output_sentinel_overwritten=comparison["bitwise_equal"],
                inactive_positive_zero_elements=controls.zero_slots(actual, p),
                reference_inactive_positive_zero_elements=reference_zeros,
                metadata_evidence=checked_metadata(p, tensors, comparison), **comparison)
            report["route_controls"].append(row); publish(dict(phase="synthetic_route_control", **row))
            assert row["bitwise_equal"] and row["nonfinite_elements"] == 0, "SYNTHETIC_BASELINE_REFERENCE_BITDIFF"
            del tensors
        report["compiled_kernels"] = compiler.publish(args.out)
        def measure(label, p, tensors, condition, captured):
            bound()
            if condition == "flush256MiB":
                flush.zero_()  # Outside event nodes; cache-conditioning, not physical traffic evidence.
            sample = captured[label].sample()
            comparison = {} if label == "empty" else bits(output(tensors), p["fields"]["baseline_gate_up"]["raw"])
            metadata = {}
            if label == "B":
                sample = calls.candidate_sample(sample)
                metadata = {"metadata_evidence": checked_metadata(p, tensors, comparison)}
            return dict(label=label, **sample, **comparison, **metadata)
        report["timings"] = []
        for p in packets:
            tensors = operands(p)
            captured = {}
            try:
                captured["A"] = graph(baseline, p, tensors)
                captured["B"] = graph(candidate, p, tensors, True)
                captured["empty"] = graph(baseline, p, tensors, empty=True)
                for label in ("A", "B"):
                    row = graph_check(captured[label], p, tensors, label == "B")
                    publish(dict(phase="timing_graph_freshness", label=label, **row))
                    assert row["bitwise_equal"], "TIMING_GRAPH_FRESH_OUTPUT_BITDIFF"
                for i in range(plan["timing"]["warmup_graph_replays"]):
                    label = "B" if i % 2 else "A"
                    row = measure(label, p, tensors, "warm", captured)
                    publish(dict(phase="graph_warmup", key=p["key"], order=i, **row))
                    assert row["bitwise_equal"], "WARM_GRAPH_OUTPUT_BITDIFF"
                for condition in plan["timing"]["conditions"]:
                    rows = []
                    for quartet in range(plan["timing"]["quartets_per_condition"]):
                        for order, label in enumerate(plan["timing"]["order"]):
                            row = dict(quartet=quartet, order=order, **measure(label, p, tensors, condition, captured))
                            rows.append(row); publish(dict(phase="timing", key=p["key"], condition=condition, **row))
                    controls = []
                    for i in range(plan["timing"]["same_kernel_AA_pairs"]):
                        samples = []
                        for j in range(2):
                            row = measure("A", p, tensors, condition, captured); samples.append(row)
                            publish(dict(phase="control", key=p["key"], condition=condition, kind="AA", pair=i, order=j, **row))
                        controls.append(dict(kind="AA", pair=i, samples=samples))
                    for i in range(plan["timing"]["empty_event_pairs"]):
                        row = measure("empty", p, tensors, condition, captured)
                        controls.append(dict(kind="empty", pair=i, samples=[row]))
                        publish(dict(phase="control", key=p["key"], condition=condition, kind="empty", pair=i, **row))
                    report["timings"].append(dict(key=p["key"], condition=condition, samples=rows, controls=controls))
                    assert all(row["bitwise_equal"] for row in rows), "TIMED_OUTPUT_BITDIFF"
                    assert all(row.get("bitwise_equal", True) for c in controls for row in c["samples"]), "CONTROL_OUTPUT_BITDIFF"
            finally:
                for timer in captured.values():
                    timer.reset()
            del tensors
        report["compiled_kernels"] = compiler.publish(args.out)
        report["status"] = "PASS_REPEAT16_CAPTURED_EXPERT_PAIR_COMPONENT"
        bound()
        return True
    except BaseException as exc:
        report["status"] = "FAIL_NATIVE_COMPONENT"
        report["error"] = {"class": type(exc).__name__, "sha256": sha(str(exc).encode())}
        raise
    finally:
        compiler_error = None
        try:
            report["compiled_kernels"] = compiler.publish(args.out)
        except BaseException as exc:
            compiler_error = exc
            report["status"] = "FAIL_NATIVE_COMPONENT"
            report["compiler_evidence_error"] = {"class": type(exc).__name__, "sha256": sha(str(exc).encode())}
        report["elapsed_seconds"] = time.monotonic() - started
        report["torch_peak_allocated_bytes"] = torch.cuda.max_memory_allocated()
        report["torch_initial_allocated_bytes"] = tensor_base
        report["progress_sha256"] = sha((args.out / "progress.jsonl").read_bytes())
        trace.close()
        with (args.out / "result.json").open("x") as file:
            file.write(json.dumps(report, sort_keys=True, indent=2, allow_nan=False) + "\n")
        if compiler_error is not None:
            raise compiler_error


def math_finite_nonnegative(value):
    return 0 <= value < float("inf")
