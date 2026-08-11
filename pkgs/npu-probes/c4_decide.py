#!/usr/bin/env python3
"""Fail-closed decision combiner for the C4 NPU score lower-bound probe."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
from typing import Any


def _load(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text())
    except Exception as error:
        raise ValueError(f"cannot parse {path}: {error}") from error
    if not isinstance(value, dict):
        raise ValueError(f"{path} must contain a JSON object")
    return value


def _finite(value: object) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value)
        and value >= 0
    )


def _verify_fixture_files(manifest_path: Path, fixture: dict[str, Any]) -> list[str]:
    errors: list[str] = []
    files = fixture.get("files")
    if not isinstance(files, dict):
        return ["fixture files table missing"]
    expected_bytes = {
        "meta_u16": (8192 + 128) * 2,
        "cache_scale_u16": (128 * 8) * (1024 + 16) * 2,
        "expected_scores_f32": 8192 * 4,
        "expected_top512_raw_u32": 512 * 4,
        "expected_top512_physical_u32": 512 * 4,
        "page_table_u32": 128 * 4,
    }
    if set(files) != set(expected_bytes):
        errors.append("fixture files table has wrong members")
    for label, record in files.items():
        if not isinstance(record, dict) or set(record) != {"file", "bytes", "sha256"}:
            errors.append(f"bad fixture file record: {label}")
            continue
        artifact = manifest_path.parent / str(record["file"])
        if not artifact.is_file():
            errors.append(f"fixture file missing: {label}")
            continue
        payload = artifact.read_bytes()
        if label in expected_bytes and record["bytes"] != expected_bytes[label]:
            errors.append(f"fixture contract size mismatch: {label}")
        if len(payload) != record["bytes"]:
            errors.append(f"fixture byte count mismatch: {label}")
        if hashlib.sha256(payload).hexdigest() != record["sha256"]:
            errors.append(f"fixture hash mismatch: {label}")
    return errors


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--fixture", type=Path, required=True)
    parser.add_argument("--npu-report", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--max-ratio",
        type=float,
        default=0.8,
        help="Pursue only if complete NPU score bound is this fraction of GPU logits",
    )
    args = parser.parse_args()
    output = args.output.resolve()
    if output == Path("/tmp") or Path("/tmp") in output.parents:
        parser.error("never write probe artifacts under /tmp")
    if not 0 < args.max_ratio < 1:
        parser.error("--max-ratio must be between zero and one")

    reasons: list[str] = []
    gates: dict[str, bool] = {}
    metrics: dict[str, float | None] = {
        "gpu_logits_wall_ms": None,
        "npu_score_lower_bound_wall_ms": None,
        "npu_to_gpu_ratio": None,
    }
    verdict = "INCONCLUSIVE"
    try:
        fixture_path = args.fixture.resolve()
        fixture = _load(fixture_path)
        npu = _load(args.npu_report.resolve())
        gates["fixture_schema"] = fixture.get("schema") == "c4-npu-fixture/v1"
        gates["real_gpu_capture"] = fixture.get("real_gpu_capture") is True
        gates["fixture_integrity"] = not _verify_fixture_files(
            fixture_path, fixture
        )
        if not gates["fixture_integrity"]:
            reasons.extend(_verify_fixture_files(fixture_path, fixture))

        gates["npu_schema"] = npu.get("schema") == "c4-npu-score-probe/v1"
        gates["npu_status"] = npu.get("status") == "OK"
        gates["real_xrt_hardware"] = npu.get("real_xrt_hardware") is True
        gates["persistent_bos"] = npu.get("persistent_bos") is True
        gates["hip_d2h_handoff"] = npu.get("hip_d2h_handoff") is True
        gates["no_host_memcpy_fallback"] = (
            npu.get("host_memcpy_fallback") is False
        )
        gates["concurrent_gpu_measured"] = (
            isinstance(npu.get("concurrent_gpu"), dict)
            and npu["concurrent_gpu"].get("measured") is True
        )
        correctness = npu.get("correctness")
        gates["score_correct"] = (
            isinstance(correctness, dict)
            and correctness.get("score_passed") is True
        )
        gates["top512_set_preserved_by_bf16_scores"] = (
            isinstance(correctness, dict)
            and correctness.get("top512_set_matches") is True
        )
        scope = npu.get("scope")
        gates["score_is_real_aie"] = (
            isinstance(scope, dict) and scope.get("score_on_npu") is True
        )
        gates["top512_is_real_aie"] = (
            isinstance(scope, dict) and scope.get("top512_on_npu") is True
        )
        gates["prepack_timed"] = (
            isinstance(scope, dict) and scope.get("prepack_timed") is True
        )
        gates["cache_mirror_update_timed"] = (
            isinstance(scope, dict)
            and scope.get("cache_mirror_update_timed") is True
        )

        gpu_baseline = fixture.get("gpu_baseline")
        gpu_ms: object = None
        if isinstance(gpu_baseline, dict):
            graph_logits = gpu_baseline.get("logits_graph_replay")
            eager_logits = gpu_baseline.get("logits")
            if isinstance(graph_logits, dict) and graph_logits.get("captured") is True:
                gpu_ms = graph_logits.get("synchronized_wall_median_ms")
            elif isinstance(eager_logits, dict):
                gpu_ms = eager_logits.get("synchronized_wall_median_ms")
                reasons.append("GPU logits graph capture unavailable; used synchronized eager wall")
        npu_timing = npu.get("timing_ms")
        npu_ms: object = None
        if isinstance(npu_timing, dict):
            npu_ms = npu_timing.get("complete_score_lower_bound_median")
        gates["gpu_timing_valid"] = _finite(gpu_ms)
        gates["npu_timing_valid"] = _finite(npu_ms)
        if _finite(gpu_ms) and _finite(npu_ms) and float(gpu_ms) > 0:
            metrics["gpu_logits_wall_ms"] = float(gpu_ms)
            metrics["npu_score_lower_bound_wall_ms"] = float(npu_ms)
            metrics["npu_to_gpu_ratio"] = float(npu_ms) / float(gpu_ms)
            gates["worthwhile_ratio"] = metrics["npu_to_gpu_ratio"] <= args.max_ratio
        else:
            gates["worthwhile_ratio"] = False

        foundational = (
            "fixture_schema",
            "real_gpu_capture",
            "fixture_integrity",
            "npu_schema",
            "npu_status",
            "real_xrt_hardware",
            "persistent_bos",
            "hip_d2h_handoff",
            "no_host_memcpy_fallback",
            "score_is_real_aie",
            "gpu_timing_valid",
            "npu_timing_valid",
        )
        missing = [name for name in foundational if not gates.get(name, False)]
        if missing:
            reasons.append("foundational evidence missing: " + ", ".join(missing))
        elif not gates["score_correct"] or not gates[
            "top512_set_preserved_by_bf16_scores"
        ]:
            verdict = "NO_GO_BF16_EXACTNESS"
            reasons.append(
                "BF16 AIE score output does not preserve the captured GPU score/top512 contract"
            )
        elif not gates["concurrent_gpu_measured"]:
            reasons.append(
                "rerun c4_score_xrt with a live --pressure-pid; idle timing cannot decide overlap"
            )
        elif not gates["worthwhile_ratio"]:
            verdict = "NO_GO_SCORE_LOWER_BOUND"
            reasons.append(
                "complete score-only lower bound misses the configured fraction of GPU logits wall"
            )
        else:
            verdict = "PURSUE_TOPK_PROTOTYPE"
            reasons.append(
                "score lower bound clears the gate under concurrent GPU pressure"
            )
            reasons.append(
                "this is not GO: exact top512, prepack, and cache-mirror update remain unmeasured"
            )
    except Exception as error:
        reasons.append(f"decision input error: {type(error).__name__}: {error}")

    result = {
        "schema": "c4-npu-worthwhile-decision/v1",
        "verdict": verdict,
        "production_go": False,
        "thresholds": {"max_npu_to_gpu_score_ratio": args.max_ratio},
        "metrics": metrics,
        "gates": gates,
        "reasons": reasons,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
