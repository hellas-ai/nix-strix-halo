#!/usr/bin/env python3
"""Read/hash expert0 ranges on the twelve selected layer/rank combinations."""
import argparse
from pathlib import Path
import sys
sys.dont_write_bytecode = True
from reconstruct import LAYERS, dumps, parse_json, reconstruct, sha

p = argparse.ArgumentParser(description=__doc__)
p.add_argument("--plan", type=Path, required=True)
p.add_argument("--plan-sha256", required=True)
p.add_argument("--model", type=Path, default=Path("/models/GLM-5.3-Flash-FP8"))
p.add_argument("--out", type=Path, required=True)
a = p.parse_args()
if a.out.exists():
    raise ValueError("OUTPUT_EXISTS")
raw = a.plan.read_bytes()
if sha(raw) != a.plan_sha256:
    raise ValueError("PLAN_HASH")
plan = parse_json(raw)
rows = []
for layer in LAYERS:
    for rank in range(4):
        w, s, receipt = reconstruct(a.model, plan, layer, rank, [0])
        rows.append(receipt)
receipt = {"schema": "GLM53_MOE_WEIGHT_LOCAL_RANGE_PROBES_V1",
    "status": "PASS_CHECKPOINT_RANGE_READS", "plan_sha256": sha(raw),
    "scripts": {n: sha((Path(__file__).parent / n).read_bytes())
                for n in ("reconstruct.py", "probe-local-ranges.py")},
    "python": {"path": sys.executable, "sha256": sha(Path(sys.executable).read_bytes())},
    "checkpoint": plan["checkpoint"], "probes": rows,
    "total_payload_bytes_read": sum(x["payload_bytes_read"] for x in rows),
    "source_cpu_only": True, "gpu_initialized": False,
    "live_weight_attested": False, "numerical_equivalence_attested": False}
with a.out.open("x") as file:
    file.write(dumps(receipt))
print(dumps({"probes": len(rows), "payload_bytes": receipt["total_payload_bytes_read"],
             "receipt_sha256": sha(a.out.read_bytes())}), end="")
