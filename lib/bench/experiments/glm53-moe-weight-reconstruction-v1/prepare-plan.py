#!/usr/bin/env python3
"""Generate header/source pins without reading tensor payloads."""
import argparse
from pathlib import Path
import sys
sys.dont_write_bytecode = True
from reconstruct import build_plan, dumps

p = argparse.ArgumentParser(description=__doc__)
p.add_argument("--runtime", type=Path, required=True)
p.add_argument("--model", type=Path, default=Path("/models/GLM-5.3-Flash-FP8"))
p.add_argument("--out", type=Path, required=True)
a = p.parse_args()
plan = build_plan(a.runtime, a.model)
with a.out.open("x") as f:
    f.write(dumps(plan))
