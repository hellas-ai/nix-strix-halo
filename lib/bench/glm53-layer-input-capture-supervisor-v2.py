#!/usr/bin/env python3
"""Fresh v2 lane with unchanged 3600-second owned/EX supervision."""
import hashlib
import importlib.util
from pathlib import Path
import sys

sys.dont_write_bytecode=True
BENCH=Path(__file__).resolve().parent
V1=BENCH/'glm53-layer-input-capture-supervisor.py'
V1_SHA='8c746d45b02915e9529a9d705ef5899dba8605f6dda674d7621047749c47d132'
PARENT=BENCH/'glm53-layer-input-capture-arm-v2.py'
PARENT_SHA='2995f880e07078259bd8be37c4edd5f4dc7ef7f0369c962200ac9e982235934c'


def load(name,path):
    spec=importlib.util.spec_from_file_location(name,path)
    value=importlib.util.module_from_spec(spec);spec.loader.exec_module(value);return value


def supervisor():
    assert hashlib.sha256(V1.read_bytes()).hexdigest()==V1_SHA
    previous=load('capture_v2_previous_outer',V1);previous.__file__=__file__
    outer=previous.supervisor()
    outer.PARENT,outer.PARENT_SHA=PARENT,PARENT_SHA
    outer.OUT=outer.G/'runs/codex-layer-input-capture-v2-supervisor'
    outer.LANES=(('0','codex-layer-input-capture-v2'),)
    parent=load('capture_v2_stage_bound_parent',PARENT)
    outer.stage_parent=parent
    old_plan,old_run=outer.plan,outer.run
    def plan(h):
        value=old_plan(h)
        value.update(previous_outer_sha256=V1_SHA,stage_binding_pending=parent.STAGE_SHA is None,
            stage_path=str(parent.STAGE),stage_sha256=parent.STAGE_SHA)
        return value
    def run(h):
        # Refuse an unbound/mismatched stage before opening the existing lease.
        parent.stage_binding()
        return old_run(h)
    outer.plan,outer.run=plan,run
    return outer


if __name__=='__main__':raise SystemExit(supervisor().main())
