#!/usr/bin/env python3
"""Fresh v3 capture lane; unchanged reviewed 3600-second owned EX supervision."""
import hashlib
import importlib.util
from pathlib import Path
import sys

sys.dont_write_bytecode=True
BENCH=Path(__file__).resolve().parent
V2=Path('/mnt/Home/src/nix-strix-halo-glm53-roofline/lib/bench/glm53-layer-input-capture-supervisor-v2.py')
V2_SHA='9daa1cc9671b789165b6572443c1fb124f03c92ba2dac1427c8261c56cb31d79'
PARENT=BENCH/'glm53-layer-input-capture-arm-v3.py'
PARENT_SHA='d9d8eb6928a654498338de37ee2d5c4bf76f138f6decb29ec8564542f2a51d5b'


def load(name,path):
    spec=importlib.util.spec_from_file_location(name,path)
    value=importlib.util.module_from_spec(spec);spec.loader.exec_module(value);return value


def supervisor():
    assert hashlib.sha256(V2.read_bytes()).hexdigest()==V2_SHA
    previous=load('capture_v3_reviewed_v2_outer',V2)
    previous.__file__=__file__;previous.PARENT,previous.PARENT_SHA=PARENT,PARENT_SHA
    outer=previous.supervisor()
    outer.OUT=outer.G/'runs/codex-layer-input-capture-v3-supervisor'
    outer.LANES=(('0','codex-layer-input-capture-v3'),)
    old_plan=outer.plan
    def plan(h):
        value=old_plan(h)
        value.update(predecessor_outer_sha256=V2_SHA,**outer.stage_parent.binding_status())
        return value
    outer.plan=plan
    return outer


if __name__=='__main__':raise SystemExit(supervisor().main())
