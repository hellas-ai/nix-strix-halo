#!/usr/bin/env python3
"""Reuse the owned OMP supervisor unchanged, with two fresh numerical lanes.

Default: local plan. Root runs --run after production is healthy. Each parent
restores production; the original EX lease/owned cleanup and 3000s bounds apply.
"""
import hashlib
import importlib.util
from pathlib import Path
import sys

sys.dont_write_bytecode = True
G = Path('/mnt/Home/src/nixos-config/artifacts/glm53-campaign')
ORIGINAL = G / 'codex/adaptive-session-supervisor-v1.py'
ORIGINAL_SHA = '4981e66a3dc3184a1d9dcf135d58f66a3d90c8b8c399c20fe5e71aaf7a62d7b0'
PARENT = G / 'codex/adaptive-numeric-arm-v1.py'
PARENT_SHA = '95a233b2fc6fb29124df03d47b7a80436e21964ce58eb3c4410579f896dcd20c'


def supervisor():
    assert hashlib.sha256(ORIGINAL.read_bytes()).hexdigest() == ORIGINAL_SHA
    spec = importlib.util.spec_from_file_location('reviewed_adaptive_outer', ORIGINAL)
    outer = importlib.util.module_from_spec(spec); spec.loader.exec_module(outer)
    outer.PARENT, outer.PARENT_SHA = PARENT, PARENT_SHA
    outer.OUT = G / 'runs/codex-adaptive-numeric-off-on-v1-supervisor'
    outer.LANES = (('0', 'codex-adaptive-numeric-off-v1'), ('1', 'codex-adaptive-numeric-on-v1'))
    original_plan = outer.plan
    def plan(h):
        assert hashlib.sha256(ORIGINAL.read_bytes()).hexdigest() == ORIGINAL_SHA
        return dict(original_plan(h), reused_supervisor_sha256=ORIGINAL_SHA,
                    measurement='Exact sealed-prefix chosen-ID check; full-vector differences diagnostic')
    outer.plan = plan
    outer.__file__ = __file__  # Durable owner/source identity binds this adapter.
    return outer


if __name__ == '__main__': raise SystemExit(supervisor().main())
