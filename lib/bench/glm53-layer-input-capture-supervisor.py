#!/usr/bin/env python3
"""One capture lane; reuse the existing owned outer with a 3600-second bound."""
import ast
import hashlib
import importlib.util
from pathlib import Path
import sys

sys.dont_write_bytecode=True
G=Path('/mnt/Home/src/nixos-config/artifacts/glm53-campaign')
BASE=G/'codex/adaptive-session-supervisor-v1.py'
BASE_SHA='4981e66a3dc3184a1d9dcf135d58f66a3d90c8b8c399c20fe5e71aaf7a62d7b0'
PARENT=Path(__file__).resolve().parent/'glm53-layer-input-capture-arm.py'
PARENT_SHA='4ed6c31dfee2c901000f966fc67cad078eb906f8a7b97e161577756936013ac0'


def supervisor():
    assert hashlib.sha256(BASE.read_bytes()).hexdigest()==BASE_SHA
    spec=importlib.util.spec_from_file_location('capture_reviewed_outer',BASE)
    outer=importlib.util.module_from_spec(spec);spec.loader.exec_module(outer)
    outer.PARENT,outer.PARENT_SHA=PARENT,PARENT_SHA
    outer.OUT=G/'runs/codex-layer-input-capture-v1-supervisor'
    outer.LANES=(('0','codex-layer-input-capture-v1'),)
    outer.SECONDS=3600
    old_argv=outer.argv
    outer.argv=lambda adaptive,label:[*old_argv(adaptive,label),'--run']
    source=BASE.read_text()
    node=next(n for n in ast.parse(source).body if isinstance(n,ast.FunctionDef) and n.name=='run')
    run=ast.get_source_segment(source,node)
    assert run.count('len(completed) == 2')==1
    run=run.replace('len(completed) == 2','len(completed) == 1')
    run=run.replace('COMPLETE_OFF_ON_SESSION','COMPLETE_LAYER_INPUT_CAPTURE').replace('FAILED_OFF_ON_SESSION','FAILED_LAYER_INPUT_CAPTURE')
    run=run.replace('SESSION_PARENT_3000_SECOND_DEADLINE','CAPTURE_PARENT_3600_SECOND_DEADLINE')
    exec(compile(run,'<reviewed-single-capture-lane-supervisor>','exec'),outer.__dict__)
    outer.__file__=__file__
    return outer


if __name__=='__main__':raise SystemExit(supervisor().main())
