#!/usr/bin/env python3
"""One static construction control with the reviewed3000s owned session supervisor."""
import ast
import hashlib
import importlib.util
from pathlib import Path
import sys

sys.dont_write_bytecode=True
G=Path('/mnt/Home/src/nixos-config/artifacts/glm53-campaign')
BASE=G/'codex/adaptive-session-supervisor-v1.py'
BASE_SHA='4981e66a3dc3184a1d9dcf135d58f66a3d90c8b8c399c20fe5e71aaf7a62d7b0'
PARENT=G/'codex/static-partial-construction-arm-v1.py'
PARENT_SHA='ab181762c0eb6c174259d19399828e9ff47ba81639fd07668b5974a7f8d0ffa0'


def supervisor():
    assert hashlib.sha256(BASE.read_bytes()).hexdigest()==BASE_SHA
    spec=importlib.util.spec_from_file_location('reviewed_static_construction_outer',BASE)
    outer=importlib.util.module_from_spec(spec);spec.loader.exec_module(outer)
    outer.PARENT,outer.PARENT_SHA=PARENT,PARENT_SHA
    outer.OUT=G/'runs/codex-static-partial-construction-v1-supervisor'
    outer.LANES=(('0','codex-static-partial-construction-v1'),)
    old_argv=outer.argv
    outer.argv=lambda adaptive,label:[*old_argv(adaptive,label),'--run']
    source=BASE.read_text()
    node=next(n for n in ast.parse(source).body if isinstance(n,ast.FunctionDef) and n.name=='run')
    run=ast.get_source_segment(source,node)
    assert run.count('len(completed) == 2')==1
    run=run.replace('len(completed) == 2','len(completed) == 1')
    run=run.replace('COMPLETE_OFF_ON_SESSION','COMPLETE_STATIC_PARTIAL_CONSTRUCTION').replace('FAILED_OFF_ON_SESSION','FAILED_STATIC_PARTIAL_CONSTRUCTION')
    exec(compile(run,'<reviewed-single-static-lane-supervisor>','exec'),outer.__dict__)
    outer.__file__=__file__
    return outer


if __name__=='__main__':raise SystemExit(supervisor().main())
