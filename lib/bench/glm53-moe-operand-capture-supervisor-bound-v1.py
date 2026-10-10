#!/usr/bin/env python3
"""One 6600-second eager operand lane; local plan unless root explicitly runs."""
import ast,hashlib,importlib.util,sys
from pathlib import Path
sys.dont_write_bytecode=True
BENCH=Path(__file__).resolve().parent
G=Path('/mnt/Home/src/nixos-config/artifacts/glm53-campaign')
BASE=G/'codex/adaptive-session-supervisor-v1.py'
BASE_SHA='4981e66a3dc3184a1d9dcf135d58f66a3d90c8b8c399c20fe5e71aaf7a62d7b0'
TEMPLATE=Path('/mnt/Home/src/nix-strix-halo-glm53-roofline/lib/bench/glm53-layer-input-capture-supervisor-v4.py')
TEMPLATE_SHA='2e1fe7366d361ffeac12835a261340fc2a06068ce157a9f8d00c4bc735b57e0b'
PARENT=BENCH/'glm53-moe-operand-capture-arm-bound-v1.py'
PARENT_SHA='c9b4861538e851526e18a4ca4d18595f039c505308674f015816d6e95b5e56f1'

def load(name,p):
    s=importlib.util.spec_from_file_location(name,p);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m

def supervisor():
    assert hashlib.sha256(BASE.read_bytes()).hexdigest()==BASE_SHA
    assert hashlib.sha256(TEMPLATE.read_bytes()).hexdigest()==TEMPLATE_SHA
    assert hashlib.sha256(PARENT.read_bytes()).hexdigest()==PARENT_SHA
    outer=load('moe_reviewed_owned_outer',BASE);parent=load('moe_parent_binding',PARENT)
    outer.__file__=__file__;outer.PARENT,outer.PARENT_SHA=PARENT,PARENT_SHA
    outer.OUT=G/'runs/codex-moe-operand-capture-v1-supervisor'
    outer.LANES=(('0','codex-moe-operand-capture-v1'),);outer.SECONDS=6600
    argv=outer.argv;outer.argv=lambda adaptive,label:[*argv(adaptive,label),'--run']
    source=BASE.read_text();node=next(n for n in ast.parse(source).body if isinstance(n,ast.FunctionDef) and n.name=='run')
    original=ast.get_source_segment(source,node);changed=original
    replacements={'len(completed) == 2':'len(completed) == 1','COMPLETE_OFF_ON_SESSION':'COMPLETE_MOE_OPERAND_CAPTURE',
      'FAILED_OFF_ON_SESSION':'FAILED_MOE_OPERAND_CAPTURE','SESSION_PARENT_3000_SECOND_DEADLINE':'MOE_PARENT_6600_SECOND_DEADLINE'}
    for before,after in replacements.items():assert before in changed;changed=changed.replace(before,after)
    exec(compile(changed,'<reviewed-one-lane-MoE-6600-second-supervisor>','exec'),outer.__dict__)
    outer.reused_run_original,outer.reused_run_source=original,changed
    old_plan,old_run=outer.plan,outer.run
    def plan(h):
        value=old_plan(h);value.update(parent_plan=parent.local_plan(),typed_whole_bound_seconds=6600,
          default_source_local_only=True,numerical_graph_performance='UNASSESSED')
        if parent.CAPTURE_ROOT is not None:
            p=Path(parent.CAPTURE_ROOT);assert not p.exists() and not any(n.is_symlink() for n in (p,*p.parents))
        return value
    def run(h):
        # All null/source/build/stage failures occur before the reused lease open.
        parent.stage_binding();return old_run(h)
    outer.plan,outer.run=plan,run
    return outer
if __name__=='__main__':raise SystemExit(supervisor().main())
