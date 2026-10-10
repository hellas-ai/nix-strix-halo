#!/usr/bin/env python3
"""Fresh v2 one-lane6600 owned supervisor; local plan until bindings complete."""
import ast,hashlib,importlib.util,sys
from pathlib import Path
sys.dont_write_bytecode=True
BENCH=Path(__file__).resolve().parent
G=Path('/mnt/Home/src/nixos-config/artifacts/glm53-campaign')
BASE=G/'codex/adaptive-session-supervisor-v1.py'
BASE_SHA='4981e66a3dc3184a1d9dcf135d58f66a3d90c8b8c399c20fe5e71aaf7a62d7b0'
TEMPLATE=Path('/mnt/Home/src/nix-strix-halo-glm53-roofline/lib/bench/glm53-layer-input-capture-supervisor-v4.py')
TEMPLATE_SHA='2e1fe7366d361ffeac12835a261340fc2a06068ce157a9f8d00c4bc735b57e0b'
PARENT=BENCH/'glm53-moe-operand-capture-arm-bound-v2.py'
PARENT_SHA='3b376daf7dbbd3096a338b3501e2b078c47bcc4150d8cd5b004bf92252c94862'

def load(name,p):
    s=importlib.util.spec_from_file_location(name,p);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m

def supervisor():
    assert hashlib.sha256(BASE.read_bytes()).hexdigest()==BASE_SHA
    assert hashlib.sha256(TEMPLATE.read_bytes()).hexdigest()==TEMPLATE_SHA
    assert hashlib.sha256(PARENT.read_bytes()).hexdigest()==PARENT_SHA
    outer=load('moe_v2_reviewed_owned_outer',BASE);parent=load('moe_v2_parent_binding',PARENT)
    outer.__file__=__file__;outer.PARENT,outer.PARENT_SHA=PARENT,PARENT_SHA
    outer.OUT=G/'runs/codex-moe-operand-capture-v2-supervisor'
    outer.LANES=(('0','codex-moe-operand-capture-v2'),);outer.SECONDS=6600
    argv=outer.argv;outer.argv=lambda adaptive,label:[*argv(adaptive,label),'--run']
    source=BASE.read_text();node=next(n for n in ast.parse(source).body if isinstance(n,ast.FunctionDef) and n.name=='run')
    original=ast.get_source_segment(source,node);changed=original
    replacements={'len(completed) == 2':'len(completed) == 1','COMPLETE_OFF_ON_SESSION':'COMPLETE_MOE_OPERAND_CAPTURE',
      'FAILED_OFF_ON_SESSION':'FAILED_MOE_OPERAND_CAPTURE','SESSION_PARENT_3000_SECOND_DEADLINE':'MOE_PARENT_6600_SECOND_DEADLINE'}
    for before,after in replacements.items():assert before in changed;changed=changed.replace(before,after)
    exec(compile(changed,'<reviewed-one-lane-MoE-v2-6600-second-supervisor>','exec'),outer.__dict__)
    outer.reused_run_original,outer.reused_run_source=original,changed
    old_plan,old_run=outer.plan,outer.run
    def plan(h):
        value=old_plan(h);p=parent.local_plan()
        bounds=dict(launch=p['launch_seconds'],first_request=p['first_cohort_seconds'],
          continuation_request=p['request_seconds'],partial_queries=p['partial_writer_queries']*p['partial_writer_seconds_per_rank'],
          production_snapshots=p['production_snapshot_rounds']*4*p['production_snapshot_seconds_per_host'],
          candidate_identity_queries=p['identity_rounds']*4*p['identity_seconds_per_host'],
          fetch=4*p['fetch_seconds_per_rank'],reader=p['reader_seconds'],remove=p['removal_seconds'],restore=p['restoration_seconds'],
          idle=p['lifecycle_idle_seconds']+p['extra_idle_allowance_seconds'],
          owned_cleanup=p['owned_command_maximum']*p['owned_cleanup_seconds_per_command'])
        assert sum(bounds.values())==p['primary_plus_idle_and_cleanup_envelope_seconds']==6339
        assert outer.SECONDS==p['outer_seconds']==6600 and outer.SECONDS-sum(bounds.values())==p['setup_headroom_seconds']==261
        assert p['owned_command_maximum']==41 and p['partial_writer_queries']==4 and len(p['producer_plan']['source_sha256'])==24
        assert p['requests']['measurement_seconds']==2400 and p['requests']['first_owned_phase_seconds']==600
        assert [(c['label'],c['actual_M'],c['steps']) for c in p['requests']['cohorts']]==[
          ('14k-c1',1,4),('14k-c4',4,4),('long-c1',1,4),('long-c4',4,4)]
        value.update(parent_plan=p,typed_whole_bound_seconds=6600,phase_upper_bounds_seconds=bounds,
          first_cohort_scope='PARTIAL only; unchanged complete reader remains mandatory',
          scheduler_configuration_scope='29 fixed hashed fields; NIX empty launch then exact absence after pinned sitecustomize pop',
          default_source_local_only=True,numerical_graph_performance='UNASSESSED')
        if parent.CAPTURE_ROOT is not None:
            path=Path(parent.CAPTURE_ROOT);assert not path.exists() and not any(n.is_symlink() for n in (path,*path.parents))
        return value
    def run(h):
        # Exact v2 source/build/stage and null refusal precede the reused EX open.
        parent.stage_binding();return old_run(h)
    outer.plan,outer.run=plan,run
    return outer
if __name__=='__main__':raise SystemExit(supervisor().main())
