#!/usr/bin/env python3
"""Default-unbound 10200-second outer over the reviewed owned EX lifecycle."""
import argparse
import ast
import hashlib
import importlib.util
import json
from pathlib import Path
import sys

sys.dont_write_bytecode=True
HERE=Path(__file__).resolve().parent
G=Path('/mnt/Home/src/nixos-config/artifacts/glm53-campaign')
BASE=G/'codex/adaptive-session-supervisor-v1.py'
BASE_SHA='4981e66a3dc3184a1d9dcf135d58f66a3d90c8b8c399c20fe5e71aaf7a62d7b0'
PARENT=HERE/'parent.py'
PARENT_SHA='2566cf8bb7bde4e97b4bd600b329ef696e770e3b02266b5921da619d1bcf81c6'
SECONDS=10200
OUTER_CLEANUP_SECONDS=35
CHILD_SECONDS=SECONDS-OUTER_CLEANUP_SECONDS


def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def load(path,name):
    spec=importlib.util.spec_from_file_location(name,path);module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);return module


def envelope():
    # Snapshot: four sequential owned SSH commands, 12 seconds each.
    lane_commands={'mkdir':12,'copy_fixture':25,'copy_guardian':12,'source_proof':15,
        'launch':510,'stop':30,'fetch':45}
    snapshot=4*12
    initial=5+snapshot
    lane=5+snapshot+sum(lane_commands.values())+5+15+snapshot
    final=15+snapshot+25+15+snapshot
    primary=initial+8*lane+final
    commands=4+8*(4+len(lane_commands)+4)+8
    command_cleanup=commands*(3+10+3+3)  # Ops TERM/KILL/reap/one reader.
    parent_aggregate=3+10  # One all-owned cleanup in parent v2, then actual scan.
    outer_close=3+10+3+2*3  # B4 Owned has stdout and stderr readers.
    outer_aggregate=3+10
    subtotal=primary+command_cleanup+parent_aggregate+outer_close+outer_aggregate
    return dict(schema='GLM53_MOE_REPLAY_DECLARED_ENVELOPE_V2',parent_seconds=SECONDS,
        owned_parent_deadline_seconds=CHILD_SECONDS,outer_cleanup_reserved_seconds=OUTER_CLEANUP_SECONDS,
        initial_primary_seconds=initial,lane_primary_seconds=lane,eight_lane_primary_seconds=8*lane,
        final_primary_seconds=final,all_primary_seconds=primary,lane_owned_commands=lane_commands,
        owned_command_count=commands,snapshot_command_count=4+8*8+8,owned_cleanup_grace_per_command=19,owned_cleanup_seconds=command_cleanup,
        primary_and_command_cleanup_seconds=primary+command_cleanup,parent_aggregate_seconds=parent_aggregate,
        outer_child_close_seconds=outer_close,outer_aggregate_seconds=outer_aggregate,
        declared_finite_subtotal_seconds=subtotal,headroom_seconds=SECONDS-subtotal,
        sufficient_declared_bound=SECONDS>subtotal,
        headroom_scope='source/header/hash/copy setup, fsync and proc scans; outer deadline bounds slow filesystem operations',
        universal_filesystem_latency_bound_claim=False,old_6600_sufficient=False)


def supervisor(args):
    assert sha(BASE)==BASE_SHA and sha(PARENT)==PARENT_SHA,'REVIEWED_OUTER_OR_PARENT_SOURCE_PIN'
    parent=load(PARENT,'replay_parent_binding');outer=load(BASE,'reviewed_replay_outer')
    outer.__file__=__file__;outer.PARENT=PARENT;outer.PARENT_SHA=PARENT_SHA;outer.SECONDS=CHILD_SECONDS
    label=args.label
    outer.OUT=G/'runs'/(label+'-supervisor') if label is not None else None
    outer.LANES=(('component',label),)
    def argv(_,label):
        return [outer.PYTHON,'-B',str(PARENT),'--run','--campaign-lock-held','--plan',str(args.plan),
                '--plan-sha256',args.plan_sha256,'--label',label]
    outer.argv=argv
    def plan(h):
        assert sha(PARENT)==PARENT_SHA and sha(BASE)==BASE_SHA
        for relative,pin in h.PINS.items():h.need(h.sha(h.B/relative)==pin,'REUSED_OWNERSHIP_SOURCE_PIN')
        value=dict(status='LOCAL_UNBOUND_PLAN_ONLY',source_sha256=sha(Path(__file__)),support_sha256=outer.SUPPORT_SHA,
            parent_sha256=PARENT_SHA,reused_ownership_pins=h.PINS,lease_or_child_opened=False,fleet_exclusive=False,
            out=None,lanes=[],original_plan=None,original_plan_sha256=None,label=None,envelope=envelope())
        if args.plan is not None or args.plan_sha256 is not None or label is not None:
            component,binding,prepared,out=parent.bound(args)
            parent.fresh(outer.OUT)
            value.update(status='LOCAL_BOUND_SOURCE_PLAN_ONLY',out=str(outer.OUT),original_plan=str(args.plan),
                original_plan_sha256=args.plan_sha256,label=label,input_id=prepared['input_id'],
                lanes=[dict(mode='component',label=label,argv=argv(None,label),seconds=CHILD_SECONDS)],
                component_bindings=binding['bindings'])
        return value
    outer.plan=plan
    source=BASE.read_text();node=next(n for n in ast.parse(source).body if isinstance(n,ast.FunctionDef) and n.name=='run')
    original=ast.get_source_segment(source,node);changed=original
    replacements={
        "name = 'off-parent' if adaptive == '0' else 'on-parent'":"name = 'replay-parent'",
        "'SESSION_PARENT_3000_SECOND_DEADLINE'":"'REPLAY_PARENT_10165_SECOND_DEADLINE'",
        "lane / 'caller-lock.json'":"lane / 'lock-attestation.json'",
        "h.need(code == result['exit'] == 0 and result['adaptive'] == adaptive and result['failures'] == []\n                   and all(v is True for v in result['checks'].values()), 'LANE_COMPLETION_AND_RESTORATION_REQUIRED')":
        "parent_owner = h.read(lane / 'parent-owner.json')\n            h.need(all(parent_owner[k] == owner[k] for k in ('pid', 'birth', 'boot'))\n                   and parent_owner['source']['sha256'] == PARENT_SHA, 'ACTUAL_REPLAY_PARENT_IDENTITY')\n            h.need(code == 0 and result['schema'] == 'GLM53_MOE_REPLAY_PARENT_RESULT_V1'\n                   and result['status'] == 'PASS_CAPTURED_COMPONENT_AND_HEALTH' and result['failures'] == []\n                   and set(result['checks']) == {'all_four_baselines', 'all_four_candidates', 'unchanged_four_identities', 'exact42_stop', 'strict_idle', 'owned_zero'}\n                   and all(v is True for v in result['checks'].values()), 'LANE_COMPLETION_AND_RESTORATION_REQUIRED')",
        "session_sha256=h.sha(lane / 'session-long.json')":"baseline_gate_sha256=h.sha(lane / 'all-rank-baseline.json')",
        "len(completed) == 2":"len(completed) == 1",
        "COMPLETE_OFF_ON_SESSION":"COMPLETE_CAPTURED_MOE_COMPONENT",
        "FAILED_OFF_ON_SESSION":"FAILED_CAPTURED_MOE_COMPONENT",
    }
    for before,after in replacements.items():
        assert before in changed,'REUSED_OUTER_CONTRACT';changed=changed.replace(before,after)
    exec(compile(changed,'<reviewed-owned-replay-outer>','exec'),outer.__dict__)
    old_run=outer.run
    def run(h):
        # Actual component preflight and output binding occur before support(),
        # os.open(cluster.lock), subreaper initialization or any child creation.
        parent.bound(args)
        assert envelope()['sufficient_declared_bound'],'DECLARED_OUTER_ENVELOPE_INSUFFICIENT'
        return old_run(h)
    outer.run=run;outer.reused_run_original=original;outer.reused_run_source=changed
    return outer


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--run',action='store_true')
    parser.add_argument('--plan',type=Path);parser.add_argument('--plan-sha256');parser.add_argument('--label')
    args=parser.parse_args();outer=supervisor(args);h=outer.helper()
    if args.run:return outer.run(h)
    print(json.dumps(outer.plan(h),indent=2,sort_keys=True));return 0


if __name__=='__main__':raise SystemExit(main())
