#!/usr/bin/env python3
"""Source-only KG fixture reuse audit; no device imports, fleet calls, or mutation."""
import argparse
import ast
import hashlib
import json
from pathlib import Path

G=Path('/mnt/Home/src/nixos-config/artifacts/glm53-campaign')
OLD=G/'prefill/codex/fp8-scale-graph-fixture-v1'
NEW=G/'prefill/codex/fp8-kg-graph-fixture-v2'
sha=lambda path:hashlib.sha256(path.read_bytes()).hexdigest()
def segment(text,name):
    nodes=[n for n in ast.parse(text).body if isinstance(n,(ast.FunctionDef,ast.ClassDef)) and n.name==name]
    assert len(nodes)==1
    return ast.get_source_segment(text,nodes[0])
def audit():
    assert sha(OLD/'manifest.json')=='f591d8e106b7140fd80303577a67ed4f157b56500d267412e98d4c0902c4f628'
    for name,pin in json.loads((OLD/'manifest.json').read_text())['files'].items():assert sha(OLD/name)==pin
    copied={}
    for before,after in [('remote-helper.py','graph-v1-helper.py'),('plan.json','graph-v1-plan.json'),
            ('native-v5-helper.py','native-v5-helper.py'),('native-v5-plan.json','native-v5-plan.json'),
            ('baseline.py','baseline.py'),('candidate.py','candidate.py'),
            ('remote-guardian.py','remote-guardian.py'),('test-native.py','test-native.py'),
            ('pinned-torch-order-test-source.py','pinned-torch-order-test-source.py')]:
        assert sha(OLD/before)==sha(NEW/after);copied[after]=sha(NEW/after)
    functions={}
    for filename,names in {'parent-arm.py':['BoundedLog','BoundedWriter','local_ownership','run_owned','run','lock_attested','idle','wait_idle','snapshot','chat42','stage_manifest','main'],
                          'remote-guardian.py':['process','enable_subreaper','scan','signal_exact','cleanup','guard','launch','stop_owned','main']}.items():
        previous=(OLD/filename).read_text();current=(NEW/filename).read_text()
        for name in names:
            value=segment(current,name);assert value==segment(previous,name)
            functions[filename+':'+name]=hashlib.sha256(value.encode()).hexdigest()
    # The parent changes only bundle/helper/plan/schema/inventory/namespace and
    # lifecycle code stays exact.
    previous=segment((OLD/'parent-arm.py').read_text(),'main')
    current=segment((NEW/'parent-arm.py').read_text(),'main')
    assert current==previous
    plan=json.loads((NEW/'plan.json').read_text())
    assert plan['remote_helper_sha256']==sha(NEW/'remote-helper.py')
    assert plan['numerics']['gather'] is False and plan['numerics']['KG']==[16,8]
    assert plan['numerics']['total_cases']==91
    text=(NEW/'remote-helper.py').read_text()
    assert "original=native.load(bundle/'baseline.py'" in text
    assert "native.load(bundle/'candidate.py'" not in text
    assert text.index('require_exactness(report);')<text.index('graph.graph_timings(')
    assert "native.correctness(torch,modules,report,progress,out)" in text
    return dict(schema='GLM53_FP8_KG_SOURCE_REUSE_V1',status='SOURCE_REUSE_PASS_GPU_NOT_RUN',live_actions=False,
                origin_manifest_sha256=sha(OLD/'manifest.json'),copied_byte_identical_sources=copied,
                unchanged_ownership_EX_lock_idle_health_and_staging_functions=functions,
                parent_deltas=['New bundle/helper/plan pins and exact40-file inventory/schema',
                               'Guardian-supported glm53-fp8-scale prefix retained; unique KG label remains',
                               'Actual parent.main→guardian.main CPU namespace test, launch stubbed; rejected old prefix never launches'],
                helper_deltas=['Same original baseline module supplies both KG16/KG8 lanes',
                               'Only launch argument14 KG changes for full4096 K; smaller original tests retained',
                               'Positive scale probes use original masked sum in both lanes, KG16 or two KG8 chunks',
                               'Wrong-index gather exists only in the deliberately invalid diagnostic',
                               'Original47 checks plus32 full32-group scale checks and12 full4096 K projections',
                               'All91 accepted and NaN payload/sign bits exact, plus group-order negatives, before any timing',
                               'Fresh outputs and every progress/failure/log/inherited-temp sidecar reject existing or symlink paths before initialization',
                               'Reject ancestor symlinks, sealed or own source bundles and protected trees; exclusive create and unique atom temp',
                               'Unmodified native/graph module JSON calls use the wrapper safe writer; progress append log claimed exclusively'],
                native_arithmetic_or_graph_timer_changes=False,
                capture_and_timing_source='Unmodified graph-v1-helper.py graph_timings/CapturedTimer/HIPGraphAPI functions',
                CPU_interpreter_receipt_sha256=sha(NEW/'kg-cpu.json'),CPU_IR_receipt_sha256=sha(NEW/'kg-ir-review.json'),
                memory_bounds=plan['bounds'],fleet_exclusivity=False,
                limits=['Source/CPU result is not native KG equality or timing proof.',
                        'Captured event elapsed includes graph/event/device scheduling; empty and four-launch controls remain raw.',
                        '256MiB pressure does not establish DRAM-cold or physical transactions.',
                        'Synthetic64-expert allocation and routes are not official288-expert frequencies or model throughput.',
                        '228GB/s PLAN.md raw stream trace was not independently requalified;205/241.5 are unqualified alternatives.'])

def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args();assert not args.out.exists()
    report=audit();args.out.write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(dict(status=report['status'],sha256=sha(args.out),unchanged_functions=len(report['unchanged_ownership_EX_lock_idle_health_and_staging_functions']))))
if __name__=='__main__':main()
