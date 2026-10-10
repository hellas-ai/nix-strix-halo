#!/usr/bin/env python3
"""Read filtered journals for the completed capture-v2 launch and restoration."""
import argparse
import hashlib
import importlib.util
import inspect
import json
from pathlib import Path
import sys

sys.dont_write_bytecode = True
G = Path('/mnt/Home/src/nixos-config/artifacts/glm53-campaign')
BASE = G / 'codex/glm53-layer-input-runtime-stage-v1.py'
BASE_SHA = '9e2251b6f650bceff78c0a4a224b7f9a719fe5ea5a3c300c9c9140a1ce24975e'
PREVIOUS = Path('/mnt/Home/src/nix-strix-halo-glm53-roofline/lib/bench/glm53-layer-input-failure-journal-v3.py')
PREVIOUS_SHA = '56370b8938a04b7e939c917fa2ab26eabe5bbcc9dd8e09cdee96cf1fbc9cddb3'
# Capture-v2 launch owner mtime 1791662718.955924; terminal parent result
# mtime 1791663342.1518424. Floor/ceil brackets the completed attempt.
SINCE, UNTIL = 1791662718, 1791663343
MAX_WINDOW_SECONDS = 3600
REMOTE = r'''
import hashlib,json,re,subprocess
from pathlib import Path
since,until=plan['since'],plan['until']
assert type(since)is int and type(until)is int and 0<since<until and until-since<=3600
argv=['journalctl','-u','glm53-serve','--no-pager','--all','-o','json','--since','@'+str(since),'--until','@'+str(until)]
raw=subprocess.check_output(argv,timeout=15);assert len(raw)<=16*1024**2
def digest(value):return hashlib.sha256(value).hexdigest()
def identity(value):
 if type(value)is str and re.fullmatch(r'[0-9a-f]{32}|[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12}',value):return value
 return None
def number(value):
 if type(value)is int and value>=0:return value
 if type(value)is str and re.fullmatch(r'[0-9]{1,20}',value):return int(value)
 return None
rows=[];count=0;binary_count=0;null_count=0
for line in raw.splitlines():
 count+=1;assert count<=8192
 record=json.loads(line);msg=record.get('MESSAGE')
 if type(msg)is list:
  assert len(msg)<=2*1024**2 and all(type(v)is int and 0<=v<=255 for v in msg)
  binary_count+=1;msg=bytes(msg).decode('utf-8',errors='replace')
 if msg is None:null_count+=1;continue
 assert type(msg)is str and len(msg.encode())<=2*1024**2
 frames=[]
 for path,line_number,function in re.findall(r'File "([^"\n]+)", line (\d+), in ([A-Za-z0-9_<>.]+)',msg):
  allowed=bool(re.fullmatch(r'/nix/store/[a-z0-9]{32}-[A-Za-z0-9+_.-]+/[A-Za-z0-9+_/.-]+\.(?:py|cc|cpp|h)|<string>|<frozen [A-Za-z0-9_. ]+>',path))
  frame=dict(line=int(line_number),function=function[:128])
  if allowed:frame['path']=path
  else:frame['path_sha256']=digest(path.encode())
  frames.append(frame)
 assert len(frames)<=128
 errors=set(re.findall(r'(?:^|\n)\s*(?:[A-Za-z_][A-Za-z0-9_]*\.)?([A-Za-z_][A-Za-z0-9_]{0,95}(?:Error|Exception|Fault|Interrupt|Exit))(?=:|\s*$)',msg,re.M))
 for kind in ('AssertionError','AttributeError','RuntimeError','ValueError','TypeError','KeyError','ImportError','ModuleNotFoundError','OSError','FileNotFoundError','PermissionError','TimeoutError','ConnectionResetError','RemoteDisconnected','std::exception','SIGSEGV','Segmentation fault','SIGABRT','SIGKILL','Bus error','core dumped'):
  if kind in msg:errors.add(kind)
 assert len(errors)<=64
 attributes=[dict(type=t,name=n) for t,n in re.findall(r"AttributeError: '([A-Za-z0-9_]{1,96})' object has no attribute '([A-Za-z0-9_]{1,96})'",msg)]
 categories=[name for name,needle in [('MSCCLPP','mscclpp'),('ALLREDUCE','allreduce'),('RDMA','ibv_'),('HIP_ERROR','HIP error'),('CUDA_ERROR','CUDA error'),('CACHE_FLUSH','flush_cache'),('PROCESS_EXIT','Main process exited'),('UNIT_FAILED','Failed with result'),('START_FAILURE','Failed to start'),('SCHEDULER_EXCEPTION','Scheduler hit an exception'),('FATAL','FATAL'),('TERMINATE','terminate called'),('CPP_ASSERT','Assertion failed')] if needle in msg]
 if frames or errors or attributes or categories:
  rows.append(dict(unit='glm53-serve.service',pid=number(record.get('_PID')),boot=identity(record.get('_BOOT_ID')),
   invocation=identity(record.get('_SYSTEMD_INVOCATION_ID')),realtime_us=number(record.get('__REALTIME_TIMESTAMP')),
   message_sha256=digest(msg.encode()),message_bytes=len(msg.encode()),frames=frames,
   error_classes=sorted(errors),attribute_errors=attributes,categories=categories))
boot=Path('/proc/sys/kernel/random/boot_id').read_text().strip();assert identity(boot)==boot
print(json.dumps(dict(schema='GLM53_LAYER_INPUT_FAILURE_JOURNAL_V4',since=since,until=until,
 boot=boot,journal_lines=count,raw_bytes=len(raw),raw_sha256=digest(raw),binary_messages=binary_count,
 null_messages=null_count,filtered=rows,raw_text_persisted=False,serving_mutations=False,GPU_or_RDMA_initialization=False),sort_keys=True))
'''


def bound_window():
    assert type(SINCE) is int and type(UNTIL) is int, 'ACTUAL_COMPLETED_CAPTURE_WINDOW_NOT_BOUND'
    assert 0 < SINCE < UNTIL and UNTIL - SINCE <= MAX_WINDOW_SECONDS, 'INVALID_CAPTURE_WINDOW'


def controller():
    assert hashlib.sha256(BASE.read_bytes()).hexdigest() == BASE_SHA
    assert hashlib.sha256(PREVIOUS.read_bytes()).hexdigest() == PREVIOUS_SHA
    spec = importlib.util.spec_from_file_location('capture_failure_v4_reused_outer', BASE)
    module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    module.LABEL = 'codex-layer-input-failure-journal-v4'
    module.__file__ = __file__
    module.REMOTE = REMOTE
    def plan(require_frozen=False):
        if require_frozen: bound_window()
        # Keep the owned/health/closure pins. A read-only journal query does not
        # require the old build's mutable producer-plan/patch paths to match.
        assert module.sha(module.BASE)==module.BASE_SHA
        assert module.sha(module.OPS)==module.OPS_SHA and module.sha(module.HEALTH)==module.HEALTH_SHA
        assert module.sha(module.COMPILE)==module.COMPILE_SHA and module.sha(module.F/'manifest.json')==module.MANIFEST
        manifest=module.read(module.F/'manifest.json')
        assert all(module.sha(module.F/n)==pin for n,pin in manifest['files'].items())
        out=G/'runs'/module.LABEL
        assert not out.exists() and not out.is_symlink()
        return dict(schema='GLM53_LAYER_INPUT_FAILURE_JOURNAL_PLAN_V4',status='LOCAL_PLAN_ONLY',
                    source_sha256=module.sha(__file__),source_outer_sha256=BASE_SHA,
                    predecessor_collector_sha256=PREVIOUS_SHA,base_helper_sha256=module.BASE_SHA,
                    ops_sha256=module.OPS_SHA,health_sha256=module.HEALTH_SHA,
                    bootstrap_manifest_sha256=module.MANIFEST,
                    legacy_build_receipt_sha256=module.COMPILE_SHA,build_or_runtime_qualification=False,
                    copy_store_path=None,label=module.LABEL,rank_hosts=list(module.HOSTS),since=SINCE,until=UNTIL,
                    window_binding_pending=SINCE is None or UNTIL is None,max_query_window_seconds=MAX_WINDOW_SECONDS,
                    whole_root_outer_bound_seconds=1000,lease_or_child_opened=False,serving_mutations=False,
                    GPU_or_RDMA_initialization=False)
    def verified(row, _):
        assert row['schema'] == 'GLM53_LAYER_INPUT_FAILURE_JOURNAL_V4'
        assert row['since'] == SINCE and row['until'] == UNTIL
        assert row['raw_text_persisted'] is row['serving_mutations'] is row['GPU_or_RDMA_initialization'] is False
        assert type(row['journal_lines']) is int and 0 <= row['journal_lines'] <= 8192
        assert type(row['raw_bytes']) is int and 0 <= row['raw_bytes'] <= 16 * 1024**2
        assert type(row['filtered']) is list and len(row['filtered']) <= row['journal_lines']
        return row
    module.plan, module.verified = plan, verified
    original = inspect.getsource(module.run)
    copy = "   op.run(['nix','copy','--to','ssh://root@'+host,p['copy_store_path']],'copy-runtime-'+host,120)\n"
    assert original.count(copy) == 1
    changed = original.replace(copy, '')
    changed = changed.replace('runtime-verified-', 'failure-journal-')
    changed = changed.replace('PINNED_LAYER_CAPTURE_RUNTIME_STAGED', 'FILTERED_FAILURE_JOURNALS_COLLECTED')
    changed = changed.replace('FAILED_LAYER_CAPTURE_RUNTIME_STAGE', 'FAILED_FAILURE_JOURNAL_COLLECTION')
    changed = changed.replace('GLM53_LAYER_CAPTURE_RUNTIME_STAGE_RESULT_V1', 'GLM53_LAYER_INPUT_FAILURE_JOURNAL_RESULT_V4')
    exec(compile(changed, '<reused-readonly-journal-outer-v4>', 'exec'), module.__dict__)
    return module


def main():
    parser = argparse.ArgumentParser(description=__doc__); parser.add_argument('--run', action='store_true')
    args = parser.parse_args()
    if args.run: bound_window()
    module = controller()
    if args.run: return module.run()
    print(json.dumps(module.plan(), sort_keys=True, indent=2)); return 0


if __name__ == '__main__': raise SystemExit(main())
