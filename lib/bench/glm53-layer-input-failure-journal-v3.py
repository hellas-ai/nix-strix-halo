#!/usr/bin/env python3
"""Read bounded, filtered failure journals through the existing owned stage outer."""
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
SINCE, UNTIL = 1791660606, 1791660950
REMOTE = r'''
import hashlib,json,re,subprocess
from pathlib import Path
argv=['journalctl','-u','glm53-serve','--no-pager','--all','-o','json','--since','@1791660606','--until','@1791660950']
raw=subprocess.check_output(argv,timeout=15);assert len(raw)<=16*1024**2
rows=[];count=0
for line in raw.splitlines():
 count+=1;assert count<=8192
 record=json.loads(line);msg=record.get('MESSAGE','')
 if type(msg)is list:
  assert all(type(v)is int and 0<=v<=255 for v in msg)
  msg=bytes(msg).decode('utf-8',errors='replace')
 if msg is None:continue
 assert type(msg)is str
 frames=[dict(path=p,line=int(n),function=f) for p,n,f in
         re.findall(r'File "(/nix/store/[^"\n]+)", line (\d+), in ([A-Za-z0-9_<>.]+)',msg)]
 errors=[]
 for kind in ('AssertionError','AttributeError','RuntimeError','ValueError','TypeError','KeyError','FileNotFoundError','PermissionError','TimeoutError','ConnectionResetError','RemoteDisconnected','std::exception','SIGSEGV','Segmentation fault','SIGABRT'):
  if kind in msg:errors.append(kind)
 attributes=[dict(type=t,name=n) for t,n in re.findall(r"AttributeError: '([A-Za-z0-9_]+)' object has no attribute '([A-Za-z0-9_]+)'",msg)]
 categories=[name for name,needle in [('MSCCLPP','mscclpp'),('ALLREDUCE','allreduce'),('RDMA','ibv_'),('HIP_ERROR','HIP error'),('CUDA_ERROR','CUDA error'),('CACHE_FLUSH','flush_cache'),('PROCESS_EXIT','Main process exited'),('SCHEDULER_EXCEPTION','Scheduler hit an exception')] if needle in msg]
 if frames or errors or attributes or categories:
  rows.append(dict(pid=record.get('_PID'),boot=record.get('_BOOT_ID'),invocation=record.get('_SYSTEMD_INVOCATION_ID'),
   realtime_us=record.get('__REALTIME_TIMESTAMP'),message_sha256=hashlib.sha256(msg.encode()).hexdigest(),
   message_bytes=len(msg.encode()),frames=frames,error_classes=errors,attribute_errors=attributes,categories=categories))
print(json.dumps(dict(schema='GLM53_LAYER_INPUT_FAILURE_JOURNAL_V1',since=1791660606,until=1791660950,
 boot=Path('/proc/sys/kernel/random/boot_id').read_text().strip(),journal_lines=count,raw_bytes=len(raw),
 raw_sha256=hashlib.sha256(raw).hexdigest(),filtered=rows,raw_text_persisted=False,serving_mutations=False,GPU_or_RDMA_initialization=False),sort_keys=True))
'''


def controller():
    assert hashlib.sha256(BASE.read_bytes()).hexdigest() == BASE_SHA
    spec = importlib.util.spec_from_file_location('capture_failure_reused_outer', BASE)
    module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    module.LABEL = 'codex-layer-input-failure-journal-v3'
    module.__file__ = __file__
    module.REMOTE = REMOTE
    old_plan = module.plan
    def plan(require_frozen=False):
        value = old_plan(require_frozen)
        return dict(value, schema='GLM53_LAYER_INPUT_FAILURE_JOURNAL_PLAN_V3',
                    source_outer_sha256=BASE_SHA, copy_store_path=None, since=SINCE, until=UNTIL)
    def verified(row, _):
        assert row['schema'] == 'GLM53_LAYER_INPUT_FAILURE_JOURNAL_V1'
        assert row['since'] == SINCE and row['until'] == UNTIL
        assert row['raw_text_persisted'] is row['serving_mutations'] is row['GPU_or_RDMA_initialization'] is False
        assert row['journal_lines'] <= 8192 and row['raw_bytes'] <= 16 * 1024**2
        return row
    module.plan, module.verified = plan, verified
    original = inspect.getsource(module.run)
    copy = "   op.run(['nix','copy','--to','ssh://root@'+host,p['copy_store_path']],'copy-runtime-'+host,120)\n"
    assert original.count(copy) == 1
    changed = original.replace(copy, '')
    changed = changed.replace('runtime-verified-', 'failure-journal-')
    changed = changed.replace('PINNED_LAYER_CAPTURE_RUNTIME_STAGED', 'FILTERED_FAILURE_JOURNALS_COLLECTED')
    changed = changed.replace('FAILED_LAYER_CAPTURE_RUNTIME_STAGE', 'FAILED_FAILURE_JOURNAL_COLLECTION')
    changed = changed.replace('GLM53_LAYER_CAPTURE_RUNTIME_STAGE_RESULT_V1', 'GLM53_LAYER_INPUT_FAILURE_JOURNAL_RESULT_V3')
    exec(compile(changed, '<reused-readonly-journal-outer>', 'exec'), module.__dict__)
    return module


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__); parser.add_argument('--run', action='store_true')
    args = parser.parse_args(); module = controller()
    if args.run:
        raise SystemExit(module.run())
    print(json.dumps(module.plan(), sort_keys=True, indent=2))
