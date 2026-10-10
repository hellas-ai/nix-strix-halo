#!/usr/bin/env python3
"""Reuse the owned static numerical parent; default local plan, root run only."""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import shlex
import sys

sys.dont_write_bytecode = True
G = Path('/mnt/Home/src/nixos-config/artifacts/glm53-campaign')
BASE = G / 'codex/adaptive-numeric-arm-v1.py'
BASE_SHA = '95a233b2fc6fb29124df03d47b7a80436e21964ce58eb3c4410579f896dcd20c'
CHECK = G / 'codex/packed1024-construction-check-v1.py'
CHECK_SHA = 'a307f65afda19ef26942a81de59422fd4e32e0f9044bd5892137fafcfcc0d46a'


def arm():
    assert hashlib.sha256(BASE.read_bytes()).hexdigest() == BASE_SHA
    assert hashlib.sha256(CHECK.read_bytes()).hexdigest() == CHECK_SHA
    spec=importlib.util.spec_from_file_location('packed1024_reviewed_numeric_arm',BASE)
    parent=importlib.util.module_from_spec(spec);spec.loader.exec_module(parent)
    parent.NUMERIC, parent.NUMERIC_SHA = CHECK, CHECK_SHA
    parent.__file__ = __file__
    old_env, old_journals = parent.candidate_env, parent.forced_journals

    def candidate_env(adaptive):
        env=old_env(adaptive)
        # Uniform for cold, both packed paths and the aligned reference.
        # The salted diagnostic cannot use the serial-prefix GPU observer.
        env['SGLANG_GLM53_CACHE_DEPTH_DIAGNOSTIC']='1'
        assert env['SGLANG_GLM53_PREFILL_GEOMETRY_TRACE']=='0'
        return env

    def journals(run,helper,out,since):
        covered=old_journals(run,helper,out,since)
        source=helper.DEPTH.read_text()
        assert hashlib.sha256(source.encode()).hexdigest()==helper.DEPTH_SHA
        paths={}
        for host in parent.HOSTS:
            pid=covered['ranks'][host]['scheduler_journal_pid']
            assert type(pid) is int and pid>0
            dest=out/('depth-records-'+host+'.jsonl')
            code=('import hashlib,json,os,subprocess\nfrom pathlib import Path\n'
                  'namespace={"__name__":"reviewed_depth_filter"}\n'
                  'exec(compile('+repr(source)+',"pinned-depth-filter","exec"),namespace)\n'
                  'argv=["journalctl","-u","glm53-serve","--no-pager","-o","cat","--since",'
                  +repr('@'+str(since))+','+repr('_PID='+str(pid))+']\n'
                  'child=subprocess.Popen(argv,stdout=subprocess.PIPE,stderr=subprocess.DEVNULL,text=True)\n'
                  'try:\n'
                  ' with Path('+repr(str(dest))+').open("x") as stream:\n'
                  '  count=0\n'
                  '  for line in child.stdout:\n'
                  '   record=namespace["journal_record"](line)\n'
                  '   if record is not None:\n'
                  '    count+=1;assert count<=4096,"Depth record budget exceeded"\n'
                  '    stream.write(json.dumps(record,sort_keys=True,allow_nan=False)+"\\n")\n'
                  '  assert child.wait()==0\n'
                  '  stream.flush();os.fsync(stream.fileno())\n'
                  'finally:\n'
                  ' if child.poll() is None:child.kill()\n'
                  ' child.wait()\n')
            command=shlex.join(['sudo','-n',parent.PYTHON,'-B','-c',code])
            run([*parent.SSH,host,command],'depth-collect-'+host+'.jsonl',45)
            paths[host]=dest
        report=helper.geometry(paths)
        report.update(source_filter_sha256=helper.DEPTH_SHA,
                      journal_scheduler_pids={h:covered['ranks'][h]['scheduler_journal_pid'] for h in parent.HOSTS})
        helper.M.write(out/'host-geometry.json',report)
        assert report['status']=='PASS','Actual host construction metadata not observed'
        covered['host_geometry_status']=report['status']
        covered['host_geometry_sha256']=hashlib.sha256((out/'host-geometry.json').read_bytes()).hexdigest()
        return covered

    parent.candidate_env, parent.forced_journals = candidate_env, journals
    return parent


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--run',action='store_true')
    ap.add_argument('--campaign-lock-held',action='store_true')
    ap.add_argument('--adaptive',choices=('0',),default='0')
    ap.add_argument('--label',default='codex-packed1024-construction-v1')
    args=ap.parse_args();parent=arm();helper=parent.module('packed1024_source',CHECK)
    p=helper.plan();env=parent.candidate_env('0')
    assert env['SGLANG_GLM53_FORCE_DECODE_REFERENCE']=='1'
    assert env['SGLANG_GLM53_CACHE_DEPTH_DIAGNOSTIC']=='1'
    if not args.run:
        print(json.dumps(dict(status='LOCAL_PLAN_ONLY',parent_source_sha256=BASE_SHA,helper_sha256=CHECK_SHA,
            sealed_ids_sha256=p['sealed_ids_sha256'],requests=36,generate_http_calls=28,
            source=env['GLM_RUNTIME'],launcher=env['GLM_SERVE_BIN'],adaptive='0',forced_reference='1',
            host_depth_diagnostic='1',serial_geometry_trace='0',depth_filter_sha256=helper.DEPTH_SHA,
            threshold_policy=p['threshold_policy'],outer_parent_seconds=3000,measurement_seconds=900,
            lease_network_model_service_actions=False),indent=2));return 0
    assert args.campaign_lock_held,'Root caller must retain inherited EX and owned3000s supervision'
    return parent.execute(args)


if __name__=='__main__':raise SystemExit(main())
