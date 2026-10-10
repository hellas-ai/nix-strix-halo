#!/usr/bin/env python3
"""Reuse the reviewed static numerical arm; default local plan, root-owned run only."""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import sys

sys.dont_write_bytecode = True
G = Path('/mnt/Home/src/nixos-config/artifacts/glm53-campaign')
BASE = G / 'codex/adaptive-numeric-arm-v1.py'
BASE_SHA = '95a233b2fc6fb29124df03d47b7a80436e21964ce58eb3c4410579f896dcd20c'
CHECK = G / 'codex/static-partial-construction-check-v1.py'
CHECK_SHA = '1cf7aa22c498e42aedeb1b8bfb4f0e85c00e521c7d323bdb23aa4b04cbeecaca'


def arm():
    assert hashlib.sha256(BASE.read_bytes()).hexdigest() == BASE_SHA
    assert hashlib.sha256(CHECK.read_bytes()).hexdigest() == CHECK_SHA
    spec=importlib.util.spec_from_file_location('reviewed_static_numeric_arm',BASE)
    parent=importlib.util.module_from_spec(spec);spec.loader.exec_module(parent)
    parent.NUMERIC, parent.NUMERIC_SHA = CHECK, CHECK_SHA
    parent.__file__ = __file__  # Copied parent provenance is the actual adapter.
    return parent


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--run',action='store_true')
    ap.add_argument('--campaign-lock-held',action='store_true')
    ap.add_argument('--adaptive',choices=('0',),default='0')
    ap.add_argument('--label',default='codex-static-partial-construction-v1')
    args=ap.parse_args();parent=arm();helper=parent.module('partial_construction_source',CHECK)
    p=helper.plan();env=parent.candidate_env('0')
    assert env['SGLANG_GLM53_FORCE_DECODE_REFERENCE']=='1'
    assert env['SGLANG_GLM53_PREFILL_GEOMETRY_TRACE']==env['SGLANG_GLM53_CACHE_DEPTH_DIAGNOSTIC']=='0'
    if not args.run:
        print(json.dumps(dict(status='LOCAL_PLAN_ONLY',parent_source_sha256=BASE_SHA,helper_sha256=CHECK_SHA,
            sealed_ids_sha256=p['sealed_ids_sha256'],requests=24,generate_http_calls=20,
            source=env['GLM_RUNTIME'],launcher=env['GLM_SERVE_BIN'],adaptive='0',forced_reference='1',
            threshold_policy=p['threshold_policy'],outer_parent_seconds=3000,measurement_seconds=900,
            lease_network_model_service_actions=False),indent=2));return 0
    assert args.campaign_lock_held,'Root caller must retain inherited EX and owned3000s supervision'
    return parent.execute(args)


if __name__=='__main__':raise SystemExit(main())
