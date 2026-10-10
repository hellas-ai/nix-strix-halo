#!/usr/bin/env python3
"""One actual-source CPU index check; Torch HIP initialization stays forbidden."""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import sys

sys.dont_write_bytecode=True
G=Path('/mnt/Home/src/nixos-config/artifacts/glm53-campaign')
F=G/'prefill/codex/safe-gate-fixture-v4'
PIN='ab4550dd95b2d9e8f054d2574724a242f8cb7b238a98882a6da8e6f2f22a7f89'


def check():
    assert hashlib.sha256((F/'remote-helper.py').read_bytes()).hexdigest()==PIN
    spec=importlib.util.spec_from_file_location('old_safe_gate',F/'remote-helper.py')
    m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
    import torch
    assert not torch.cuda.is_initialized()
    p=json.loads((F/'plan.json').read_bytes());p['_bundle']=str(F)
    rows=[]
    for prefix,length,expected in [(0,1277,16),(0,1024,-1),(0,539,-1),(0,576,-1),(576,448,-1)]:
        fb,meta,r=m.metadata(p,torch,[prefix],[length],adaptive=False,ceiling=1024,track_rows={0})
        assert r['track_chunk_idx']==[expected],r
        if length==1277:assert r['conv_indices']==[[1021,1022,1023]] and r['markers']==[1025],r
        if prefix==576:assert r['conv_indices']==[[445,446,447]] and r['markers']==[1024],r
        rows.append(r)
    assert not torch.cuda.is_initialized()
    return dict(status='ACTUAL_SOURCE_CPU_METADATA_PASS',original_helper_sha256=PIN,
                GPU_initialized=False,cases=rows,
                scope='Actual installed scheduler/index methods with CPU tensors; no copied GPU state attestation')


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--out',type=Path,required=True);args=ap.parse_args()
    result=check()
    with args.out.open('x') as f:json.dump(result,f,sort_keys=True,indent=2);f.write('\n')
    print(json.dumps(result))
