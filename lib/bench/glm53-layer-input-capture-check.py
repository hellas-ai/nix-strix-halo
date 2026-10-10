#!/usr/bin/env python3
"""Exact packed1024 numeric requests; corrected finished-empty host observer."""
import ast
import hashlib
import importlib.util
from pathlib import Path
import sys

sys.dont_write_bytecode=True
BASE=Path('/mnt/Home/src/nixos-config/artifacts/glm53-campaign/codex/packed1024-construction-check-v1.py')
BASE_SHA='a307f65afda19ef26942a81de59422fd4e32e0f9044bd5892137fafcfcc0d46a'
assert hashlib.sha256(BASE.read_bytes()).hexdigest()==BASE_SHA
spec=importlib.util.spec_from_file_location('capture_original_packed1024_check',BASE)
B=importlib.util.module_from_spec(spec);spec.loader.exec_module(B)
source=BASE.read_text()
node=next(n for n in ast.parse(source).body if isinstance(n,ast.FunctionDef) and n.name=='geometry')
function=ast.get_source_segment(source,node)
old="required=('skip_insert',None,0,0) if tracked is None else ('before_insert',tracked,tracked,tracked)"
new="required=('before_insert' if row['finished'] else 'skip_insert',None,0,0) if tracked is None else ('before_insert',tracked,tracked,tracked)"
assert function.count(old)==1
exec(compile(function.replace(old,new),'<corrected-finished-empty-depth-observer>','exec'),B.__dict__)
for name in ('plan','body','assess','geometry','sealed','ORIGINAL','PARSER','FORCED','FORCED_SHA',
             'SEAL_SHA','DEPTH','DEPTH_SHA','load','coverage','M'):
    globals()[name]=getattr(B,name)


if __name__=='__main__':raise SystemExit(B.main())
