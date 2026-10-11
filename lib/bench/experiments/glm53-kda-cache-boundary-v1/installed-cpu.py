"""Installed source/default-OFF CPU gate; imports no model/native package."""
import argparse
import ast
import dataclasses
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace as N
from unittest.mock import patch

sys.dont_write_bytecode=True
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import generate as G
import test as T


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--package',type=Path,required=True);args=ap.parse_args()
    plan=json.loads((HERE/'plan.json').read_bytes());pins=plan['applied_source_sha256']|plan['context_source_sha256']
    assert {n:G.sha((args.package/n).read_bytes()) for n in pins}==pins
    for name in plan['original_source_sha256']:
        tree=ast.parse((args.package/name).read_text());stripped=G.Strip().visit(tree)
        assert G.sha(ast.dump(stripped,include_attributes=False).encode())==plan['original_source_ast_sha256'][name]
    with patch.dict(os.environ,{},clear=True):
        producer=T.load('actual_installed_focused_producer',args.package/G.NEW)
    assert not producer.ENABLED and producer.prepare(None,None,None) is None
    # Source-derived dataclass field view and actual pinned EagerRunner/registry
    # bodies prove preservation without loading Torch or distributed runtime.
    forward=ast.parse((args.package/'srt/model_executor/forward_batch_info.py').read_text())
    cls=next(n for n in forward.body if isinstance(n,ast.ClassDef) and n.name=='ForwardBatch')
    annotations={n.target.id:ast.unparse(n.annotation) for n in cls.body if isinstance(n,ast.AnnAssign) and isinstance(n.target,ast.Name)}
    assert annotations['glm53_kda_cache_boundary']=='Optional[dict]'
    FB=dataclasses.make_dataclass('InstalledSourceCPUView',[(n,object,dataclasses.field(default=None)) for n in annotations])
    slot=object();fb=FB();fb.batch_size=1;fb.input_ids=N(shape=(253,));fb.glm53_kda_cache_boundary=slot
    code=(args.package/'srt/model_executor/cuda_graph_buffer_registry.py').read_text()
    extract=T.actual_function(code,'extract_buffer',{})
    registry=N(_slots={},fill_from=lambda *a,**k:None)
    registry.extract_buffer=lambda **kwargs:extract(registry,**kwargs)
    flag=N(get=lambda:True)
    load=T.actual_function((args.package/'srt/model_executor/runner/eager_runner.py').read_text(),
                           'load_batch',dict(envs=N(SGLANG_EAGER_INPUT_NO_COPY=flag),replace=dataclasses.replace))
    for enabled in (True,False):
        flag.get=lambda:enabled
        assert load(N(_eager_registry=registry),fb).glm53_kda_cache_boundary is slot
    assert 'torch' not in sys.modules and 'triton' not in sys.modules
    print(json.dumps(dict(status='PASS_INSTALLED_SOURCE_DEFAULT_OFF_CPU_ONLY',source_pins=len(pins),
                         native_imports=False,gpu_execution=False),sort_keys=True))


if __name__=='__main__':main()
