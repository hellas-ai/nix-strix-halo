"""Installed source/default-OFF CPU gate; imports no model/native package."""
import argparse
import ast
import dataclasses
import hashlib
import importlib.abc
import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from types import SimpleNamespace as N
from unittest.mock import patch

sys.dont_write_bytecode=True
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))


class NoNativeImports(importlib.abc.MetaPathFinder):
    def find_spec(self,fullname,path=None,target=None):
        if fullname.split('.')[0] in ('torch','triton','sglang'):
            raise AssertionError('INSTALLED_CPU_NATIVE_IMPORT_FORBIDDEN')


sys.meta_path.insert(0,NoNativeImports())
import generate as G
import test as T

SITE='lib/python3.13/site-packages/sglang'


def inventory(root):
    result={}
    for item in sorted(root.rglob('*')):
        name=str(item.relative_to(root))
        if item.is_symlink():result[name]={'symlink':os.readlink(item)}
        elif item.is_file():result[name]={'sha256':G.sha(item.read_bytes()),'executable':bool(item.stat().st_mode&0o111)}
        else:assert item.is_dir(),name
    return result


def stale_bytecode(rows,plan):
    removed=set()
    for name in plan['original_source_sha256']:
        source=Path(SITE)/name
        prefix=str(source.parent/'__pycache__'/(source.stem+'.'))
        removed.update(n for n in rows if n.startswith(prefix) and n.endswith('.pyc'))
    return removed


def baseline_sources(package,plan):
    assert str(package)==plan['source_package'],'EXACT_DECLARED_BASE_REQUIRED'
    original=plan['original_source_sha256'];applied=plan['applied_source_sha256']
    assert set(original)<=set(G.PATHS) and original
    assert set(applied)==set(original)|{G.NEW}
    assert set(plan['original_source_ast_sha256'])==set(original)
    assert not set(plan['context_source_sha256'])&set(applied)
    assert not (package/G.NEW).exists(),'OBSERVER_ALREADY_INSTALLED'
    for name,pin in (original|plan['context_source_sha256']).items():
        assert G.sha((package/name).read_bytes())==pin,name
    for name,pin in plan['original_source_ast_sha256'].items():
        assert G.sha(ast.dump(ast.parse((package/name).read_text()),include_attributes=False).encode())==pin,name


def construct(base,candidate,plan,patch_path):
    """Copy the explicitly selected store closure; never derive from h6 here."""
    assert str(base).startswith('/nix/store/') and base.parent==Path('/nix/store')
    assert candidate.is_absolute() and '..' not in candidate.parts
    assert not any(p.is_symlink() for p in candidate.parents)
    assert not os.path.lexists(candidate) and not candidate.resolve().is_relative_to(base)
    baseline_sources(base/SITE,plan)
    assert G.sha(patch_path.read_bytes())==plan['patch_sha256']
    rows=inventory(base)
    shutil.copytree(base,candidate,symlinks=True)
    for item in [candidate,*candidate.rglob('*')]:
        if not item.is_symlink():item.chmod(item.stat().st_mode|0o200)
    for name in rows:
        if name.startswith('bin/') and 'sha256' in rows[name]:
            raw=(base/name).read_bytes()
            if str(base).encode() in raw:
                assert raw.startswith(b'#!'),'SELF_PATH_IN_NON_SCRIPT_BINARY'
                (candidate/name).write_bytes(raw.replace(str(base).encode(),str(candidate).encode()))
    result=subprocess.run(['patch','--batch','--fuzz=0','-p1','--input',str(patch_path)],
                          cwd=candidate/'lib/python3.13/site-packages',capture_output=True,text=True)
    expected={f'patching file sglang/{name}' for name in plan['applied_source_sha256']}
    assert result.returncode==0 and result.stderr=='' and set(result.stdout.splitlines())==expected
    assert len(result.stdout.splitlines())==len(expected),'PATCH_NOT_ZERO_OFFSET_ZERO_FUZZ'
    for name in stale_bytecode(rows,plan):(candidate/name).unlink()
    return correspondence(base,candidate,plan)


def correspondence(base,candidate,plan):
    baseline_sources(base/SITE,plan)
    old=inventory(base);new=inventory(candidate)
    removed=stale_bytecode(old,plan)
    assert old.keys()-new.keys()==removed,'UNEXPECTED_DELETED_FILE'
    assert new.keys()-old.keys()=={SITE+'/'+G.NEW},'UNEXPECTED_ADDED_FILE'
    source_changes={SITE+'/'+n for n in plan['original_source_sha256']}
    wrappers={n for n in old if n.startswith('bin/') and 'sha256' in old[n]
              and str(base).encode() in (base/n).read_bytes()}
    expected=source_changes|wrappers
    changed={n for n in old.keys()&new.keys() if old[n]!=new[n]}
    assert changed==expected,'UNEXPECTED_PACKAGE_BYTE_CHANGE'
    for name in wrappers:
        assert (candidate/name).read_bytes()==(base/name).read_bytes().replace(str(base).encode(),str(candidate).encode())
        assert str(base).encode() not in (candidate/name).read_bytes(),'OLD_MODULE_WRAPPER_REDIRECTION'
    for name,pin in plan['applied_source_sha256'].items():assert new[SITE+'/'+name]['sha256']==pin,name
    for name in plan['original_source_sha256']:
        stripped=G.Strip().visit(ast.parse((candidate/SITE/name).read_text()))
        assert ast.dump(stripped,include_attributes=False)==ast.dump(ast.parse((base/SITE/name).read_text()),include_attributes=False),name
    kernels=[n for n in old if '/kernels/' in n and not n.endswith('.pyc')]
    libraries=[n for n in old if n.endswith('.so')]
    assert all(old[n]==new[n] for n in kernels+libraries),'KERNEL_OR_ELF_CHANGED'
    upstream=base/'share/nsr2-forced-reference/correspondence.json'
    upstream_pin=None
    if upstream.is_file():
        prior=json.loads(upstream.read_bytes())
        assert prior['schema']=='GLM53_NSR2_FORCED_REFERENCE_PACKAGE_CORRESPONDENCE_V1'
        assert prior['status']=='PASS_EXACT_STORE_OVERLAY_SOURCE_AND_BYTE_CLOSURE'
        assert prior['candidate_runtime']==str(base)
        upstream_pin={'path':str(upstream),'sha256':G.sha(upstream.read_bytes()),
                      'baseline_runtime':prior['baseline_runtime'],'candidate_runtime':prior['candidate_runtime'],
                      'status':prior['status']}
    canonical=lambda rows:json.dumps(rows,sort_keys=True,separators=(',',':'),allow_nan=False).encode()
    unchanged={n:old[n] for n in old.keys()&new.keys() if n not in changed}
    return {'schema':'GLM53_KDA_CACHE_BOUNDARY_OBSERVER_CORRESPONDENCE_V1',
            'status':'PASS_EXACT_OBSERVER_OVERLAY_RELATIVE_TO_IMMEDIATE_BASE',
            'baseline_runtime':str(base),'immediate_observer_base':str(base),'candidate_runtime':str(candidate),
            'upstream_package_correspondence':upstream_pin,
            'baseline_inventory_sha256':G.sha(canonical(old)),'candidate_inventory_sha256':G.sha(canonical(new)),
            'unchanged_entries':len(unchanged),'unchanged_inventory_sha256':G.sha(canonical(unchanged)),
            'baseline_files':len(old),'candidate_files':len(new),'changed_sources':sorted(source_changes),
            'observer_sources':{n:{'baseline_sha256':plan['original_source_sha256'][n],
                                 'patched_sha256':plan['applied_source_sha256'][n],
                                 'original_ast_sha256':plan['original_source_ast_sha256'][n]}
                                for n in plan['original_source_sha256']},
            'added_observer_helper':{'path':G.NEW,'sha256':plan['applied_source_sha256'][G.NEW]},
            'self_path_only_wrapper_rebases':sorted(wrappers),'removed_stale_bytecode':sorted(removed),
            'kernel_source_files_byte_identical':len(kernels),
            'library_bytes_identical':{n:old[n] for n in libraries},
            'all_other_package_entries_byte_identical':True,'loaded_runtime_or_model_qualified':False}


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--package',type=Path)
    ap.add_argument('--plan',type=Path,default=HERE/'plan.json')
    ap.add_argument('--baseline-package',type=Path)
    ap.add_argument('--baseline-runtime',type=Path);ap.add_argument('--runtime',type=Path)
    ap.add_argument('--patch',type=Path);ap.add_argument('--construct',action='store_true')
    args=ap.parse_args();plan=json.loads(args.plan.read_bytes());closure=None
    assert plan['schema'] in ('GLM53_KDA_CACHE_BOUNDARY_PLAN_V1','GLM53_KDA_CACHE_BOUNDARY_PLAN_V2')
    if args.construct:
        assert args.baseline_runtime is not None and args.runtime is not None and args.patch is not None
        assert args.package is None and args.baseline_package is None
        closure=construct(args.baseline_runtime,args.runtime,plan,args.patch)
        args.package=args.runtime/SITE;args.baseline_package=args.baseline_runtime/SITE
    elif args.baseline_runtime is not None or args.runtime is not None:
        assert args.baseline_runtime is not None and args.runtime is not None
        assert args.package is None and args.baseline_package is None
        closure=correspondence(args.baseline_runtime,args.runtime,plan)
        args.package=args.runtime/SITE;args.baseline_package=args.baseline_runtime/SITE
    assert args.package is not None,'INSTALLED_PACKAGE_REQUIRED'
    if args.baseline_package is not None:baseline_sources(args.baseline_package,plan)
    if args.patch is not None:assert G.sha(args.patch.read_bytes())==plan['patch_sha256']
    pins=plan['applied_source_sha256']|plan['context_source_sha256']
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
    print(json.dumps(dict(schema='GLM53_KDA_CACHE_BOUNDARY_INSTALLED_CPU_V1',
                         status='PASS_INSTALLED_SOURCE_DEFAULT_OFF_CPU_ONLY',source_pins=len(pins),
                         source_package=plan['source_package'],plan_sha256=G.sha(args.plan.read_bytes()),
                         explicit_base_verified=args.baseline_package is not None,package_correspondence=closure,
                         native_imports=False,gpu_execution=False,model_numerical_qualification=False),sort_keys=True))


if __name__=='__main__':main()
