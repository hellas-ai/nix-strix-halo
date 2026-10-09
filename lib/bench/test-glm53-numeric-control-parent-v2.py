#!/usr/bin/env python3
"""CPU label/nonoverwrite/exclusive-lease checks; no live helper calls."""
import ast
import fcntl
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
from unittest.mock import patch
import urllib.request

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parent


def load(path, name):
    spec = importlib.util.spec_from_file_location(name,path)
    module = importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    return module


m = load(ROOT/'glm53-numeric-control-parent-v2.py','parent_v2_cpu')
q = load(ROOT/'glm53-quality-arm.py','actual_lease_attestation_cpu')


def fails(function, exception):
    try: function()
    except exception: return
    raise AssertionError('Unsafe parent invocation accepted')


def argv(label=None):
    values=['parent-v2','--variant','pm4-off']
    if label is not None:values.extend(['--label',label])
    return values


def test_preserved_source():
    source=ROOT/'glm53-numeric-control-parent.py'
    if not source.is_file():source=Path('/mnt/Home/src/nix-strix-halo-glm53-roofline/lib/bench/glm53-numeric-control-parent.py')
    assert m.sha(source)==m.BASE_PARENT_SHA
    old,new=ast.parse(source.read_text()),ast.parse((ROOT/'glm53-numeric-control-parent-v2.py').read_text())
    def function(tree,name):return next(node for node in tree.body if isinstance(node,ast.FunctionDef) and node.name==name)
    for name in ('sha','load','verify','snapshots'):
        assert ast.dump(function(old,name))==ast.dump(function(new,name))
    def restoration(tree):return next(node for node in ast.walk(function(tree,'main')) if isinstance(node,ast.Try))
    assert ast.dump(restoration(old))==ast.dump(restoration(new))


def setup(directory):
    campaign=directory/'campaign';campaign.mkdir();(campaign/'runs').mkdir()
    return campaign


def test_names(directory):
    campaign=setup(directory)
    with patch.object(m,'G',campaign):
        out,checks=m.output_paths('pm4-off')
        assert out.name=='codex-plain-pm4-off-control-v2' and checks.name==out.name+'-root-checks'
        repeat,_=m.output_paths('pm4-off','codex-plain-pm4-off-control-v2-repeat1')
        assert repeat!=out
        for label in ('','../codex-x','codex-x/y','codex-x;id','Codex-x','codex-Ä','codex-','codex-'+('a'*65)):
            fails(lambda:m.output_paths('pm4-off',label),ValueError)
        for target in (out,checks):
            target.write_text('sealed archive marker')
            fails(lambda:m.output_paths('pm4-off'),FileExistsError)
            assert target.read_text()=='sealed archive marker';target.unlink()
            target.symlink_to(campaign/'missing')
            fails(lambda:m.output_paths('pm4-off'),FileExistsError)
            assert target.is_symlink();target.unlink()


def test_parent(directory,case):
    campaign=setup(directory);events=[];lease_fd=[None];safe=None
    label='codex-plain-pm4-off-control-v2-repeat1'
    out=campaign/'runs'/label;checks=campaign/'runs'/(label+'-root-checks')
    hosts=('strix-1','strix-2','strix-3','strix-4')
    def atom(path,value):path.write_text(json.dumps(value))
    def assert_held():
        q.require_lease(lease_fd[0],campaign/'cluster.lock')
        with (campaign/'cluster.lock').open('a') as other:
            fails(lambda:fcntl.flock(other,fcntl.LOCK_EX|fcntl.LOCK_NB),BlockingIOError)
    def idle(path):
        assert not out.exists() and checks.is_dir()
        events.append('idle-before');atom(path,{'strict_idle':True})
    def run(command,log,seconds,record_mode):
        events.append(('snapshot',log.name));host=command[1]
        assert record_mode=='snapshot' and seconds==12
        if lease_fd[0] is not None:assert_held()
        atom(log.with_suffix(log.suffix+'.cleanup.json'),{'status':'PASS','remaining_owned_descendants':[]})
        if log.name.startswith('after') and case=='missing-final' and host=='strix-4':raise RuntimeError('Synthetic snapshot unavailable')
        return [{'pid':123,'birth':456,'boot':'00000000-0000-0000-0000-000000000001',
            'dropins':[{'path':'/run/systemd/system/glm53-serve.service.d/50-path.conf','sha256':'0'*64}]}]
    def wait_idle(path):assert_held();events.append('idle-after');atom(path,{'strict_idle':True})
    def driver_live(args):
        assert args.out==out and not out.exists() and checks.is_dir()
        lease_fd[0]=args.lock_fd;assert_held();events.append('driver');out.mkdir()
        return 0
    safe=SimpleNamespace(HOSTS=hosts,SSH=['ssh'],PYTHON='/python',SNAPSHOT='source-pinned-numeric-snapshot',
        run=run,atom=atom,idle=idle,wait_idle=wait_idle)
    driver=SimpleNamespace(live=driver_live)
    loads=[safe,driver]
    def helper(path,name):
        if case=='raced-label' and len(loads)==1:out.mkdir()
        return loads.pop(0)
    blocked=None
    if case in ('ex-held','shared-held'):
        blocked=(campaign/'cluster.lock').open('a')
        fcntl.flock(blocked,fcntl.LOCK_EX if case=='ex-held' else fcntl.LOCK_SH)
    if case=='out-exists':out.mkdir()
    if case=='checks-exists':checks.mkdir()
    try:
        with patch.object(m,'G',campaign),patch.object(m,'verify') as verification,patch.object(m,'load',side_effect=helper),patch.object(sys,'argv',argv(label)):
            if case in ('out-exists','checks-exists'):
                fails(m.main,FileExistsError);assert not verification.called
            elif case in ('ex-held','shared-held'):fails(m.main,BlockingIOError)
            elif case=='raced-label':fails(m.main,FileExistsError)
            else:
                result=m.main();assert result==(1 if case=='missing-final' else 0)
                proof=json.loads((checks/'source.json').read_bytes())
                assert proof['base_parent_sha256']==m.BASE_PARENT_SHA and proof['output_label']==label
                final=json.loads((checks/'result.json').read_bytes())
                assert final['strict_idle'] and final['extra_owned_cleanup_zero']
                assert sum(isinstance(event,tuple) and event[0]=='snapshot' for event in events)==8
                if case=='missing-final':assert not final['same_four_boots_and_benign_dropins'] and not final['final_active_99_absent']
        if case in ('out-exists','checks-exists','ex-held','shared-held','raced-label'):assert not events
    finally:
        if blocked:blocked.close()
    # The parent closes its descriptor only after all final checks.
    with (campaign/'cluster.lock').open('a') as released:
        fcntl.flock(released,fcntl.LOCK_EX|fcntl.LOCK_NB)


def main():
    test_preserved_source()
    with tempfile.TemporaryDirectory() as tmp:
        directory=Path(tmp)
        target=directory/'names';target.mkdir();test_names(target)
        for case in ('success','out-exists','checks-exists','ex-held','shared-held','raced-label','missing-final'):
            target=directory/case;target.mkdir();test_parent(target,case)
    print('PASS: safe bounded labels; defaults/repeats; existing output/checks and dangling symlink refusal before helpers; under-lock collision recheck; actual same-process exclusive descriptor retained through all four final snapshots/strict idle/cleanup; EX/shared contention refused; original restoration body unchanged. CPU only; no campaign writes, HTTP, GPU, SSH or service calls.')


if __name__=='__main__':
    with patch.object(urllib.request,'urlopen',side_effect=AssertionError('CPU checks prohibit HTTP')):main()
