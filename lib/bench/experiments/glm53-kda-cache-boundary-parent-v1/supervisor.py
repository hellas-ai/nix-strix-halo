#!/usr/bin/env python3
"""Focused capture; reuse reviewed EX/Owned outer, default local plan only."""
import hashlib
import importlib.util
from pathlib import Path
import sys

sys.dont_write_bytecode=True
HERE=Path(__file__).resolve().parent
BASE=Path('/mnt/Home/src/nix-strix-halo-glm53-roofline/lib/bench/glm53-layer-input-capture-supervisor-v2.py')
BASE_SHA='9daa1cc9671b789165b6572443c1fb124f03c92ba2dac1427c8261c56cb31d79'
PARENT=HERE/'parent.py'
PARENT_SHA='d2c14ceecaf527dd1c964fd84af71580433ab033dd5e1ff6f151f311326d3cc5'


def supervisor():
    assert hashlib.sha256(BASE.read_bytes()).hexdigest()==BASE_SHA
    assert hashlib.sha256(PARENT.read_bytes()).hexdigest()==PARENT_SHA
    spec=importlib.util.spec_from_file_location('focused_reviewed_outer',BASE)
    previous=importlib.util.module_from_spec(spec);spec.loader.exec_module(previous)
    previous.__file__=__file__;previous.PARENT,previous.PARENT_SHA=PARENT,PARENT_SHA
    outer=previous.supervisor()
    parent=outer.stage_parent
    outer.OUT=outer.G/'runs'/(parent.LABEL+'-supervisor')
    outer.LANES=(('0',parent.LABEL),)
    outer.SECONDS=4800
    old_plan=outer.plan
    def plan(h):
        value=old_plan(h)
        value.update(parent.local_plan(),out=str(outer.OUT),
            lanes=[dict(adaptive=a,label=l,argv=outer.argv(a,l),seconds=outer.SECONDS) for a,l in outer.LANES],
            reviewed_outer_sha256=BASE_SHA)
        return value
    outer.plan=plan
    return outer


if __name__=='__main__':raise SystemExit(supervisor().main())
