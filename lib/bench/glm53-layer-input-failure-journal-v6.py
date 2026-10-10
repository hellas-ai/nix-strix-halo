#!/usr/bin/env python3
"""Fresh capture-v4 failure journals; default local plan, actual window unbound."""
import argparse
import hashlib
import importlib.util
import inspect
import json
from pathlib import Path
import sys

sys.dont_write_bytecode=True
PREVIOUS=Path('/mnt/Home/src/nixos-config/artifacts/glm53-campaign/codex/glm53-layer-input-failure-journal-v5.py')
PREVIOUS_SHA='9c2d9fdc88872e8e989459dd31ecf211305dd1761e2ecfff0a58448180f2cef6'
# Root binds the actual completed v4 launch through terminal restoration.
SINCE,UNTIL=None,None
MAX_WINDOW_SECONDS=3600


def pinned():
    assert hashlib.sha256(PREVIOUS.read_bytes()).hexdigest()==PREVIOUS_SHA
    spec=importlib.util.spec_from_file_location('capture_failure_v6_reviewed_v5',PREVIOUS)
    previous=importlib.util.module_from_spec(spec);spec.loader.exec_module(previous);return previous


_parser=pinned().REMOTE
assert _parser.count('GLM53_LAYER_INPUT_FAILURE_JOURNAL_V5')==1
REMOTE=_parser.replace('GLM53_LAYER_INPUT_FAILURE_JOURNAL_V5','GLM53_LAYER_INPUT_FAILURE_JOURNAL_V6')


def bound_window():
    assert type(SINCE)is int and type(UNTIL)is int, 'ACTUAL_COMPLETED_CAPTURE_WINDOW_NOT_BOUND'
    assert 0<SINCE<UNTIL and UNTIL-SINCE<=MAX_WINDOW_SECONDS, 'INVALID_CAPTURE_WINDOW'


def controller():
    # The pinned v5 adapter already verifies and reuses the immutable v4
    # generic parser/owned controller. Apply only fresh namespace bindings
    # to that same reviewed controller body.
    previous=pinned().pinned()
    previous.__file__=__file__
    previous.PREVIOUS,previous.PREVIOUS_SHA=PREVIOUS,PREVIOUS_SHA
    previous.SINCE,previous.UNTIL=SINCE,UNTIL
    previous.REMOTE=REMOTE
    source=inspect.getsource(previous.controller)
    replacements=(
        ('capture_failure_v4_reused_outer','capture_failure_v6_reused_outer'),
        ('codex-layer-input-failure-journal-v4','codex-layer-input-failure-journal-v6'),
        ('GLM53_LAYER_INPUT_FAILURE_JOURNAL_PLAN_V4','GLM53_LAYER_INPUT_FAILURE_JOURNAL_PLAN_V6'),
        ('GLM53_LAYER_INPUT_FAILURE_JOURNAL_V4','GLM53_LAYER_INPUT_FAILURE_JOURNAL_V6'),
        ('GLM53_LAYER_INPUT_FAILURE_JOURNAL_RESULT_V4','GLM53_LAYER_INPUT_FAILURE_JOURNAL_RESULT_V6'),
        ('<reused-readonly-journal-outer-v4>','<reused-readonly-journal-outer-v6>'))
    for old,new in replacements:
        assert source.count(old)==1
        source=source.replace(old,new)
    exec(compile(source,'<capture-failure-v6-reviewed-v5>','exec'),previous.__dict__)
    return previous.controller()


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--run',action='store_true')
    args=parser.parse_args()
    if args.run:bound_window()
    module=controller()
    if args.run:return module.run()
    print(json.dumps(module.plan(),sort_keys=True,indent=2));return 0


if __name__=='__main__':raise SystemExit(main())
