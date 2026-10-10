#!/usr/bin/env python3
"""Fresh capture-v3 failure journals; default local plan, actual window unbound."""
import argparse
import hashlib
import importlib.util
import inspect
import json
from pathlib import Path
import sys

sys.dont_write_bytecode=True
PREVIOUS=Path('/mnt/Home/src/nixos-config/artifacts/glm53-campaign/codex/glm53-layer-input-failure-journal-v4.py')
PREVIOUS_SHA='ab1887c41d48ac7490d4f2f6c1057531232510eb15d1afec8e248cfa4c21b6c9'
# Actual v3 launch owner mtime 1791664285.140229 through terminal parent
# result mtime 1791664910.9342675, bracketed with floor/ceil.
SINCE,UNTIL=1791664285,1791664911
MAX_WINDOW_SECONDS=3600


def pinned():
    assert hashlib.sha256(PREVIOUS.read_bytes()).hexdigest()==PREVIOUS_SHA
    spec=importlib.util.spec_from_file_location('capture_failure_v5_reviewed_v4',PREVIOUS)
    previous=importlib.util.module_from_spec(spec);spec.loader.exec_module(previous);return previous


_parser=pinned().REMOTE
assert _parser.count('GLM53_LAYER_INPUT_FAILURE_JOURNAL_V4')==1
REMOTE=_parser.replace('GLM53_LAYER_INPUT_FAILURE_JOURNAL_V4','GLM53_LAYER_INPUT_FAILURE_JOURNAL_V5')


def bound_window():
    assert type(SINCE)is int and type(UNTIL)is int, 'ACTUAL_COMPLETED_CAPTURE_WINDOW_NOT_BOUND'
    assert 0<SINCE<UNTIL and UNTIL-SINCE<=MAX_WINDOW_SECONDS, 'INVALID_CAPTURE_WINDOW'


def controller():
    previous=pinned()
    previous.__file__=__file__
    previous.PREVIOUS,previous.PREVIOUS_SHA=PREVIOUS,PREVIOUS_SHA
    previous.SINCE,previous.UNTIL=SINCE,UNTIL
    previous.REMOTE=REMOTE
    source=inspect.getsource(previous.controller)
    replacements=(
        ('capture_failure_v4_reused_outer','capture_failure_v5_reused_outer'),
        ('codex-layer-input-failure-journal-v4','codex-layer-input-failure-journal-v5'),
        ('GLM53_LAYER_INPUT_FAILURE_JOURNAL_PLAN_V4','GLM53_LAYER_INPUT_FAILURE_JOURNAL_PLAN_V5'),
        ('GLM53_LAYER_INPUT_FAILURE_JOURNAL_V4','GLM53_LAYER_INPUT_FAILURE_JOURNAL_V5'),
        ('GLM53_LAYER_INPUT_FAILURE_JOURNAL_RESULT_V4','GLM53_LAYER_INPUT_FAILURE_JOURNAL_RESULT_V5'),
        ('<reused-readonly-journal-outer-v4>','<reused-readonly-journal-outer-v5>'))
    for old,new in replacements:
        assert source.count(old)==1
        source=source.replace(old,new)
    exec(compile(source,'<capture-failure-v5-reviewed-v4>','exec'),previous.__dict__)
    return previous.controller()


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--run',action='store_true')
    args=parser.parse_args()
    if args.run:bound_window()
    module=controller()
    if args.run:return module.run()
    print(json.dumps(module.plan(),sort_keys=True,indent=2));return 0


if __name__=='__main__':raise SystemExit(main())
