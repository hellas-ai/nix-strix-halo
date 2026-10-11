#!/usr/bin/env python3
"""Existing source-only stage plan; root alone may pass --run."""
import importlib.util
from pathlib import Path
import sys

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent


def controller():
    source = HERE.parent / 'glm53-nsr2-diagnostic-launcher-v1/stage.py'
    spec = importlib.util.spec_from_file_location('nsr2_completed_build_stage', source)
    module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    assert module.sha(source) == 'e47c58752242148025d0bbb4eadbef405fe9ea018672b46f5e45d7a99ef4f7d4'
    module.CONTRACT = HERE / 'stage-plan-proposal.json'
    module.__file__ = __file__
    return module


if __name__ == '__main__':
    raise SystemExit(controller().main())
