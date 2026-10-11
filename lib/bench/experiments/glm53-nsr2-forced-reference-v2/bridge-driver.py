#!/usr/bin/env python3
"""Bound helper entrypoint; currently refuses before child/lease operations."""
import importlib.util
from pathlib import Path
import sys
sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent

def main():
    spec = importlib.util.spec_from_file_location('nsr2_bridge_rebinding', HERE / 'bridge-rebinding.py')
    adapter = importlib.util.module_from_spec(spec); spec.loader.exec_module(adapter)
    adapter.check(len(sys.argv) < 2 or sys.argv[1] != 'prepare',
                  'ROOT_FRESH_FREEZE_REQUIRED_NOT_HISTORICAL_PREPARE')
    plan = adapter.contract(bound=True)
    module = adapter.driver(Path(plan['bindings']['bundle_path']), plan)
    module.main()

if __name__ == '__main__': main()
