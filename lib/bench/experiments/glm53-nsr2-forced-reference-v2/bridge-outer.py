#!/usr/bin/env python3
"""Default local source plan. --run is root-only and currently unbound."""
import argparse
import importlib.util
import json
from pathlib import Path
import sys
sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', action='store_true')
    parser.add_argument('--label')
    parser.add_argument('--lock-fd', type=int)
    args = parser.parse_args()
    spec = importlib.util.spec_from_file_location('nsr2_bridge_rebinding', HERE / 'bridge-rebinding.py')
    adapter = importlib.util.module_from_spec(spec); spec.loader.exec_module(adapter)
    plan = adapter.contract(bound=args.run)
    if not args.run:
        print(json.dumps(plan, sort_keys=True, indent=2)); return 0
    bundle = Path(plan['bindings']['bundle_path'])
    adapter.verify_bundle(bundle, plan)
    module = adapter.outer(bundle, plan)
    # Its reviewed all-four health/finally/lease body remains the actual owner.
    sys.argv = [str(Path(__file__))]
    if args.label: sys.argv.extend(['--label', args.label])
    if args.lock_fd is not None: sys.argv.extend(['--lock-fd', str(args.lock_fd)])
    return module.main()

if __name__ == '__main__': raise SystemExit(main())
