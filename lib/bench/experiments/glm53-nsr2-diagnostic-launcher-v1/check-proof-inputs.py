#!/usr/bin/env python3
"""Verify the narrow recipe delta and saved storePath context; no build/imports."""
import argparse
import hashlib
import json
from pathlib import Path
import re

HERE = Path(__file__).resolve().parent
ORIGINAL_RECIPE = 'dc6908f3aab4669240d871f262c613cb9ad5fe7d60129048eb3d9dcd2c8cc849'


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check(recipe, plan, context):
    prefix = ('  # Every absolute store root opened by launcher-source.py, including proof-only\n'
              '  # historical inputs. JSON path strings alone do not carry a Nix dependency.\n')
    start = recipe.index(prefix)
    end = recipe.index('  ];\n', start) + len('  ];\n')
    block = recipe[start:end]
    roots = re.findall(r'"(/nix/store/[^\"]+)"', block)
    expected = sorted({re.match(r'(/nix/store/[^/]+)', row['path']).group(1)
        for row in plan['reviewed_sources'].values() if row['path'].startswith('/nix/store/')})
    assert sorted(roots) == expected and len(roots) == len(set(roots)) == 10
    inherit = '  inherit proofInputs;\n'
    consumed = ('    for proof in ${builtins.concatStringsSep " " proofInputs}; do\n'
                '      test -e "$proof"\n    done\n')
    assert recipe.count(inherit) == recipe.count(consumed) == 1
    assert 'proofInputs = map fixed [' in block and 'fixed = builtins.storePath;' in recipe
    retained = recipe.replace(block, '').replace(inherit, '').replace(consumed, '')
    assert hashlib.sha256(retained.encode()).hexdigest() == ORIGINAL_RECIPE
    assert set(context) == set(expected)
    assert all(type(value) is dict and set(value) == {'path'} and value['path'] is True
               for value in context.values())
    return expected


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--context', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    a = p.parse_args()
    recipe = HERE / 'launcher.nix'; plan = HERE / 'plan-unbound.json'
    context = json.loads(a.context.read_bytes())
    roots = check(recipe.read_text(), json.loads(plan.read_bytes()), context)
    for damaged in ({}, {name: {'path': False} for name in context},
                    {**context, '/nix/store/unknown-extra': {'path': True}}):
        try: check(recipe.read_text(), json.loads(plan.read_bytes()), damaged)
        except AssertionError: pass
        else: raise AssertionError('EXPECTED_CONTEXT_REFUSAL')
    result = dict(schema='GLM53_NSR2_LAUNCHER_PROOF_INPUT_FIX_SOURCE_CPU_V2',
        status='PASS_EXACT_DEPENDENCY_ONLY_SOURCE_DELTA_AND_STOREPATH_CONTEXT',
        old_recipe_sha256=ORIGINAL_RECIPE, new_recipe_sha256=sha(recipe),
        unchanged_plan_sha256=sha(plan), checker_sha256=sha(Path(__file__)),
        context_sha256=sha(a.context), proof_roots=roots,
        root_reported_previous_build={'session': 58888, 'exit': 1, 'chunk': '1f984b',
            'cause': 'Historical proof-only paths were undeclared sandbox inputs'},
        launcher_gate_script_and_all_source_pins_changed=False,
        actual_derivation_inputSrcs_and_rebuild='PENDING_ROOT_REBUILD_INSPECTION',
        actual_package_build_stage_GPU_native_fleet_lease_actions=0)
    with a.out.open('x') as f:
        json.dump(result, f, sort_keys=True, indent=2); f.write('\n')
    print(json.dumps({'status': result['status'], 'proof_roots': len(roots), 'sha256': sha(a.out)}))


if __name__ == '__main__':
    main()
