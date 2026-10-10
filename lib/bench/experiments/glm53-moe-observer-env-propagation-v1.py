#!/usr/bin/env python3
"""Local shell/source reproduction; never invokes a serving/native entrypoint."""
import ast
import hashlib
import json
from pathlib import Path
import shlex
import subprocess
import sys
sys.dont_write_bytecode = True
G = Path('/mnt/Home/src/nixos-config/artifacts/glm53-campaign')
RUN = G / 'runs/codex-moe-operand-capture-v1'
RUNTIME = Path('/nix/store/9dwlgp9bzb16p1xz0jp3bw3x59ya1v8z-sglang-rocm-gfx1151-moe-operands-0.5.20')
SERVE = Path('/nix/store/vibfqh6226242gcipjqr2jqzqn81xc39-glm53-serve/bin/glm53-serve')
NODE = Path('/nix/store/sv4cy8imw63axx9s0kw7rkghyfmd3fqp-glm53-node.sh')
BASH = '/nix/store/2ndah67h0z5m31v2wkdmg2md4380ggr5-bash-interactive-5.3p15/bin/bash'
KEY = 'SGLANG_GLM53_MOE_DECODE_OPERAND_PLAN'


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def function(path, name, namespace):
    node = next(n for n in ast.parse(path.read_text()).body if isinstance(n, ast.FunctionDef) and n.name == name)
    exec(compile(ast.Module(body=[node], type_ignores=[]), str(path), 'exec'), namespace)
    return namespace[name]


def shell(code, argv=(), env=None):
    # Only copied assignments/filter/printf blocks below; no whole launcher.
    return subprocess.check_output([BASH, '--noprofile', '--norc', '-c', code, 'CPU-source-reproduction', *argv],
                                   env={'PATH': '/run/current-system/sw/bin:/usr/bin:/bin', **(env or {})},
                                   text=True, timeout=5)


def main():
    expected = json.loads((RUN / 'expected-env.json').read_bytes())
    assert expected[KEY] == str(RUN / 'operand-plan.json')
    parent = RUN / 'parent-arm.py'
    base = G / 'codex/adaptive-numeric-arm-v1.py'
    assert sha(parent) == 'c9b4861538e851526e18a4ca4d18595f039c505308674f015816d6e95b5e56f1'
    assert sha(base) == '95a233b2fc6fb29124df03d47b7a80436e21964ce58eb3c4410579f896dcd20c'
    scope = dict(RUNTIME=str(RUNTIME), SERVE=str(SERVE.parent.parent))
    derived = function(parent, 'candidate_env', scope)(expected, RUN)
    assert derived == expected, 'SAVED_EXPECTED_ENV_DIFFERS_FROM_ACTUAL_BUILDER'
    argv = function(base, 'launch_argv', scope)(RUN / 'src', derived)
    assert argv[5:7] == [str(RUN / 'src/glm_arm.sh'), str(RUNTIME)]
    assignments = argv[7:]
    assert KEY + '=' + expected[KEY] in assignments
    arm = (RUN / 'src/glm_arm.sh').read_text()
    start = arm.index('body=$(printf '); end = arm.index('\nprovision() {', start)
    body = shell('set -u\nR=$1;shift\n' + arm[start:end] + '\nprintf "%s\\n" "$body"\n', [str(RUNTIME), *assignments])
    unit_env = {}
    for line in body.splitlines():
        if line.startswith('Environment='):
            for pair in shlex.split(line.removeprefix('Environment=')):
                key, value = pair.split('=', 1); unit_env[key] = value
    assert unit_env[KEY] == expected[KEY] and KEY in unit_env['GLM_KEEP_ENV'].split()
    rank = (RUN / 'src/glm_rank.sh').read_text()
    start = rank.index('for v in $(compgen -e); do'); end = rank.index('\ndone', start) + len('\ndone')
    filter_code = rank[start:end]
    emit = '\nprintf "%s\\n" "$SGLANG_GLM53_MOE_DECODE_OPERAND_PLAN" "${SGLANG_DSV41_REMOVE_ME-unset}" "$SGLANG_DSV41_MSAR"\n'
    env = {**unit_env, 'SGLANG_DSV41_REMOVE_ME': '1'}
    observed = shell(filter_code + emit, env=env).splitlines()
    assert observed == [expected[KEY], 'unset', expected['SGLANG_DSV41_MSAR']]
    # The GLM53 observer survives even if omitted from KEEP: that filter removes
    # only legacy prefix families. Explicit legacy MSAR still requires KEEP.
    env['GLM_KEEP_ENV'] = env['GLM_KEEP_ENV'].replace(KEY + ' ', '')
    assert shell(filter_code + emit, env=env).splitlines() == observed
    serving = SERVE.read_text(); start = serving.index('\nrank=') + 1
    end = serving.index('\nexec bash ', start)
    assert shell(serving[start:end] + '\nprintf "%s\\n" "$SGLANG_GLM53_MOE_DECODE_OPERAND_PLAN" "${PYTHONPATH%%:*}" "$GLM_CUDA_GRAPH"\n', ['0'], unit_env).splitlines() == [
        expected[KEY], '/nix/store/f7in8lnqwa9rp4xm33gryfplljkgghws-pm4-bootstrap', '0']
    # Node exports do not include clearing commands or the observer key. No
    # checkpoint preflight, sysfs selection or actual exec is executed here.
    node = NODE.read_text()
    assert KEY not in node and '\nunset ' not in node and 'env -i' not in node
    assert node.rstrip().endswith('exec "${GLM_SGLANG_BIN:-sglang}" serve "${options[@]}" "$@"')
    wrappers = [p for p in (RUNTIME / 'bin').iterdir() if p.is_file() and (p.name.lstrip('.').startswith(('sglang-wrapped', 'sglang-python-wrapped')) or p.name in ('sglang', 'sglang-python'))]
    assert wrappers
    for path in wrappers:
        text = path.read_text()
        assert KEY not in text and 'env -i' not in text and '\nunset ' not in text
    bootstrap = Path('/nix/store/f7in8lnqwa9rp4xm33gryfplljkgghws-pm4-bootstrap/sitecustomize.py')
    assert KEY not in bootstrap.read_text()
    producer = RUNTIME / 'lib/python3.13/site-packages/sglang/srt/managers/glm53_moe_decode_operands.py'
    tree = ast.parse(producer.read_text())
    statement = next(n for n in tree.body if isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id == 'PLAN_PATH' for t in n.targets))
    assert ast.unparse(statement.value) == "os.environ.get('SGLANG_GLM53_MOE_DECODE_OPERAND_PLAN')"
    ops = G / 'codex/glm53-startup-ops-v1.py'
    assert 'startup-ops' not in base.read_text()  # A separate ops helper, not a launch environment filter.
    paths = [Path(BASH), parent, base, RUN / 'expected-env.json', RUN / 'src/glm_arm.sh', RUN / 'src/glm_rank.sh', SERVE, NODE, bootstrap, producer, ops, *wrappers]
    result = dict(schema='GLM53_MOE_OBSERVER_ENV_SOURCE_REPRO_V1', status='PASS_SCOPED_SOURCE_PROPAGATION',
        exact_shell_blocks=['dropin Environment and KEEP construction', 'rank legacy-variable filter', 'packaged launcher export/PM4 selection'],
        controls=['unlisted legacy variable removed', 'explicit legacy MSAR kept', 'observer kept without KEEP membership'],
        observer_plan_value_sha256=hashlib.sha256(expected[KEY].encode()).hexdigest(),
        module_import_getenv_source_proven=True, serving_scheduler_environment_readback='UNAVAILABLE',
        missing_capture_cause='UNASSIGNED; no environment-dropping source path demonstrated',
        unexecuted=['systemd application', 'whole launchers', 'PM4 bootstrap', 'native/Python runtime wrappers', 'scheduler/producer import', 'network/GPU'],
        source_sha256={str(p): sha(p) for p in paths})
    text = json.dumps(result, sort_keys=True, indent=2) + '\n'
    if len(sys.argv) == 2:
        with Path(sys.argv[1]).open('x') as f:
            f.write(text)
    print(text, end='')


if __name__ == '__main__':
    main()
