#!/usr/bin/env python3
"""Focused CPU controls; no fleet, HTTP, GPU binary or campaign lock access."""
import argparse
import ast
import ctypes
import importlib.util
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
from unittest.mock import patch

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent

def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m); return m

def rows(rank, delayed):
    result = [{'phase': 'native_bits', 'rank': rank, 'dtype': dtype, 'case': case,
        'calls': count, 'bad_bytes': 0} for dtype in ('bf16', 'f32') for case, count in R.CASES.items()]
    if not delayed:
        result += [{'phase': 'timing', 'rank': rank, 'algorithm': algorithm, 'dtype': dtype,
            'bytes': size, 'iters': 1000, 'event_p50_us': 10., 'event_p99_us': 12.,
            'eager_p50_us': 10., 'graph_p50_us': 9., 'graph_max_us': 12.}
            for algorithm in ('two-shot', 'one-shot') for dtype in ('bf16', 'f32') for size in sorted(R.SIZES)]
    return result + [{'phase': 'completed', 'rank': rank, 'native_bits_pass': True, 'timing': not delayed}]

def refused(function):
    try: function()
    except (AssertionError, ValueError, TypeError, KeyError): return
    raise AssertionError('EXPECTED_REFUSAL')

P = load('msar_parent_cpu', HERE / 'parent.py')
R = load('msar_records_cpu', HERE / 'records.py')
G = load('msar_guardian_cpu', HERE / 'remote-guardian.py')
groups = []
with patch('subprocess.Popen', side_effect=AssertionError('NO_CHILD_IN_DEFAULT_PLAN')), \
     patch('urllib.request.urlopen', side_effect=AssertionError('NO_HTTP_IN_CPU')):
    h, _, _, plan = P.local_plan(argparse.Namespace(label='codex-msar-one-shot-native-v1'))
    assert plan['lease_or_child_opened'] is False and plan['rank_hosts'] == ['strix-3', 'strix-4', 'strix-2', 'strix-1']
    assert plan['phases'] == ['normal', 'delayed'] and plan['variant_receipt_sha256'] is None
    optional = P.local_plan(argparse.Namespace(label='codex-msar-one-shot-native-v1', include_256=True))[3]
    assert optional['phases'] == ['normal', 'delayed', 'normal256']
    assert optional['variant_receipt_sha256'] == P.RECEIPT_256
    assert len({port for ports in optional['bootstraps'].values() for port in ports}) == 6
groups.append('actual_default_plan_no_child_or_http')
for rank in range(4):
    for delayed in (False, True): assert R.complete(rows(rank, delayed), rank, delayed)['native_calls'] == 138
negative = rows(0, False); negative[6]['event_p50_us'] = float('nan')
refused(lambda: R.complete(negative, 0, False))
negative = rows(0, False); negative[0]['rank'] = False
refused(lambda: R.complete(negative, 0, False))
refused(lambda: R.complete(rows(0, False)[1:], 0, False))
refused(lambda: R.complete(rows(0, False) + rows(0, False), 0, False))
negative = rows(0, False); negative[0]['bad_bytes'] = 1
refused(lambda: R.complete(negative, 0, False))
groups.append('native_schema_complete_and_negative')
tree = ast.parse((HERE / 'parent.py').read_text())
node = next(n for n in ast.walk(tree) if isinstance(n, ast.Assign)
    and any(isinstance(t, ast.Name) and t.id == 'preflight' for t in n.targets))
for host in P.HOSTS:
    ns = {'dependencies': {'/nix/store/fixture-cpu-only'}, 'host': host, 'IP': P.IP}
    exec(compile(ast.Module(body=[node], type_ignores=[]), 'actual_preflight_builder', 'exec'), ns)
    compile(ns['preflight'], 'actual_preflight-' + host, 'exec')
groups.append('four_actual_generated_prerequisite_queries_compile_only')
class FixturePath:
    def __init__(self, value): self.value = str(value)
    @property
    def name(self): return self.value.rsplit('/', 1)[-1]
    def exists(self): return True
    def iterdir(self): return iter([FixturePath('mlx5_1')])
    def resolve(self): return FixturePath('/device/mlx5_1')
    def __truediv__(self, value): return FixturePath(self.value + '/' + value)
    def read_text(self):
        return 'RoCE v2' if self.value.endswith('gid_attrs/types/3') else '0000:0000:0000:0000:0000:ffff:c0a8:1967'
class FixtureCall:
    def __init__(self, call): self.call = call
    def __call__(self, *args): return self.call(*args)
class FixtureVerbs:
    def __init__(self, names):
        self.freed = 0; self.devices = (ctypes.c_void_p * 2)(1, 2)
        def get_list(count):
            ctypes.cast(count, ctypes.POINTER(ctypes.c_int))[0] = 2
            return self.devices
        def free_list(_): self.freed += 1
        self.ibv_get_device_list = FixtureCall(get_list)
        self.ibv_get_device_name = FixtureCall(lambda device: names[int(device) - 1].encode())
        self.ibv_free_device_list = FixtureCall(free_list)
ns = {'dependencies': {'/nix/store/fixture-cpu-only'}, 'host': 'strix-3', 'IP': P.IP}
exec(compile(ast.Module(body=[node], type_ignores=[]), 'actual_preflight_builder', 'exec'), ns)
for order, valid in ((['mlx5_0', 'mlx5_1'], True), (['mlx5_1', 'mlx5_0'], False)):
    verbs = FixtureVerbs(order)
    with patch('pathlib.Path', FixturePath), patch('ctypes.CDLL', return_value=verbs) as loader:
        action = lambda: exec(compile(ns['preflight'], 'actual_preflight_fixture', 'exec'), {})
        if valid: action()
        else: refused(action)
        assert verbs.freed == 1
        loader.assert_called_once_with('/nix/store/0nh7cq00nq607dyfh909ldfzj48xhnpi-rdma-core-usb4-64.0/lib/libibverbs.so.1')
groups.append('actual_generated_preflight_uses_ibverbs_order_and_frees_list')
with tempfile.TemporaryDirectory(prefix='glm53-msar-parent-cpu-') as tmp:
    out = Path(tmp); S, O, _ = h.support(); O.enable_subreaper(); facade = P.ConcurrentOwnership(O)
    first = S.Owned([P.PYTHON, '-B', '-c', 'import time;time.sleep(60)'], None, out, 'first', facade, lambda _: None)
    second = S.Owned([P.PYTHON, '-B', '-c', 'import time;time.sleep(60)'], None, out, 'second', facade, lambda _: None)
    try:
        first.close()
        assert second.peek() is None and O.process(second.proc.pid)['state'] != 'Z'
    finally: second.close()
    assert S.aggregate_cleanup(O)['remaining_owned_descendants'] == []
    assert all(json.loads((out / (name + '-cleanup.json')).read_text())['status'] == 'PASS' for name in ('first', 'second'))
groups.append('actual_parallel_owned_close_does_not_kill_other')
with tempfile.TemporaryDirectory(prefix='glm53-msar-guardian-cpu-') as tmp:
    out = Path(tmp)
    for name in ('owned.py', 'ownership.py'): shutil.copyfile(h.B / 'src' / name, out / name)
    for name in ('remote-guardian.py', 'records.py'): shutil.copyfile(HERE / name, out / name)
    for name in ('baseline.so', 'one-shot.so', 'one-shot-delay.so', 'one-shot-256.so'): (out / name).write_bytes(b'CPU_FAKE_NEVER_LOADED')
    # This executable only prints the predetermined CPU fixture rows. It never
    # imports HIP, loads the .so fixtures or reaches the compiled native binary.
    fake = out / 'paired-native'
    fake.write_text('#!' + P.PYTHON + '\nimport json,sys\nassert sys.argv[2].endswith("/one-shot-256.so")\nfor row in ' + repr(rows(0, False)) + ':print(json.dumps(row))\n')
    fake.chmod(0o700)
    names = ('owned.py', 'ownership.py', 'remote-guardian.py', 'records.py',
        'baseline.so', 'one-shot.so', 'one-shot-delay.so', 'one-shot-256.so', 'paired-native')
    p = {'schema': 'GLM53_MSAR_REMOTE_NATIVE_V1', 'rank': 0, 'lane': 'normal256', 'seconds': 300,
        'boot': Path('/proc/sys/kernel/random/boot_id').read_text().strip(),
        'bootstraps': P.BOOTSTRAPS['normal256'], 'files': {n: P.sha(out / n) for n in names}}
    (out / 'plan.json').write_text(json.dumps(p))
    S, O = G.support(out)
    with patch('urllib.request.urlopen', side_effect=AssertionError('NO_HTTP_IN_CPU')):
        assert G.guard(out, P.sha(out / 'plan.json'), S, O) == 0
    result = json.loads((out / 'remote-result.json').read_text())
    assert result['status'] == 'COMPLETE_NATIVE_RANK' and len(result['records']) == 23
    assert result['cleanup']['remaining_owned_descendants'] == []
groups.append('actual_guardian_fake_cpu_child_records_and_wnowait_cleanup')
print(json.dumps({'status': 'PASS_FOCUSED_CPU_ONLY', 'groups': groups,
    'fleet_http_gpu_campaign_lease': 'NOT_USED'}, sort_keys=True))
