#!/usr/bin/env python3
"""Local source/parser/callback checks. Never execute the bootstrap binary."""
import argparse, ast, hashlib, importlib.util, json, os, shutil, sys, tempfile
from pathlib import Path
from unittest.mock import patch
sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent

def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m); return m

def success(rank):
    schedule = [(i, 1, e, -1) for i in (0, 1) for e in (0, 1)]
    for i in (0, 1):
        schedule += [(i, p, e, -1) for p in (2, 3) for e in (0, 1)]
        schedule += [(i, 4, 0, -1)]
        for src in range(4):
            for dst in range(4):
                if src != dst:
                    if src == rank: schedule += [(i, 4, 3, dst)]
                    if dst == rank: schedule += [(i, 4, 4, src)]
        schedule += [(i, 4, 1, -1), (i, 6, 0, -1), (i, 6, 1, -1)]
    schedule += [(-1, 7, 0, -1), (-1, 7, 1, -1), (-1, 8, 1, -1)]
    return [dict(event='step', rank=rank, seq=n, instance=i, phase=p, edge=e,
        peer=peer, error_class=0, error_code=0, literal=0)
        for n, (i, p, e, peer) in enumerate(schedule)]

def refuse(call):
    try: call()
    except (AssertionError, TypeError, ValueError, KeyError): return
    raise AssertionError('EXPECTED_REFUSAL')

R = load('bootstrap_cpu_records', HERE / 'bootstrap-records.py')
P = load('bootstrap_cpu_parent', HERE / 'parent.py')
Q = load('bootstrap_cpu_guardian', HERE / 'remote-guardian.py')
groups = []
for rank in range(4):
    assert len(success(rank)) == 35
    assert R.complete(list(reversed(success(rank))), rank)['allgather_payloads_exact'] is True
    refuse(lambda: R.complete(success(rank)[1:], rank))
    refuse(lambda: R.complete(success(rank)[:-1] + [success(rank)[0]], rank))
    bad = success(rank); bad[0]['peer'] = 0
    refuse(lambda: R.complete(bad, rank))
    bad = success(rank); bad[0]['rank'] = bool(rank)
    refuse(lambda: R.complete(bad, rank))
    bad = success(rank); bad[0]['error_code'] = float('nan')
    refuse(lambda: R.complete(bad, rank))
    bad = success(rank); bad[0]['unknown'] = 'UNAPPROVED'
    refuse(lambda: R.complete(bad, rank))
groups.append('all_four_complete_position_schema_and_missing_duplicate_nonfinite_refusal')
poll = dict(event='poll', rank=2, seq=1, instance=0, phase=1, peer=-1,
    fd=7, rc=1, events=4, revents=16, errno=0)
assert R.validate(poll, 2) == poll
assert R.validate(dict(poll, rc=-1, errno=111), 2)['errno'] == 111
for delta in ({'errno': 111}, {'revents': 4}, {'rc': 0}, {'fd': True}, {'errno': float('inf')}):
    refuse(lambda delta=delta: R.validate(dict(poll, **delta), 2))
error = dict(success(2)[1], edge=2, error_class=1, error_code=1, literal=1)
assert R.validate(error, 2)['literal'] == 1
refuse(lambda: R.complete([success(2)[0], poll, error], 2))
groups.append('numeric_poll_and_known_error_retained_never_complete')
with patch('subprocess.Popen', side_effect=AssertionError('NO_CHILD')), \
     patch('os.open', side_effect=AssertionError('NO_LEASE')), \
     patch('urllib.request.urlopen', side_effect=AssertionError('NO_HTTP')):
    plan = P.local_plan(argparse.Namespace(label='codex-msar-tcp-bootstrap-cpu-plan', bootstrap_only=True))[3]
    assert plan['phases'] == ['bootstrap'] and set(plan['binary_paths']) == {'tcp-bootstrap'}
    assert plan['rank_hosts'] == ['strix-3', 'strix-4', 'strix-2', 'strix-1']
    assert plan['bootstraps'] == {'bootstrap': P.BOOTSTRAP_ENDPOINTS}
    assert not plan['lease_or_child_opened'] and not plan['live_actions_performed']
    refuse(lambda: P.local_plan(argparse.Namespace(label='codex-msar-tcp-bootstrap-cpu-plan',
        bootstrap_only=True, include_256=True)))
    default = P.local_plan(argparse.Namespace(label='codex-msar-native-default-cpu-plan'))[3]
    assert default['phases'] == ['normal', 'delayed'] and len(default['binary_paths']) == 4
    assert default['bootstraps'] == P.BOOTSTRAPS and not default['cpu_bootstrap_only']
groups.append('actual_local_plan_only_cpu_binary_or_original_native_defaults_no_child_lease_http')
# Evaluate the actual CPU-only prerequisite builder with no remote calls.
tree = ast.parse((HERE / 'parent.py').read_text())
node = [n for n in ast.walk(tree) if isinstance(n, ast.Assign) and
    any(isinstance(t, ast.Name) and t.id == 'preflight' for t in n.targets) and
    'PINNED_CPU_BOOTSTRAP_DEPENDENCIES_PRESENT' in ast.unparse(n)][0]
required_hashes = {plan['bootstrap_library']['path']: plan['bootstrap_library']['sha256'],
    P.PYTHON: sha(P.PYTHON)}
ns = {'dependencies': {'/nix/store/CPU_ONLY_FIXTURE'}, 'required_hashes': required_hashes}
exec(compile(ast.Module(body=[node], type_ignores=[]), 'actual_cpu_preflight_builder', 'exec'), ns)
query = ns['preflight']; assert 'ctypes' not in query and 'ibv_' not in query
class FixturePath:
    corrupt = False
    def __init__(self, p): self.path = p
    def exists(self): return True
    def read_bytes(self): return Path(self.path).read_bytes() + (b'BAD_PIN' if self.corrupt else b'')
for corrupt in (False, True):
    FixturePath.corrupt = corrupt
    with patch('pathlib.Path', FixturePath), patch('builtins.print'):
        call = lambda: exec(compile(query, 'actual_cpu_preflight_fixture', 'exec'), {})
        if corrupt: refuse(call)
        else: call()
groups.append('actual_cpu_prerequisite_query_exact_library_python_hashes_no_ibverbs_and_drift_refusal')

# Exercise the actual guardian callback/argv/completion path with a fake child.
# This does not replace or qualify the retained, separately reviewed ownership.
class O:
    @staticmethod
    def enable_subreaper(): pass
    @staticmethod
    def process(pid): return {'pid': pid, 'birth': 1, 'boot': 'CPU_FAKE'}
class S:
    output = []; exit = 0; argv = None
    @staticmethod
    def durable(path, value): Path(path).write_text(json.dumps(value))
    @staticmethod
    def unknown(raw): return {'unknown_sha256': hashlib.sha256(raw).hexdigest(), 'bytes': len(raw)}
    @staticmethod
    def aggregate_cleanup(_): return {'status': 'PASS', 'remaining_owned_descendants': []}
    class Owned:
        def __init__(self, argv, env, out, name, ownership, callback):
            assert len(argv) == 4 and Path(argv[0]).name == 'tcp-bootstrap'
            assert env['HIP_VISIBLE_DEVICES'] == env['ROCR_VISIBLE_DEVICES'] == ''
            assert 'LD_PRELOAD' not in env and 'MSCCLPP_IBV_SO' not in env
            S.argv = argv; self.callback = callback
        def peek(self): return S.exit
        def close(self):
            for row in S.output: self.callback(json.dumps(row).encode() + b'\n')
            self.callback(b'UNRECOGNIZED_STDERR_MUST_BE_HASHED\n')
with tempfile.TemporaryDirectory(prefix='glm53-tcp-bootstrap-cpu-') as tmp:
    for name, output, code in [('success', success(2), 0), ('failed', [success(2)[0], poll, error], 2)]:
        out = Path(tmp) / name; out.mkdir()
        for source in ('remote-guardian.py', 'bootstrap-records.py'): shutil.copyfile(HERE / source, out / source)
        (out / 'tcp-bootstrap').write_bytes(b'CPU_FAKE_NEVER_EXECUTED')
        p = dict(schema='GLM53_MSAR_REMOTE_NATIVE_V1', rank=2, lane='bootstrap', seconds=300,
            boot=Path('/proc/sys/kernel/random/boot_id').read_text().strip(), bootstraps=P.BOOTSTRAP_ENDPOINTS,
            files={n: sha(out / n) for n in ('remote-guardian.py', 'bootstrap-records.py', 'tcp-bootstrap')})
        (out / 'plan.json').write_text(json.dumps(p))
        S.output = output; S.exit = code
        with patch('subprocess.Popen', side_effect=AssertionError('NO_REAL_CHILD')):
            assert Q.guard(out, sha(out / 'plan.json'), S, O) == int(code != 0)
        result = json.loads((out / 'remote-result.json').read_text())
        assert result['records'] == output and result['exit'] == code
        assert (result['failure'] is None) == (code == 0)
        assert S.argv[1:] == ['2', *P.BOOTSTRAP_ENDPOINTS]
        saved = [json.loads(line) for line in (out / 'numeric.jsonl').read_text().splitlines()]
        assert saved[:-1] == output and set(saved[-1]) == {'unknown_sha256', 'bytes'}
groups.append('actual_guardian_cpu_argv_env_reader_join_and_partial_error_hash_only_callback')
source = (HERE / 'tcp-bootstrap.cpp').read_text()
assert 'int result=original(fds,nfds,timeout),saved=errno;' in source
assert 'errno=saved; return result;' in source and 'getsockopt(' not in source
assert 'Communicator(' not in source and 'ibv_' not in source
assert '--cuda-host-only' in (HERE / 'build-bootstrap-local.py').read_text()
groups.append('poll_forward_return_errno_preserved_and_host_only_source_contract')
p = argparse.ArgumentParser(); p.add_argument('--receipt', type=Path); args = p.parse_args()
receipt = dict(schema='GLM53_MSAR_TCP_BOOTSTRAP_CPU_TEST_V1', status='PASS_LOCAL_CPU_SOURCE_CALLBACK_ONLY',
    groups=groups, count=len(groups), source_pins={n: sha(HERE/n) for n in ('tcp-bootstrap.cpp',
        'bootstrap-records.py', 'build-bootstrap-local.py', 'parent.py', 'remote-guardian.py', 'test-bootstrap-cpu.py')},
    compile_receipt_sha256=P.BOOTSTRAP_RECEIPT, bootstrap_binary_executed=False, peers_queried=False,
    gpu_initialized=False, lease_acquired=False, initiating_cause='UNASSIGNED')
if args.receipt:
    with args.receipt.open('x') as f: f.write(json.dumps(receipt, sort_keys=True, indent=2)+'\n')
print(json.dumps(receipt, sort_keys=True))
