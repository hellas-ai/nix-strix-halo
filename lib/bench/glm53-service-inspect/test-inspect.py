#!/usr/bin/env python3
"""Pure CPU tests. No subprocesses, signals, buses, SSH, services or API calls."""
import ast
import hashlib
import importlib.util
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

HERE = Path(__file__).parent
def load(name, file):
    spec = importlib.util.spec_from_file_location(name, HERE / file)
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    return m
s = load('service_inspected', 'inspect-service.py')
q = load('service_owned_tested', 'owned-query.py')


def raw(pid=99, active='active', sub='running', paths=''):
    return f'ActiveState={active}\nSubState={sub}\nMainPID={pid}\nNRestarts=3\nDropInPaths={paths}\n'.encode()


class Tests(unittest.TestCase):
    def test_active_and_failed_service_fixed_types(self):
        for active, sub in [('active', 'running'), ('failed', 'failed'), ('inactive', 'dead'),
                            ('activating', 'auto-restart-queued')]:
            p = s.parse_show(raw(0, active, sub))
            self.assertEqual(p['MainPID'], 0)
            self.assertEqual(p['NRestarts'], 3)
            self.assertEqual(p['ActiveState'], active)

    def test_unknown_missing_duplicate_and_secret_fields_rejected(self):
        for value in (raw() + b'Environment=SECRET\n', raw() + b'MainPID=9\n',
                      raw().replace(b'NRestarts=3\n', b''), raw(active='SECRET'),
                      raw(pid='-1'), raw(pid='4294967296'), raw(pid='true')):
            with self.assertRaises(ValueError):
                s.parse_show(value)

    def test_dropin_approved_paths(self):
        path = '/run/systemd/system/glm53-serve.service.d/99-glm53.conf'
        self.assertEqual(s.parse_show(raw(paths=path))['DropInPaths'], [path])
        for path in ('/etc/passwd', '/run/systemd/system/other.service.d/99-glm53.conf',
                     '/run/systemd/system/glm53-serve.service.d/../SECRET.conf'):
            with self.assertRaises(ValueError):
                s.parse_show(raw(paths=path))

    def test_actual_query_parses_before_storage_and_closes(self):
        argv_seen, closed = [], []
        class FakeOwned:
            threads = []
            def __init__(self, argv, env, out, name, ownership, receive):
                argv_seen.append(argv); receive(raw())
            def peek(self):
                return 0
            def close(self):
                closed.append(True)
        with tempfile.TemporaryDirectory() as directory:
            args = SimpleNamespace(systemctl=Path('/pinned/systemctl'), out=Path(directory))
            with patch.object(q, 'Owned', FakeOwned):
                result = s.query_show(args, None, q, 1)
            self.assertEqual(result['MainPID'], 99)
            self.assertEqual(closed, [True])
            self.assertIn('--all', argv_seen[0])
            self.assertEqual({x.split('=', 1)[1] for x in argv_seen[0] if x.startswith('--property=')}, s.KEYS)
            self.assertEqual(json.loads((args.out / 'show-1-properties.json').read_text()), result)

    def test_actual_query_failure_retains_hash_not_raw_and_closes(self):
        closed = []
        class FakeOwned:
            threads = []
            def __init__(self, argv, env, out, name, ownership, receive):
                receive(b'Environment=SECRET\n')
            def peek(self):
                return 0
            def close(self):
                closed.append(True)
        with tempfile.TemporaryDirectory() as directory:
            args = SimpleNamespace(systemctl=Path('/pinned/systemctl'), out=Path(directory))
            with patch.object(q, 'Owned', FakeOwned):
                with self.assertRaises(ValueError):
                    s.query_show(args, None, q, 1)
            self.assertEqual(closed, [True])
            self.assertNotIn('SECRET', (args.out / 'show-1-response-hash.json').read_text())
            self.assertFalse((args.out / 'show-1-properties.json').exists())

    def test_inventory_hashes_contents_and_reports50_99(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / 'glm53-serve.service.d'; root.mkdir()
            (root / '50-path.conf').write_text('SECRET')
            paths = {'DropInPaths': [str(root / '50-path.conf')]}
            with patch.object(s, 'ROOTS', (root,)), patch.object(s, 'EXPECTED', (root / '50-path.conf', root / '99-glm53.conf')):
                data = s.inventory(paths, paths)
            self.assertNotIn('SECRET', json.dumps(data))
            self.assertEqual(data['files'][0]['sha256'], hashlib.sha256(b'SECRET').hexdigest())
            self.assertEqual([r['exists'] for r in data['runtime_50_99']], [True, False])

    def test_positive_pid_birth_stable_and_changed_negative(self):
        args = SimpleNamespace(hostname='strix-3')
        props = s.parse_show(raw())
        for last_birth, expected in [(500, 'STABLE_DURING_INSPECTION'), (501, 'UNPROVABLE')]:
            states = iter([{'birth': 500, 'state': 'S'}, {'birth': last_birth, 'state': 'S'}])
            ownership = SimpleNamespace(process=lambda pid: next(states))
            with patch.object(s, 'query_show', side_effect=[props, props]), patch.object(s, 'inventory', return_value={}), \
                 patch.object(q, 'boot_id', return_value='same'), patch.object(s.os, 'pidfd_open', return_value=42), \
                 patch.object(s.os, 'close') as close:
                data = s.inspect(args, ownership, q)
            self.assertEqual(data['main_identity']['status'], expected)
            self.assertEqual(data['main_identity']['birth'], 500 if last_birth == 500 else None)
            close.assert_called_once_with(42)

    def test_zero_pid_and_boot_change_unproven(self):
        args = SimpleNamespace(hostname='strix-4'); props = s.parse_show(raw(0, 'inactive', 'dead'))
        with patch.object(s, 'query_show', side_effect=[props, props]), patch.object(s, 'inventory', return_value={}), \
             patch.object(q, 'boot_id', side_effect=['old', 'new']), patch.object(s.os, 'pidfd_open') as opened:
            data = s.inspect(args, SimpleNamespace(process=None), q)
        opened.assert_not_called()
        self.assertFalse(data['same_boot'])
        self.assertEqual(data['main_identity'], {'status': 'NOT_RUNNING', 'pid': 0, 'birth': None})

    def test_copied_owned_source_semantics_and_gate_order(self):
        tree = ast.parse((HERE / 'owned-query.py').read_text())
        selected = ('digest', 'unknown', 'durable', 'boot_id', 'Owned', 'aggregate_cleanup')
        def functions(tree):
            return {n.name: ast.dump(n, include_attributes=False) for n in tree.body
                    if isinstance(n, (ast.FunctionDef, ast.ClassDef)) and n.name in selected}
        self.assertEqual(hashlib.sha256(json.dumps(functions(tree), sort_keys=True).encode()).hexdigest(), 'b138e46c0a783155166826532ede89fbc58bf0472adbda85e73026fa7f45a6fb')
        source = (HERE / 'inspect-service.py').read_text()
        self.assertNotIn('journalctl', source)
        self.assertNotIn('Environment', source)
        self.assertFalse({'restart', 'start', 'stop', 'daemon-reload'} &
                         {n.value for n in ast.walk(next(n for n in ast.parse(source).body
                           if isinstance(n, ast.FunctionDef) and n.name == 'query_show'))
                          if isinstance(n, ast.Constant) and isinstance(n.value, str)})
        self.assertNotIn('urllib', source)
        self.assertIn('time.monotonic() + 5', source)
        self.assertEqual(hashlib.sha256((HERE / 'owned-process.py').read_bytes()).hexdigest(),
                         'bd52ce852f4c08890b5f21f5069fcbc0f021d21cfa444c55d3ad2390cc89107e')


if __name__ == '__main__':
    unittest.main()
