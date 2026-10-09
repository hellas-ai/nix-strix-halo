#!/usr/bin/env python3
"""Pure CPU/source tests: no bus, subprocesses, signals, SSH or tracing."""
import ast
import importlib.util
import json
import os
import socket
import struct
import tempfile
from types import SimpleNamespace
import unittest
from pathlib import Path
from unittest.mock import patch

HERE = Path(__file__).parent
spec = importlib.util.spec_from_file_location('reboot_requester_tested', HERE / 'collector.py')
c = importlib.util.module_from_spec(spec); spec.loader.exec_module(c)


def message(interface=c.LOGIN, member='RebootWithFlags', payload=None):
    return {'type': 'method_call', 'sender': ':1.42', 'interface': interface,
            'destination': 'org.freedesktop.login1' if interface == c.LOGIN else 'org.freedesktop.systemd1',
            'member': member,
            'path': '/org/freedesktop/login1' if interface == c.LOGIN else '/org/freedesktop/systemd1',
            'timestamp-realtime': 1234567,
            'payload': {'type': 't', 'data': [0]} if payload is None else payload}


class FilterTests(unittest.TestCase):
    def test_login_original_and_flags(self):
        for member, payload in [('Reboot', {'type': 'b', 'data': [True]}),
                                ('RebootWithFlags', {'type': 't', 'data': [0]})]:
            safe, sender = c.classify(json.dumps(message(member=member, payload=payload)).encode())
            self.assertEqual(safe['kind'], 'observed_request')
            self.assertEqual(sender, ':1.42')
            self.assertFalse(safe['request_success_or_reboot_cause_proven'])

    def test_manager_units_and_replace_mapping(self):
        for member, signature, data in [('StartUnit', 'ss', ['reboot.target', 'SECRET']),
                                       ('StartUnitWithFlags', 'sst', ['reboot.target', 'SECRET', 0]),
                                       ('StartUnitReplace', 'sss', ['SECRET', 'reboot.target', 'SECRET'])]:
            raw = json.dumps(message(c.MANAGER, member, {'type': signature, 'data': data})).encode()
            safe, sender = c.classify(raw)
            self.assertEqual(safe['unit'], 'reboot.target')
            self.assertNotIn('SECRET', json.dumps(safe))
            self.assertNotIn(sender, json.dumps(safe))

    def test_manager_reboot(self):
        safe, _ = c.classify(json.dumps(message(c.MANAGER, 'Reboot', {'type': '', 'data': []})).encode())
        self.assertEqual(safe['member'], 'Reboot')

    def test_schedule_shutdown_fixed_classification(self):
        safe, _ = c.classify(json.dumps(message(member='ScheduleShutdown', payload={'type': 'st', 'data': ['reboot', 99]})).encode())
        self.assertEqual(safe['unit'], 'reboot.target')
        self.assertNotIn('data', safe)

    def test_arbitrary_method_payload_is_hash_only(self):
        raw = json.dumps(message(member='SetWallMessage', payload={'type': 'sb', 'data': ['SECRET', False]})).encode()
        safe, sender = c.classify(raw)
        self.assertEqual(set(safe), {'kind', 'bytes', 'sha256'})
        self.assertIsNone(sender)
        self.assertNotIn('SECRET', json.dumps(safe))

    def test_unrelated_units_or_spoofed_header_fail_closed(self):
        variants = [message(c.MANAGER, 'StartUnit', {'type': 'ss', 'data': ['SECRET.service', 'replace']}),
                    message(member='Reboot', payload={'type': 'b', 'data': [1]}),
                    dict(message(), path='/wrong'), dict(message(), sender='SECRET'),
                    dict(message(), destination='org.example.SECRET'),
                    dict(message(), **{'timestamp-realtime': True}),
                    dict(message(), type='method_return')]
        for row in variants:
            safe, sender = c.classify(json.dumps(row).encode())
            self.assertEqual(safe['kind'], 'filtered_unknown')
            self.assertIsNone(sender)
            self.assertNotIn('SECRET', json.dumps(safe))

    def test_malformed_and_stderr_hash(self):
        for raw in (b'not JSON SECRET', b'null', b'[]', b'{}'):
            safe, _ = c.classify(raw)
            self.assertEqual(safe['kind'], 'filtered_unknown')
            self.assertNotIn('SECRET', json.dumps(safe))
        self.assertEqual(c.unknown(b'SECRET', 'stderr_hash')['sha256'], c.digest(b'SECRET'))

    def test_uint64_and_bool_rejection(self):
        self.assertEqual(c.scalar(b'{"type":"t","data":[60000000]}', 't'), 60000000)
        self.assertEqual(c.scalar(json.dumps({'type': 't', 'data': [c.U64]}).encode(), 't'), c.U64)
        for value in (True, -1, 1.5, c.U64 + 1, 'SECRET'):
            with self.assertRaises(ValueError):
                c.scalar(json.dumps({'type': 't', 'data': [value]}).encode(), 't')
        for raw in (b'{"type":"u","data":[1]}', b'{"type":"t","data":[1,2]}'):
            with self.assertRaises(ValueError):
                c.scalar(raw, 't')

    def test_property_subtree_scalar_is_distinct_from_method_array(self):
        self.assertEqual(c.scalar(b'{"type":"t","data":60000000}', 't', property_reply=True), 60000000)
        self.assertEqual(c.scalar(b'{"type":"u","data":[42]}', 'u'), 42)
        for raw in (b'{"type":"t","data":[60000000]}', b'{"type":"t","data":true}',
                    b'{"type":"t","data":-1}', b'{"type":"t","data":"SECRET"}'):
            with self.assertRaises(ValueError):
                c.scalar(raw, 't', property_reply=True)
        with self.assertRaises(ValueError):
            c.scalar(b'{"type":"u","data":42}', 'u')

    def test_rules_restrict_to_calls_and_known_units(self):
        rules = c.match_rules()
        self.assertTrue(all("type='method_call'" in rule for rule in rules))
        self.assertTrue(any("member='RebootWithFlags'" in rule for rule in rules))
        replace = [rule for rule in rules if "member='StartUnitReplace'" in rule]
        self.assertTrue(all("arg1='" in rule and "arg0='" not in rule for rule in replace))


class IdentityTests(unittest.TestCase):
    def test_proven_double_lookup_same_birth(self):
        calls, closed = [], []
        result = c.prove_sender(':1.2', lambda s: calls.append(s) or 12,
                                lambda pid: {'birth': 500, 'state': 'S'}, lambda pid: 8, closed.append)
        self.assertEqual(result, {'status': 'PROVEN_CURRENT_BUS_CONNECTION', 'pid': 12, 'birth': 500})
        self.assertEqual(calls, [':1.2', ':1.2'])
        self.assertEqual(closed, [8])

    def test_pid_reuse_and_disconnected_sender_unprovable(self):
        births = iter([{'birth': 500, 'state': 'S'}, {'birth': 501, 'state': 'S'}])
        result = c.prove_sender(':1.2', lambda s: 12, lambda pid: next(births), lambda pid: 8, lambda fd: None)
        self.assertEqual(result['status'], 'UNPROVABLE')
        def disconnected(sender):
            raise ValueError('SECRET disappeared')
        result = c.prove_sender(':1.2', disconnected, None, None, None)
        self.assertEqual(result, {'status': 'UNPROVABLE', 'error_type': 'ValueError'})

    def test_changed_pid_or_zombie_unprovable(self):
        queries = iter([12, 13])
        result = c.prove_sender(':1.2', lambda s: next(queries), lambda pid: {'birth': 500, 'state': 'S'},
                                lambda pid: 8, lambda fd: None)
        self.assertEqual(result['status'], 'UNPROVABLE')
        result = c.prove_sender(':1.2', lambda s: 12, lambda pid: {'birth': 500, 'state': 'Z'},
                                lambda pid: 8, lambda fd: None)
        self.assertEqual(result['status'], 'UNPROVABLE')

    def test_readiness_requires_owned_pid_birth_and_credentials(self):
        owner = {'pid': 12, 'birth': 500}
        def ancillary(pid):
            return [(socket.SOL_SOCKET, socket.SCM_CREDENTIALS, struct.pack('3i', pid, os.geteuid(), os.getegid()))]
        process = lambda pid: {'birth': 500}
        self.assertTrue(c.readiness_from_child(b'READY=1', ancillary(12), owner, process))
        self.assertFalse(c.readiness_from_child(b'READY=1', ancillary(13), owner, process))
        self.assertFalse(c.readiness_from_child(b'READY=1', ancillary(12), owner, lambda pid: {'birth': 501}))
        self.assertFalse(c.readiness_from_child(b'SECRET', ancillary(12), owner, process))


class SourceAndInspectionTests(unittest.TestCase):
    def test_actual_query_method_selects_source_derived_reply_shape(self):
        fixtures = json.loads((HERE / 'fixtures/busctl-261-json.json').read_text())
        for name, arguments, signature in [('property', ['get-property', 'fixed'], 't'),
                                            ('method', ['call', 'fixed'], 'u')]:
            raw = json.dumps(fixtures[name]['reply']).encode()
            closed = []
            class FakeOwned:
                def __init__(self, argv, env, out, name, ownership, stdout):
                    self.threads = []
                    stdout(raw)
                def peek(self):
                    return 0
                def close(self):
                    closed.append(True)
            with tempfile.TemporaryDirectory() as out:
                args = SimpleNamespace(busctl=Path('/pinned/busctl'), out=Path(out))
                collector = c.Collector(args, None)
                with patch.object(c, 'Owned', FakeOwned):
                    self.assertEqual(collector.call(arguments, signature), fixtures[name]['expected'])
                self.assertEqual(closed, [True])
                saved = json.loads((Path(out) / 'query-1-response.json').read_text())
                self.assertNotIn('data', saved)

    def test_current_watchdog_actual_method_typed_values_and_boot(self):
        with tempfile.TemporaryDirectory() as out:
            args = type('Args', (), {'busctl': Path('/pinned/busctl'), 'out': Path(out)})()
            collector = c.Collector(args, None)
            calls = []
            def call(arguments, signature):
                calls.append((arguments, signature))
                return 60000000 if arguments[-1] == 'RuntimeWatchdogUSec' else 30000000
            collector.call = call
            with patch.object(c, 'boot_id', return_value='fixed-boot'):
                result = collector.watchdog()
            self.assertEqual(result['values_usec'], {'RuntimeWatchdogUSec': 60000000, 'RebootWatchdogUSec': 30000000})
            self.assertTrue(all(args[0] == 'get-property' and signature == 't' for args, signature in calls))
            self.assertFalse(result['hardware_programmed_timeout_or_old_reboot_value_proven'])

    def test_partial_inspection_failure_and_boot_change_fail_closed(self):
        with tempfile.TemporaryDirectory() as out:
            args = type('Args', (), {'busctl': Path('/pinned/busctl'), 'out': Path(out)})()
            collector = c.Collector(args, None)
            collector.call = lambda arguments, signature: 0
            with patch.object(c, 'boot_id', side_effect=['old', 'new']):
                with self.assertRaises(RuntimeError):
                    collector.watchdog()
            saved = json.loads((Path(out) / 'watchdog.json').read_text())
            self.assertFalse(saved['same_boot'])

    def test_exec_gate_ownership_written_before_release_and_wait_reserved(self):
        source = (HERE / 'collector.py').read_text()
        tree = ast.parse(source)
        owned = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == 'Owned')
        constructor = next(n for n in owned.body if isinstance(n, ast.FunctionDef) and n.name == '__init__')
        rendered = ast.unparse(constructor)
        self.assertLess(rendered.index("durable(out / (name + '-owner.json')"), rendered.index("os.write(gate_write, b'G')"))
        self.assertIn('os.WNOWAIT', source)
        self.assertIn('self.ownership.cleanup(self.proc.pid, self.known, adopt=False)', source)
        self.assertIn('ownership.cleanup(anchor, known, adopt=True)', source)
        self.assertIn('900', source)
        self.assertNotIn('journalctl', source)
        self.assertNotIn('set-property', source)
        self.assertNotIn('systemctl', source)
        self.assertNotIn('/proc/{', source)  # no environment/command line inspection

    def test_source_copy_ownership_reuse(self):
        self.assertEqual(c.digest((HERE / 'owned-process.py').read_bytes()), 'bd52ce852f4c08890b5f21f5069fcbc0f021d21cfa444c55d3ad2390cc89107e')

    def test_aggregate_receipt_does_not_claim_reaped_anchor_reserved(self):
        calls = []
        def cleanup(anchor, known, adopt):
            calls.append((anchor, dict(known), adopt))
            return {'status': 'PASS', 'remaining_owned_descendants': [], 'leader_reserved_until_cleanup': True}
        ownership = SimpleNamespace(diagnostic_known={123: 500, 456: 600}, cleanup=cleanup)
        receipt = c.aggregate_cleanup(ownership)
        self.assertEqual(calls, [(123, {123: 500, 456: 600}, True)])
        self.assertNotIn('leader_reserved_until_cleanup', receipt)
        self.assertEqual(receipt['anchor_reservation_claim'], 'NOT_ASSERTED')
        self.assertEqual(receipt['remaining_owned_descendants'], [])


if __name__ == '__main__':
    unittest.main()
