#!/usr/bin/env python3
"""Actual local CPU ownership and strict prospective adapter controls; no live calls."""
from copy import deepcopy
import contextlib
import fcntl
import hashlib
import importlib.util
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module); return module


transport = load('serial_concrete_cpu', HERE / 'transport.py')
prepare = load('serial_prepare_cpu', HERE / 'prepare-adapter.py')
support = load('serial_owned_cpu', HERE / 'owned.py')
ownership = load('serial_identity_cpu', HERE / 'ownership.py')
wire = transport.wire
geomtest = load('serial_geometry_fixtures_cpu', HERE / 'test-geometry.py')
driver = load('serial_driver_cpu', HERE / 'driver.py')
parent = load('serial_parent_cpu', HERE / 'parent.py')
basetest = load('serial_parent_fixtures_cpu', HERE / 'test-parent.py')


def cpu_adapter(out):
    obj = transport.Adapter.__new__(transport.Adapter)
    obj.out = out; obj.support = support; obj.ownership = ownership
    ownership.enable_subreaper(); ownership.diagnostic_known = {}
    return obj


class ConcreteCPU(unittest.TestCase):
    def test_frozen_local_interpreter_pin_checked_before_adapter_execution(self):
        with tempfile.TemporaryDirectory() as t:
            bundle = Path(t); runtime = bundle / 'runtime/bin'; serve = bundle / 'serve/bin'
            runtime.mkdir(parents=True); serve.mkdir(parents=True)
            (runtime / 'sglang-python').write_bytes(b'wrapper'); (serve / 'glm53-serve').write_bytes(b'launcher')
            interpreter = bundle / 'python'; interpreter.write_bytes(b'pinned interpreter')
            manifest = {'status': 'ROOT_REVIEWED_RUNTIME_SOURCE_BOUND_NOT_EXECUTED', 'files': {},
                'binding': {'runtime': str(runtime.parent), 'serve': str(serve.parent),
                    'runtime_wrapper_sha256': transport.sha(runtime / 'sglang-python'),
                    'launcher_sha256': transport.sha(serve / 'glm53-serve'), 'local_python': str(interpreter)},
                'interpreters': {'local_python': {'path': str(interpreter), 'sha256': transport.sha(interpreter)}}}
            driver.fresh(bundle / 'manifest.json', manifest); pin = transport.sha(bundle / 'manifest.json')
            transport.verify(bundle, pin)
            interpreter.write_bytes(b'changed interpreter')
            with self.assertRaisesRegex(ValueError, 'LOCAL_INTERPRETER_PIN'): transport.verify(bundle, pin)

    def test_local_owned_cleanup_bijection_and_full_certificate_negatives(self):
        with tempfile.TemporaryDirectory() as t:
            out = Path(t); adapter = cpu_adapter(out); adapter.driver = driver; adapter.worker_mode = True
            adapter._owned([sys.executable, '-c', 'pass'], 'proof', 3)
            driver.fresh(out / 'controller-owner.json', ownership.process(os.getpid()))
            self.assertTrue(adapter.owned_cleanup_zero())
            aggregate = driver.read(out / 'local-aggregate-cleanup.json')
            self.assertEqual(aggregate['controller_owner_sha256'], transport.sha(out / 'controller-owner.json'))
            self.assertTrue(aggregate['controller_birth_identity_checked'])
            self.assertNotIn('leader_reserved_until_cleanup', aggregate)
            owner = out / 'owned/proof-owner.json'; cleanup = out / 'owned/proof-cleanup.json'
            good = cleanup.read_bytes(); owner_bytes = owner.read_bytes()
            cleanup.unlink()
            with self.assertRaisesRegex(ValueError, 'BIJECTION'): adapter.owned_cleanup_zero()
            cleanup.write_bytes(good); owner.unlink()
            with self.assertRaises(ValueError): adapter.owned_cleanup_zero()
            owner.write_bytes(owner_bytes)
            extra = out / 'owned/orphan-cleanup.json'; extra.write_bytes(good)
            with self.assertRaisesRegex(ValueError, 'BIJECTION'): adapter.owned_cleanup_zero()
            extra.unlink()
            owner.write_text('{}')
            with self.assertRaisesRegex(ValueError, 'OWNER_FIELDS'): adapter.owned_cleanup_zero()
            owner.write_bytes(owner_bytes)
            for mutate in ('session', 'birth', 'argv', 'gate'):
                row = json.loads(owner_bytes)
                if mutate == 'session': row['session'] += 1
                elif mutate == 'birth': row['birth'] = 0
                elif mutate == 'argv': row['argv_sha256'] = 'not a hash'
                else: row['exec_gate'] = 'not gated'
                owner.write_text(json.dumps(row))
                with self.assertRaises(ValueError): adapter.owned_cleanup_zero()
            owner.write_bytes(owner_bytes)
            for mutate in ('status', 'remaining', 'reservation', 'schema', 'corrupt'):
                row = json.loads(good)
                if mutate == 'status': row['status'] = 'FAIL'
                elif mutate == 'remaining': row['remaining_owned_descendants'] = [{'pid': 8}]
                elif mutate == 'reservation': row['leader_reserved_until_cleanup'] = False
                elif mutate == 'schema': row['raw_env'] = 'PRIVATE_CANARY'
                cleanup.write_bytes(b'not JSON' if mutate == 'corrupt' else json.dumps(row).encode())
                before = cleanup.read_bytes()
                with self.assertRaises((ValueError, json.JSONDecodeError)): adapter.owned_cleanup_zero()
                self.assertEqual(cleanup.read_bytes(), before)
            cleanup.write_bytes(good)
            bad_controller = json.loads((out / 'controller-owner.json').read_bytes()); bad_controller['birth'] += 1
            (out / 'controller-owner.json').write_text(json.dumps(bad_controller))
            with self.assertRaisesRegex(ValueError, 'CONTROLLER_BIRTH'): adapter.owned_cleanup_zero()

    def test_remote_cleanup_full_schema_bijection_and_preserved_retry_negatives(self):
        with tempfile.TemporaryDirectory() as t:
            out = Path(t); adapter = cpu_adapter(out); adapter.driver = driver; adapter.worker_mode = True
            adapter.manifest_sha = 'a'*64; adapter.bundle = out; adapter.b = {'remote_python': sys.executable}
            adapter._owned([sys.executable, '-c', 'pass'], 'proof', 3)
            driver.fresh(out / 'controller-owner.json', ownership.process(os.getpid()))
            queries = out / 'queries'; queries.mkdir()
            launch = queries / 'query.launch.json'; cleanup = queries / 'query.cleanup.json'
            receipt = {'host': 'strix-3', 'remote_out': '/run/glm53-serial-prefix/'+'a'*12+'/'+out.name+'/query',
                'manifest_sha256': adapter.manifest_sha, 'query_sha256': 'b'*64, 'context_sha256': 'c'*64,
                'kind': 'snapshot', 'boot': support.boot_id()}
            driver.fresh(launch, receipt)
            good = {'cleanup': {'status': 'PASS', 'remaining_owned_descendants': [],
                'exact_boot_birth_only': True, 'model_signals': False, 'anchor_reservation_claim': 'NOT_ASSERTED'}}
            calls = []
            def stopped(argv, name, seconds, receive):
                calls.append(name)
                return [receive(json.dumps(good).encode()+b'\n')]
            adapter._owned = stopped
            # A missing certificate receives an independent stop; no fleet command is executed.
            adapter.close_owned_queries(); self.assertEqual(len(calls), 1)
            self.assertTrue(adapter.owned_cleanup_zero()); self.assertEqual(len(calls), 1)
            cleanup.unlink()
            with patch.object(adapter, '_stop_query', return_value=good):
                with self.assertRaises(ValueError): adapter.close_owned_queries()
                with self.assertRaises(ValueError): adapter.owned_cleanup_zero()
            driver.fresh(cleanup, good)
            launch_bytes = launch.read_bytes(); launch.unlink()
            with self.assertRaises(ValueError): adapter.close_owned_queries()
            with self.assertRaises(ValueError): adapter.owned_cleanup_zero()
            launch.write_bytes(launch_bytes)
            extra = queries / 'orphan.cleanup.json'; extra.write_text(json.dumps(good))
            with self.assertRaises(ValueError): adapter.close_owned_queries()
            extra.unlink()
            for mutate in ('status', 'remaining', 'boot', 'signals', 'anchor', 'schema', 'corrupt'):
                wrong = deepcopy(good)
                if mutate == 'status': wrong['cleanup']['status'] = 'FAIL'
                elif mutate == 'remaining': wrong['cleanup']['remaining_owned_descendants'] = [{'pid': 8}]
                elif mutate == 'boot': wrong['cleanup']['exact_boot_birth_only'] = False
                elif mutate == 'signals': wrong['cleanup']['model_signals'] = True
                elif mutate == 'anchor': wrong['cleanup']['anchor_reservation_claim'] = 'RESERVED'
                elif mutate == 'schema': wrong['cleanup']['raw_env'] = 'PRIVATE_CANARY'
                cleanup.write_bytes(b'not JSON' if mutate == 'corrupt' else json.dumps(wrong).encode())
                original = cleanup.read_bytes(); retries_before = set(queries.glob('*.retry-cleanup-*.json'))
                call_count = len(calls)
                with self.assertRaises(ValueError): adapter.close_owned_queries()
                self.assertEqual(cleanup.read_bytes(), original)
                self.assertEqual(len(calls), call_count+1)
                retries = set(queries.glob('*.retry-cleanup-*.json')) - retries_before
                self.assertEqual(len(retries), 1)
                self.assertEqual(driver.read(next(iter(retries))), good)
                with self.assertRaises(ValueError): adapter.owned_cleanup_zero()
                self.assertEqual(cleanup.read_bytes(), original)
            cleanup.write_text(json.dumps(good)); self.assertTrue(adapter.owned_cleanup_zero())

    def test_actual_reset_receipt_contract_and_bad_ack_or_idle_refusals(self):
        with tempfile.TemporaryDirectory() as t:
            adapter = cpu_adapter(Path(t)); calls = []
            class Reply:
                status = 200
                body = b'Cache flushed.\n'
                def __enter__(self): return self
                def __exit__(self, *a): pass
                def read(self): return self.body
            def idle(seconds): calls.append('idle')
            adapter.idle = idle
            with patch.object(transport.urllib.request, 'urlopen', return_value=Reply()):
                value = adapter.reset(30)
            receipt = driver.reset_receipt(value)
            self.assertTrue(receipt['acknowledged']); self.assertEqual(calls, ['idle', 'idle'])
            self.assertEqual(receipt['response_sha256'], hashlib.sha256(Reply.body).hexdigest())
            for status, body in [(200, b'Unexpected response\n'), (503, b'Cache flushed.\n')]:
                reply = Reply(); reply.status = status; reply.body = body
                with patch.object(transport.urllib.request, 'urlopen', return_value=reply), self.assertRaises(ValueError): adapter.reset(30)
            for fail_on in (1, 2):
                counter = [0]
                def refused_idle(seconds):
                    counter[0] += 1
                    if counter[0] == fail_on: raise ValueError('IDLE_REFUSED')
                adapter.idle = refused_idle
                with patch.object(transport.urllib.request, 'urlopen', return_value=Reply()), self.assertRaises(ValueError): adapter.reset(30)

    def test_node_actual_cli_refuses_dotdot_relative_and_symlink_paths_before_queries(self):
        node = load('serial_node_path_cpu', HERE / 'node-query.py'); prefix = Path('/run/glm53-serial-prefix') / ('a'*12)
        with self.assertRaises(ValueError): node.guarded_output(prefix / '..' / 'escape', 'a'*64)
        with self.assertRaises(ValueError): node.guarded_output(Path('relative'), 'a'*64)
        with tempfile.TemporaryDirectory() as t:
            link = Path(t) / 'link'; link.symlink_to(prefix)
            with self.assertRaises(ValueError): node.guarded_output(link / 'child', 'a'*64)
        argv = [sys.executable, '-B', str(HERE / 'node-query.py'), 'stop', '--bundle', '/not-existing-bundle',
            '--manifest-sha256', 'a'*64, '--out', str(prefix / '..' / 'escape')]
        result = subprocess.run(argv, capture_output=True, timeout=5)
        self.assertNotEqual(result.returncode, 0)
        self.assertEqual(json.loads(result.stdout)['error_type'], 'ValueError')
        self.assertNotIn(b'Traceback', result.stderr)

    def test_actual_correspondence_receipt_retains_elf_false_text_true_scope(self):
        path = Path('/mnt/Home/src/nix-strix-halo-glm53-geometry-build/lib/bench/results/glm53-package-source-correspondence-v1.json')
        self.assertEqual(transport.sha(path), 'e1543115c08c1f8ece76331aaeff9d5597989d59712e20f0b7663ac4a107bca5')
        value = json.loads(path.read_text()); prepare.correspondence_valid(value, value['candidate_runtime'])
        for mutation in ('ELF', 'text', 'extra'):
            wrong = deepcopy(value)
            if mutation == 'ELF': wrong['shared_objects']['rebuilt_msar']['byte_identical'] = True
            elif mutation == 'text': wrong['shared_objects']['rebuilt_msar']['levels'][0]['text_and_rodata_identical'] = False
            else: wrong['shared_objects']['rebuilt_msar']['levels'][0]['unexplained_changes'] = ['unknown']
            with self.assertRaises(ValueError): prepare.correspondence_valid(wrong, value['candidate_runtime'])

    def test_pending_binding_refuses_before_any_file_or_command(self):
        with tempfile.TemporaryDirectory() as t:
            out = Path(t) / 'must-not-exist'
            with patch.object(prepare, 'load', side_effect=AssertionError('MUST_NOT_IMPORT_HELPERS')):
                with self.assertRaisesRegex(ValueError, 'LIVE_BINDING_DISABLED'):
                    prepare.prepare(out, json.loads((HERE / 'pending-binding.json').read_text()))
            self.assertFalse(out.exists())

    def test_actual_unlocked_shared_foreign_and_exclusive_fd(self):
        with tempfile.TemporaryDirectory() as t:
            path = Path(t) / 'cluster.lock'; path.touch()
            with path.open() as fd:
                with self.assertRaises(ValueError): transport.lease(fd.fileno(), path)
                fcntl.flock(fd, fcntl.LOCK_SH)
                with self.assertRaises(ValueError): transport.lease(fd.fileno(), path)
                fcntl.flock(fd, fcntl.LOCK_EX)
                self.assertTrue(transport.lease(fd.fileno(), path)['same_open_description_EX'])
            source = 'import fcntl,sys;f=open(sys.argv[1]);fcntl.flock(f,fcntl.LOCK_EX);print("READY",flush=True);sys.stdin.read()'
            child = subprocess.Popen([sys.executable, '-c', source, str(path)], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
            try:
                self.assertEqual(child.stdout.readline().strip(), 'READY')
                with path.open() as fd:
                    with self.assertRaisesRegex(ValueError, 'FOREIGN'): transport.lease(fd.fileno(), path)
            finally: child.communicate(timeout=3)

    def test_owned_exec_gate_receipt_and_raw_canaries(self):
        with tempfile.TemporaryDirectory() as t:
            out = Path(t); adapter = cpu_adapter(out); owner = out / 'owned/probe-owner.json'
            source = 'import json,os,sys;from pathlib import Path;r=json.loads(Path('+repr(str(owner))+').read_text());assert r["pid"]==os.getpid() and "boot" in r;print("RAW_PRIVATE_CANARY");print("STDERR_PRIVATE_CANARY",file=sys.stderr)'
            adapter._owned([sys.executable, '-c', source], 'probe', 3)
            for p in (out / 'owned').glob('*.json*'):
                self.assertNotIn('PRIVATE_CANARY', p.read_text())
            receipt = json.loads((out / 'owned/probe-cleanup.json').read_text())
            self.assertTrue(receipt['leader_reserved_until_cleanup'])
            self.assertEqual(receipt['remaining_owned_descendants'], [])
            self.assertIsNone(ownership.process(json.loads(owner.read_text())['pid']))

    def test_successful_leader_escaped_setsid_child_is_cleaned(self):
        with tempfile.TemporaryDirectory() as t:
            out = Path(t); marker = out / 'child.json'; adapter = cpu_adapter(out)
            source = '''import json,os,signal,time
from pathlib import Path
p=os.fork()
if p==0:
 os.setsid();signal.signal(signal.SIGTERM,signal.SIG_IGN)
 row=Path('/proc/self/stat').read_text().rsplit(')',1)[1].split()
 Path(MARKER).write_text(json.dumps(dict(pid=os.getpid(),birth=int(row[19]))))
 time.sleep(100);os._exit(0)
end=time.monotonic()+2
while not Path(MARKER).exists() and time.monotonic()<end:time.sleep(.005)
assert Path(MARKER).exists();os._exit(0)
'''.replace('MARKER', repr(str(marker)))
            adapter._owned([sys.executable, '-c', source], 'escaped', 4)
            self.assertIsNone(ownership.process(json.loads(marker.read_text())['pid']))
            aggregate = support.aggregate_cleanup(ownership)
            self.assertEqual(aggregate['remaining_owned_descendants'], [])
            self.assertNotIn('leader_reserved_until_cleanup', aggregate)
            self.assertEqual(aggregate['anchor_reservation_claim'], 'NOT_ASSERTED')

    def test_timeout_and_nonzero_exit_still_cleanup(self):
        with tempfile.TemporaryDirectory() as t:
            out = Path(t); adapter = cpu_adapter(out)
            for name, source, seconds in [('timeout', 'import time;time.sleep(100)', .15),
                                           ('failed', 'raise SystemExit(3)', 3)]:
                with self.assertRaises((TimeoutError, ValueError)):
                    adapter._owned([sys.executable, '-c', source], name, seconds)
                r = json.loads((out / 'owned' / (name + '-cleanup.json')).read_text())
                self.assertEqual(r['remaining_owned_descendants'], [])

    def test_only_requested_collector_fd_is_inherited(self):
        with tempfile.TemporaryDirectory() as t:
            out = Path(t); adapter = cpu_adapter(out)
            with (out / 'lock').open('w') as fd:
                adapter.lock_fd = fd.fileno()
                source = 'import os;os.fstat('+str(fd.fileno())+')'
                with self.assertRaises(ValueError): adapter._owned([sys.executable, '-c', source], 'not-inherited', 3)
                adapter._owned([sys.executable, '-c', source], 'collector-inherited', 3, inherit=True)

    def test_wire_rejects_secrets_unknown_keys_truncation_and_nonfinite(self):
        context = {'host': 'strix-3', 'rank': 0}; boot = support.boot_id()
        good = {'pid': 8, 'birth': 8, 'boot': boot, 'dropins': []}
        self.assertEqual(wire.frame(json.dumps(good).encode()+b'\n', 'snapshot', context), good)
        for raw in [json.dumps({**good, 'env': 'RAW_PRIVATE_CANARY'}).encode()+b'\n',
                    json.dumps(good).encode(), b'{"pid":NaN}\n']:
            safe = wire.frame(raw, 'snapshot', context)
            self.assertEqual(safe['kind'], 'redacted'); self.assertNotIn('PRIVATE_CANARY', json.dumps(safe))

    def test_all_seven_idle_fields_are_typed_and_unknowns_removed(self):
        good = {'loads': [{**{k: 0 for k in wire.IDLE_KEYS}, 'raw_env': 'PRIVATE_CANARY'}], 'credentials': 'PRIVATE_CANARY'}
        self.assertEqual(wire.idle(good), {'loads': [{k: 0 for k in wire.IDLE_KEYS}]})
        for key in wire.IDLE_KEYS:
            bad = deepcopy(good); del bad['loads'][0][key]
            with self.assertRaises(ValueError): wire.idle(bad)
        bad = deepcopy(good); bad['loads'][0][wire.IDLE_KEYS[0]] = False
        with self.assertRaises(ValueError): wire.idle(bad)

    def test_untrimmed_chat42_gate_does_not_accept_spaces(self):
        with tempfile.TemporaryDirectory() as t:
            adapter = cpu_adapter(Path(t))
            for answer, valid in [('42', True), (' 42', False), ('42\n', False), ('42 extra', False)]:
                adapter._http = lambda *a, **k: {'choices': [{'message': {'content': answer}, 'finish_reason': 'stop'}]}
                if valid: self.assertEqual(adapter._chat(.001)['answer'], '42')
                else:
                    with self.assertRaises(ValueError): adapter._chat(.000001)
            for reason in ('length', 'other', None):
                choice = {'message': {'content': '42'}}
                if reason is not None: choice['finish_reason'] = reason
                adapter._http = lambda *a, **k: {'choices': [choice]}
                with self.assertRaises(ValueError): adapter._chat(.000001)

    def test_actual_reviewed_runtime_binding_is_validated_without_preparing(self):
        path = Path('/mnt/Home/src/nixos-config/artifacts/glm53-campaign/codex/serial-prefix-runtime-root-binding-v1.json')
        self.assertEqual(transport.sha(path), '4d5ae6fb448ecec1eae489bccef55528dc11d8629fb50208a2b525cfea753d30')
        prepare.binding_valid(json.loads(path.read_text()))

    def test_checked_trace_transfer_above_generic_256KiB_and_loss_refusal(self):
        records = []; events = {}; next_event = 0; peer = None
        for source in geomtest.fixture(0):
            row = deepcopy(source)
            if row['kind'] == 'submitted':
                events[row['event_id']] = next_event; next_event += 1
                row['event_id'] = events[row['event_id']]
            elif row['kind'] == 'completed':
                row['event_id'] = events[row['event_id']]; peer = deepcopy(row['peers'][0])
            elif 'source_event' in row: row['source_event'] = events[row['source_event']]
            if row['kind'] == 'request_finished':
                for step in range(8):
                    p = deepcopy(peer); p.update(chunk_sha256=None, prefix_len=None, extend_len=None,
                        cow_match_event=None, seq_len=peer['seq_len']+step+1, track_mask=False, needs_clear=False)
                    records += [{'kind': 'submitted', 'event_id': next_event, 'mode': 'DECODE', 'peers': 1, 'live_M': 1},
                        {'kind': 'completed', 'event_id': next_event, 'mode': 'DECODE', 'live_M': 1,
                         'executed_M': None, 'executed_bs': None, 'dispatch': 'decode_graph', 'deferred_ops': {}, 'peers': [p]}]
                    next_event += 1
            if row['kind'] == 'reset_completed': row.update(submitted_total=next_event, completed_total=next_event)
            records.append(row)
        geomtest.rechain(records, 0)
        raw = ''.join(json.dumps(r, sort_keys=True, separators=(',', ':'))+'\n' for r in records).encode()
        self.assertGreater(len(raw), 256*1024)
        with tempfile.TemporaryDirectory() as t:
            bundle = Path(t); shutil.copyfile(geomtest.CHECKER, bundle / 'checker.py')
            path = bundle / 'trace.jsonl'; path.write_bytes(raw)
            descriptor = {'path': str(path), 'sha256': hashlib.sha256(raw).hexdigest(), 'bytes': len(raw),
                'records': len(records), 'rank': 0,
                'final_chain_sha256': geomtest.checker.validate(records, driver.expected_rids(), 0)['final_chain_sha256']}
            code = transport.transfer_source(bundle, descriptor, driver.expected_rids())
            output = io.StringIO()
            with contextlib.redirect_stdout(output): exec(code, {})
            # All frames are accepted and no arbitrary 256 KiB bound is applied.
            context = {'rank': 0, 'archive_path': str(path)}
            frames = [wire.frame(x+b'\n', 'trace', context, geomtest.checker) for x in output.getvalue().encode().splitlines()]
            self.assertFalse(any(r.get('kind') == 'redacted' for r in frames))
            self.assertEqual(len(frames), len(records)+1)
            self.assertIn('trace_summary', frames[-1])
            path.write_bytes(raw[:-1])
            with self.assertRaises(AssertionError): exec(code, {})

    def test_journal_filter_executes_actual_source_without_persisting_raw_messages(self):
        records = geomtest.fixture(0); pid = os.getpid(); birth = ownership.process(pid)['birth']; boot = support.boot_id()
        with tempfile.TemporaryDirectory() as t:
            bundle = Path(t); shutil.copyfile(geomtest.CHECKER, bundle / 'checker.py')
            archive = bundle / 'safe.jsonl'
            lines = [{'MESSAGE': 'RAW_PRIVATE_CANARY', '_PID': str(pid), '_BOOT_ID': boot.replace('-', '')}]
            lines += [{'MESSAGE': 'GLM53_PREFILL_GEOMETRY '+json.dumps(r), '_PID': str(pid), '_BOOT_ID': boot.replace('-', '')} for r in records]
            class Child:
                def __init__(self): self.stdout = io.StringIO(''.join(json.dumps(x)+'\n' for x in lines))
                def wait(self, **kwargs): return 0
                def poll(self): return 0
            seen = []
            def popen(argv, **kwargs): seen.append(argv); return Child()
            code = transport.journal_archive_source(bundle, {'pid': pid, 'birth': birth, 'rank': 0}, boot, archive, driver.expected_rids())
            result = io.StringIO()
            with patch('subprocess.Popen', side_effect=popen), contextlib.redirect_stdout(result): exec(code, {})
            self.assertNotIn('PRIVATE_CANARY', result.getvalue()+archive.read_text())
            self.assertEqual(json.loads(result.getvalue())['trace_archive']['sha256'], transport.sha(archive))
            self.assertIn('_BOOT_ID='+boot.replace('-', ''), seen[0])
            with patch('subprocess.Popen', side_effect=popen), self.assertRaises(FileExistsError): exec(code, {})

    def test_malformed_trace_unknown_fields_are_invalid_instead_of_omitted(self):
        records = geomtest.fixture(0); r = deepcopy(records[1]); r['env'] = 'PRIVATE_CANARY'
        raw = json.dumps({'trace_record': r}).encode()+b'\n'
        value = wire.frame(raw, 'trace', {'rank': 0}, geomtest.checker)
        self.assertEqual(value['kind'], 'redacted'); self.assertNotIn('PRIVATE_CANARY', json.dumps(value))

    def test_actual_partial_install_child_failure_attempts_independent_restoration(self):
        with tempfile.TemporaryDirectory() as t:
            root = Path(t); out = root / 'fresh'; guard = root / 'bundle/guards'; guard.mkdir(parents=True)
            marker = root / 'mutations.jsonl'; shell = guard / 'glm_arm.sh'
            shell.write_text('if [ "$1" = --remove ]; then echo remove >> '+str(marker)+'; exit 3; fi\necho install >> '+str(marker)+'; exit 7\n')
            adapter = cpu_adapter(out); adapter.bundle = guard.parent; adapter.b = {'runtime': '/nix/store/'+'a'*32+'-fake', 'serve': '/nix/store/'+'b'*32+'-fake'}
            adapter.expected = {}; calls = []
            adapter.assert_reviewed_exclusive_binding = lambda _: {'fake_binding_for_CPU_only': True}
            adapter.source_attestation = lambda: {'CPU_fake_source': True}
            adapter.close_owned_queries = lambda: calls.append('pending-cleanup')
            adapter.strict_idle = lambda n: calls.append('idle')
            snapshot = {h: {'active': True, 'pid': 8, 'birth': 8, 'boot': support.boot_id(), 'dropins': []} for h, _ in transport.HOST_RANKS}
            adapter.snapshot_all = lambda n: (calls.append('snapshot') or snapshot)
            adapter.ready = lambda n: calls.append('ready')
            adapter.production_chat = lambda n: (calls.append('chat') or '42')
            adapter.driver = driver
            result = parent.run({}, adapter, out, driver, None, None)
            self.assertEqual(marker.read_text().splitlines(), ['install', 'remove'])
            self.assertTrue(result['launch_attempted']); self.assertFalse(result['qualified_completed_control'])
            self.assertTrue(all(x in calls for x in ('pending-cleanup', 'ready', 'chat', 'idle', 'snapshot')))
            self.assertEqual(len(list((out / 'owned').glob('*-owner.json'))), 2)
            self.assertTrue(all(json.loads(p.read_text())['remaining_owned_descendants'] == [] for p in (out / 'owned').glob('*-cleanup.json')))

    def test_node_guardian_exec_gate_redaction_and_cleanup_actual_cpu_child(self):
        with tempfile.TemporaryDirectory() as t:
            root = Path(t); bundle = root / 'bundle'; bundle.mkdir(); shutil.copyfile(geomtest.CHECKER, bundle / 'checker.py')
            out = root / 'node'; query = root / 'query.py'; context = root / 'context.json'
            row = {'pid': 8, 'birth': 8, 'boot': support.boot_id(), 'dropins': []}
            query.write_text('import json,os;from pathlib import Path;assert Path('+repr(str(out / 'query-owner.json'))+').exists();print('+repr(json.dumps(row))+');print("NODE_PRIVATE_CANARY",file=__import__("sys").stderr)')
            context.write_text(json.dumps({'host': os.uname().nodename, 'boot': support.boot_id(), 'rank': 0}))
            source = '''import importlib.util,sys
from pathlib import Path
from types import SimpleNamespace as NS
sys.path.insert(0,HERE)
def load(n,p):
 s=importlib.util.spec_from_file_location(n,p);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m
n=load('node',Path(HERE)/'node-query.py');o=load('own',Path(HERE)/'ownership.py');s=load('support',Path(HERE)/'owned.py')
a=NS(out=Path(OUT),bundle=Path(BUNDLE),query=Path(QUERY),context=Path(CONTEXT),kind='snapshot',seconds=3,manifest_sha256='a'*64,query_sha256=n.hashlib.sha256(Path(QUERY).read_bytes()).hexdigest())
raise SystemExit(n.run(a,{'binding':{'remote_python':sys.executable}},s,o))
'''
            for k, v in {'HERE': str(HERE), 'OUT': str(out), 'BUNDLE': str(bundle), 'QUERY': str(query), 'CONTEXT': str(context)}.items(): source = re_sub_token(source, k, repr(v))
            result = subprocess.run([sys.executable, '-B', '-c', source], start_new_session=True, capture_output=True, timeout=15)
            self.assertEqual(result.returncode, 0, hashlib.sha256(result.stderr).hexdigest())
            self.assertEqual(json.loads(result.stdout), row)
            self.assertNotIn('PRIVATE_CANARY', ''.join(p.read_text() for p in out.glob('*.json*')))
            self.assertEqual(json.loads((out / 'node-owned-cleanup.json').read_text())['remaining_owned_descendants'], [])
            self.assertEqual(json.loads((out / 'controller-owner.json').read_text())['query_sha256'], transport.sha(query))


def re_sub_token(source, token, value):
    import re
    return re.sub(r'\b'+token+r'\b', lambda _: value, source)


if __name__ == '__main__': unittest.main()
