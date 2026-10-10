#!/usr/bin/env python3
"""Concrete prospective serial transport. Import/prepare performs no live action."""
import argparse
import fcntl
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import re
import shlex
import signal
import subprocess
import sys
import time
import urllib.request

sys.dont_write_bytecode = True
import wire
HERE = Path(__file__).resolve().parent
G = Path('/mnt/Home/src/nixos-config/artifacts/glm53-campaign')
HOST_RANKS = (('strix-1', 3), ('strix-2', 2), ('strix-3', 0), ('strix-4', 1))
URL = 'http://strix-3:31041'
SSH = ('ssh', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=5', '-o', 'ControlMaster=no', '-o', 'ControlPath=none')


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    value = importlib.util.module_from_spec(spec); spec.loader.exec_module(value); return value


def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def check(value, code):
    if not value: raise ValueError(code)


def lease(fd, lock):
    """Actual inherited EX open description, with no SH-to-EX upgrade."""
    wanted, actual = Path(lock).stat(), os.fstat(fd)
    check((wanted.st_dev, wanted.st_ino) == (actual.st_dev, actual.st_ino), 'WRONG_LEASE_FILE')
    for operation in (fcntl.LOCK_SH, fcntl.LOCK_EX):
        with Path(lock).open('rb') as separate:
            try: fcntl.flock(separate, operation | fcntl.LOCK_NB)
            except BlockingIOError: pass
            else:
                fcntl.flock(separate, fcntl.LOCK_UN); raise ValueError('PREEXISTING_EX_LEASE_REQUIRED')
    try: fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError as error: raise ValueError('FOREIGN_LEASE_OPEN_DESCRIPTION') from error
    return {'inherited_fd': fd, 'device': actual.st_dev, 'inode': actual.st_ino,
            'separate_shared_and_exclusive_opens_blocked': True, 'same_open_description_EX': True}


def verify(bundle, manifest_sha):
    check(not bundle.is_symlink() and sha(bundle / 'manifest.json') == manifest_sha, 'FROZEN_MANIFEST_PIN')
    manifest = json.loads((bundle / 'manifest.json').read_text())
    check(manifest['status'] == 'ROOT_REVIEWED_RUNTIME_SOURCE_BOUND_NOT_EXECUTED', 'LIVE_BINDING_DISABLED')
    for name, digest in manifest['files'].items():
        path = bundle / name
        check(not path.is_symlink() and path.resolve().is_relative_to(bundle.resolve()) and sha(path) == digest, 'FROZEN_SOURCE_PIN')
    check(sha(Path(manifest['binding']['runtime']) / 'bin/sglang-python') == manifest['binding']['runtime_wrapper_sha256'], 'RUNTIME_WRAPPER_PIN')
    check(sha(Path(manifest['binding']['serve']) / 'bin/glm53-serve') == manifest['binding']['launcher_sha256'], 'LAUNCHER_PIN')
    interpreter = manifest['interpreters']['local_python']
    check(interpreter['path'] == manifest['binding']['local_python']
        and sha(interpreter['path']) == interpreter['sha256'], 'FROZEN_LOCAL_INTERPRETER_PIN')
    return manifest


def remote_cleanup_certificate(value):
    check(type(value) is dict and set(value) == {'cleanup'}, 'REMOTE_CLEANUP_ENVELOPE')
    row = value['cleanup']
    check(type(row) is dict and set(row) == {'status', 'remaining_owned_descendants',
        'exact_boot_birth_only', 'model_signals', 'anchor_reservation_claim'}, 'REMOTE_CLEANUP_FIELDS')
    check(row['status'] == 'PASS' and row['remaining_owned_descendants'] == []
        and row['exact_boot_birth_only'] is True and row['model_signals'] is False
        and row['anchor_reservation_claim'] == 'NOT_ASSERTED', 'REMOTE_CLEANUP_NOT_ZERO')
    return value


def scoped_ledger(directory, owner_suffix, cleanup_suffix, validate_files=True):
    owners = {p.name.removesuffix(owner_suffix): p for p in directory.glob('*' + owner_suffix)}
    cleanups = {p.name.removesuffix(cleanup_suffix): p for p in directory.glob('*' + cleanup_suffix)}
    if validate_files:
        check(all(p.is_file() and not p.is_symlink() for p in (*owners.values(), *cleanups.values())),
            'OWNED_LEDGER_FILE_TYPE')
    return owners, cleanups


def source_attestation(bundle, manifest, manifest_sha):
    verify(bundle, manifest_sha)
    b = manifest['binding']; source = Path(b['runtime']) / 'lib/python3.13/site-packages/sglang'
    for relative, digest in b['runtime_source_inventory'].items():
        check(sha(source / relative) == digest, 'ACTUAL_INSTALLED_SOURCE_PIN')
    return {'manifest_sha256': manifest_sha, 'runtime': b['runtime'], 'serve': b['serve'],
        'runtime_source_inventory': b['runtime_source_inventory'], 'installed_cpu_receipt_sha256': b['installed_cpu_receipt']['sha256'],
        'root_review_receipt_sha256': b['root_review_receipt']['sha256'], 'checker_sha256': sha(bundle / 'checker.py'),
        'source_binary_correspondence': manifest['source_binary_correspondence'],
        'whole_build_revision_claim': False, 'PM4_backend_attested': False}


class Adapter:
    def __init__(self, bundle, manifest_sha, out, lock_fd, worker=False):
        self.bundle = Path(bundle).resolve(); self.manifest_sha = manifest_sha
        self.manifest = verify(self.bundle, manifest_sha); self.b = self.manifest['binding']
        self.out = Path(out); self.lock_fd = lock_fd; self.worker_mode = worker
        self.plan = json.loads((self.bundle / 'plan.json').read_text())
        self.expected = json.loads((self.bundle / 'expected-env.json').read_text())['plain']
        self.driver = load('serial_bound_driver', HERE / 'driver.py')
        self.support = load('serial_bound_owned', HERE / 'owned.py')
        self.ownership = load('serial_bound_identity', HERE / 'ownership.py')
        self.ownership.enable_subreaper(); self.ownership.diagnostic_known = {}
        self.checker = load('serial_bound_checker', self.bundle / 'checker.py')
        self.number = 0; self.configuration = None; self.boots = None

    def assert_reviewed_exclusive_binding(self, plan_sha):
        check(plan_sha == self.driver.digest(self.plan), 'BINDING_PLAN_PIN')
        receipt = lease(self.lock_fd, G / 'cluster.lock')
        verify(self.bundle, self.manifest_sha)
        return receipt

    def source_attestation(self):
        if self.out.is_dir() and not (self.out / 'controller-owner.json').exists():
            self.support.durable(self.out / 'controller-owner.json', dict(self.ownership.process(os.getpid()),
                manifest_sha256=self.manifest_sha, source_sha256=sha(HERE / 'transport.py'),
                caller_lease=self.assert_reviewed_exclusive_binding(self.driver.digest(self.plan))))
        return source_attestation(self.bundle, self.manifest, self.manifest_sha)

    def _owned(self, argv, name, seconds, receive=None, inherit=False):
        frames = []; hashes = [0]; invalid = [False]
        directory = self.out / 'owned'; directory.mkdir(parents=True, exist_ok=True)
        def filtered(raw):
            safe = wire.hashed(raw)
            if receive is not None: safe = receive(raw)
            if safe.get('kind') != 'redacted': frames.append(safe)
            else:
                if receive is not None: invalid[0] = True
                if hashes[0] >= 1024: return
                hashes[0] += 1
            with (directory / (name + '-output.jsonl')).open('a') as stream:
                stream.write(json.dumps(safe, sort_keys=True, allow_nan=False) + '\n'); stream.flush(); os.fsync(stream.fileno())
        child = self.support.Owned(argv, None, directory, name, self.ownership, filtered,
                                   inherited_fds=(self.lock_fd,) if inherit else ())
        try:
            end = time.monotonic() + seconds
            while (code := child.peek()) is None:
                if time.monotonic() >= end: raise TimeoutError('OWNED_STAGE_DEADLINE')
                time.sleep(.025)
            check(code == 0, 'OWNED_STAGE_EXIT')
        finally: child.close()
        check(not invalid[0], 'UNKNOWN_QUERY_BYTES_REFUSED')
        return frames

    def _worker(self, action, seconds, result, extra=()):
        argv = [self.b['local_python'], str(HERE / 'transport.py'), 'worker', '--bundle', str(self.bundle),
            '--manifest-sha256', self.manifest_sha, '--out', str(self.out), '--lock-fd', str(self.lock_fd),
            '--operation', action, '--result', str(result), *extra]
        self._owned(argv, 'worker-' + action + '-' + result.stem, seconds, inherit=True)
        return self.driver.read(result) if result.is_file() else None

    def _http(self, endpoint, body=None, timeout=10):
        check(endpoint in ('/generate', '/server_info', '/v1/loads?include=core,spec', '/v1/chat/completions'), 'HTTP_ENDPOINT')
        request = urllib.request.Request(URL + endpoint, None if body is None else json.dumps(body).encode(),
            {} if body is None else {'Content-Type': 'application/json'})
        with urllib.request.urlopen(request, timeout=timeout) as response: return json.load(response)

    def idle(self, timeout):
        end = time.monotonic() + timeout; attempt = 0
        while True:
            attempt += 1
            try:
                value = wire.idle(self._http('/v1/loads?include=core,spec', timeout=min(5, max(.001, end - time.monotonic()))))
                self.driver.fresh(self.out / 'idle' / f'{time.monotonic_ns()}-{attempt}.json', value)
                if all(row[k] == 0 for row in value['loads'] for k in wire.IDLE_KEYS): return value
            except Exception as error:
                self.driver.fresh(self.out / 'idle' / f'{time.monotonic_ns()}-error.json',
                    {'error_type': type(error).__name__, 'error_sha256': hashlib.sha256(str(error).encode()).hexdigest()})
            check(time.monotonic() < end, 'SEVEN_KEY_IDLE_NOT_ZERO')
            time.sleep(min(.25, max(0, end - time.monotonic())))

    def strict_idle(self, seconds):
        result = self.out / ('idle-stage-' + str(time.monotonic_ns()) + '.json')
        return self._worker('idle', seconds, result, ('--seconds', str(seconds)))

    def reset(self, timeout):
        end = time.monotonic() + timeout; self.idle(max(.001, end - time.monotonic()))
        request = urllib.request.Request(URL + '/flush_cache', method='POST')
        with urllib.request.urlopen(request, timeout=max(.001, end - time.monotonic())) as response:
            raw = response.read(); check(response.status == 200 and raw.startswith(b'Cache flushed.\n'), 'CACHE_RESET_ACK')
        self.idle(max(.001, end - time.monotonic()))
        return {'status': 'PASS_IDLE_CACHE_RESET', 'response_sha256': hashlib.sha256(raw).hexdigest(),
                'acknowledged': True, 'before_after_strict_idle': True}

    def generate(self, body, timeout):
        response = self._http('/generate', body, timeout)
        meta = response['meta_info']
        check(meta['id'] == body['rid'] and type(meta['prompt_tokens']) is int
            and type(meta['completion_tokens']) is int and all(meta.get(k) is None for k in
            ('spec_verify_ct', 'spec_num_correct_drafts', 'spec_num_proposed_drafts')), 'GENERATION_RID_OR_PLAIN_META')
        quality = load('serial_immutable_parser', self.bundle / 'bridge/src/lib/bench/glm53-generated-prefix-check.py')
        case = dict(body['sampling_params'], label=body['rid'], input_ids=body['input_ids'])
        return quality.parse_generation(response, case, 154880 if 'token_ids_logprob' in body else 0, False)

    def _query(self, host, kind, code, seconds, context_extra=None):
        self.number += 1; rank = dict(HOST_RANKS)[host]
        name = kind + '-' + host + '-' + str(time.monotonic_ns())
        query_dir = self.out / 'queries'; query_dir.mkdir(parents=True, exist_ok=True)
        query = query_dir / (name + '.py'); context_path = query.with_suffix('.context.json')
        with query.open('x') as stream: stream.write(code); stream.flush(); os.fsync(stream.fileno())
        remote = Path('/run/glm53-serial-prefix') / self.manifest_sha[:12] / self.out.name / name
        context = {'host': host, 'rank': rank, 'boot': self.boots[host] if self.boots else None, 'runtime': self.b['runtime'],
            'expected': self.expected, 'war_source_sha256': {k: self.manifest['launcher_provenance'][k]['sha256']
            for k in ('war_scheduler', 'war_environment', 'war_platform')},
            'reference_source_sha256': {k: v['sha256'] for k, v in self.manifest['reference_sources'].items()},
            'required_source_readbacks': self.plan['required_source_readbacks'], **(context_extra or {})}
        self.driver.fresh(context_path, context)
        launch = [self.b['remote_python'], str(HERE / 'node-query.py'), 'run', '--bundle', str(self.bundle),
            '--manifest-sha256', self.manifest_sha, '--out', str(remote), '--query', str(query),
            '--query-sha256', sha(query), '--context', str(context_path), '--kind', kind, '--seconds', str(seconds)]
        # Durable node controller receipt precedes its child query. Independent
        # stop below also prevents a delayed remote launch after SSH cancellation.
        receipt = {'host': host, 'remote_out': str(remote), 'manifest_sha256': self.manifest_sha,
            'query_sha256': sha(query), 'context_sha256': sha(context_path), 'kind': kind, 'boot': context['boot']}
        self.driver.fresh(query.with_suffix('.launch.json'), receipt)
        frames = []
        failure = None
        try:
            frames = self._owned([*SSH, host, shlex.join(['sudo', '-n', 'setsid', '--wait', *launch])],
                name, seconds + 3, lambda raw: wire.frame(raw, kind, context, self.checker))
            check(frames and all(r.get('kind') != 'redacted' for r in frames), 'QUERY_TRANSFER_LOSS')
        except BaseException as error: failure = error
        finally:
            self._stop_query(query.with_suffix('.launch.json'))
        if failure is not None: raise failure
        return frames

    def _stop_query(self, launched):
        receipt = self.driver.read(launched); host = receipt['host']; remote = Path(receipt['remote_out'])
        check(host in dict(HOST_RANKS) and receipt['manifest_sha256'] == self.manifest_sha
            and remote.is_relative_to(Path('/run/glm53-serial-prefix') / self.manifest_sha[:12] / self.out.name)
            and '..' not in remote.parts, 'REMOTE_CLEANUP_SCOPE')
        stop = [self.b['remote_python'], str(HERE / 'node-query.py'), 'stop', '--bundle', str(self.bundle),
                '--manifest-sha256', self.manifest_sha, '--out', str(remote)]
        def cleanup_frame(raw):
            try:
                return remote_cleanup_certificate(json.loads(raw))
            except Exception: return wire.hashed(raw)
        name = launched.stem + '-stop-' + str(time.monotonic_ns())
        cleaned = self._owned([*SSH, host, shlex.join(['sudo', '-n', *stop])], name, 20, cleanup_frame)
        check(len(cleaned) == 1, 'REMOTE_CLEANUP_UNPROVEN')
        target = launched.with_name(launched.name.replace('.launch.json', '.cleanup.json'))
        if target.exists() or target.is_symlink():
            # Never replace a prior failure/corrupt certificate. Restoration
            # receives fresh retry evidence, but this control stays invalid.
            retry = launched.with_name(launched.name.replace('.launch.json', '.retry-cleanup-' + str(time.monotonic_ns()) + '.json'))
            self.driver.fresh(retry, cleaned[0])
            check(target.is_file() and not target.is_symlink(), 'REMOTE_CLEANUP_FILE_TYPE')
            remote_cleanup_certificate(self.driver.read(target))
        else:
            self.driver.fresh(target, cleaned[0])
        return cleaned[0]

    def close_owned_queries(self):
        if not self.worker_mode:
            result = self.out / ('remote-cleanup-stage-' + str(time.monotonic_ns()) + '.json')
            return self._worker('cleanup-queries', 90, result)
        # Discover durable launch receipts even when a killed stage never wrote
        # its result. Each cleanup attempt is independent and finite.
        failures = []
        owners, cleanups = scoped_ledger(self.out / 'queries', '.launch.json', '.cleanup.json', validate_files=False)
        if set(cleanups) - set(owners): failures.append('REMOTE_CLEANUP_WITHOUT_LAUNCH')
        for stem, path in owners.items():
            if not path.is_file() or path.is_symlink():
                failures.append('REMOTE_LAUNCH_FILE_TYPE'); continue
            if stem in cleanups:
                try:
                    check(cleanups[stem].is_file() and not cleanups[stem].is_symlink(), 'REMOTE_CLEANUP_FILE_TYPE')
                    remote_cleanup_certificate(self.driver.read(cleanups[stem]))
                    continue
                except Exception as error:
                    failures.append(type(error).__name__)
            try: self._stop_query(path)
            except BaseException as error: failures.append(type(error).__name__)
        final_owners, final_cleanups = scoped_ledger(self.out / 'queries', '.launch.json', '.cleanup.json', validate_files=False)
        if set(final_owners) != set(final_cleanups): failures.append('REMOTE_CLEANUP_LEDGER_BIJECTION')
        check(not failures, 'PENDING_REMOTE_QUERIES_NOT_CLEAN')
        return {'status': 'PASS_PENDING_REMOTE_QUERY_CLEANUP', 'failures': []}

    def snapshot_all(self, seconds):
        result = self.out / ('snapshot-stage-' + str(time.monotonic_ns()) + '.json')
        rows = self._worker('snapshot', seconds, result)
        self.boots = {h: r['boot'] for h, r in rows.items()}; return rows

    def _snapshots(self, seconds):
        guard = load('serial_snapshot_guard', self.bundle / 'snapshot.py'); rows = {}; errors = []
        end = time.monotonic() + seconds
        # Each initial guardian reads boot before its durable owner receipt,
        # then owns the systemctl snapshot query in a separate exec-gated child.
        for host, rank in HOST_RANKS:
            try:
                values = self._query(host, 'snapshot', guard.SNAPSHOT,
                    min(8, max(.001, end - time.monotonic())), {'boot': None})
                check(len(values) == 1, 'SNAPSHOT_FRAME_COUNT'); rows[host] = dict(values[0], active=True)
            except BaseException as error:
                errors.append({'host': host, 'error_type': type(error).__name__, 'error_sha256': hashlib.sha256(str(error).encode()).hexdigest()})
        self.driver.fresh(self.out / ('snapshot-attempts-' + str(time.monotonic_ns()) + '.json'), {'nodes': rows, 'errors': errors})
        check(not errors and len(rows) == 4, 'ALL_FOUR_SNAPSHOTS_REQUIRED'); return rows

    def install_and_start(self, seconds):
        launch = ['env', 'GLM_UNIT=glm53-serve', 'GLM_WAIT=600', 'GLM_COPY_PATHS=' + self.b['serve'],
            'bash', str(self.bundle / 'guards/glm_arm.sh'), self.b['runtime'],
            *(k + '=' + v for k, v in sorted(self.expected.items()) if k != 'GLM_RUNTIME')]
        self._owned(launch, 'candidate-install-start', seconds)

    def matched_configuration(self, seconds):
        result = self.out / ('configuration-stage-' + str(time.monotonic_ns()) + '.json')
        extra = ('--boots-json', json.dumps(self.boots, sort_keys=True))
        value = self._worker('configuration', seconds, result, extra)
        self.configuration = value; return value

    def _configuration(self):
        base = self.bundle / 'bridge'
        q = load('serial_bridge_q', base / 'src/lib/bench/glm53-quality-arm.py')
        n = load('serial_bridge_n', base / 'src/lib/bench/glm53-numeric-control-arm.py')
        v2 = load('serial_bridge_v2', base / 'src/lib/bench/glm53-forced-reference-arm-v2.py')
        call = [0]
        def remote(host, python, code, timeout=20):
            index = call[0]; call[0] += 1
            kind = 'configuration' if index < 4 else 'mapping'
            frames = self._query(host, kind, code, timeout)
            check(len(frames) == 1, 'CONFIGURATION_FRAME_COUNT'); return frames[0]
        q.remote_json = remote
        q.http_json = lambda url, body=None, timeout=10: self._http(url[len(URL):], body, timeout)
        # Immutable source uses the fixed parser sibling layout; the manifest
        # and runtime/launcher/source variables are all new reviewed inputs.
        manifest = {'runtime': self.b['runtime'], 'serve': self.b['serve'], 'remote_python': self.b['remote_python']}
        value = n.configuration(q, self.bundle, manifest, self.expected, URL)
        sources = self.manifest['reference_sources']
        for host, row in value['nodes'].items():
            frame = self._query(host, 'flags', v2.reference_flag_source(row['pid'], row['birth'], sources), 20)
            check(len(frame) == 1, 'FLAG_FRAME_COUNT'); row['reference_flags'] = frame[0]
            row['boot'] = self.boots[host]
            pins = {str(Path(self.b['runtime']) / 'lib/python3.13/site-packages/sglang' / k): v
                    for k, v in self.b['runtime_source_inventory'].items()}
            pins.update({self.b['runtime'] + '/bin/sglang-python': self.b['runtime_wrapper_sha256'],
                         self.b['serve'] + '/bin/glm53-serve': self.b['launcher_sha256']})
            source_code = 'CONFIG=' + repr({'pins': pins, 'pid': row['pid'], 'birth': row['birth'],
                'boot': self.boots[host], 'runtime': self.b['runtime'], 'host': host}) + '\n' + '''import hashlib,json,os
from pathlib import Path
def birth():return int(Path('/proc/'+str(CONFIG['pid'])+'/stat').read_text().rsplit(')',1)[1].split()[19])
assert birth()==CONFIG['birth'] and Path('/proc/sys/kernel/random/boot_id').read_text().strip()==CONFIG['boot']
for path,digest in CONFIG['pins'].items():assert hashlib.sha256(Path(path).read_bytes()).hexdigest()==digest
assert birth()==CONFIG['birth']
print(json.dumps(dict(source_pins_match=True,runtime=CONFIG['runtime'],hostname=os.uname().nodename,boot=CONFIG['boot'])))
'''
            frame = self._query(host, 'sources', source_code, 20)
            check(len(frame) == 1, 'SOURCE_FRAME_COUNT'); row['runtime_source_proof'] = frame[0]
        # Source q imports its parser at bundle/src/...; prepare places exact
        # immutable bytes there too. Sanitize the whitelisted snapshot types.
        value['server'] = server_safe(value['server'])
        return value

    def collect_under_owned600(self, plan, out, seconds):
        check(seconds == 600, 'COLLECTION_BOUND_CHANGED')
        self._worker('collect', 600, self.out / 'collection-worker-result.json', ('--collection', str(out)))

    def collect_filtered_trace_records(self, seconds):
        result = self.out / 'trace-stage-result.json'
        extra = ('--boots-json', json.dumps(self.boots, sort_keys=True), '--configuration-file',
                 str(next(iter(sorted(self.out.glob('configuration-stage-*.json'), reverse=True)))))
        self._worker('trace', seconds, result, extra)
        return {rank: [json.loads(x) for x in (self.out / 'traces' / f'rank{rank}.jsonl').read_text().splitlines()] for rank in range(4)}

    def _traces(self, configuration):
        inventory = {}; end = time.monotonic() + 120
        for host, rank in HOST_RANKS:
            row = configuration['nodes'][host]
            archive = Path('/run/glm53-serial-prefix') / self.manifest_sha[:12] / self.out.name / ('archive-rank' + str(rank)) / 'trace-records.jsonl'
            code = journal_archive_source(self.bundle, row, self.boots[host], archive, self.plan['expected_rids'])
            frames = self._query(host, 'trace', code, min(40, max(.001, end - time.monotonic())), {'archive_path': str(archive)})
            check(len(frames) == 1 and 'trace_archive' in frames[0], 'TRACE_ARCHIVE_DESCRIPTOR')
            descriptor = frames[0]['trace_archive']
            code = transfer_source(self.bundle, descriptor, self.plan['expected_rids'])
            frames = self._query(host, 'trace', code, min(30, max(.001, end - time.monotonic())), {'archive_path': str(archive)})
            summary = [r['trace_summary'] for r in frames if 'trace_summary' in r]
            records = [r['trace_record'] for r in frames if 'trace_record' in r]
            check(len(summary) == 1 and len(records) == descriptor['records'] == summary[0]['records'], 'TRACE_RECORD_LOSS')
            self.checker.validate(records, self.plan['expected_rids'], rank)
            target = self.out / 'traces' / f'rank{rank}.jsonl'; target.parent.mkdir(exist_ok=True)
            with target.open('x') as stream:
                for record in records: stream.write(json.dumps(record, sort_keys=True, separators=(',', ':'), allow_nan=False) + '\n')
                stream.flush(); os.fsync(stream.fileno())
            check(sha(target) == descriptor['sha256'] and target.stat().st_size == descriptor['bytes'], 'TRACE_TRANSFER_HASH_OR_SIZE')
            inventory[host] = descriptor
        self.driver.fresh(self.out / 'traces/inventory.json', inventory)
        return {'status': 'ALL_FOUR_FILTERED_TRACE_ARCHIVES_TRANSFERRED', 'inventory': inventory}

    def assess_under_owned180(self, out, numeric, seconds):
        return self._worker('assess', seconds, self.out / 'numeric-stage-result.json', ('--collection', str(out)))

    def remove(self, seconds):
        self._owned(['env', 'GLM_UNIT=glm53-serve', 'bash', str(self.bundle / 'guards/glm_arm.sh'), '--remove'],
                    'production-remove', seconds)

    def ready(self, seconds):
        return self._worker('chat', seconds, self.out / 'production-ready.json', ('--seconds', str(seconds)))

    def production_chat(self, seconds):
        result = self._worker('chat', seconds, self.out / 'production-chat.json', ('--seconds', str(seconds)))
        return result['answer']

    def _chat(self, seconds):
        end = time.monotonic() + seconds
        while True:
            try:
                body = {'model': 'glm-5.3-flash', 'messages': [{'role': 'user',
                    'content': 'What is 6*7? Answer with just the number.'}], 'temperature': 0, 'max_tokens': 96}
                response = self._http('/v1/chat/completions', body, min(25, max(.001, end - time.monotonic())))
                check(response['choices'][0]['message'].get('content') == '42'
                    and response['choices'][0].get('finish_reason') == 'stop', 'UNTRIMMED_CHAT42_AND_STOP_REQUIRED')
                return {'status': 'PASS', 'answer': '42', 'finish_reason': 'stop', 'raw_response_persisted': False}
            except Exception:
                check(time.monotonic() < end, 'PRODUCTION_CHAT42_DEADLINE')
                time.sleep(min(2, max(0, end - time.monotonic())))

    def owned_cleanup_zero(self):
        self.close_owned_queries()
        controller_path = self.out / 'controller-owner.json'
        check(controller_path.is_file() and not controller_path.is_symlink(), 'CONTROLLER_OWNER_MISSING')
        controller = self.driver.read(controller_path); current = self.ownership.process(os.getpid())
        check(current is not None and controller['pid'] == os.getpid()
            and controller['birth'] == current['birth'] and controller['boot'] == current['boot'],
            'CONTROLLER_BIRTH_IDENTITY')
        aggregate = self.support.aggregate_cleanup(self.ownership)
        aggregate.update(controller_owner_sha256=sha(controller_path), controller_birth_identity_checked=True)
        self.support.durable(self.out / 'local-aggregate-cleanup.json', aggregate)
        check(aggregate['status'] == 'PASS' and aggregate['remaining_owned_descendants'] == []
            and aggregate['anchor_reservation_claim'] == 'NOT_ASSERTED'
            and 'leader_reserved_until_cleanup' not in aggregate, 'AGGREGATE_CLEANUP_NOT_ZERO')
        owners, cleanups = scoped_ledger(self.out / 'owned', '-owner.json', '-cleanup.json')
        check(owners, 'OWNERSHIP_RECEIPTS_MISSING')
        check(set(owners) == set(cleanups), 'CHILD_LEDGER_BIJECTION')
        for stem, cleanup in cleanups.items():
            owner = self.driver.read(owners[stem])
            identity_keys = {'pid', 'state', 'ppid', 'pgid', 'session', 'birth', 'boot'}
            check(type(owner) is dict and set(owner) == identity_keys | {'argv_sha256', 'exec_gate'},
                'CHILD_OWNER_FIELDS')
            identity = wire.identity({k: owner[k] for k in identity_keys})
            check(identity['pid'] == identity['pgid'] == identity['session'] and identity['birth'] > 0
                and type(owner['argv_sha256']) is str and re.fullmatch('[0-9a-f]{64}', owner['argv_sha256'])
                and owner['exec_gate'] == 'Command cannot execute before fsynced ownership receipt',
                'GATED_CHILD_SESSION_OWNER')
            row = self.driver.read(cleanup)
            check(type(row) is dict and set(row) == {'status', 'remaining_owned_descendants',
                'leader_reserved_until_cleanup'}, 'CHILD_CLEANUP_FIELDS')
            check(row['status'] == 'PASS' and row['remaining_owned_descendants'] == []
                and row['leader_reserved_until_cleanup'] is True, 'CHILD_CLEANUP_NOT_ZERO')
        launched, remote_cleanups = scoped_ledger(self.out / 'queries', '.launch.json', '.cleanup.json')
        check(set(launched) == set(remote_cleanups), 'REMOTE_LEDGER_BIJECTION')
        for cleanup in remote_cleanups.values(): remote_cleanup_certificate(self.driver.read(cleanup))
        return True


def server_safe(value):
    # Exact immutable quality.snapshot closure, independently typed before
    # persistence. Pinned0.5.20 publishes structured startup durations.
    strings = {'model_path', 'version', 'speculative_draft_model_path'}
    integers = {'context_length', 'max_running_requests', 'max_total_tokens', 'max_total_num_tokens',
        'chunked_prefill_size', 'tp_size', 'nnodes', 'speculative_num_steps', 'speculative_num_draft_tokens',
        'prefill_decode_interval', 'launch_prefill_decode_interval'}
    booleans = {'speculative_use_rejection_sampling', 'disable_overlap_schedule', 'enable_mixed_chunk'}
    keys = strings | integers | booleans | {'speculative_algorithm', 'mem_fraction_static',
        'startup_time', 'scheduler_memory_usage'}
    check(type(value) is dict and set(value) == keys, 'SERVER_SNAPSHOT_KEYS')
    phases = {'decode', 'draft_decode', 'draft_extend', 'draft_prefill', 'prefill', 'target_verify'}

    def number(v):
        return (type(v) is int and v >= 0) or (type(v) is float and math.isfinite(v) and v >= 0)

    def graph(v):
        check(type(v) is dict and set(v) == phases, 'SERVER_GRAPH_KEYS')
        check(all(number(x) for x in v.values()), 'SERVER_GRAPH_SCALARS')

    for key in strings:
        v = value[key]
        check(v is None or (type(v) is str and 0 < len(v) <= 256
            and re.fullmatch('[A-Za-z0-9_./:+ -]+', v)), 'SERVER_STRING_TYPE')
    for key in integers:
        v = value[key]
        check(v is None or (type(v) is int and v >= 0), 'SERVER_INTEGER_TYPE')
    for key in booleans:
        check(value[key] is None or type(value[key]) is bool, 'SERVER_BOOLEAN_TYPE')
    check(value['mem_fraction_static'] is None or number(value['mem_fraction_static']), 'SERVER_FRACTION_TYPE')
    # Builtin source enums and the reserved NEXTN alias; plugins require a new
    # reviewed schema rather than permitting arbitrary strings into the archive.
    algorithm = value['speculative_algorithm']
    check(algorithm is None or (type(algorithm) is str and algorithm in (
        'NONE', 'NEXTN', 'DFLASH', 'UNO', 'DSPARK', 'EAGLE', 'EAGLE3', 'FROZEN_KV_MTP', 'STANDALONE', 'NGRAM')),
        'SERVER_SPECULATIVE_ALGORITHM')
    startup = value['startup_time']
    check(type(startup) is dict and set(startup) == {'load_weight', 'kv_cache_allocation',
        'scheduler_e2e', 'cuda_graph', 'tokenizer_e2e'}, 'SERVER_STARTUP_KEYS')
    check(all(number(v) for k, v in startup.items() if k != 'cuda_graph'), 'SERVER_STARTUP_SCALARS')
    graph(startup['cuda_graph'])
    memory = value['scheduler_memory_usage']
    check(type(memory) is list and 0 < len(memory) <= 4, 'SERVER_MEMORY_TYPE')
    for row in memory:
        check(type(row) is dict and set(row) == {'graph', 'kvcache', 'startup_available',
            'token_capacity', 'token_capacity_swa', 'weight'}, 'SERVER_MEMORY_KEYS')
        graph(row['graph'])
        check(all(number(row[k]) for k in ('weight', 'kvcache', 'startup_available')), 'SERVER_MEMORY_SCALARS')
        check(type(row['token_capacity']) is int and row['token_capacity'] >= 0
            and (row['token_capacity_swa'] is None or (type(row['token_capacity_swa']) is int
                and row['token_capacity_swa'] >= 0)), 'SERVER_MEMORY_CAPACITY_TYPE')
    return dict(value)


def journal_archive_source(bundle, scheduler, boot, archive, expected_rids):
    config = {'checker': str(bundle / 'checker.py'), 'pid': scheduler['pid'], 'birth': scheduler['birth'],
        'boot': boot, 'rank': scheduler['rank'], 'archive': str(archive), 'rids': expected_rids}
    return 'CONFIG=' + repr(config) + '\n' + '''import hashlib,importlib.util,json,os,subprocess,sys
sys.dont_write_bytecode=True
from pathlib import Path
def birth():return int(Path('/proc/'+str(CONFIG['pid'])+'/stat').read_text().rsplit(')',1)[1].split()[19])
assert birth()==CONFIG['birth'] and Path('/proc/sys/kernel/random/boot_id').read_text().strip()==CONFIG['boot']
spec=importlib.util.spec_from_file_location('strict_trace',CONFIG['checker']);checker=importlib.util.module_from_spec(spec);spec.loader.exec_module(checker)
child=subprocess.Popen(['journalctl','--all','-u','glm53-serve.service','--no-pager','-o','json','_BOOT_ID='+CONFIG['boot'].replace('-',''),'_PID='+str(CONFIG['pid'])],stdout=subprocess.PIPE,stderr=subprocess.DEVNULL,text=True)
records=[];seen=0
try:
 for raw in child.stdout:
  seen+=len(raw.encode());assert seen<=128*1024*1024
  envelope=json.loads(raw);assert envelope['_BOOT_ID']==CONFIG['boot'].replace('-','') and int(envelope['_PID'])==CONFIG['pid'];message=envelope.get('MESSAGE','')
  if not isinstance(message,str):continue
  if 'GLM53_PREFILL_GEOMETRY ' not in message:continue
  row=json.loads(message.split('GLM53_PREFILL_GEOMETRY ',1)[1]);records.append(row)
  assert len(records)<=20000
 assert child.wait(timeout=3)==0
finally:
 if child.poll() is None:child.kill();child.wait(timeout=3)
receipt=checker.validate(records,CONFIG['rids'],CONFIG['rank'])
assert birth()==CONFIG['birth'] and Path('/proc/sys/kernel/random/boot_id').read_text().strip()==CONFIG['boot']
path=Path(CONFIG['archive']);path.parent.mkdir(parents=True,exist_ok=True)
with path.open('x') as f:
 for row in records:f.write(json.dumps(row,sort_keys=True,separators=(',',':'),allow_nan=False)+'\\n')
 f.flush();os.fsync(f.fileno())
print(json.dumps({'trace_archive':dict(path=str(path),sha256=hashlib.sha256(path.read_bytes()).hexdigest(),records=len(records),bytes=path.stat().st_size,rank=CONFIG['rank'],final_chain_sha256=receipt['final_chain_sha256'])}))
'''


def transfer_source(bundle, descriptor, expected_rids):
    config = {'checker': str(bundle / 'checker.py'), 'descriptor': descriptor, 'rids': expected_rids}
    return 'CONFIG=' + repr(config) + '\n' + '''import hashlib,importlib.util,json,sys
sys.dont_write_bytecode=True
from pathlib import Path
d=CONFIG['descriptor'];path=Path(d['path']);raw=path.read_bytes()
assert len(raw)==d['bytes'] and hashlib.sha256(raw).hexdigest()==d['sha256']
records=[json.loads(line) for line in raw.splitlines()]
spec=importlib.util.spec_from_file_location('strict_transfer',CONFIG['checker']);checker=importlib.util.module_from_spec(spec);spec.loader.exec_module(checker)
receipt=checker.validate(records,CONFIG['rids'],d['rank']);assert len(records)==d['records'] and receipt['final_chain_sha256']==d['final_chain_sha256']
for row in records:print(json.dumps({'trace_record':row},sort_keys=True),flush=True)
print(json.dumps({'trace_summary':dict(records=len(records),rank=d['rank'],final_chain_sha256=receipt['final_chain_sha256'])}),flush=True)
'''


def worker(args):
    adapter = Adapter(args.bundle, args.manifest_sha256, args.out, args.lock_fd, worker=True)
    adapter.assert_reviewed_exclusive_binding(adapter.driver.digest(adapter.plan))
    if args.boots_json: adapter.boots = json.loads(args.boots_json)
    op = args.operation
    try:
        if op == 'idle': value = adapter.idle(args.seconds)
        elif op == 'chat': value = adapter._chat(args.seconds)
        elif op == 'snapshot': value = adapter._snapshots(120)
        elif op == 'configuration': value = adapter._configuration()
        elif op == 'collect': value = adapter.driver.collect(adapter.plan, adapter, args.collection)
        elif op == 'trace': value = adapter._traces(adapter.driver.read(args.configuration_file))
        elif op == 'assess':
            quality = load('serial_bound_vector_math', adapter.bundle / 'bridge/src/lib/bench/glm53-generated-prefix-check.py')
            value = adapter.driver.assess_numeric(args.collection, quality.vector_metrics)
        elif op == 'cleanup-queries': value = adapter.close_owned_queries()
        else: raise ValueError('WORKER_OPERATION')
    finally:
        adapter.support.durable(args.out / ('worker-' + op + '-aggregate-' + str(time.monotonic_ns()) + '.json'), adapter.support.aggregate_cleanup(adapter.ownership))
    adapter.driver.fresh(args.result, value)
    return 0


def main():
    p = argparse.ArgumentParser(description=__doc__); p.add_argument('action', choices=('run', 'worker'))
    p.add_argument('--bundle', type=Path, required=True); p.add_argument('--manifest-sha256', required=True)
    p.add_argument('--out', type=Path, required=True); p.add_argument('--lock-fd', type=int, required=True)
    p.add_argument('--operation', choices=('idle', 'chat', 'snapshot', 'configuration', 'collect', 'trace', 'assess', 'cleanup-queries'))
    p.add_argument('--result', type=Path); p.add_argument('--seconds', type=float, default=30)
    p.add_argument('--collection', type=Path); p.add_argument('--boots-json'); p.add_argument('--configuration-file', type=Path)
    args = p.parse_args()
    if args.action == 'worker': return worker(args)
    adapter = Adapter(args.bundle, args.manifest_sha256, args.out, args.lock_fd)
    adapter.assert_reviewed_exclusive_binding(adapter.driver.digest(adapter.plan))
    check(HERE == args.bundle.resolve() / 'src', 'LIVE_MUST_EXECUTE_FROZEN_PARENT')
    check(args.out.parent.resolve() == (G / 'runs').resolve() and re.fullmatch('codex-[a-z0-9_-]+', args.out.name), 'FIXED_FRESH_ROOT_OUTPUT')
    lifecycle = load('serial_bound_lifecycle', HERE / 'parent.py'); geom = load('serial_bound_geometry', HERE / 'geometry.py')
    def interrupted(signum, frame):
        for sig in (signal.SIGTERM, signal.SIGINT): signal.signal(sig, signal.SIG_IGN)
        raise InterruptedError('OWNED_SERIAL_PARENT_INTERRUPTED')
    saved = {sig: signal.signal(sig, interrupted) for sig in (signal.SIGTERM, signal.SIGINT)}
    try:
        result = lifecycle.run(adapter.plan, adapter, args.out, adapter.driver, None,
            lambda records, plan, ids: geom.compare(records, plan, adapter.checker.validate, ids))
        return 0 if result['qualified_completed_control'] and result['numeric_cohort_pass'] else 1
    finally:
        for sig, handler in saved.items(): signal.signal(sig, handler)


if __name__ == '__main__':
    try: result = main()
    except BaseException as error:
        print(json.dumps({'status': 'REFUSED_OR_FAILED', 'error_type': type(error).__name__,
            'error_sha256': hashlib.sha256(str(error).encode()).hexdigest()}), flush=True); result = 1
    raise SystemExit(result)
