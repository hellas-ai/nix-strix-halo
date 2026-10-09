#!/usr/bin/env python3
"""Prospective node-local diagnostics. Import/tests never connect to a bus."""
import argparse
import hashlib
import importlib.util
import json
import os
import queue
import re
import signal
import socket
import struct
import subprocess
import sys
import threading
import time
from pathlib import Path

U64 = (1 << 64) - 1
LOGIN = 'org.freedesktop.login1.Manager'
MANAGER = 'org.freedesktop.systemd1.Manager'
UNITS = ('reboot.target', 'soft-reboot.target', 'kexec.target',
         'halt.target', 'poweroff.target')
PROPERTIES = ('RuntimeWatchdogUSec', 'RebootWatchdogUSec')
MAX_LINE = 65536


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def unknown(raw, kind='filtered_unknown'):
    return {'kind': kind, 'bytes': len(raw), 'sha256': digest(raw)}


def durable(path, value):
    temporary = path.with_suffix(path.suffix + '.tmp')
    with temporary.open('x') as stream:
        json.dump(value, stream, sort_keys=True); stream.write('\n')
        stream.flush(); os.fsync(stream.fileno())
    temporary.replace(path)
    fd = os.open(path.parent, os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def boot_id():
    value = Path('/proc/sys/kernel/random/boot_id').read_text().strip()
    if not re.fullmatch('[0-9a-f]{8}(-[0-9a-f]{4}){3}-[0-9a-f]{12}', value):
        raise ValueError('Invalid boot identity')
    return value


def scalar(raw, signature, property_reply=False):
    value = json.loads(raw)
    if set(value) != {'type', 'data'} or value['type'] != signature:
        raise ValueError('Unexpected typed bus response')
    data = value['data']
    maximum = U64 if signature == 't' else (1 << 32) - 1
    if not property_reply:
        if not isinstance(data, list) or len(data) != 1:
            raise ValueError('Unexpected call response arity')
        data = data[0]
    if type(data) is not int or not 0 <= data <= maximum:
        raise ValueError('Unexpected scalar bus response')
    return data


def match_rules():
    rules = []
    for member in ('Reboot', 'RebootWithFlags'):
        rules.append(f"type='method_call',destination='org.freedesktop.login1',interface='{LOGIN}',member='{member}',path='/org/freedesktop/login1'")
    for kind in ('reboot', 'soft-reboot', 'kexec', 'halt', 'poweroff'):
        rules.append(f"type='method_call',destination='org.freedesktop.login1',interface='{LOGIN}',member='ScheduleShutdown',path='/org/freedesktop/login1',arg0='{kind}'")
    rules.append(f"type='method_call',destination='org.freedesktop.systemd1',interface='{MANAGER}',member='Reboot',path='/org/freedesktop/systemd1'")
    for member in ('StartUnit', 'StartUnitWithFlags', 'StartUnitReplace'):
        argument = 'arg1' if member == 'StartUnitReplace' else 'arg0'
        for unit in UNITS:
            rules.append(f"type='method_call',destination='org.freedesktop.systemd1',interface='{MANAGER}',member='{member}',path='/org/freedesktop/systemd1',{argument}='{unit}'")
    return rules


def classify(raw):
    """Return safe fields plus a transient sender for resolution; never raw payload."""
    try:
        row = json.loads(raw)
        if not isinstance(row, dict) or row.get('type') != 'method_call':
            return unknown(raw), None
        interface, member, path = (row.get(k) for k in ('interface', 'member', 'path'))
        payload = row.get('payload')
        if not isinstance(payload, dict) or set(payload) != {'type', 'data'}:
            return unknown(raw), None
        signature, data = payload['type'], payload['data']
        if not isinstance(data, list):
            return unknown(raw), None
        unit = None
        if (interface == LOGIN and path == '/org/freedesktop/login1' and
                row.get('destination') == 'org.freedesktop.login1'):
            if member == 'Reboot':
                valid = signature == 'b' and len(data) == 1 and type(data[0]) is bool
            elif member == 'RebootWithFlags':
                valid = signature == 't' and len(data) == 1 and type(data[0]) is int and 0 <= data[0] <= U64
            elif member == 'ScheduleShutdown':
                valid = (signature == 'st' and len(data) == 2 and
                         data[0] in ('reboot', 'soft-reboot', 'kexec', 'halt', 'poweroff') and
                         type(data[1]) is int and 0 <= data[1] <= U64)
                if valid:
                    unit = data[0] + '.target'
            else:
                valid = False
        elif (interface == MANAGER and path == '/org/freedesktop/systemd1' and
                row.get('destination') == 'org.freedesktop.systemd1'):
            if member == 'Reboot':
                valid = signature == '' and data == []
            elif member == 'StartUnit':
                valid = signature == 'ss' and len(data) == 2 and all(type(x) is str for x in data)
                if valid:
                    unit = data[0]
            elif member == 'StartUnitWithFlags':
                valid = (signature == 'sst' and len(data) == 3 and
                         all(type(x) is str for x in data[:2]) and type(data[2]) is int and 0 <= data[2] <= U64)
                if valid:
                    unit = data[0]
            elif member == 'StartUnitReplace':
                valid = signature == 'sss' and len(data) == 3 and all(type(x) is str for x in data)
                if valid:
                    unit = data[1]
            else:
                valid = False
            if member != 'Reboot':
                valid = valid and unit in UNITS
        else:
            valid = False
        sender = row.get('sender')
        timestamp = row.get('timestamp-realtime')
        if (not valid or type(sender) is not str or len(sender) > 64 or
                not re.fullmatch(r':[0-9]+\.[0-9]+', sender) or
                type(timestamp) is not int or not 0 < timestamp <= U64):
            return unknown(raw), None
        safe = {'kind': 'observed_request', 'interface': interface, 'member': member,
                'unit': unit, 'timestamp_realtime_usec': timestamp,
                'sender_name_sha256': digest(sender.encode()),
                'message_sha256': digest(raw), 'request_success_or_reboot_cause_proven': False}
        return safe, sender
    except (ValueError, TypeError, KeyError):
        return unknown(raw), None


class Owned:
    """One exec-gated child. Raw pipe bytes never go to files/stdout."""
    def __init__(self, argv, env, out, name, ownership, stdout):
        self.ownership = ownership
        self.out, self.name = out, name
        self.known, self.threads, self.reader_errors = {}, [], []
        self.persisted_known = None
        gate_read, gate_write = os.pipe()
        gate = 'import os,sys;f=int(sys.argv[1]);v=os.read(f,1);os.close(f);assert v==b"G";os.execvp(sys.argv[2],sys.argv[2:])'
        self.proc = subprocess.Popen([sys.executable, '-c', gate, str(gate_read), *argv],
            pass_fds=(gate_read,), start_new_session=True, stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, env=env)
        os.close(gate_read)
        row = None
        try:
            row = ownership.process(self.proc.pid)
            if not row or row['pgid'] != self.proc.pid or row['session'] != self.proc.pid:
                raise RuntimeError('Child session not established')
            self.known[row['pid']] = row['birth']
            ownership.diagnostic_known.update(self.known)
            durable(out / (name + '-owner.json'), dict(row,
                argv_sha256=digest(json.dumps(argv, separators=(',', ':')).encode()),
                exec_gate='Command cannot execute before fsynced ownership receipt'))
            def read(pipe, callback):
                try:
                    for line in iter(lambda: pipe.readline(MAX_LINE), b''):
                        callback(line)
                except BaseException as error:
                    self.reader_errors.append(type(error).__name__)
            def stderr(raw):
                with (out / (name + '-stderr.jsonl')).open('a') as stream:
                    stream.write(json.dumps(unknown(raw, 'stderr_hash')) + '\n')
                    stream.flush(); os.fsync(stream.fileno())
            for pipe, callback in ((self.proc.stdout, stdout), (self.proc.stderr, stderr)):
                thread = threading.Thread(target=read, args=(pipe, callback), daemon=True)
                self.threads.append(thread); thread.start()
            os.write(gate_write, b'G')
        except BaseException:
            os.close(gate_write); gate_write = None
            receipt = ownership.cleanup(self.proc.pid, self.known, adopt=False)
            durable(out / (name + '-cleanup.json'), receipt)
            self.proc.wait(timeout=3)
            for thread in self.threads:
                thread.join(timeout=3)
            for pipe in (self.proc.stdout, self.proc.stderr):
                pipe.close()
            raise
        finally:
            if gate_write is not None:
                os.close(gate_write)

    def peek(self):
        self.ownership.scan(self.proc.pid, self.known, adopt=False)
        self.ownership.diagnostic_known.update(self.known)
        if self.known != self.persisted_known:
            durable(self.out / (self.name + '-descendants.json'),
                    {'births': self.known, 'no_raw_commands': True})
            self.persisted_known = dict(self.known)
        result = os.waitid(os.P_PID, self.proc.pid, os.WEXITED | os.WNOHANG | os.WNOWAIT)
        return None if result is None else (result.si_status if result.si_code == os.CLD_EXITED else -result.si_status)

    def close(self):
        saved = {s: signal.signal(s, signal.SIG_IGN) for s in (signal.SIGTERM, signal.SIGINT)}
        try:
            receipt = self.ownership.cleanup(self.proc.pid, self.known, adopt=False)
            self.ownership.diagnostic_known.update(self.known)
            durable(self.out / (self.name + '-cleanup.json'), receipt)
            self.proc.wait(timeout=3)
            for thread in self.threads:
                thread.join(timeout=3)
            if any(t.is_alive() for t in self.threads) or self.reader_errors:
                raise RuntimeError('Output readers not clean')
            for pipe in (self.proc.stdout, self.proc.stderr):
                pipe.close()
        finally:
            for s, handler in saved.items():
                signal.signal(s, handler)


class Collector:
    def __init__(self, args, ownership):
        self.args, self.ownership = args, ownership
        self.counter = 0
        self.env = {'PATH': '/run/current-system/sw/bin', 'LC_ALL': 'C'}
        self.base = [str(args.busctl), '--system', '--no-pager', '--json=short',
                     '--auto-start=no', '--allow-interactive-authorization=no', '--timeout=2']

    def call(self, arguments, signature):
        self.counter += 1
        chunks, size = [], [0]
        def read(raw):
            size[0] += len(raw)
            if size[0] <= MAX_LINE:
                chunks.append(raw)
        child = Owned(self.base + arguments, self.env, self.args.out,
                      f'query-{self.counter}', self.ownership, read)
        try:
            deadline = time.monotonic() + 3
            while child.peek() is None:
                if time.monotonic() >= deadline:
                    raise TimeoutError('Typed query deadline')
                time.sleep(.01)
            code = child.peek()
            for thread in child.threads:
                thread.join(timeout=.2)
            raw = b''.join(chunks)
            durable(self.args.out / f'query-{self.counter}-response.json',
                    {'kind': 'typed_query_response', 'signature': signature,
                     'response_sha256': digest(raw), 'retained_bytes': len(raw),
                     'bytes': size[0], 'child_exit': code})
            if code != 0 or size[0] > MAX_LINE:
                raise ValueError('Typed query failed')
            value = scalar(raw, signature, property_reply=arguments[0] == 'get-property')
            return value
        finally:
            child.close()

    def sender_pid(self, sender):
        return self.call(['call', 'org.freedesktop.DBus', '/org/freedesktop/DBus',
                         'org.freedesktop.DBus', 'GetConnectionUnixProcessID', 's', sender], 'u')

    def resolve(self, sender):
        return prove_sender(sender, self.sender_pid, self.ownership.process,
                            os.pidfd_open, os.close)

    def watchdog(self):
        before = boot_id()
        values, errors = {}, []
        for property_name in PROPERTIES:
            try:
                values[property_name] = self.call(['get-property', 'org.freedesktop.systemd1',
                    '/org/freedesktop/systemd1', MANAGER, property_name], 't')
            except Exception as error:
                errors.append({'property': property_name, 'error_type': type(error).__name__})
        after = boot_id()
        result = {'kind': 'current_manager_watchdog_settings', 'boot_before': before,
            'boot_after': after, 'same_boot': before == after, 'values_usec': values,
            'errors': errors, 'current_setting_only': True,
            'hardware_programmed_timeout_or_old_reboot_value_proven': False}
        durable(self.args.out / 'watchdog.json', result)
        if before != after or errors:
            raise RuntimeError('Watchdog inspection incomplete')
        return result


def prove_sender(sender, query, process, pidfd_open, close):
    fd = None
    try:
        pid = query(sender)
        if type(pid) is not int or pid <= 0:
            raise ValueError('Invalid sender PID')
        fd = pidfd_open(pid)
        before = process(pid)
        again = query(sender)
        after = process(pid)
        if (not before or not after or before['state'] == 'Z' or after['state'] == 'Z' or
                again != pid or before['birth'] != after['birth']):
            raise ValueError('Sender identity did not remain stable')
        return {'status': 'PROVEN_CURRENT_BUS_CONNECTION', 'pid': pid, 'birth': before['birth']}
    except Exception as error:
        return {'status': 'UNPROVABLE', 'error_type': type(error).__name__}
    finally:
        if fd is not None:
            close(fd)


def readiness_from_child(raw, ancillary, owner, process):
    """SO_PASSCRED binds sd_notify readiness to the owned busctl process."""
    if raw != b'READY=1':
        return False
    for level, kind, data in ancillary:
        if level == socket.SOL_SOCKET and kind == socket.SCM_CREDENTIALS and len(data) == 12:
            pid, uid, gid = struct.unpack('3i', data)
            current = process(pid)
            return (pid == owner['pid'] and uid == os.geteuid() and gid == os.getegid() and
                    current is not None and current['birth'] == owner['birth'])
    return False


def aggregate_cleanup(ownership):
    known = ownership.diagnostic_known
    if known:
        anchor = min(known, key=known.get)
        receipt = dict(ownership.cleanup(anchor, known, adopt=True))
    else:
        receipt = {'status': 'PASS', 'remaining_owned_descendants': []}
    # The historical anchor may already be reaped; only individual child
    # receipts can assert their WNOWAIT reservation through cleanup.
    receipt.pop('leader_reserved_until_cleanup', None)
    receipt['scope'] = 'aggregate prior birth identities and this controllers adopted children'
    receipt['anchor_reservation_claim'] = 'NOT_ASSERTED'
    return receipt


def monitor(collector):
    args = collector.args
    inbox = queue.Queue(maxsize=64)
    dropped = [0]
    def filtered(raw):
        safe, sender = classify(raw)
        try:
            inbox.put_nowait((safe, sender))
        except queue.Full:
            dropped[0] += 1
    # Linux abstract socket has no inherited filesystem permission dependency.
    address = '\0glm53-reboot-' + str(os.getpid())
    notify = socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM)
    notify.setsockopt(socket.SOL_SOCKET, socket.SO_PASSCRED, 1)
    notify.bind(address); notify.setblocking(False)
    env = dict(collector.env, NOTIFY_SOCKET='@' + address[1:])
    argv = [str(args.busctl), '--system', '--no-pager', '--json=short',
            '--timeout=' + str(args.seconds)]
    for rule in match_rules():
        argv.append('--match=' + rule)
    argv.append('monitor')
    child = None
    began = time.monotonic()
    ready = False
    count = 0
    exit_code = None
    end_reason = 'COLLECTOR_DEADLINE'
    try:
        child = Owned(argv, env, args.out, 'monitor', collector.ownership, filtered)
        deadline = began + args.seconds
        readiness = min(deadline, began + 5)
        with (args.out / 'requests.jsonl').open('x') as output:
            while time.monotonic() < deadline:
                if not ready:
                    try:
                        raw, ancillary, flags, _ = notify.recvmsg(4096, socket.CMSG_SPACE(12))
                        owner = {'pid': child.proc.pid, 'birth': child.known[child.proc.pid]}
                        if not flags and readiness_from_child(raw, ancillary, owner, collector.ownership.process):
                            ready = True
                            durable(args.out / 'monitor-ready.json',
                                    {'kind': 'BecomeMonitor_completed_sd_notify', 'monotonic_ns': time.monotonic_ns()})
                    except BlockingIOError:
                        pass
                    if not ready and time.monotonic() >= readiness:
                        raise TimeoutError('Monitor did not confirm readiness')
                try:
                    safe, sender = inbox.get(timeout=.025)
                except queue.Empty:
                    safe = None
                if safe is not None:
                    safe['received_monotonic_ns'] = time.monotonic_ns()
                    if sender is not None:
                        # Persist the request before spending time on a sender that may disconnect.
                        safe['sender_identity'] = {'status': 'PENDING'}
                    output.write(json.dumps(safe, sort_keys=True) + '\n')
                    output.flush(); os.fsync(output.fileno()); count += 1
                    if sender is not None:
                        resolved = {'kind': 'sender_resolution', 'message_sha256': safe['message_sha256'],
                                    'sender_identity': collector.resolve(sender)}
                        output.write(json.dumps(resolved, sort_keys=True) + '\n')
                        output.flush(); os.fsync(output.fileno())
                exit_code = child.peek()
                if exit_code is not None:
                    end_reason = 'BUS_MONITOR_EXITED'
                    break
        if not ready:
            raise RuntimeError('No monitored interval established')
        if exit_code not in (None, 0):
            raise RuntimeError('Monitor exited with error')
        return {'ready': ready, 'records': count, 'queue_drops': dropped[0],
                'observation_complete': False, 'scope': 'system_bus_requests_only',
                'end_reason': end_reason, 'monitor_exit': exit_code}
    finally:
        if child is not None:
            child.close()
        notify.close()
        durable(args.out / 'monitor-end.json', {'ready': ready, 'records': count,
                'queue_drops': dropped[0], 'monitor_exit': exit_code,
                'scope': 'system_bus_requests_only', 'end_reason': end_reason})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('inspect-watchdog', 'monitor'))
    parser.add_argument('--out', required=True, type=Path)
    parser.add_argument('--busctl', required=True, type=Path)
    parser.add_argument('--busctl-sha256', required=True)
    parser.add_argument('--hostname', required=True, choices=('strix-1', 'strix-4'))
    parser.add_argument('--seconds', type=int, default=300)
    args = parser.parse_args()
    if (not args.busctl.is_absolute() or not args.out.is_absolute() or
            not 1 <= args.seconds <= 900 or not re.fullmatch('[0-9a-f]{64}', args.busctl_sha256)):
        raise ValueError('Invalid pinned arguments')
    if digest(args.busctl.read_bytes()) != args.busctl_sha256:
        raise ValueError('busctl source identity differs')
    if socket.gethostname() != args.hostname:
        raise ValueError('Node hostname differs')
    if os.getpid() != os.getpgrp() or os.getpid() != os.getsid(0):
        raise RuntimeError('Launch collector in its own new session')
    args.out.mkdir(mode=0o700)
    spec = importlib.util.spec_from_file_location('requester_owned', Path(__file__).with_name('owned-process.py'))
    ownership = importlib.util.module_from_spec(spec); spec.loader.exec_module(ownership)
    ownership.enable_subreaper()
    ownership.diagnostic_known = {}
    durable(args.out / 'controller-owner.json', dict(ownership.process(os.getpid()),
        helper_sha256=digest(Path(__file__).read_bytes()),
        busctl_sha256=args.busctl_sha256, boot_before=boot_id(), mode=args.mode,
        hostname=args.hostname, seconds=args.seconds, no_raw_storage_or_transport=True))
    def interrupted(signum, frame):
        raise InterruptedError('Owned collector interrupted')
    for signum in (signal.SIGTERM, signal.SIGINT):
        signal.signal(signum, interrupted)
    collector = Collector(args, ownership)
    result = {'status': 'FAIL', 'mode': args.mode}
    try:
        result['inspection'] = collector.watchdog()
        if args.mode == 'monitor':
            result['monitor'] = monitor(collector)
        result['status'] = 'PASS'
    except BaseException as error:
        result['error_type'] = type(error).__name__
    finally:
        for signum in (signal.SIGTERM, signal.SIGINT):
            signal.signal(signum, signal.SIG_IGN)
        try:
            cleanup = aggregate_cleanup(ownership)
            durable(args.out / 'all-owned-cleanup.json', cleanup)
        except BaseException as error:
            result['status'] = 'FAIL'
            result['cleanup_error_type'] = type(error).__name__
        result['boot_after'] = boot_id()
        result['request_success_or_cause_proven'] = False
        durable(args.out / 'result.json', result)
    print(json.dumps({'status': result['status'], 'mode': args.mode,
                      'request_success_or_cause_proven': False}, sort_keys=True))
    return 0 if result['status'] == 'PASS' else 1


if __name__ == '__main__':
    raise SystemExit(main())
