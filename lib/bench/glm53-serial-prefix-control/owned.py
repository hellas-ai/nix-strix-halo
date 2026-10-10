"""Private query ownership copy from reviewed metadata parent, with explicit inherited lease FD support and dedicated-subsupervisor orphan discovery."""
import hashlib,json,os,re,signal,subprocess,sys,threading,time
from pathlib import Path
MAX_LINE=65536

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

class Owned:
    """One exec-gated child. Raw pipe bytes never go to files/stdout."""
    def __init__(self, argv, env, out, name, ownership, stdout, inherited_fds=()):
        self.ownership = ownership
        self.out, self.name = out, name
        self.known, self.threads, self.reader_errors = {}, [], []
        self.persisted_known = None
        gate_read, gate_write = os.pipe()
        gate = 'import os,sys;f=int(sys.argv[1]);v=os.read(f,1);os.close(f);assert v==b"G";os.execvp(sys.argv[2],sys.argv[2:])'
        self.proc = subprocess.Popen([sys.executable, '-c', gate, str(gate_read), *argv],
            pass_fds=(gate_read, *inherited_fds), start_new_session=True, stdin=subprocess.DEVNULL,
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
                stderr.total += len(raw); stderr.digest.update(raw)
                if stderr.saved >= 1024: return
                with (out / (name + '-stderr.jsonl')).open('a') as stream:
                    stream.write(json.dumps(unknown(raw, 'stderr_hash')) + '\n')
                    stream.flush(); os.fsync(stream.fileno())
                stderr.saved += 1
            stderr.saved = stderr.total = 0; stderr.digest = hashlib.sha256()
            self.stderr_summary = stderr
            for pipe, callback in ((self.proc.stdout, stdout), (self.proc.stderr, stderr)):
                thread = threading.Thread(target=read, args=(pipe, callback), daemon=True)
                self.threads.append(thread); thread.start()
            os.write(gate_write, b'G')
        except BaseException:
            os.close(gate_write); gate_write = None
            receipt = ownership.cleanup(self.proc.pid, self.known, adopt=True)
            durable(out / (name + '-cleanup.json'), receipt)
            self.proc.wait(timeout=3)
            for thread in self.threads:
                thread.join(timeout=3)
            for pipe in (self.proc.stdout, self.proc.stderr):
                pipe.close()
            if hasattr(self, 'stderr_summary'): durable(self.out / (self.name + '-stderr-summary.json'),
                    {'total_bytes': self.stderr_summary.total,
                     'sha256': self.stderr_summary.digest.hexdigest(),
                     'stored_hash_records': self.stderr_summary.saved, 'raw_text_persisted': False})
            raise
        finally:
            if gate_write is not None:
                os.close(gate_write)

    def peek(self):
        self.ownership.scan(self.proc.pid, self.known, adopt=True)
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
            receipt = self.ownership.cleanup(self.proc.pid, self.known, adopt=True)
            self.ownership.diagnostic_known.update(self.known)
            durable(self.out / (self.name + '-cleanup.json'), receipt)
            self.proc.wait(timeout=3)
            for thread in self.threads:
                thread.join(timeout=3)
            if any(t.is_alive() for t in self.threads) or self.reader_errors:
                raise RuntimeError('Output readers not clean')
            for pipe in (self.proc.stdout, self.proc.stderr):
                pipe.close()
            durable(self.out / (self.name + '-stderr-summary.json'),
                    {'total_bytes': self.stderr_summary.total,
                     'sha256': self.stderr_summary.digest.hexdigest(),
                     'stored_hash_records': self.stderr_summary.saved, 'raw_text_persisted': False})
        finally:
            for s, handler in saved.items():
                signal.signal(s, handler)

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
