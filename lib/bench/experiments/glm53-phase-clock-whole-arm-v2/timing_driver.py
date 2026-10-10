"""Bounded native token-progress collector; default is a CPU source plan.

No fleet lifecycle lives here. The prospective root-owned parent must supply
the same absolute monotonic deadline to all four lanes, attest identities and
hold the lease through restoration. CLI execution refuses while those bindings
are unbound. Native /generate meta_info already provides cumulative usage.
"""
import argparse
import ast
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import time
import urllib.request

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location('whole_v2_handoff', HERE / 'handoff.py')
h = importlib.util.module_from_spec(spec); spec.loader.exec_module(h)
KEYS = ('num_running_reqs', 'num_waiting_reqs', 'num_waiting_uncached_tokens',
        'num_used_tokens', 'num_total_tokens', 'num_active_tokens', 'num_prealloc_ready_tokens')
MAX_SECONDS = 2400  # one shared collection budget, never 2400 per lane/cohort
MAX_EVENTS = 4096
MAX_LINE = 256 * 1024
MAX_STREAM = 8 * 1024**2
MAX_JSON = 4 * 1024**2


class ProtocolError(ValueError):
    pass


def need(value, code):
    if not value: raise ProtocolError(code)


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()


def sha(value):
    return hashlib.sha256(value).hexdigest()


def decode(raw):
    def pairs(values):
        out = {}
        for key, value in values:
            need(key not in out, 'DUPLICATE_JSON_KEY'); out[key] = value
        return out
    def invalid(value): raise ProtocolError('NONFINITE_JSON')
    return json.loads(raw, object_pairs_hook=pairs, parse_constant=invalid)


def write(path, value):
    # Every receipt is exclusive and durable; existing evidence is never repaired.
    with Path(path).open('xb') as stream:
        stream.write(canonical(value) + b'\n'); stream.flush(); os.fsync(stream.fileno())
    fd = os.open(Path(path).parent, os.O_RDONLY | os.O_DIRECTORY)
    try: os.fsync(fd)
    finally: os.close(fd)


def fresh_output(path):
    path = Path(path)
    need(path.is_absolute() and '..' not in path.parts, 'OUTPUT_PATH')
    need(not any(p.is_symlink() for p in (path, *path.parents)), 'OUTPUT_SYMLINK')
    resolved = path.resolve()
    # Never use source, installed modules or historical frozen artifacts as output.
    protected = (HERE.parent, Path('/nix/store'),
                 Path('/mnt/Home/src/nixos-config/artifacts/glm53-campaign/codex'))
    need(not any(resolved.is_relative_to(p.resolve()) for p in protected), 'PROTECTED_OUTPUT')
    need(not path.exists() and path.parent.is_dir(), 'FRESH_OUTPUT_REQUIRED')
    path.mkdir(mode=0o700)
    return path


def token_window():
    """Execute only the exact pinned pure common-window function, no imports."""
    ref = h.source_contract()['committed_token_window_reference']
    source = Path(ref['path']).read_text(); module = ast.parse(source)
    nodes = [n for n in module.body if isinstance(n, ast.FunctionDef) and n.name == 'common_decode_window']
    need(len(nodes) == 1, 'TOKEN_WINDOW_SOURCE')
    scope = {}; exec(compile(ast.Module(body=nodes, type_ignores=[]), ref['path'], 'exec'), scope)
    return scope['common_decode_window']


class Budget:
    def __init__(self, deadline_ns, clock):
        self.clock, self.deadline = clock, deadline_ns
        need(type(deadline_ns) is int and 0 < deadline_ns - clock() <= MAX_SECONDS * 10**9,
             'SHARED_ABSOLUTE_DEADLINE')

    def remaining(self, cap=60):
        left = (self.deadline - self.clock()) / 10**9
        need(left > 0, 'SHARED_COLLECTION_DEADLINE')
        return min(cap, left)


def load_rows(value):
    need(type(value) is dict and type(value.get('loads')) is list and 1 <= len(value['loads']) <= 4,
         'LOAD_SCHEMA')
    rows = []
    for row in value['loads']:
        need(type(row) is dict and all(type(row.get(k)) is int and row[k] >= 0 for k in KEYS),
             'LOAD_COUNTER_TYPE')
        rows.append({key: row[key] for key in KEYS})
    return rows


def native_row(value, rid, prompt, index=None, maximum=256):
    need(type(value) is dict and type(value.get('meta_info')) is dict, 'NATIVE_METADATA')
    meta = value['meta_info']
    need(meta.get('id') == rid and type(meta.get('prompt_tokens')) is int
         and meta['prompt_tokens'] == prompt, 'NATIVE_REQUEST_ID_OR_PROMPT')
    if index is not None:
        need(type(value.get('index')) is int and value['index'] == index, 'NATIVE_BATCH_INDEX')
    count, cached = meta.get('completion_tokens'), meta.get('cached_tokens')
    need(type(count) is int and 0 <= count <= maximum, 'NATIVE_COMPLETION_COUNT')
    need(type(cached) is int and 0 <= cached <= prompt, 'NATIVE_CACHE_COUNT')
    reason = meta.get('finish_reason')
    need('finish_reason' in meta, 'NATIVE_FINISH_MISSING')
    if reason is not None:
        need(type(reason) is dict and reason.get('type') in ('stop', 'length'), 'NATIVE_ABORT_OR_ERROR')
    return dict(rid_sha256=sha(rid.encode()), prompt_tokens=prompt, completion_tokens=count,
                cached_tokens=cached, finish_reason=None if reason is None else reason['type'],
                response_sha256=sha(canonical(value)))


def failure(exc):
    # Neither exceptions nor server response prose cross this receipt boundary.
    code = str(exc) if isinstance(exc, ProtocolError) else 'TRANSPORT_OR_INTERNAL_ERROR'
    return dict(code=code, exception_type=type(exc).__name__ if type(exc).__name__ in
                ('ProtocolError', 'TimeoutError', 'ConnectionError', 'OSError', 'HTTPError',
                 'URLError', 'JSONDecodeError', 'RuntimeError', 'KeyboardInterrupt') else 'OTHER',
                detail_sha256=sha(str(exc).encode()))


def collect(requests, output, deadline_ns, post, get, reset, clock=time.monotonic_ns, sleep=time.sleep):
    """Concrete collector; tests supply CPU transports, never fake health proofs.

    post(payload, budget) returns a nonstream response or a stream iterator;
    get(path, budget) returns decoded JSON; reset(budget) returns (status, bytes).
    All transports must apply budget.remaining() before every blocking operation.
    """
    # Validate the entire exact derivative before creating any output or transport.
    need(type(requests) is dict and canonical(requests) == canonical(h.derive_requests(requests.get('namespace'), requests.get('phase'))),
         'EXACT_DERIVED_REQUEST_FIXTURE')
    budget = Budget(deadline_ns, clock); window = token_window(); out = fresh_output(output)
    evidence = out / 'request-evidence'; evidence.mkdir(mode=0o700)
    epoch = clock(); submitted = set(); rows = []; errors = []; counters = dict(intent=0, idle=0, reset=0, event=0)
    write(out / 'collection-start.json', dict(schema='GLM53_WHOLE_TIMING_START_V2',
        phase=requests['phase'], mode=requests['mode'], requests_sha256=sha(canonical(requests)),
        shared_deadline_monotonic_ns=deadline_ns, started_monotonic_ns=epoch, no_retry=True))

    def save(kind, row):
        number = counters[kind]; counters[kind] += 1
        write(evidence / f'{kind}-{number:05d}.json', row)

    def idle():
        limit = min(deadline_ns, clock() + 15 * 10**9)
        for _ in range(64):
            budget.remaining(); need(clock() < limit, 'STRICT_IDLE_WAIT_BOUND')
            value = get('/v1/loads?include=core,spec', budget); budget.remaining()
            counters_only = load_rows(value)
            save('idle', dict(monotonic_ns=clock(), counters=counters_only, response_sha256=sha(canonical(value))))
            if all(v == 0 for row in counters_only for v in row.values()): return
            need(clock() < limit, 'STRICT_IDLE_WAIT_BOUND')
            sleep(min(.25, (limit - clock()) / 10**9))
        raise ProtocolError('STRICT_IDLE_SAMPLE_BOUND')

    def submit(payload, cohort, kind):
        budget.remaining()
        rids = payload['rid'] if type(payload['rid']) is list else [payload['rid']]
        need(not submitted.intersection(rids), 'RID_ALREADY_SUBMITTED')
        submitted.update(rids)
        start = clock()
        save('intent', dict(cohort=cohort, kind=kind, submitted_monotonic_ns=start,
            rid_sha256=[sha(rid.encode()) for rid in rids], payload_sha256=sha(canonical(payload)),
            stream=payload['stream'], no_retry=True))
        # fsynced intent exists before HTTP, including a failed first attempt.
        result = post(payload, budget); budget.remaining()
        return result, start

    try:
        for case in requests['cohorts']:
            label = case['label']; idle()
            budget.remaining(); status, raw = reset(budget); budget.remaining()
            need(type(status) is int and type(raw) is bytes and len(raw) <= MAX_LINE, 'RESET_RESPONSE_TYPE')
            save('reset', dict(cohort=label, status=status, response_sha256=sha(raw), monotonic_ns=clock()))
            # Pinned http_server returns this prefix plus a fixed explanatory suffix.
            need(status == 200 and raw.startswith(b'Cache flushed.\n'), 'RESET_ACKNOWLEDGEMENT')
            idle()
            for payload in case['warmups']:
                result, start = submit(payload, label, 'warm')
                row = native_row(result, payload['rid'], len(payload['input_ids']), maximum=1)
                need(row['completion_tokens'] == 1 and row['finish_reason'] is not None, 'WARM_COMPLETION')
                row.update(cohort=label, kind='warm', submitted_monotonic_ns=start, ended_monotonic_ns=clock())
                save('event', row); rows.append(row); idle()
            payload = case['measured_batch']; stream, start = submit(payload, label, 'measured')
            peers = [dict(ok=False, started_s=(start-epoch)/10**9, token_progress=[],
                          rid_sha256=sha(rid.encode()), prompt_tokens=len(ids), last=None)
                     for rid, ids in zip(payload['rid'], payload['input_ids'], strict=True)]
            events = 0
            # Generator close belongs to this collector on early failure, never a retry.
            try:
                for value in stream:
                    budget.remaining(); need(events < MAX_EVENTS, 'STREAM_EVENT_BOUND'); events += 1
                    index = value.get('index') if type(value) is dict else None
                    need(type(index) is int and 0 <= index < len(peers), 'NATIVE_BATCH_INDEX')
                    peer = peers[index]
                    row = native_row(value, payload['rid'][index], peer['prompt_tokens'], index)
                    previous = peer['last']
                    need(previous is None or previous['finish_reason'] is None, 'RESPONSE_AFTER_FINISH')
                    need(previous is None or row['completion_tokens'] >= previous['completion_tokens'], 'DECREASING_USAGE')
                    need(previous is None or row['cached_tokens'] == previous['cached_tokens'], 'CHANGING_CACHE_COUNT')
                    old_count = 0 if previous is None else previous['completion_tokens']
                    now = clock(); increment = row['completion_tokens'] - old_count
                    # Persist typed raw usage/timing before consuming the next event.
                    save('event', dict(cohort=label, kind='measured', index=index, event_index=events-1,
                        at_monotonic_ns=now, token_increment=increment, **row))
                    if increment:
                        peer['token_progress'].append(dict(at_s=(now-start)/10**9,
                                                          completion_tokens=row['completion_tokens']))
                    if row['finish_reason'] is not None:
                        peer['finished_monotonic_ns'] = now
                    peer['last'] = row
                budget.remaining()
            finally:
                if hasattr(stream, 'close'): stream.close()
            need(all(p['last'] is not None and p['last']['finish_reason'] is not None
                     and p['last']['completion_tokens'] > 0 for p in peers), 'MISSING_FINISHED_PEER')
            for peer in peers:
                peer['ok'] = True
                peer['usage'] = dict(completion_tokens=peer['last']['completion_tokens'])
                peer['ttft_s'] = peer['token_progress'][0]['at_s']
                peer['ended_s'] = (peer['finished_monotonic_ns']-epoch)/10**9
                peer['wall_s'] = (peer['finished_monotonic_ns']-start)/10**9
            # Retain all HTTP outcomes before checking the performance window.
            measured = dict(cohort=label, kind='measured', batch_size=case['actual_M'], events=events,
                submitted_monotonic_ns=start, ended_monotonic_ns=clock(), peers=peers,
                ordinary_EOS=True, max_new_tokens=256, completed_HTTP_peers=True)
            rows.append(measured)
            try: measured['decode'] = window(peers)
            except RuntimeError: raise ProtocolError('INSUFFICIENT_COMMON_TOKEN_PROGRESS') from None
            need(measured['decode']['tokens'] > 0, 'NO_COMMON_WINDOW_TOKENS')
            idle()
    except BaseException as exc:
        errors.append(failure(exc))
    report = dict(schema='GLM53_WHOLE_NATIVE_TOKEN_TIMING_COLLECTION_V2',
        status='COMPLETE_REQUESTS_WITH_TOKEN_PROGRESS' if not errors else 'FAILED_OR_INCOMPLETE_REQUESTS',
        phase=requests['phase'], mode=requests['mode'], requests_sha256=sha(canonical(requests)),
        started_monotonic_ns=epoch, ended_monotonic_ns=clock(), shared_deadline_monotonic_ns=deadline_ns,
        rows=rows, errors=errors, submission_rids=len(submitted), durable_records=counters,
        no_request_retry=True, source_token_window_sha256=h.source_contract()['committed_token_window_reference']['sha256'],
        evidence_inventory={p.name:sha(p.read_bytes()) for p in sorted(evidence.iterdir())},
        phase_samples_quality_HIP_identity_PM4_or_performance_qualified=False,
        clock_scope='Controller monotonic clock; node phase windows require independently bound bracket mapping',
        timing_scope='Cumulative committed output usage; token blocks can contain multiple tokens; no chunk-rate substitution')
    write(out / 'session-timing.json', report)
    return report


class NativeHTTP:
    """Transport only; no retries, subprocesses, lease or service control."""
    def __init__(self, base): self.base = base.rstrip('/')

    def open(self, path, budget, payload=None):
        req = urllib.request.Request(self.base + path,
            data=None if payload is None else canonical(payload),
            headers={'Content-Type':'application/json'} if payload is not None else {})
        response = urllib.request.urlopen(req, timeout=budget.remaining())
        if response.status != 200:
            response.close(); raise ProtocolError('HTTP_STATUS')
        return response

    @staticmethod
    def timeout(response, budget):
        # urllib's socket remains the owned response's socket; update before read.
        response.fp.raw._sock.settimeout(budget.remaining())

    def get(self, path, budget):
        with self.open(path, budget) as response:
            self.timeout(response, budget); raw=response.read(MAX_JSON+1); budget.remaining()
            need(len(raw) <= MAX_JSON, 'HTTP_JSON_BOUND'); return decode(raw)

    def reset(self, budget):
        with self.open('/flush_cache', budget) as response:
            self.timeout(response, budget); raw=response.read(MAX_LINE+1); budget.remaining()
            need(len(raw) <= MAX_LINE, 'RESET_RESPONSE_BOUND'); return response.status, raw

    def post(self, payload, budget):
        if not payload['stream']:
            with self.open('/generate', budget, payload) as response:
                self.timeout(response, budget); raw=response.read(MAX_JSON+1); budget.remaining()
                need(len(raw) <= MAX_JSON, 'HTTP_JSON_BOUND'); return decode(raw)
        def events():
            total, lines, done = 0, 0, False
            with self.open('/generate', budget, payload) as response:
                while True:
                    self.timeout(response, budget); line=response.readline(MAX_LINE+1); budget.remaining()
                    total += len(line); lines += 1
                    need(len(line) <= MAX_LINE and total <= MAX_STREAM and lines <= MAX_EVENTS*4, 'SSE_BOUND')
                    if not line: break
                    if not line.startswith(b'data: '):
                        need(not line.strip() or line.startswith(b':'), 'UNKNOWN_SSE_LINE'); continue
                    raw=line[6:].strip()
                    if raw == b'[DONE]': done=True; break
                    need(bool(raw), 'EMPTY_SSE_DATA'); yield decode(raw)
            need(done, 'MISSING_NATIVE_STREAM_DONE')
        return events()


def plan():
    h.source_contract()
    return dict(schema='GLM53_WHOLE_TIMING_DRIVER_SOURCE_PLAN_V2', status='UNBOUND_SOURCE_ONLY_NOT_RUNNABLE',
        source_sha256=sha(Path(__file__).read_bytes()), shared_collection_seconds=MAX_SECONDS,
        phase_cadence=4, prefill_decode_interval=4, ordinary_EOS=True, max_new_tokens=256,
        cohort_order=list(h.LABELS), reset_per_cohort=1, sequential_warms_per_lane=10,
        native_batches_per_lane=4, measured_peers_per_lane=10, no_retry=True,
        continuous_token_usage='native /generate meta_info.completion_tokens (cumulative)',
        evidence='Exclusive fsynced intent before submit; exclusive per-event usage/timestamps and typed outcomes',
        absolute_deadline_reuse='One controller clock deadline shared across all OFF/ON/ON/OFF requests, resets and warms',
        observed_phase_samples_required_per_cohort_rank=2, phase_sample_coverage_is_separate=True,
        bindings=h.BINDINGS, no_live_GPU_network_lease_or_children=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',action='store_true')
    parser.add_argument('--requests',type=Path);parser.add_argument('--requests-sha256')
    parser.add_argument('--out',type=Path);parser.add_argument('--deadline-monotonic-ns',type=int)
    parser.add_argument('--base-url',default='http://strix-3:31041');args=parser.parse_args()
    if args.run:
        h.refuse_unbound()  # before source/output/HTTP; root-owned adapter still pending
        need(args.requests is not None and args.out is not None and args.deadline_monotonic_ns is not None,
             'ROOT_OWNED_TIMING_DRIVER_ARGUMENTS')
        raw=args.requests.read_bytes()
        need(len(raw)<=MAX_STREAM and sha(raw)==args.requests_sha256, 'REQUEST_DERIVATIVE_FILE_PIN')
        transport=NativeHTTP(args.base_url)
        report=collect(decode(raw),args.out,args.deadline_monotonic_ns,
            transport.post,transport.get,transport.reset)
        return int(bool(report['errors']))
    print(json.dumps(plan(),sort_keys=True,indent=2,allow_nan=False))
    return 0


if __name__ == '__main__': raise SystemExit(main())
