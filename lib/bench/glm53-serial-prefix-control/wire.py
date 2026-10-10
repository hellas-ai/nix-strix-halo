"""Strict query frames. Unknown bytes are hashed before disk or SSH transport."""
import hashlib
import json
import re

HOSTS = ('strix-1', 'strix-2', 'strix-3', 'strix-4')
SHA = re.compile(r'[0-9a-f]{64}\Z')
BOOT = re.compile(r'[0-9a-f]{8}(-[0-9a-f]{4}){3}-[0-9a-f]{12}\Z')
IDLE_KEYS = ('num_running_reqs', 'num_waiting_reqs', 'num_waiting_uncached_tokens',
    'num_used_tokens', 'num_total_tokens', 'num_active_tokens', 'num_prealloc_ready_tokens')


def check(value):
    if not value:
        raise ValueError('INVALID_TYPED_QUERY_FRAME')


def hashed(raw):
    return {'kind': 'redacted', 'bytes': len(raw), 'sha256': hashlib.sha256(raw).hexdigest()}


def identity(row):
    check(type(row) is dict and set(row) == {'pid', 'state', 'ppid', 'pgid', 'session', 'birth', 'boot'})
    check(all(type(row[k]) is int and row[k] >= (0 if k == 'ppid' else 1)
              for k in ('pid', 'ppid', 'pgid', 'session', 'birth')) and row['pid'] > 1)
    check(type(row['state']) is str and re.fullmatch('[A-ZIt]', row['state']))
    check(type(row['boot']) is str and BOOT.fullmatch(row['boot']))
    return row


def idle(value):
    rows = value.get('loads')
    check(type(rows) is list and 0 < len(rows) <= 4)
    check(all(type(r) is dict and all(type(r.get(k)) is int and r[k] >= 0 for k in IDLE_KEYS) for r in rows))
    # Exclude every unapproved response key before saving even a failed idle gate.
    return {'loads': [{k: r[k] for k in IDLE_KEYS} for r in rows]}


def project(kind, value, context, checker=None):
    check(type(value) is dict)
    if kind == 'snapshot':
        check(set(value) == {'pid', 'birth', 'boot', 'dropins'})
        check(all(type(value[k]) is int and value[k] > 1 for k in ('pid', 'birth')))
        check(type(value['boot']) is str and BOOT.fullmatch(value['boot']))
        check(type(value['dropins']) is list and len(value['dropins']) < 32)
        for p in value['dropins']:
            check(set(p) == {'path', 'sha256'} and type(p['path']) is str
                and re.fullmatch('/run/systemd/system/glm53-serve[.]service[.]d/[A-Za-z0-9_.-]+', p['path'])
                and p['path'].split('/')[-1] != '99-glm53.conf' and SHA.fullmatch(p['sha256']))
        return value
    if kind == 'configuration':
        check(set(value) == {'rank', 'pid', 'birth', 'hostname', 'environment_matches', 'matched_keys'})
        check(value['hostname'] == context['host'] and value['rank'] == context['rank'])
        check(all(type(value[k]) is int and value[k] > 1 for k in ('pid', 'birth')))
        check(value['environment_matches'] is True and value['matched_keys'] == sorted(context['expected']))
        return value
    if kind == 'mapping':
        keys = {'private_execstart', 'frozen_guards_match', 'runtime_mapping_matches', 'pm4',
                'shadow_min_m', 'war_flags', 'war_source_sha256', 'scope'}
        check(set(value) == keys and all(value[k] is True for k in
              ('private_execstart', 'frozen_guards_match', 'runtime_mapping_matches')))
        check(value['pm4'] == '1' and value['shadow_min_m'] == '16')
        check(value['war_source_sha256'] == context['war_source_sha256'])
        flags = value['war_flags']
        check(set(flags) == {'SGLANG_ENABLE_WAR_BARRIER', 'SGLANG_FORCE_COARSE_WAR_BARRIER'})
        check(all(v == {'present': False, 'explicit': None, 'default': False, 'effective_on_hip': False}
                  for v in flags.values()))
        return {k: value[k] for k in keys - {'scope'}}
    if kind == 'flags':
        check(set(value) == {'flags', 'source_sha256', 'raw_scope', 'scope'})
        check(value['source_sha256'] == context['reference_source_sha256'])
        check(value['flags'] == context['required_source_readbacks'])
        return {k: value[k] for k in ('flags', 'source_sha256')}
    if kind == 'sources':
        check(value == {'source_pins_match': True, 'runtime': context['runtime'],
                        'hostname': context['host'], 'boot': context['boot']})
        return value
    if kind == 'trace':
        if set(value) == {'trace_archive'}:
            v = value['trace_archive']
            check(set(v) == {'path', 'sha256', 'records', 'bytes', 'rank', 'final_chain_sha256'})
            check(v['path'] == context['archive_path'] and SHA.fullmatch(v['sha256'])
                and type(v['records']) is int and 0 < v['records'] <= 20000
                and type(v['bytes']) is int and 0 < v['bytes'] <= 128 * 1024 * 1024
                and v['rank'] == context['rank'] and SHA.fullmatch(v['final_chain_sha256']))
            return value
        if set(value) == {'trace_summary'}:
            v = value['trace_summary']
            check(set(v) == {'records', 'rank', 'final_chain_sha256'})
            check(type(v['records']) is int and 0 < v['records'] <= 20000
                  and v['rank'] == context['rank'] and SHA.fullmatch(v['final_chain_sha256']))
            return value
        check(set(value) == {'trace_record'} and checker is not None)
        r = value['trace_record']; check(type(r) is dict and r.get('kind') in checker.FIELDS)
        extras = {'source_event', 'slot_logical', 'slot_physical'} if r['kind'] == 'match' and r.get('depth', 0) else set()
        check(set(r) == checker.COMMON | checker.FIELDS[r['kind']] | extras)
        check(type(r.get('rank')) is int and r['rank'] == context['rank'])
        # The completed-chain checker runs on the node before any record is
        # emitted. This independent transport gate excludes arbitrary strings
        # and keys, including from a forged journal line or modified query.
        def scalar(v):
            if type(v) is dict:
                check(set(v) <= checker.PEER | {'mamba_cow_src_indices', 'mamba_cow_dst_indices', 'mamba_clear_indices'})
                for x in v.values(): scalar(x)
            elif type(v) is list:
                check(len(v) <= 32)
                for x in v: scalar(x)
            elif type(v) is str:
                check(SHA.fullmatch(v) or v in (*checker.FIELDS, 'EXTEND', 'DECODE', 'eager', 'prefill_graph', 'decode_graph'))
            else:
                check(v is None or type(v) in (bool, int))
        for key, v in r.items():
            scalar(v)
        return value
    raise ValueError('UNAPPROVED_QUERY_KIND')


def frame(raw, kind, context, checker=None):
    try:
        check(len(raw) <= 65536 and raw.endswith(b'\n'))
        value = json.loads(raw, parse_constant=lambda _: (_ for _ in ()).throw(ValueError('NONFINITE')))
        return project(kind, value, context, checker)
    except Exception:
        return hashed(raw)
