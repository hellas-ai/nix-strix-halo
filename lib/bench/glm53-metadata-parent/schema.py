"""Strict node/local wire schemas. Unknown content becomes hashes only."""
import hashlib
import json
import re

ERRORS = {'AssertionError', 'ValueError', 'RuntimeError', 'TimeoutError',
          'InterruptedError', 'FileNotFoundError', 'PermissionError', 'OSError',
          'ProcessLookupError', 'CalledProcessError', 'TimeoutExpired',
          'ImportError', 'ModuleNotFoundError', 'UnicodeDecodeError', 'KeyError', 'TypeError'}


def hashed(raw):
    return {'kind': 'redacted', 'bytes': len(raw), 'sha256': hashlib.sha256(raw).hexdigest()}


def error(error):
    name = type(error).__name__
    return name if name in ERRORS else 'UNKNOWN_ERROR_TYPE'


def integer(value, maximum=(1 << 64) - 1):
    assert type(value) is int and 0 <= value <= maximum
    return value


def identity(row):
    assert set(row) <= {'pid', 'state', 'ppid', 'pgid', 'session', 'birth'}
    for name in ('pid', 'birth', 'pgid', 'session', 'ppid'):
        if name in row:
            integer(row[name])
    assert row['state'] in ('R', 'S', 'D', 'Z', 'T', 't', 'X', 'x', 'K', 'W', 'P', 'I')
    return dict(row)


def validate(value):
    """Validate against fixed keys/enums; every unrecognized leaf is refused."""
    enums = {
        'status': {'PASS', 'FAIL', 'NOT_RUNNING', 'UNPROVABLE', 'STABLE_DURING_INSPECTION',
                   'INVALIDATED_BY_NEW_BOOT', 'NOT_STARTED', 'STOP_REQUESTED'},
        'kind': {'current_service_snapshot', 'current_manager_watchdog_settings',
                 'node_result', 'node_cleanup', 'bootstrap_refused', 'bootstrap_refused_stop'},
        'mode': {'service', 'watchdog', 'inspect-watchdog'},
        'hostname': {'strix-1', 'strix-2', 'strix-3', 'strix-4', 'UNKNOWN'},
        'unit': {'glm53-serve.service'},
        'ActiveState': {'active', 'reloading', 'inactive', 'failed', 'activating', 'deactivating', 'maintenance', 'refreshing'},
        'SubState': {'dead', 'condition', 'start-pre', 'start', 'start-post', 'running', 'exited',
                     'refresh-extensions', 'refresh-credentials', 'reload', 'reload-signal', 'reload-notify',
                     'reload-post', 'stop', 'stop-watchdog', 'stop-sigterm', 'stop-sigkill', 'stop-post',
                     'final-watchdog', 'final-sigterm', 'final-sigkill', 'failed', 'dead-before-auto-restart',
                     'failed-before-auto-restart', 'dead-resources-pinned', 'auto-restart', 'auto-restart-queued', 'cleaning', 'mounting'},
        'property': {'RuntimeWatchdogUSec', 'RebootWatchdogUSec'},
        'anchor_reservation_claim': {'NOT_ASSERTED'},
        'scope': {'aggregate prior birth identities and this controllers adopted children'},
    }
    bools = {'same_boot', 'current_setting_only', 'hardware_programmed_timeout_or_old_reboot_value_proven',
             'production_API_health_proven', 'service_properties_unchanged', 'loaded_before', 'loaded_after',
             'exists', 'request_success_or_cause_proven', 'exact_boot_birth_only', 'model_signals',
             'leader_reserved_until_cleanup', 'no_raw_storage_or_transport', 'previous_boot_receipts_ignored'}
    ints = {'MainPID', 'NRestarts', 'RuntimeWatchdogUSec', 'RebootWatchdogUSec', 'pid', 'birth',
            'pgid', 'session', 'ppid', 'child_exit', 'monotonic_ns'}
    nests = {'inspection', 'snapshot', 'before', 'after', 'main_identity', 'dropins', 'files', 'runtime_50_99',
             'errors', 'values_usec', 'data', 'cleanup', 'remaining_owned_descendants', 'identities'}
    boots = {'boot_before', 'boot_after', 'boot', 'current_boot'}
    def walk(item, key=None):
        if key in enums:
            assert type(item) is str and item in enums[key]
        elif key in bools:
            assert type(item) is bool
        elif key in ints:
            if key in ('birth', 'child_exit') and item is None:
                return
            if key == 'child_exit':
                assert type(item) is int and -255 <= item <= 255
            else:
                integer(item)
        elif key in boots:
            assert type(item) is str and re.fullmatch(r'[0-9a-f]{8}(-[0-9a-f]{4}){3}-[0-9a-f]{12}', item)
        elif key in ('error_type', 'cleanup_error_type'):
            assert type(item) is str and (item in ERRORS or item == 'UNKNOWN_ERROR_TYPE')
        elif key == 'sha256':
            assert type(item) is str and re.fullmatch('[0-9a-f]{64}', item)
        elif key in ('path', 'DropInPaths'):
            paths = item if isinstance(item, list) else [item]
            assert len(paths) <= 64
            for path in paths:
                assert type(path) is str and re.fullmatch(r'/(run|etc|usr)/(systemd|lib/systemd|local/lib/systemd)/[A-Za-z0-9._-]+/glm53-serve\.service\.d/[A-Za-z0-9][A-Za-z0-9._-]{0,250}\.conf', path)
        elif key == 'state':
            assert item in ('R', 'S', 'D', 'Z', 'T', 't', 'X', 'x', 'K', 'W', 'P', 'I')
        elif key is None or key in nests:
            if isinstance(item, dict):
                for name, child in item.items():
                    walk(child, name)
            else:
                assert isinstance(item, list) and len(item) <= 128
                for child in item:
                    walk(child)
        else:
            raise ValueError('Unknown output field')
    walk(value)
    return value


def wire(raw):
    try:
        value = json.loads(raw)
        assert isinstance(value, dict) and value.get('kind') in ('node_result', 'node_cleanup', 'bootstrap_refused', 'bootstrap_refused_stop')
        validate(value)
        assert {'kind', 'hostname', 'mode', 'status'} <= set(value)
        if value['status'] == 'PASS' and value['kind'] == 'node_result':
            assert {'data', 'cleanup', 'child_exit', 'boot_after'} <= set(value)
            assert value['data'].get('status') == 'PASS' and value['child_exit'] == 0
            assert value['cleanup'].get('status') == 'PASS' and value['cleanup'].get('remaining_owned_descendants') == []
        if value['status'] == 'PASS' and value['kind'] == 'node_cleanup':
            assert {'current_boot', 'remaining_owned_descendants', 'exact_boot_birth_only', 'model_signals', 'previous_boot_receipts_ignored'} <= set(value)
            assert value['remaining_owned_descendants'] == [] and value['exact_boot_birth_only'] is True and value['model_signals'] is False
        return value
    except (AssertionError, ValueError, TypeError, KeyError):
        return hashed(raw)
