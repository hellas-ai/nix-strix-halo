"""Source-only outer lifecycle contract; no concrete transport/live entrypoint.

The finalized adapter must use the reviewed frozen bridge guards and gated
owned-process runner. This module cannot supply or infer runtime/schema pins.
"""
import hashlib
import json
from pathlib import Path

HOSTS = {'strix-1', 'strix-2', 'strix-3', 'strix-4'}


def check(value, code):
    if not value:
        raise ValueError(code)


def typed_failure(phase, error):
    return {'phase': phase, 'error_type': type(error).__name__,
            'error_sha256': hashlib.sha256(str(error).encode()).hexdigest()}


def snapshot(value):
    check(set(value) == HOSTS, 'ALL_FOUR_SNAPSHOTS_REQUIRED')
    for row in value.values():
        check(type(row['active']) is bool and row['active'] is True, 'PRODUCTION_NOT_ACTIVE')
        check(type(row['pid']) is int and row['pid'] > 1 and type(row['birth']) is int and row['birth'] > 0,
              'PRODUCTION_IDENTITY')
        check(type(row['boot']) is str and len(row['boot']) == 36, 'BOOT_TYPE')
        check(type(row['dropins']) is list and all(set(p) == {'path', 'sha256'}
              and p['path'] != '/run/systemd/system/glm53-serve.service.d/99-glm53.conf'
              for p in row['dropins']), 'EXPERIMENT_OVERRIDE_REMAINS')
    return value


def run(plan, adapter, out, collection, numeric, geometry):
    """Prospective call order behind the root-reviewed immutable adapter.

    Each callback must retain gated durable PID/birth receipts, WNOWAIT leader
    reservation, descendant cleanup on success/failure, node-side redaction,
    and its finite bound. collect_under_owned600 runs the collection core in
    an owned600-second child; it does not restart that deadline per phase.
    collect_filtered_trace_records returns only finalized strict trace fields.
    No raw stdout/journal/server-info may be returned or persisted here.
    """
    driver = collection
    adapter.assert_reviewed_exclusive_binding(driver.digest(plan))
    out = Path(out)
    check(not out.exists() and not out.is_symlink() and not any(p.is_symlink() for p in out.parents), 'OUTPUT_NOT_FRESH')
    out.mkdir(parents=True, exist_ok=False)
    driver.fresh(out / 'source-plan.json', plan)
    failures, after, before, launch_attempted, assessment = [], None, None, False, None
    source_before = None
    try:
        source_before = adapter.source_attestation()
        adapter.strict_idle(30)
        before = snapshot(adapter.snapshot_all(120))
        # Must be set before partial installation/start can fail. Root's
        # reviewed adapter is responsible for independent remove/ready.
        launch_attempted = True
        adapter.install_and_start(720)
        configuration = adapter.matched_configuration(120)
        adapter.collect_under_owned600(plan, out / 'collection', 600)
        final = adapter.matched_configuration(120)
        check(final == configuration, 'LOADED_SOURCE_CONFIG_OR_SCHEDULER_CHANGED')
        records = adapter.collect_filtered_trace_records(120)
        driver.validate_saved_traces(out / 'collection')
        seal = driver.read(out / 'collection/ordinary-ID-seal.json')
        geometry_result = geometry(records, plan, seal['ordinary_ids'])
        check(geometry_result['status'] == 'PASS_STRICT_SERIAL_GEOMETRY_COHORT', 'INVALID_GEOMETRY')
        numeric_result = adapter.assess_under_owned180(out / 'collection', numeric, 180)
        assessment = {'geometry': geometry_result, 'numeric': numeric_result,
            'scope': 'Three serial prefixes with observed token/shape/checkpoint/lifecycle metadata only'}
        driver.fresh(out / 'assessment.json', assessment)
    except Exception as error:
        failures.append(typed_failure('collection-or-assessment', error))
    finally:
        # Independent attempts: a failed journal/source/cleanup or remove
        # cannot bypass production readiness, chat, idle or all-four snapshots.
        operations = []
        if hasattr(adapter, 'close_owned_queries'):
            operations.append(('pending-remote-query-cleanup', adapter.close_owned_queries))
        if launch_attempted:
            operations += [('remove', lambda: adapter.remove(360)), ('ready', lambda: adapter.ready(600))]
        operations += [('exact-chat42', lambda: check(adapter.production_chat(600) == '42', 'EXACT_CHAT42')),
                       ('strict-idle', lambda: adapter.strict_idle(30))]
        for phase, operation in operations:
            try:
                operation()
            except Exception as error:
                failures.append(typed_failure(phase, error))
        try:
            after = snapshot(adapter.snapshot_all(120))
            check(before is not None and all(after[h]['boot'] == before[h]['boot']
                  and after[h]['dropins'] == before[h]['dropins'] for h in HOSTS), 'BOOTS_OR_BENIGN_DROPINS_CHANGED')
        except Exception as error:
            failures.append(typed_failure('four-production-snapshots', error))
        try:
            check(adapter.source_attestation() == source_before and source_before is not None, 'SOURCE_ATTESTATION_CHANGED')
        except Exception as error:
            failures.append(typed_failure('source-after', error))
        try:
            check(adapter.owned_cleanup_zero() is True, 'OWNED_CLEANUP_NOT_ZERO')
        except Exception as error:
            failures.append(typed_failure('owned-cleanup', error))
    structural = assessment is not None and not failures
    numeric_pass = structural and assessment['numeric']['status'] == 'PASS_SERIAL_NUMERIC_COHORT'
    result = {'status': 'COMPLETE_SERIAL_COHORT' if structural else 'INVALID_SERIAL_CONTROL',
        'numeric_cohort_status': None if assessment is None else assessment['numeric']['status'],
        'qualified_completed_control': structural, 'numeric_cohort_pass': numeric_pass,
        'launch_attempted': launch_attempted, 'failures': failures,
        'restoration_checks_attempted_independently': True, 'scope': 'Observed metadata and fixed serial numerical cohort',
        'state_contents_attested': False, 'physical_remapping_attested': False,
        'per_layer_dispatch_attested': False, 'C4_qualified': False, 'NEXTN_qualified': False,
        'sampling_law_pass': False, 'model_quality_pass': False, 'fleet_exclusive': False}
    driver.fresh(out / 'parent-result.json', result)
    return result
