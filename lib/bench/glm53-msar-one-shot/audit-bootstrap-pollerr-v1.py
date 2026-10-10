#!/usr/bin/env python3
"""Local saved-evidence attribution; never imports or executes a live parent."""
import argparse
import hashlib
import json
from pathlib import Path

HOSTS = ('strix-3', 'strix-4', 'strix-2', 'strix-1')
G = Path('/mnt/Home/src/nixos-config/artifacts/glm53-campaign')
SOURCE = Path('/nix/store/ipfjfbhlpa730gp1g040mfqsx8fwvmw3-source/src/core/bootstrap/socket.cc')
SOURCE_SHA = '0cd7aa43f7d888ff6f52ad0a739e7ad17b72522eedaa9682e560a0e844784dcd'

def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()

def audit(g):
    original = g / 'runs/codex-msar-tcp-bootstrap-v2'
    recovered = g / 'runs/codex-msar-tcp-bootstrap-recovery-readonly-v1'
    inputs = {}
    def read(p):
        inputs[str(p.relative_to(g))] = sha(p)
        return json.loads(p.read_text())
    parent = read(original / 'parent-result.json')
    assert parent['status'] == 'FAILED_CPU_BOOTSTRAP_COMPONENT' and parent['results'] == []
    assert parent['failures'] == [{'phase': 'component', 'type': 'AssertionError',
        'sha256': hashlib.sha256(b'RANK_LAUNCHER_EXIT').hexdigest()}]
    assert all(parent['checks'][k] is True for k in ('exact42_stop', 'local_owned_zero',
        'remote_owned_zero', 'strict_seven_idle', 'unchanged_four_pid_birth_boot_dropins'))
    assert parent['checks']['cpu_bootstrap_payloads_and_phases'] is False
    listener = read(original / 'listener-precheck.json')
    assert listener['observation']['ports'] == [{'listening': False, 'port': 58621},
        {'listening': False, 'port': 58622}]
    recovery = read(recovered / 'result.json')
    assert recovery['failures'] == [] and recovery['read_only'] is True
    assert recovery['original_failure_unchanged'] is True
    ranks = []
    for rank, host in enumerate(HOSTS):
        report = read(recovered / (host + '-recovery.json'))
        evidence = recovered / ('bootstrap-' + host + '-evidence')
        # Bind every fetched file to the original read-only transport receipt.
        for name, pin in report['saved'].items():
            p = evidence / name
            assert p.stat().st_size == pin['bytes'] and sha(p) == pin['sha256']
            inputs[str(p.relative_to(g))] = pin['sha256']
        plan = read(evidence / 'plan.json')
        assert sha(original / ('bootstrap-' + host) / 'plan.json') == report['plan_sha256']
        assert sha(evidence / 'plan.json') == report['plan_sha256']
        assert plan['rank'] == rank and plan['boot'] == report['boot']
        assert plan['files'] == report['staged_file_pins']
        remote = read(evidence / 'remote-result.json')
        launcher = read(evidence / 'launcher-result.json')
        rows = [json.loads(x) for x in (evidence / 'numeric.jsonl').read_text().splitlines()]
        assert rows == remote['records'] and remote['rank'] == rank
        assert remote['boot'] == plan['boot'] and remote['plan_sha256'] == report['plan_sha256']
        for name in ('native-cleanup.json', 'guardian-cleanup.json'):
            cert = read(evidence / name)
            assert cert['status'] == 'PASS' and cert['remaining_owned_descendants'] == []
        for result in (remote, launcher):
            assert result['cleanup']['status'] == 'PASS'
            assert result['cleanup']['remaining_owned_descendants'] == []
        first = dict(event='step', rank=rank, seq=0, instance=0, phase=1,
            peer=-1, edge=0, error_class=0, error_code=0, literal=0)
        assert rows[0] == first
        if rank:
            assert remote['exit'] == 2 and launcher['exit'] == 1
            assert len(rows) == 3
            assert rows[1] == dict(event='poll', rank=rank, seq=1, instance=0,
                phase=1, peer=-1, fd=5, rc=1, events=4, revents=8, errno=0)
            assert rows[2] == dict(event='step', rank=rank, seq=2, instance=0,
                phase=1, peer=-1, edge=2, error_class=1, error_code=1, literal=1)
            assert remote['failure'] == {'type': 'AssertionError',
                'sha256': hashlib.sha256(b'NATIVE_RANK_EXIT').hexdigest()}
            observed = 'POLLERR_ONLY_THEN_LIBRARY_INTERNAL_ERROR'
        else:
            assert rows == [first] and remote['exit'] is None
            assert remote['failure']['type'] == launcher['failure']['type'] == 'InterruptedError'
            observed = 'INITIALIZATION_ENTER_THEN_OWNED_CLEANUP'
        qos = report['qos']['cx5fabric0']
        assert qos['numeric_dscp26_priority3'] is True and qos['priority3'] == 'on'
        assert report['timer']['properties']['ActiveState'] == 'active'
        ranks.append({'rank': rank, 'host': host, 'observed': observed,
            'native_exit': remote['exit'], 'rows': len(rows), 'all_saved_cleanup_zero': True})
    assert sha(SOURCE) == SOURCE_SHA
    body = SOURCE.read_text().split('void Socket::pollConnect() {', 1)[1].split(
        '\nvoid Socket::finalizeConnect()', 1)[0]
    assert body.index('pfd.revents & POLLOUT') < body.index('getsockopt(fd_, SOL_SOCKET, SO_ERROR')
    assert 'ret == ECONNREFUSED || ret == ETIMEDOUT' in body
    return {'schema': 'GLM53_CPU_BOOTSTRAP_POLLERR_ATTRIBUTION_V1',
        'status': 'PASS_SAVED_FAILURE_ATTRIBUTION', 'original_arm_status': parent['status'],
        'source': {'path': str(SOURCE), 'sha256': SOURCE_SHA, 'method': 'Socket::pollConnect',
            'early_error_lines': [677, 680], 'so_error_read_lines': [681, 683]},
        'ranks': ranks, 'inputs': inputs,
        'established': 'POLLERR-only connect completion throws before SO_ERROR and existing retry policy',
        'so_error': 'UNOBSERVED', 'initiating_async_error_cause': 'UNASSIGNED',
        'poll_record_errno_scope': 'zero is emitted for nonnegative poll return; it is not SO_ERROR',
        'GPU_RDMA_correctness': 'UNASSESSED', 'live_actions': False,
        'audit_source_sha256': sha(Path(__file__))}

if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--campaign', type=Path, default=G)
    p.add_argument('--out', type=Path)
    a = p.parse_args(); result = audit(a.campaign)
    text = json.dumps(result, sort_keys=True, indent=2) + '\n'
    if a.out:
        with a.out.open('x') as f: f.write(text)
    else: print(text, end='')
