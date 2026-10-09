#!/usr/bin/env python3
"""Prospective root-reviewed parent: six fixed read-only metadata cases."""
import argparse
import hashlib
import importlib.util
import json
import os
import shlex
import signal
import sys
import time
from pathlib import Path
import schema


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    value = importlib.util.module_from_spec(spec); spec.loader.exec_module(value)
    return value


def verify(bundle, expected):
    raw = (bundle / 'manifest.json').read_bytes()
    if hashlib.sha256(raw).hexdigest() != expected:
        raise ValueError('Frozen parent manifest differs')
    for name, sha in json.loads(raw)['files'].items():
        path = Path(name)
        if path.is_absolute() or '..' in path.parts or hashlib.sha256((bundle / path).read_bytes()).hexdigest() != sha:
            raise ValueError('Frozen source inventory differs')
    return json.loads((bundle / 'plan.json').read_text())


def bootstrap(plan, bundle, manifest_sha, hostname, mode, out):
    payload = {'plan': plan, 'bundle': str(bundle), 'manifest_sha': manifest_sha,
               'hostname': hostname, 'mode': mode, 'out': str(out)}
    # Inline code is reviewed source, not a shell-generated environment dump.
    return 'CONFIG=' + repr(payload) + '\n' + '''import hashlib,json,os,pathlib,socket,sys
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def boot():return pathlib.Path('/proc/sys/kernel/random/boot_id').read_text().strip()
def atom(p,v):
 t=p.with_suffix(p.suffix+'.tmp')
 with t.open('x') as f:json.dump(v,f,sort_keys=True);f.write('\\n');f.flush();os.fsync(f.fileno())
 t.replace(p)
 fd=os.open(p.parent,os.O_DIRECTORY)
 try:os.fsync(fd)
 finally:os.close(fd)
def row():
 x=pathlib.Path('/proc/self/stat').read_text().rsplit(')',1)[1].split()
 return dict(pid=os.getpid(),state=x[0],ppid=int(x[1]),pgid=int(x[2]),session=int(x[3]),birth=int(x[19]))
out=pathlib.Path(CONFIG['out']);host=CONFIG['hostname'];mode=CONFIG['mode']
try:
 assert socket.gethostname()==host
 if (out/'recovery-stop').exists():
  print(json.dumps(dict(kind='bootstrap_refused_stop',hostname=host,mode=mode,status='STOP_REQUESTED')),flush=True);sys.exit(1)
 out.mkdir(parents=True)
 bundle=pathlib.Path(CONFIG['bundle']);raw=(bundle/'manifest.json').read_bytes()
 assert hashlib.sha256(raw).hexdigest()==CONFIG['manifest_sha']
 for name,wanted in json.loads(raw)['files'].items():
  p=pathlib.Path(name);assert not p.is_absolute() and '..' not in p.parts
  assert sha(bundle/p)==wanted
 plan=CONFIG['plan'];case=plan['helpers'][mode];helper=pathlib.Path(case['bundle'])
 if 'python_sha256' in plan:assert sha(pathlib.Path(plan['python']))==plan['python_sha256']
 raw=(helper/'manifest.json').read_bytes();assert hashlib.sha256(raw).hexdigest()==case['manifest_sha256']
 for name,wanted in json.loads(raw)['files'].items():
  p=pathlib.Path(name);assert not p.is_absolute() and '..' not in p.parts
  assert sha(helper/p)==wanted
 tools={}
 for name,pin in plan['tools'].items():
  resolved=pathlib.Path(pin['path']).resolve(strict=True);actual=sha(resolved)
  if actual!=pin['sha256']:
   atom(out/'pin-failure.json',dict(pin_class=name,expected_sha256=pin['sha256'],actual_sha256=actual))
   raise ValueError('Binary pin differs')
  tools[name]=dict(resolved=str(resolved),sha256=actual)
 context=dict(hostname=host,mode=mode,boot=boot(),tools=tools,manifest_sha256=CONFIG['manifest_sha'],
              helper_manifest_sha256=case['manifest_sha256'],helper_entry_sha256=sha(helper/case['entry']),
              node_guardian_source_sha256=sha(bundle/'src/node-parent.py'),source_binary_derivation_correspondence='UNASSESSED')
 atom(out/'bootstrap-context.json',context)
 atom(out/'bootstrap-owner.json',dict(row(),boot=context['boot'],manifest_sha256=CONFIG['manifest_sha']))
 if (out/'recovery-stop').exists():raise InterruptedError('Recovery stop before guardian exec')
 argv=[tools['setsid']['resolved'],'--wait',plan['python'],str(bundle/'src/node-parent.py'),'run',
       '--mode',mode,'--hostname',host,'--out',str(out),'--bundle',str(bundle),'--manifest-sha256',CONFIG['manifest_sha']]
 os.execv(argv[0],argv)
except BaseException as e:
 name=type(e).__name__;allowed={'AssertionError','ValueError','FileNotFoundError','PermissionError','OSError','InterruptedError','SystemExit'}
 if isinstance(e,SystemExit):raise
 print(json.dumps(dict(kind='bootstrap_refused',hostname=host,mode=mode,status='FAIL',error_type=name if name in allowed else 'UNKNOWN_ERROR_TYPE')),flush=True)
 sys.exit(1)
'''


def ssh_command(plan, code):
    return ['sudo', '-n', plan['python'], '-c', code]


def stop_gate(plan, bundle, manifest_sha, host, mode, remote):
    # Cleanup also verifies the frozen sources BEFORE importing node modules.
    # Tool mismatches must never prevent cleanup of our already owned children.
    payload = {'bundle': str(bundle), 'sha': manifest_sha, 'python': plan['python'],
               'host': host, 'mode': mode, 'out': str(remote)}
    return 'CONFIG=' + repr(payload) + '\n' + '''import hashlib,json,os,pathlib,sys
try:
 b=pathlib.Path(CONFIG['bundle']);raw=(b/'manifest.json').read_bytes()
 assert hashlib.sha256(raw).hexdigest()==CONFIG['sha']
 for name,wanted in json.loads(raw)['files'].items():
  p=pathlib.Path(name);assert not p.is_absolute() and '..' not in p.parts
  assert hashlib.sha256((b/p).read_bytes()).hexdigest()==wanted
 os.execv(CONFIG['python'],[CONFIG['python'],str(b/'src/node-parent.py'),'stop','--mode',CONFIG['mode'],
   '--hostname',CONFIG['host'],'--out',CONFIG['out'],'--bundle',CONFIG['bundle'],'--manifest-sha256',CONFIG['sha']])
except BaseException as e:
 if isinstance(e,SystemExit):raise
 allowed={'AssertionError','FileNotFoundError','PermissionError','OSError','ValueError'}
 print(json.dumps(dict(kind='node_cleanup',hostname=CONFIG['host'],mode=CONFIG['mode'],status='FAIL',
   error_type=type(e).__name__ if type(e).__name__ in allowed else 'UNKNOWN_ERROR_TYPE')),flush=True)
 sys.exit(1)
'''


def run_ssh(plan, hostname, argv, out, name, seconds, support, ownership):
    records = []
    def receive(raw):
        safe = schema.wire(raw)
        with (out / (name + '-wire.jsonl')).open('a') as stream:
            stream.write(json.dumps(safe, sort_keys=True) + '\n'); stream.flush(); os.fsync(stream.fileno())
        if safe.get('kind') != 'redacted':
            records.append(safe)
    command = [*plan['ssh'], hostname, shlex.join(argv)]
    child = support.Owned(command, {'PATH': '/run/current-system/sw/bin', 'LC_ALL': 'C'},
                          out, name, ownership, receive)
    try:
        deadline = time.monotonic() + seconds
        while (code := child.peek()) is None:
            if time.monotonic() >= deadline:
                raise TimeoutError('Owned SSH deadline')
            time.sleep(.025)
        for thread in child.threads:
            thread.join(timeout=.2)
        if code != 0:
            raise RuntimeError('Owned SSH failed')
        return records
    finally:
        child.close()


def case(plan, bundle, manifest_sha, host, mode, out, support, ownership):
    remote = Path(plan['node_out']) / host / mode
    result = {'hostname': host, 'mode': mode, 'status': 'FAIL'}
    try:
        code = bootstrap(plan, bundle, manifest_sha, host, mode, remote)
        frames = run_ssh(plan, host, ssh_command(plan, code), out, host + '-' + mode + '-run', 120, support, ownership)
        frames = [f for f in frames if f['kind'] == 'node_result' and f.get('hostname') == host and f.get('mode') == mode]
        if len(frames) != 1 or frames[0]['status'] != 'PASS':
            raise ValueError('Typed node result missing or failed')
        result['data'] = frames[0]
        result['status'] = 'PASS'
    except BaseException as exc:
        result['error_type'] = schema.error(exc)
    finally:
        # Independent stop is attempted after partial bootstrap, failed SSH,
        # helper timeout or success. It has its own owned SSH process.
        saved = {s: signal.signal(s, signal.SIG_IGN) for s in (signal.SIGTERM, signal.SIGINT)}
        try:
            stop_argv = ssh_command(plan, stop_gate(plan, bundle, manifest_sha, host, mode, remote))
            frames = run_ssh(plan, host, stop_argv, out, host + '-' + mode + '-stop', 65, support, ownership)
            cleanups = [f for f in frames if f['kind'] == 'node_cleanup' and f.get('hostname') == host and f.get('mode') == mode]
            if len(cleanups) != 1 or cleanups[0]['status'] != 'PASS' or cleanups[0]['remaining_owned_descendants']:
                raise ValueError('Independent cleanup not proven')
            result['cleanup'] = cleanups[0]
        except BaseException as exc:
            result['status'] = 'FAIL'; result['cleanup_error_type'] = schema.error(exc)
        finally:
            for s, handler in saved.items():
                signal.signal(s, handler)
    support.durable(out / (host + '-' + mode + '-result.json'), result)
    return result


def main():
    class QuietParser(argparse.ArgumentParser):
        def error(self, message):
            raise ValueError('Invalid fixed CLI shape')
    p = QuietParser(description=__doc__)
    p.add_argument('--bundle', required=True, type=Path)
    p.add_argument('--manifest-sha256', required=True)
    args = p.parse_args()
    plan = verify(args.bundle, args.manifest_sha256)
    out = Path(plan['out']); out.mkdir()
    support = load('metadata_parent_support', args.bundle / 'src/owned-query.py')
    ownership = load('metadata_parent_ownership', args.bundle / 'src/owned-process.py')
    ownership.enable_subreaper(); ownership.diagnostic_known = {}
    support.durable(out / 'controller-owner.json', dict(ownership.process(os.getpid()),
        manifest_sha256=args.manifest_sha256, boot=support.boot_id(),
        parent_source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        python_sha256=plan['python_sha256'], no_campaign_lease_required=True,
        purpose='fixed read-only metadata, no API/GPU/services'))
    results = []
    status = 'FAIL'
    cancelled = [False]
    def interrupt(signum, frame):
        cancelled[0] = True
        raise InterruptedError('Owned metadata parent interrupted')
    for s in (signal.SIGTERM, signal.SIGINT):
        signal.signal(s, interrupt)
    try:
        for mode, hosts in (('service', ('strix-1', 'strix-2', 'strix-3', 'strix-4')),
                            ('watchdog', ('strix-1', 'strix-4'))):
            for host in hosts:
                results.append(case(plan, args.bundle, args.manifest_sha256, host, mode, out, support, ownership))
                if cancelled[0]:
                    break
            if cancelled[0]:
                break
        status = 'PASS' if len(results) == 6 and all(r['status'] == 'PASS' for r in results) else 'FAIL'
    except BaseException as exc:
        support.durable(out / 'parent-error.json', {'error_type': schema.error(exc)})
    finally:
        for s in (signal.SIGTERM, signal.SIGINT):
            signal.signal(s, signal.SIG_IGN)
        try:
            support.durable(out / 'all-local-owned-cleanup.json', support.aggregate_cleanup(ownership))
        except BaseException:
            status = 'FAIL'
        support.durable(out / 'result.json', {'status': status, 'cases': results,
            'read_only': True, 'API_GPU_services': False, 'source_binary_derivation_correspondence': 'UNASSESSED'})
    print(json.dumps({'status': status, 'cases': len(results), 'read_only': True}, sort_keys=True))
    return 0 if status == 'PASS' else 1


if __name__ == '__main__':
    try:
        code = main()
    except BaseException as exc:
        if isinstance(exc, SystemExit):
            raise
        print(json.dumps({'status': 'FAIL', 'error_type': schema.error(exc)}, sort_keys=True))
        code = 1
    raise SystemExit(code)
