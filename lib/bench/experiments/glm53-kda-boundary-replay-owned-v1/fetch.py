#!/usr/bin/env python3
"""Bounded explicit saved-file snapshot; no model/native/SSH operations."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import time

CONTROL=('failure.json','subreaper.json','gpu.json','progress.json','progress.jsonl',
         'guardian-error.json','remote-result.json','fixture-owner.json','guardian-owner.json')
RAW_MAX=137822208
PACKED_RAW_MAX=256*1024**2
REPORT_MAX=32*1024**2
TOTAL_MAX=4*RAW_MAX+5*REPORT_MAX+8*1024**2


def need(value,code):
    if not value:raise ValueError(code)


def plain(path):
    p=Path(path);need('..' not in p.parts and not any(a.is_symlink() for a in (p,*p.parents)),'NO_SYMLINK_OR_PARENT_ESCAPE');return p.resolve()


def digest(path):
    d=hashlib.sha256()
    with path.open('rb') as f:
        for raw in iter(lambda:f.read(1024**2),b''):d.update(raw)
    return d.hexdigest()


def identity(path):
    row=path.stat();return [row.st_dev,row.st_ino,row.st_size,row.st_mtime_ns]


def fresh_json(path,value):
    with path.open('x') as f:json.dump(value,f,sort_keys=True,allow_nan=False);f.write('\n');f.flush();os.fsync(f.fileno())


def relative(name):
    allowed=set(CONTROL)|{'fixture.log'}|{f'rank-{r}/{name}' for r in range(4) for name in ('replay.bin','report.json')}
    need(name in allowed,'FETCH_PATH_NOT_WHITELISTED');return name


def raw_bounds(raw_max):
    need(type(raw_max) is int and raw_max in (RAW_MAX,PACKED_RAW_MAX),'FETCH_EXPLICIT_RAW_BOUND')
    return raw_max,4*raw_max+5*REPORT_MAX+8*1024**2


def validate(manifest,*,raw_max=RAW_MAX):
    raw_max,total_max=raw_bounds(raw_max)
    need(set(manifest)=={'schema','files','total_bytes','source_stable_during_snapshot','partial_allowed','unknown_files_not_transferred'}
         and manifest['schema']=='GLM53_KDA_REPLAY_FETCH_V1' and manifest['source_stable_during_snapshot'] is True
         and manifest['partial_allowed'] is True and manifest['unknown_files_not_transferred'] is True,'FETCH_SCHEMA')
    total=0
    for name,row in manifest['files'].items():
        relative(name);need(set(row)=={'bytes','sha256','source_identity','redacted_unknown_lines'}
                            and type(row['bytes']) is int and 0<=row['bytes']<= (raw_max if name.endswith('replay.bin') else REPORT_MAX), 'FETCH_FILE_BOUND')
        need(isinstance(row['sha256'],str) and len(row['sha256'])==64 and all(c in '0123456789abcdef' for c in row['sha256']), 'FETCH_HASH')
        need(isinstance(row['source_identity'],list) and len(row['source_identity'])==4
             and all(type(v) is int and v>=0 for v in row['source_identity']) and row['source_identity'][1]>0,'FETCH_SOURCE_IDENTITY')
        need(row['redacted_unknown_lines'] is (name in ('fixture.log','guardian-error.json')),'EXACT_REDACTION_SCOPE')
        total+=row['bytes']
    need(type(manifest['total_bytes']) is int and manifest['total_bytes']==total and total<=total_max,'FETCH_TOTAL_BOUND');return manifest


def snapshot(root,*,raw_max=RAW_MAX):
    raw_max,total_max=raw_bounds(raw_max)
    root=plain(root);target=root/'saved-fetch';need(not target.exists(),'FRESH_REMOTE_SNAPSHOT');target.mkdir(mode=0o700)
    files={};total=0
    names=[n for n in CONTROL if (root/n).exists()]
    if (root/'fixture.log').exists():names.append('fixture.log')
    names.extend(f'rank-{r}/{n}' for r in range(4) for n in ('replay.bin','report.json') if (root/f'rank-{r}'/n).exists())
    for name in names:
        source=plain(root/name);need(source.is_relative_to(root) and source.is_file(),'EXACT_TASK_FILE')
        original=identity(source);limit=raw_max if name.endswith('replay.bin') else REPORT_MAX
        need(original[2]<=limit,'SOURCE_FILE_BOUND');destination=target/name;destination.parent.mkdir(exist_ok=True)
        redacted=name in ('fixture.log','guardian-error.json')
        if redacted:
            # Never transport raw exception/log content. These hashes preserve
            # exact input byte evidence; original node file remains untouched.
            with source.open('rb') as inp,destination.open('xb') as out:
                count=written=0
                for raw in iter(lambda:inp.readline(65536),b''):
                    count+=len(raw);need(count<=limit,'REDACTION_INPUT_BOUND')
                    encoded=json.dumps(dict(bytes=len(raw),line_sha256=hashlib.sha256(raw).hexdigest())).encode()+b'\n'
                    written+=len(encoded);need(written<=limit,'REDACTION_OUTPUT_BOUND');out.write(encoded)
                out.flush();os.fsync(out.fileno())
        else:
            with source.open('rb') as inp,destination.open('xb') as out:
                count=0
                while raw:=inp.read(1024**2):
                    count+=len(raw);need(count<=limit,'COPY_RUNNING_BOUND');out.write(raw)
                out.flush();os.fsync(out.fileno())
        need(identity(source)==original,'SOURCE_CHANGED_DURING_SNAPSHOT')
        row=dict(bytes=destination.stat().st_size,sha256=digest(destination),source_identity=original,redacted_unknown_lines=redacted)
        files[name]=row;total+=row['bytes'];need(total<=total_max,'TOTAL_SNAPSHOT_BOUND')
    manifest=dict(schema='GLM53_KDA_REPLAY_FETCH_V1',files=files,total_bytes=total,source_stable_during_snapshot=True,
                  partial_allowed=True,unknown_files_not_transferred=True)
    validate(manifest,raw_max=raw_max);fresh_json(target/'fetch-manifest.json',manifest)


def checked_local(root,manifest,*,raw_max=RAW_MAX):
    root=plain(root);validate(manifest,raw_max=raw_max)
    actual={str(p.relative_to(root)) for p in root.rglob('*') if p.is_file()}
    need(actual==set(manifest['files'])|{'fetch-manifest.json'},'EXACT_LOCAL_FETCH_INVENTORY')
    for name,row in manifest['files'].items():
        p=plain(root/name);need(p.is_relative_to(root) and p.is_file() and p.stat().st_size==row['bytes']
                               and digest(p)==row['sha256'],'FETCH_LOCAL_HASH_SIZE')
    return True


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,required=True)
    p.add_argument('--raw-max-bytes',type=int,choices=(RAW_MAX,PACKED_RAW_MAX),default=RAW_MAX)
    a=p.parse_args();snapshot(a.root,raw_max=a.raw_max_bytes)


if __name__=='__main__':main()
