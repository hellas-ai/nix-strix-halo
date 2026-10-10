#!/usr/bin/env python3
"""Optional read-only fixed-priority NIC evidence. No counter reset or writes."""
import hashlib, json, re, subprocess
from pathlib import Path
KEYS = tuple(f'{direction}_prio{priority}_{kind}' for direction in ('rx','tx')
    for priority in (0,3) for kind in ('bytes','packets','discards','pause','pause_duration'))

def parse(text):
    values={};unknown=[]
    assert len(text.encode())<=1048576,'NIC_COUNTER_OUTPUT_BOUND'
    for line in text.splitlines():
        match=re.fullmatch(r'\s*([a-zA-Z0-9_]+):\s*([0-9]+)\s*',line)
        if match and match[1] in KEYS:
            assert match[1] not in values,'NIC_COUNTER_DUPLICATE'
            values[match[1]]=int(match[2])
        else:unknown.append(line)
    return values,hashlib.sha256('\n'.join(unknown).encode()).hexdigest()

def validate(row):
    assert type(row) is dict and set(row)=={'schema','interface','boot','tool_sha256','exit','counters','missing_keys','unknown_lines_sha256'}
    assert row['schema']=='GLM53_MSAR_TC_NIC_COUNTERS_V1' and row['interface']=='cx5fabric0'
    assert type(row['boot']) is str and re.fullmatch('[0-9a-f-]{36}',row['boot'])
    assert all(type(row[k]) is str and re.fullmatch('[0-9a-f]{64}',row[k]) for k in ('tool_sha256','unknown_lines_sha256'))
    assert type(row['exit']) is int and row['exit']==0
    assert type(row['counters']) is dict and set(row['counters'])<=set(KEYS)
    assert all(type(v) is int and v>=0 for v in row['counters'].values())
    assert row['missing_keys']==sorted(set(KEYS)-set(row['counters']))
    return row

def main():
    tool=Path('/run/current-system/sw/bin/ethtool')
    p=subprocess.run([str(tool),'-S','cx5fabric0'],stdout=subprocess.PIPE,stderr=subprocess.PIPE,timeout=5)
    assert p.returncode==0,'NIC_COUNTER_READ_EXIT'
    counters,unknown=parse(p.stdout.decode('ascii'))
    row={'schema':'GLM53_MSAR_TC_NIC_COUNTERS_V1','interface':'cx5fabric0',
        'boot':Path('/proc/sys/kernel/random/boot_id').read_text().strip(),
        'tool_sha256':hashlib.sha256(tool.read_bytes()).hexdigest(),'exit':p.returncode,
        'counters':counters,'missing_keys':sorted(set(KEYS)-set(counters)),'unknown_lines_sha256':unknown}
    print(json.dumps(validate(row),sort_keys=True))
if __name__=='__main__':main()
