#!/usr/bin/env python3
"""Optional read-only fixed-priority NIC evidence. No counter reset or writes."""
import hashlib, json, re, subprocess
from pathlib import Path
BOUND=1048576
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

def pfc(value):
    assert type(value) is dict and set(value)=={'pfc_cap','macsec_bypass','delay','prio_pfc'},'PFC_SCHEMA'
    assert type(value['pfc_cap']) is int and 0<=value['pfc_cap']<=8
    assert type(value['delay']) is int and 0<=value['delay']<=65535
    assert type(value['macsec_bypass']) is bool
    assert type(value['prio_pfc']) is list and len(value['prio_pfc'])==8
    assert all(type(v) is bool for v in value['prio_pfc'])
    assert value['prio_pfc'][3] is True,'PFC_PRIORITY3_OFF'
    return value

def app(value):
    assert type(value) is dict and set(value)=={'dscp_prio'},'DSCP_APP_SCHEMA'
    assert type(value['dscp_prio']) is list
    pairs=[]
    for row in value['dscp_prio']:
        # Current iproute2 JSON prints a final literal space in each pair.
        assert type(row) is list and len(row) in (2,3)
        assert len(row)==2 or row[2]==' '
        assert type(row[0]) is int and 0<=row[0]<=63
        assert type(row[1]) is int and 0<=row[1]<=7
        pair=row[:2];assert pair not in pairs,'DSCP_APP_DUPLICATE';pairs.append(pair)
    assert [row for row in pairs if row[0]==26]==[[26,3]],'DSCP26_PRIORITY3_MISSING_OR_CONFLICTING'
    return pairs

def pause(text):
    lines=text.splitlines();assert lines and lines[0].strip()=='Pause parameters for cx5fabric0:','PAUSE_INTERFACE'
    values={};names={'Autonegotiate':'autonegotiate','RX':'rx','TX':'tx',
                    'RX negotiated':'rx_negotiated','TX negotiated':'tx_negotiated'}
    for line in lines[1:]:
        if not line.strip():continue
        match=re.fullmatch(r'\s*(Autonegotiate|RX|TX|RX negotiated|TX negotiated):\s*(on|off)\s*',line)
        assert match,'PAUSE_SCHEMA'
        key=names[match[1]];assert key not in values,'PAUSE_DUPLICATE';values[key]=match[2]=='on'
    assert {'autonegotiate','rx','tx'}<=set(values)
    assert values['rx'] is False and values['tx'] is False,'GLOBAL_PAUSE_ENABLED'
    assert not values.get('rx_negotiated',False) and not values.get('tx_negotiated',False),'GLOBAL_NEGOTIATED_PAUSE_ENABLED'
    return values

def policy(value):
    assert type(value) is dict and set(value)=={'pfc','dscp_prio','pause'}
    pfc(value['pfc']);app({'dscp_prio':value['dscp_prio']})
    assert all(len(row)==2 for row in value['dscp_prio'])
    v=value['pause'];assert type(v) is dict and {'autonegotiate','rx','tx'}<=set(v)
    assert set(v)<={'autonegotiate','rx','tx','rx_negotiated','tx_negotiated'}
    assert all(type(x) is bool for x in v.values()) and v['rx'] is False and v['tx'] is False
    assert not v.get('rx_negotiated',False) and not v.get('tx_negotiated',False)
    return value

def tool_paths(base=Path('/run/current-system/sw/bin')):
    ethtool=(base/'ethtool').resolve(strict=True)
    dcb=(base/'dcb').resolve(strict=True) if (base/'dcb').exists() else (base/'ip').resolve(strict=True).with_name('dcb').resolve(strict=True)
    assert dcb.is_file() and ethtool.is_file(),'QOS_TOOL_NOT_FOUND'
    return {'ethtool':ethtool,'dcb':dcb}

def validate(row):
    assert type(row) is dict and set(row)=={'schema','interface','boot','tool_sha256','exit','counters','missing_keys','unknown_lines_sha256','tools','commands','policy'}
    assert row['schema']=='GLM53_MSAR_TC_NIC_COUNTERS_POLICY_V2' and row['interface']=='cx5fabric0'
    assert type(row['boot']) is str and re.fullmatch('[0-9a-f-]{36}',row['boot'])
    assert all(type(row[k]) is str and re.fullmatch('[0-9a-f]{64}',row[k]) for k in ('tool_sha256','unknown_lines_sha256'))
    assert type(row['exit']) is int and row['exit']==0
    assert type(row['counters']) is dict and set(row['counters'])<=set(KEYS)
    assert all(type(v) is int and v>=0 for v in row['counters'].values())
    assert row['missing_keys']==sorted(set(KEYS)-set(row['counters']))
    assert type(row['tools']) is dict and set(row['tools'])=={'ethtool','dcb'}
    for name,value in row['tools'].items():
        assert type(value) is dict and set(value)=={'path','sha256'}
        assert type(value['path']) is str and re.fullmatch(r'/nix/store/[a-z0-9]{32}-[^/]+/bin/'+name,value['path'])
        assert type(value['sha256']) is str and re.fullmatch('[0-9a-f]{64}',value['sha256'])
    assert row['tool_sha256']==row['tools']['ethtool']['sha256']
    assert type(row['commands']) is dict and set(row['commands'])=={'counters','pfc','app','pause'}
    for value in row['commands'].values():
        assert type(value) is dict and set(value)=={'exit','stdout_bytes','stderr_bytes','stdout_sha256','stderr_sha256'}
        assert type(value['exit']) is int and value['exit']==0
        assert all(type(value[k]) is int and 0<=value[k]<=BOUND for k in ('stdout_bytes','stderr_bytes'))
        assert all(type(value[k]) is str and re.fullmatch('[0-9a-f]{64}',value[k]) for k in ('stdout_sha256','stderr_sha256'))
    policy(row['policy'])
    return row

def main():
    paths=tool_paths();tools={name:{'path':str(path),'sha256':hashlib.sha256(path.read_bytes()).hexdigest()} for name,path in paths.items()}
    commands={}
    def read(name,tool,args):
        p=subprocess.run([str(paths[tool]),*args],stdout=subprocess.PIPE,stderr=subprocess.PIPE,timeout=5)
        assert p.returncode==0 and len(p.stdout)<=BOUND and len(p.stderr)<=BOUND,'NIC_QOS_READ_EXIT_OR_BOUND'
        commands[name]={'exit':p.returncode,'stdout_bytes':len(p.stdout),'stderr_bytes':len(p.stderr),
            'stdout_sha256':hashlib.sha256(p.stdout).hexdigest(),'stderr_sha256':hashlib.sha256(p.stderr).hexdigest()}
        return p.stdout.decode('ascii')
    counters,unknown=parse(read('counters','ethtool',['-S','cx5fabric0']))
    observed={'pfc':pfc(json.loads(read('pfc','dcb',['-j','pfc','show','dev','cx5fabric0']))),
        'dscp_prio':app(json.loads(read('app','dcb',['-j','app','show','dev','cx5fabric0']))),
        'pause':pause(read('pause','ethtool',['--show-pause','cx5fabric0']))}
    assert all(hashlib.sha256(path.read_bytes()).hexdigest()==tools[name]['sha256'] for name,path in paths.items()),'QOS_TOOL_CHANGED'
    row={'schema':'GLM53_MSAR_TC_NIC_COUNTERS_POLICY_V2','interface':'cx5fabric0',
        'boot':Path('/proc/sys/kernel/random/boot_id').read_text().strip(),
        'tool_sha256':tools['ethtool']['sha256'],'exit':0,'tools':tools,'commands':commands,'policy':observed,
        'counters':counters,'missing_keys':sorted(set(KEYS)-set(counters)),'unknown_lines_sha256':unknown}
    print(json.dumps(validate(row),sort_keys=True))
if __name__=='__main__':main()
