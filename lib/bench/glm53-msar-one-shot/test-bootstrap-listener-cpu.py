#!/usr/bin/env python3
"""Execute only the actual read-only listener query against CPU string fixtures."""
import argparse, ast, contextlib, hashlib, importlib.util, io, json, sys
from pathlib import Path
from unittest.mock import patch
sys.dont_write_bytecode=True
HERE=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('bootstrap_listener_parent_cpu',HERE/'bootstrap-parent-v2.py')
P=importlib.util.module_from_spec(spec);spec.loader.exec_module(P)
def refused(call):
    try:call()
    except (AssertionError,ValueError,TypeError,KeyError):return
    raise AssertionError('EXPECTED_REFUSAL')
def table(port=None,ipv6=False,state='0A'):
    header='sl local_address rem_address st\n'
    if port is None:return header
    addr='0'*32 if ipv6 else '0'*8
    return header+f'0: {addr}:{port:04X} {addr}:0000 {state} 00000000:00000000 00:00000000 00000000 1000 0 999\n'
class FixturePath:
    data={}
    def __init__(self,p):self.p=p
    def open(self,*_,**__):return io.StringIO(self.data[self.p])
def query(tcp,tcp6):
    FixturePath.data={'/proc/net/tcp':tcp,'/proc/net/tcp6':tcp6}
    captured=io.StringIO()
    with patch('pathlib.Path',FixturePath),contextlib.redirect_stdout(captured), \
         patch('subprocess.Popen',side_effect=AssertionError('NO_CHILD')), \
         patch('urllib.request.urlopen',side_effect=AssertionError('NO_HTTP')):
        exec(compile(P.LISTENER_PRECHECK,'actual_listener_query','exec'),{})
    row=json.loads(captured.getvalue());P.listener_row(row)
    assert set(row)=={'schema','ports'} and all(set(v)=={'port','listening'} for v in row['ports'])
    return row
groups=[]
for tcp,tcp6 in ((table(),table()),(table(58620),table(58623,True)),(table(58621,state='06'),table(58622,True,state='01'))):
    row=query(tcp,tcp6);P.require_listener_clear(row)
    assert row['ports']==[{'port':58621,'listening':False},{'port':58622,'listening':False}]
groups.append('actual_source_clear_unrelated_and_nonlisten_ports_only_fixed_bool_metadata')
for tcp,tcp6 in ((table(58621),table()),(table(),table(58622,True)),(table(58621),table(58622,True))):
    row=query(tcp,tcp6)
    assert any(v['listening'] for v in row['ports'])
    refused(lambda:P.require_listener_clear(row))
groups.append('actual_source_ipv4_and_ipv6_wildcard_occupied_refusal')
refused(lambda:query('X'*1048577,table()))
refused(lambda:query('header\nmalformed\n',table()))
refused(lambda:P.listener_row({'schema':'GLM53_CPU_BOOTSTRAP_LISTENER_V1','ports':[{'port':True,'listening':False},{'port':58622,'listening':False}]}))
refused(lambda:P.listener_row({'schema':'GLM53_CPU_BOOTSTRAP_LISTENER_V1','ports':[{'port':58621,'listening':0},{'port':58622,'listening':False}]}))
groups.append('table_bound_schema_and_integer_boolean_confusion_refusal')
source=(HERE/'bootstrap-parent-v2.py').read_text();tree=ast.parse(source)
run=ast.get_source_segment(source,next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='run'))
assert run.index('LOCK_EX')<run.index('command([*SCP')<run.index("ssh('strix-3'")<run.index('active[key] = S.Owned')
assert run.index('require_listener_clear(rows[0])')<run.index('active[key] = S.Owned')
assert "inherited_fds=(fd,)" in run
assert P.sha(HERE/'parent.py')=='3c615b41fde9219f4d34953194086631b2c690f491fd9435cc86e1f40f1c9fea'
groups.append('actual_source_check_under_EX_after_staging_before_launch_and_original_parent_unchanged')
p=argparse.ArgumentParser();p.add_argument('--receipt',type=Path);a=p.parse_args()
r={'schema':'GLM53_MSAR_CPU_LISTENER_SOURCE_TEST_V1','status':'PASS_LOCAL_QUERY_FIXTURES_ONLY','groups':groups,
    'parent_sha256':P.sha(HERE/'bootstrap-parent-v2.py'),'query_sha256':hashlib.sha256(P.LISTENER_PRECHECK.encode()).hexdigest(),
    'test_sha256':P.sha(__file__),'peer_queries':False,'lease_or_child_opened':False,'gpu_actions':False,
    'external_actor_race':'NOT_PREVENTED_BY_PRECHECK_OR_CAMPAIGN_LOCK'}
if a.receipt:
    with a.receipt.open('x')as f:f.write(json.dumps(r,sort_keys=True,indent=2)+'\n')
print(json.dumps(r,sort_keys=True))
