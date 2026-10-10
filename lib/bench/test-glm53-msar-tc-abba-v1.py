#!/usr/bin/env python3
"""CPU-only actual guardian/schema controls; no HIP/native output is executed."""
import ast, contextlib, copy, ctypes, hashlib, importlib.util, io, json, os
from pathlib import Path
import socket, subprocess, tempfile
from types import SimpleNamespace
from unittest.mock import patch
import sys
sys.dont_write_bytecode=True
D=Path(__file__).with_name('glm53-msar-tc-abba-v1')
G=Path('/mnt/Home/src/nixos-config/artifacts/glm53-campaign')
OLD=G/'codex/msar-native-b61p-arm-v1'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def load(name,path):
    s=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m
def refuses(f):
    try:f()
    except (AssertionError,KeyError,ValueError,TypeError):return
    raise AssertionError('NEGATIVE_ACCEPTED')

def fixture(R,rank,tc):
    rows=[{'phase':'environment','rank':rank,'requested_ib_tc':tc,'baseline_ib_tc':tc,'candidate_ib_tc':tc,
        'baseline_library_path_match':True,'candidate_library_path_match':True,'expected_library_sha256':R.LIBRARY_SHA}]
    def place(point,sample=-1,size=0):
        assignment=0 if point!='timing' else sample//2
        return {'phase':'affinity','rank':rank,'pid':100,'point':point,'sample':sample,'bytes':size,'assignment':assignment,
            'baseline_tid':101,'candidate_tid':102,'baseline_birth':111,'candidate_birth':222,
            'baseline_cpu':10 if not assignment else 11,'candidate_cpu':11 if not assignment else 10,
            'package0':0,'package1':0,'core0':10,'core1':11,'other_threads_checked':1,
            'allowed_cpus':list(range(12)),'reserved_cpus':[10,11],'main_cpus':list(range(10))}
    rows.append(place('setup'))
    for dtype in ('bf16','f32'):
        for case,count in R.CASES.items():rows.append({'phase':'native_bits','rank':rank,'dtype':dtype,'case':case,'calls':count,'bad_bytes':0})
    for dtype in ('bf16','f32'):
        for size in sorted(R.SIZES[dtype]):
            for step,(algorithm,sample) in enumerate((('baseline-A',0),('baseline-B',0),('baseline-B',1),('baseline-A',1))):
                rows.append(place('timing',step,size))
                rows.append({'phase':'timing','rank':rank,'algorithm':algorithm,'dtype':dtype,'bytes':size,'iters':1000,
                    'sample':sample,'core_assignment':sample,**{k:2.0 for k in ('event_p50_us','event_p99_us','eager_p50_us','graph_p50_us','graph_max_us')}})
    rows.extend([place('final'),{'phase':'completed','rank':rank,'native_bits_pass':True,'timing':True}]);return rows

def main():
    def forbidden(*a,**k):raise AssertionError('NETWORK_EXEC_OR_DLOPEN_FORBIDDEN')
    checks=[]
    with patch.object(subprocess,'Popen',forbidden),patch.object(socket,'socket',forbidden),patch.object(ctypes,'CDLL',forbidden):
        R=load('tc_test_records',D/'records.py');P=load('tc_test_parent',D/'parent.py')
        H=load('tc_test_guardian',D/'remote-guardian.py');N=load('tc_test_counters',D/'nic-counters.py')
        Q=load('tc_test_prepare',D/'prepare.py');candidate=Q.candidate()
        assert candidate['TC_order']==[0,106,106,0] and candidate['hidden_size']==4096
        assert P.PHASE_TC=={'tc0-a':0,'tc106-a':106,'tc106-b':106,'tc0-b':0}
        assert len({v for pairs in P.BOOTSTRAPS.values() for v in pairs})==8
        assert candidate['GPU_or_fleet_executed'] is False
        checks.append('actual_default_plan_candidate_no_child_lease_HIP_or_network')
        for tc in (0,106):
            values=fixture(R,3,tc);v=R.complete(values,3,tc)
            assert v['timing_rows']==32 and v['native_calls']==260 and len(values)==80
            refuses(lambda:R.complete(values,3,106 if tc==0 else 0))
            refuses(lambda:R.complete(values[:-1],3,tc))
        values=fixture(R,3,106)
        for mutate in (lambda v:v[0].update(candidate_ib_tc=0),lambda v:v[0].update(baseline_library_path_match=False),
            lambda v:v[15].update(event_p50_us=float('nan')),lambda v:v[15].update(algorithm='one-shot'),
            lambda v:v[15].update(bytes=6144*2),lambda v:v[15].update(sample=True)):
            bad=copy.deepcopy(values);mutate(bad);refuses(lambda:R.complete(bad,3,106))
        refuses(lambda:R.complete(values,3,True))
        checks.append('TC_readback_library_identity_shape_finite_cardinality_negative_controls')
        # Exercise the actual guardian callback/argv/environment through a fake
        # already-completed child. This qualifies contracts, not Owned itself.
        with tempfile.TemporaryDirectory() as t:
            out=Path(t);calls=[];boot=Path('/proc/sys/kernel/random/boot_id').read_text().strip()
            for name in ('records.py','remote-guardian.py'):(out/name).write_bytes((D/name).read_bytes())
            for tc,lane in ((0,'tc0-a'),(106,'tc106-a')):
                rows=fixture(R,3,tc)
                p={'schema':'GLM53_MSAR_REMOTE_NATIVE_V1','rank':3,'lane':lane,'traffic_class':tc,'seconds':300,
                    'boot':boot,'bootstraps':P.BOOTSTRAPS[lane],'files':{n:sha(out/n) for n in ('records.py','remote-guardian.py')}}
                (out/'plan.json').write_text(json.dumps(p))
                class Child:
                    def __init__(self,argv,env,directory,name,owned,callback):
                        assert argv[1]==argv[2]==str(out/'baseline.so') and argv[-1]==str(tc)
                        assert 'MSCCLPP_IB_TC' not in env and name=='native'
                        calls.append(argv)
                        for row in rows:callback(json.dumps(row).encode())
                    def peek(self):return 0
                    def close(self):calls.append('closed')
                zero={'status':'PASS','remaining_owned_descendants':[]}
                S=SimpleNamespace(Owned=Child,durable=lambda p,v:p.write_text(json.dumps(v)),aggregate_cleanup=lambda O:zero,
                    unknown=lambda raw:(_ for _ in ()).throw(AssertionError('UNEXPECTED_UNKNOWN')))
                O=SimpleNamespace(enable_subreaper=lambda:None,process=lambda pid:{'pid':pid})
                with patch.dict(os.environ,{'MSCCLPP_IB_TC':'255'}):assert H.guard(out,sha(out/'plan.json'),S,O)==0
                result=json.loads((out/'remote-result.json').read_text());assert result['records']==rows and result['exit']==0
                (out/'numeric.jsonl').unlink()
            assert calls.count('closed')==2
        checks.append('actual_guardian_two_TC_process_argv_env_callbacks_complete_and_close')
        text=(D/'paired-native.hip.cpp').read_text();old=(OLD/'paired-native.hip.cpp').read_text()
        assert text.index('setenv("MSCCLPP_IB_TC"')<text.index('HIP_CHECK(hipSetDevice')<text.index('Library baseline(argv[1]')
        assert 'std::string(argv[1]) != argv[2]' in text and 'baseline_tc != tc || candidate_tc != tc' in text
        assert '(tc != 0 && tc != 106)' in text
        assert (D/'baseline.hip.cpp').read_bytes()==(OLD/'baseline.hip.cpp').read_bytes()
        assert (D/'proxy-affinity.h').read_bytes()==(OLD/'proxy-affinity.h').read_bytes()
        # Numerical producers, saved-output comparator and timing method remain
        # exact: only main() selects TC, shape union and baseline labels.
        assert text[:text.index('int main(')]==old[:old.index('int main(')].replace('// Separate baseline/candidate instances and bootstrap ports; one ordered stream',
            '// Two identical baseline instances and bootstrap ports; one ordered stream')
        checks.append('TC_before_cached_env_HIP_dlopen_exact_baseline_and_numerical_helper_source')
        def defs(path):return {v.name:v for v in ast.parse(path.read_text()).body if isinstance(v,(ast.FunctionDef,ast.ClassDef))}
        oldp,newp=defs(OLD/'parent.py'),defs(D/'parent.py');oldg,newg=defs(OLD/'remote-guardian.py'),defs(D/'remote-guardian.py')
        for name in ('ConcurrentOwnership','collect_phase','snapshot_row'):
            assert ast.dump(oldp[name])==ast.dump(newp[name])
        for name in ('support','stop','launch'):assert ast.dump(oldg[name])==ast.dump(newg[name])
        old_final=[v for v in oldp['run'].body if isinstance(v,ast.Try) and v.finalbody][-1].finalbody
        new_final=[v for v in newp['run'].body if isinstance(v,ast.Try) and v.finalbody][-1].finalbody
        assert [ast.dump(v) for v in old_final]==[ast.dump(v) for v in new_final]
        checks.append('unchanged_actual_owned_stop_launcher_final_health_and_cleanup_AST')
        parsed,unknown=N.parse(' NIC statistics:\n tx_prio3_bytes: 123\n rx_prio0_discards: 7\n secret_unknown: 4\n')
        assert parsed=={'tx_prio3_bytes':123,'rx_prio0_discards':7} and len(unknown)==64
        refuses(lambda:N.parse('tx_prio3_bytes: 1\ntx_prio3_bytes: 2'))
        # Use actual saved DCB JSON, including iproute2's third literal-space
        # member in DSCP rows. The pause fixture covers ethtool's fixed labels.
        archived=G/'runs/codex-glm53-after-wake-readonly-v1/004-strix-3-qos-output.json'
        q=json.loads(archived.read_text())['records'][0]
        observed={'pfc':N.pfc(q['pfc']),'dscp_prio':N.app(q['apps']),
            'pause':N.pause('Pause parameters for cx5fabric0:\nAutonegotiate: off\nRX: off\nTX: off\n')}
        info=lambda name:{'path':'/nix/store/'+'a'*32+'-fixture/bin/'+name,'sha256':'a'*64}
        command={'exit':0,'stdout_bytes':1,'stderr_bytes':0,'stdout_sha256':'b'*64,'stderr_sha256':'c'*64}
        row={'schema':'GLM53_MSAR_TC_NIC_COUNTERS_POLICY_V2','interface':'cx5fabric0','boot':boot,
            'tool_sha256':'a'*64,'exit':0,'counters':parsed,'missing_keys':sorted(set(N.KEYS)-set(parsed)),
            'unknown_lines_sha256':unknown,'policy':observed,'tools':{name:info(name) for name in ('ethtool','dcb')},
            'commands':{name:dict(command) for name in ('counters','pfc','app','pause')}}
        assert N.validate(row)==row
        bad=copy.deepcopy(row);bad['counters']['tx_prio3_bytes']=True;refuses(lambda:N.validate(bad))
        source=(D/'parent.py').read_text()
        assert source.index("counters(lane,'before')")<source.index("active[key] = S.Owned")<source.index("counters(lane,'after')")<source.index("('chat42',")
        assert "values=ssh(host,['sudo','-n',PYTHON,'-B','-c'" in source
        checks.append('fixed_readonly_NIC_schema_duplicates_boolean_refusal_phase_before_chat_bracket')
        for key,value in (('pfc_cap',True),('delay',float('nan')),('macsec_bypass',0)):
            bad=copy.deepcopy(q['pfc']);bad[key]=value;refuses(lambda:N.pfc(bad))
        bad=copy.deepcopy(q['pfc']);bad['prio_pfc'][3]=False;refuses(lambda:N.pfc(bad))
        for value in ({'dscp_prio':[[26,2]]},{'dscp_prio':[[26,3],[26,2]]},
            {'dscp_prio':[[26,3],[26,3]]},{'dscp_prio':[[True,3]]},{'dscp_prio':[[64,3]]},
            {'dscp_prio':[[26,8]]},{'dscp_prio':[[26,3,'arbitrary']]}, {'unknown':[]}):
            refuses(lambda:N.app(value))
        assert N.app({'dscp_prio':[[26,3]]})==[[26,3]]
        for text in ('Pause parameters for other:\nAutonegotiate: off\nRX: off\nTX: off',
            'Pause parameters for cx5fabric0:\nAutonegotiate: off\nRX: on\nTX: off',
            'Pause parameters for cx5fabric0:\nAutonegotiate: off\nRX: off\nTX: on',
            'Pause parameters for cx5fabric0:\nAutonegotiate: off\nRX: off\nTX: off\nRX: off',
            'Pause parameters for cx5fabric0:\nAutonegotiate: off\nRX: off\nTX: off\nRX negotiated: on',
            'Pause parameters for cx5fabric0:\nAutonegotiate: off\nRX: 0\nTX: off'):
            refuses(lambda:N.pause(text))
        for mutate in (lambda r:r['tools']['dcb'].update(path='/tmp/dcb'),
            lambda r:r['commands']['pfc'].update(stdout_bytes=True),
            lambda r:r['commands']['app'].update(stdout_bytes=N.BOUND+1),
            lambda r:r['policy']['pause'].update(tx=True)):
            bad=copy.deepcopy(row);mutate(bad);refuses(lambda:N.validate(bad))
        checks.append('saved_actual_DCB_schema_PFC3_DSCP26_global_pause_tool_domain_negative_controls')
        with tempfile.TemporaryDirectory() as t:
            base=Path(t)/'global';base.mkdir();package=Path(t)/'package/bin';package.mkdir(parents=True)
            for name in ('ip','dcb','ethtool'):(package/name).write_text('fixture')
            (base/'ip').symlink_to(package/'ip');(base/'ethtool').symlink_to(package/'ethtool')
            assert N.tool_paths(base)['dcb']==package/'dcb'
            (base/'dcb').symlink_to(package/'dcb');assert N.tool_paths(base)['dcb']==package/'dcb'
        # Actual reader route, replacing all subprocess executions with saved
        # numeric/policy bytes. Tool files are read locally; no NIC command runs.
        seen=[]
        payload={'counters':b'tx_prio3_bytes: 123\n','pfc':json.dumps(q['pfc']).encode(),
            'app':json.dumps(q['apps']).encode(),
            'pause':b'Pause parameters for cx5fabric0:\nAutonegotiate: off\nRX: off\nTX: off\n'}
        def fake_run(argv,**kw):
            assert kw['timeout']==5 and kw['stdout']==subprocess.PIPE and kw['stderr']==subprocess.PIPE
            args=argv[1:]
            key={('-S','cx5fabric0'):'counters',('-j','pfc','show','dev','cx5fabric0'):'pfc',
                ('-j','app','show','dev','cx5fabric0'):'app',('--show-pause','cx5fabric0'):'pause'}[tuple(args)]
            seen.append(key);return SimpleNamespace(returncode=0,stdout=payload[key],stderr=b'')
        out=io.StringIO()
        with patch.object(N.subprocess,'run',fake_run),contextlib.redirect_stdout(out):N.main()
        actual=N.validate(json.loads(out.getvalue()))
        assert seen==['counters','pfc','app','pause'] and actual['policy']==observed
        assert all(actual['commands'][key]['stdout_sha256']==hashlib.sha256(raw).hexdigest() for key,raw in payload.items())
        checks.append('actual_reader_four_readonly_routes_raw_hashes_tool_resolution_IP_sibling_fallback')
    result={'schema':'GLM53_MSAR_TC_CPU_GUARDS_V2','status':'PASS_CPU_SOURCE_AND_MOCK_CONTRACTS',
        'checks':checks,'groups':len(checks),'sources':{n:sha(D/n) for n in sorted(candidate['files'])},
        'test_sha256':sha(__file__),'compile_receipt_sha256':candidate['compile_receipt_sha256'],
        'saved_QoS_fixture':{'path':str(archived),'sha256':sha(archived)},
        'GPU_or_fleet_executed':False,'native_numerical_result':'UNASSESSED','performance':'UNMEASURED'}
    print(json.dumps(result,sort_keys=True,indent=2))
if __name__=='__main__':main()
