#!/usr/bin/env python3
"""Fresh v2 eager MoE diagnostic proposal; unbound default is local source plan."""
import argparse,ast,copy,hashlib,importlib.util,inspect,json,re,shlex,shutil,sys
from pathlib import Path
from uuid import UUID
sys.dont_write_bytecode=True
BENCH=Path(__file__).resolve().parent
ROOT_BENCH=Path('/mnt/Home/src/nix-strix-halo-glm53-roofline/lib/bench')
G=Path('/mnt/Home/src/nixos-config/artifacts/glm53-campaign')
BASE=G/'codex/adaptive-numeric-arm-v1.py'
BASE_SHA='95a233b2fc6fb29124df03d47b7a80436e21964ce58eb3c4410579f896dcd20c'
TEMPLATE=ROOT_BENCH/'glm53-layer-input-capture-arm-v4.py'
TEMPLATE_SHA='9b198f561debd73cf3b3b8d4ae1d185633a8a7845dbbccdf147e9c899b7c02af'
STAGE_TEMPLATE=ROOT_BENCH/'glm53-layer-input-runtime-stage-v4.py'
STAGE_TEMPLATE_SHA='1c7c4bb5cc606a19420b80e58ab00498450b08b07f898039afc5b8da74b4b5ac'
ASSETS=ROOT_BENCH/'experiments/glm53-moe-decode-operands-v3'
REQUEST=BENCH/'glm53-moe-operand-requests-v2.py'
REQUEST_SHA='467ec965f9880c5cce8eeea87d48482cae1ee543fe8b0495b8a43608ab50a573'
FIXTURE=ROOT_BENCH/'experiments/glm53-moe-decode-requests-v1/data/requests.json'
FIXTURE_SHA='bee754a4e36d232c985f7f406515e2d3ead465029da3f5a931daa93f0e0bc8b9'
PINS={
    'producer.py':'a85695c8c51c54a7102ce5d3bb1db09de9ba6cda34eac913192135547707a1d5',
    'read-operands.py':'3d8e897ad2cc9b6cc3a6633efbe406ec250f4493eece02d788fa730636902661',
    'runtime-plan-unbound.json':'ff3d8a97a7c7f930ee1d4fa952cbdea493ae8254f49b5ee3ca1a4adb7b76470e',
    'producer.patch':'8de76e4a4876bdb359d0fc954e5099b90847d0b8c5fcab10c4152906858b1a96',
    'build-plan.json':'d14ff72fd50bdaa405da38d2d105f9da52ea41664a86252b05de482521c3bed6',
    'plan.json':'ffdf2ca6ee27d8aa9e1dabab72fc303f21026cc448cb626925a25dbcbb0f95ee',
}
# Root binds the actual new build, completed staging and fresh capture namespace.
RUNTIME='/nix/store/0wm0d9hfnj9fz6kkr3l18a6hir5h5z47-sglang-rocm-gfx1151-moe-operands-0.5.20'
SERVE='/nix/store/fwd550rb4369f244b4dlkv445zky3cz6-glm53-serve'
SERVE_BIN_SHA='625923dd1b0c6b83fd5ef954d32b4b8045bf19a6409c36e4e1b5105fc887af5d'
BUILD_SHA='57681128f9c3cda58fe3ae47147fa410e21b66a7de8f2e3e08d0ed567d036c32'
STAGE_SHA='6a9344d0620711a4b1ce747e85753cb091a23fa69aabc1d1c42d4c695d5eb4bd'
CAPTURE_ROOT='/mnt/Home/src/nixos-config/artifacts/glm53-campaign/runs/codex-moe-operands-raw-v2'
BUILD=ROOT_BENCH/'results/glm53-moe-decode-observer-build-v2.json'
STAGE=G/'runs/codex-glm53-moe-observer-runtime-stage-v2/result.json'
RANKS={'strix-3':0,'strix-4':1,'strix-2':2,'strix-1':3}
SECONDS=6600
NIX_SITE=Path('/nix/store/wj1f56qky4pmjc7l0r6b6l7whnnw7hp6-python3-3.13.15/lib/python3.13/site-packages/sitecustomize.py')
NIX_SITE_SHA='5778dbc0e4f80ab0f4767d316fc5c2dea842ee349cba02187ce5f88ab56ec078'

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def load(name,p):
    spec=importlib.util.spec_from_file_location(name,p);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m
def binding_status():
    fields=('RUNTIME','SERVE','SERVE_BIN_SHA','BUILD','BUILD_SHA','STAGE','STAGE_SHA','CAPTURE_ROOT','PINS')
    return dict(binding_pending=any(globals()[k] is None for k in fields),unbound_fields=[k for k in fields if globals()[k] is None])
def source_contract():
    assert PINS is not None,'V3_PRODUCER_SOURCE_PINS_PENDING'
    assert sha(BASE)==BASE_SHA and sha(TEMPLATE)==TEMPLATE_SHA and sha(STAGE_TEMPLATE)==STAGE_TEMPLATE_SHA
    assert sha(REQUEST)==REQUEST_SHA and sha(FIXTURE)==FIXTURE_SHA
    assert {n:sha(ASSETS/n) for n in PINS}==PINS
    request=load('moe_request_contract',REQUEST);assert request.FIXTURE.resolve()==FIXTURE.resolve()
    value=request.fixture();producer=load('moe_producer_contract',ASSETS/'producer.py')
    plan=json.loads((ASSETS/'runtime-plan-unbound.json').read_bytes())
    plan['request_fixture']=dict(path=str(FIXTURE),sha256=FIXTURE_SHA)
    plan['cohorts']=copy.deepcopy(value['collector_cohorts']);producer.validate_plan(plan,require_bound=False)
    assert plan['capture_root'] is None and len(plan['source_sha256'])==24
    assert {'srt/model_executor/runner/eager_runner.py','srt/model_executor/cuda_graph_buffer_registry.py'}<=set(plan['source_sha256'])
    return plan

def build_binding():
    assert not any(globals()[k] is None for k in ('RUNTIME','SERVE','SERVE_BIN_SHA','BUILD_SHA')),'ACTUAL_MOE_BUILD_NOT_BOUND'
    assert all(re.fullmatch('[0-9a-f]{64}',globals()[k]) for k in ('SERVE_BIN_SHA','BUILD_SHA'))
    assert all(re.fullmatch('/nix/store/[a-z0-9]{32}-[a-zA-Z0-9.+_-]+',globals()[k]) for k in ('RUNTIME','SERVE'))
    plan=source_contract();assert sha(BUILD)==BUILD_SHA
    build=json.loads(BUILD.read_bytes())
    assert build['schema']=='GLM53_MOE_DECODE_OBSERVER_BUILD_V2'
    assert build['status']=='PASS_CPU_PACKAGE_BUILD_AND_SOURCE_PINS' and build['actual_build_exit']==0
    assert build['runtime']==RUNTIME and build['launcher']==SERVE and build['capture_enabled_by_default'] is False and build['fleet_staging_or_activation_performed'] is False
    assert build['source_correspondence']['installed_source_pins']==plan['source_sha256']
    assert build['runtime_plan_template']==dict(path=str(ASSETS/'runtime-plan-unbound.json'),sha256=PINS['runtime-plan-unbound.json'])
    assert build['launcher_script']==dict(path=SERVE+'/bin/glm53-serve',sha256=SERVE_BIN_SHA)
    site=Path(RUNTIME)/'lib/python3.13/site-packages/sglang'
    assert sha(NIX_SITE)==NIX_SITE_SHA
    assert (Path(RUNTIME)/'bin/..sglang-wrapped-wrapped').read_text().splitlines()[0]=='#!'+str(NIX_SITE.parents[3]/'bin/python3.13')
    assert {n:sha(site/n) for n in plan['source_sha256']}==plan['source_sha256']
    assert sha(Path(SERVE)/'bin/glm53-serve')==SERVE_BIN_SHA
    pins={str(site/n):v for n,v in plan['source_sha256'].items()}
    pins[SERVE+'/bin/glm53-serve']=SERVE_BIN_SHA
    row=build['native_msar'];assert sha(row['path'])==row['sha256'];pins[row['path']]=row['sha256']
    mscclpp='/nix/store/b61p3g78rkw9xyzgmcf53zbildc44gcc-mscclpp-gfx1151-0.9.0/lib/libmscclpp.so.0'
    pins[mscclpp]='1766e76e9ceed8d7a2df97d8c1f8b5edd4d738b05951fe9d860dab25e8d49b30'
    python='/nix/store/d64q19q1xjdwfhqx6czvrjgrhq0n3lcc-python3-3.14.7/bin/python3'
    pins[python]=sha(python)
    assert all(sha(n)==v for n,v in pins.items())
    assert len(pins)==len(plan['source_sha256'])+4
    return pins

def stage_binding():
    assert not binding_status()['binding_pending'],'ACTUAL_MOE_BUILD_STAGE_AND_NAMESPACE_NOT_BOUND'
    pins=build_binding();assert sha(STAGE)==STAGE_SHA
    staged=json.loads(STAGE.read_bytes())
    assert staged['schema']=='GLM53_MOE_OBSERVER_RUNTIME_STAGE_RESULT_V2'
    assert staged['status']=='PINNED_MOE_OBSERVER_RUNTIME_STAGED' and staged['failures']==[]
    assert staged['copy_store_path']==SERVE and staged['build_receipt_sha256']==BUILD_SHA
    assert staged['same_four_production_identities'] is True
    assert staged['owned_closure']['cleanup']['status']=='PASS' and staged['owned_closure']['cleanup']['remaining_owned_descendants']==[]
    assert set(staged['verified_hosts'])==set(RANKS)
    for row in staged['verified_hosts'].values():assert row['files']=={n:True for n in pins}
    p=Path(CAPTURE_ROOT)
    assert p.is_absolute() and p.parent==G/'runs' and p.name.startswith('codex-moe-operands-raw-v2')
    assert not p.exists() and not any(n.is_symlink() for n in (p,*p.parents))

def candidate_env(baseline,out):
    env=dict(baseline)
    env.update(GLM_RUNTIME=RUNTIME,GLM_SERVE_BIN=SERVE+'/bin/glm53-serve',GLM_CUDA_GRAPH='0',
      GLM_MAX_TOTAL_TOKENS='196608',GLM_PREFILL_CHUNK='1024',GLM_MAX_REQUESTS='4',GLM_MEMORY_FRACTION='0.83',
      GLM_EXTRA_ARGS='--prefill-decode-interval 4',SGLANG_GLM53_ADAPTIVE_PREFILL='0',
      SGLANG_GLM53_FORCE_DECODE_REFERENCE='0',SGLANG_GLM53_PREFILL_GEOMETRY_TRACE='0',
      SGLANG_GLM53_CACHE_DEPTH_DIAGNOSTIC='0',SGLANG_GLM53_GRAPH_TIMING='0',
      SGLANG_GLM53_INDEXER_16K_GRAPH='0',SGLANG_GLM53_MOE_GROUPED='1',
      SGLANG_GLM53_MOE_GEMV_MAX_ROWS='16',SGLANG_GLM53_BF16_SHADOW_MIN_M='16',
      SGLANG_GLM53_MOE_SKIP_ZERO_ROUTES='1',SGLANG_GLM53_MOE_GROUPED_UP_MIN_ROWS='24',
      SGLANG_GLM53_MOE_GROUPED_DOWN_MIN_ROWS='1',SGLANG_GLM53_MOE_DECODE_OPERAND_PLAN=str(out/'operand-plan.json'),NIX_PYTHONPATH='')
    assert not any('SPECULATIVE' in k or k in ('SGLANG_GLM53_LAYER_INPUT_CAPTURE_PLAN','GLM_SPEC') for k in env)
    return env

def scheduler_config_expected(env):
    keys=('SGLANG_GLM53_MOE_DECODE_OPERAND_PLAN','NIX_PYTHONPATH','GLM_RUNTIME','GLM_CUDA_GRAPH',
      'GLM_CONTEXT_LENGTH','GLM_MAX_TOTAL_TOKENS','GLM_PREFILL_CHUNK','GLM_MAX_REQUESTS',
      'GLM_MEMORY_FRACTION','GLM_RADIX_CACHE','GLM_PM4','SGLANG_GLM53_ADAPTIVE_PREFILL',
      'SGLANG_GLM53_FORCE_DECODE_REFERENCE','SGLANG_GLM53_PREFILL_GEOMETRY_TRACE',
      'SGLANG_GLM53_CACHE_DEPTH_DIAGNOSTIC','SGLANG_GLM53_GRAPH_TIMING','SGLANG_GLM53_INDEXER_16K_GRAPH',
      'SGLANG_GLM53_MOE_GROUPED','SGLANG_GLM53_MOE_GEMV_MAX_ROWS','SGLANG_GLM53_BF16_SHADOW_MIN_M',
      'SGLANG_GLM53_MOE_SKIP_ZERO_ROUTES','SGLANG_GLM53_MOE_GROUPED_UP_MIN_ROWS','SGLANG_GLM53_MOE_GROUPED_DOWN_MIN_ROWS')
    assert all(k in env and type(env[k])is str and len(env[k])<=4096 for k in keys)
    expected={k:env[k] for k in keys}
    expected.update(GLM_MODEL_PATH='/models/GLM-5.3-Flash-FP8',SGLANG_USE_AITER='0',
      SGLANG_OPT_USE_JIT_KERNEL_GROUPED_TOPK='1',SGLANG_ROCM_USE_MULTI_STREAM='0',
      SGLANG_DSA_PREFIX_SHARING_CHUNK='1',SGLANG_CACHE_NUMERICS_ID=env['GLM_RUNTIME']+'-pm4')
    # The pinned Nix sitecustomize pops the explicitly empty launch key before
    # scheduler spawn. Require actual absence, not arbitrary empty/absent parity.
    expected['NIX_PYTHONPATH']=None
    return expected

def selected_environment(raw,expected):
    """Bounded fixed configuration keys only; unmatched values publish hashes."""
    import hashlib
    assert type(raw)is bytes and len(raw)<=262144
    assert type(expected)is dict and 0<len(expected)<=32
    allowed={'SGLANG_GLM53_MOE_DECODE_OPERAND_PLAN','NIX_PYTHONPATH','GLM_RUNTIME','GLM_CUDA_GRAPH',
      'GLM_CONTEXT_LENGTH','GLM_MAX_TOTAL_TOKENS','GLM_PREFILL_CHUNK','GLM_MAX_REQUESTS',
      'GLM_MEMORY_FRACTION','GLM_RADIX_CACHE','GLM_PM4','SGLANG_GLM53_ADAPTIVE_PREFILL',
      'SGLANG_GLM53_FORCE_DECODE_REFERENCE','SGLANG_GLM53_PREFILL_GEOMETRY_TRACE',
      'SGLANG_GLM53_CACHE_DEPTH_DIAGNOSTIC','SGLANG_GLM53_GRAPH_TIMING','SGLANG_GLM53_INDEXER_16K_GRAPH',
      'SGLANG_GLM53_MOE_GROUPED','SGLANG_GLM53_MOE_GEMV_MAX_ROWS','SGLANG_GLM53_BF16_SHADOW_MIN_M',
      'SGLANG_GLM53_MOE_SKIP_ZERO_ROUTES','SGLANG_GLM53_MOE_GROUPED_UP_MIN_ROWS','SGLANG_GLM53_MOE_GROUPED_DOWN_MIN_ROWS',
      'GLM_MODEL_PATH','SGLANG_USE_AITER','SGLANG_OPT_USE_JIT_KERNEL_GROUPED_TOPK','SGLANG_ROCM_USE_MULTI_STREAM',
      'SGLANG_DSA_PREFIX_SHARING_CHUNK','SGLANG_CACHE_NUMERICS_ID'}
    assert set(expected)==allowed,'FIXED_SCHEDULER_ENV_ALLOWLIST'
    assert expected['NIX_PYTHONPATH']is None and all(v is not None for k,v in expected.items() if k!='NIX_PYTHONPATH')
    assert all(type(k)is str and (k.startswith('GLM_') or k.startswith('SGLANG_') or k=='NIX_PYTHONPATH')
      and (v is None or (type(v)is str and len(v)<=4096)) for k,v in expected.items())
    seen={}
    for entry in raw.split(b'\0'):
        key,separator,value=entry.partition(b'=')
        if not separator:continue
        name=key.decode('ascii',errors='ignore')
        if name not in expected:continue
        assert key==name.encode() and name not in seen,'DUPLICATE_OR_NONASCII_SELECTED_ENV'
        seen[name]=value
    return {k:dict(present=k in seen,matches_expected=(k not in seen if v is None else seen.get(k)==v.encode()),
      value_bytes=len(seen[k]) if k in seen else None,
      value_sha256=hashlib.sha256(seen[k]).hexdigest() if k in seen else None) for k,v in expected.items()}

def identity_query(dest,rank,expected):
    """Read serving identity and hashed fixed scheduler configuration only."""
    import hashlib,json,os,re,subprocess
    from pathlib import Path
    from uuid import UUID
    unit='glm53-serve.service'
    def props():
        raw=subprocess.check_output(['systemctl','show',unit,'-p','MainPID','-p','ActiveState','-p','ControlGroup'],text=True)
        return dict(line.split('=',1) for line in raw.splitlines())
    a=props();assert a['ActiveState']=='active' and int(a['MainPID'])>0
    cgroup=a['ControlGroup'];assert cgroup.startswith('/system.slice/glm53-serve.service') and '..' not in Path(cgroup).parts
    cg=Path('/sys/fs/cgroup')/cgroup.lstrip('/')
    files=[cg/'cgroup.procs',*cg.rglob('cgroup.procs')];assert len(files)<=64
    pids=set()
    for f in files:pids.update(int(n) for n in f.read_text().split())
    assert 0<len(pids)<=4096 and int(a['MainPID']) in pids
    def birth(pid):return int(Path(f'/proc/{pid}/stat').read_text().rsplit(')',1)[1].split()[19])
    main_birth=birth(int(a['MainPID']));selected=[]
    for pid in sorted(pids):
        try:
            born=birth(pid);title=Path(f'/proc/{pid}/cmdline').read_bytes().split(b'\0',1)[0]
            if re.fullmatch(rb'sglang::scheduler_TP'+str(rank).encode(),title):
                assert birth(pid)==born;selected.append(dict(pid=pid,birth=born))
        except FileNotFoundError:continue
    assert len(selected)==1,'EXACT_SCHEDULER_TITLE_NOT_FOUND'
    with Path(f"/proc/{selected[0]['pid']}/environ").open('rb') as f:
        raw=f.read(262145)
    configuration=selected_environment(raw,expected)
    boot=Path('/proc/sys/kernel/random/boot_id').read_text().strip();assert str(UUID(boot))==boot
    drops=[dict(path=str(p),sha256=hashlib.sha256(p.read_bytes()).hexdigest()) for p in sorted(Path('/run/systemd/system/glm53-serve.service.d').glob('*')) if p.is_file()]
    assert props()==a and birth(int(a['MainPID']))==main_birth and birth(selected[0]['pid'])==selected[0]['birth']
    value=dict(schema='GLM53_MOE_CANDIDATE_IDENTITY_V2',rank=rank,boot=boot,main_pid=int(a['MainPID']),main_birth=main_birth,
        scheduler=selected[0],dropins=drops,cgroup=cgroup,scheduler_configuration=configuration,
        identity_source='Serving cgroup and exact scheduler title; fixed environment hashes, independent of capture records')
    with Path(dest).open('x') as f:json.dump(value,f,sort_keys=True);f.write('\n');f.flush();os.fsync(f.fileno())
    print(json.dumps(dict(status='IDENTITY_SNAPSHOT_SAVED',rank=rank),sort_keys=True))

def identities(rows,expected):
    assert set(rows)==set(RANKS)
    ranks={}
    for host,rank in RANKS.items():
        v=rows[host];assert v['schema']=='GLM53_MOE_CANDIDATE_IDENTITY_V2' and type(v['rank'])is int and v['rank']==rank
        assert str(UUID(v['boot']))==v['boot']
        assert all(type(v[k])is int and v[k]>0 for k in ('main_pid','main_birth'))
        assert set(v['scheduler'])=={'pid','birth'} and all(type(n)is int and n>0 for n in v['scheduler'].values())
        assert isinstance(v['dropins'],list) and v['cgroup']=='/system.slice/glm53-serve.service'
        config=v['scheduler_configuration'];assert set(config)==set(expected)
        for key,target in expected.items():
            row=config[key];assert set(row)=={'present','matches_expected','value_bytes','value_sha256'}
            if target is None:
                assert row==dict(present=False,matches_expected=True,value_bytes=None,value_sha256=None),'SCHEDULER_ENV_EXPECTED_ABSENCE'
                continue
            assert row['present']is True and row['matches_expected']is True and type(row['value_bytes'])is int
            assert row['value_bytes']==len(target.encode()) and row['value_sha256']==hashlib.sha256(target.encode()).hexdigest(),'SCHEDULER_ENV_CONFIGURATION_MISMATCH'
        ranks[str(rank)]=dict(**v['scheduler'],boot=v['boot'])
    return dict(schema='GLM53_MOE_OPERAND_EXPECTED_PRODUCERS_V1',ranks=ranks)

def copy_rank(source,dest,receipt,rank):
    import hashlib,json,os
    from pathlib import Path
    source,dest=Path(source),Path(dest)
    assert not any(p.is_symlink() for p in (source,*source.parents,dest,*dest.parents))
    assert {p.name for p in source.iterdir()}=={'operands.bin','records.jsonl'}
    assert sum(p.stat().st_size for p in source.iterdir())<=5*1024**2
    dest.mkdir(mode=0o700);files={}
    for name in ('operands.bin','records.jsonl'):
        p=source/name;assert p.is_file();a=p.stat();assert 0<a.st_size<=5*1024**2
        h=hashlib.sha256();size=0
        with p.open('rb') as f,(dest/name).open('xb') as target:
            while data:=f.read(1024**2):size+=len(data);assert size<=5*1024**2;h.update(data);target.write(data)
            target.flush();os.fsync(target.fileno())
        b=p.stat();sig=lambda s:(s.st_dev,s.st_ino,s.st_size,s.st_mtime_ns)
        assert sig(a)==sig(b) and size==a.st_size
        files[name]=dict(sha256=h.hexdigest(),bytes=size)
    with Path(receipt).open('x') as f:json.dump(dict(rank=rank,files=files),f,sort_keys=True);f.write('\n');f.flush();os.fsync(f.fileno())
    print(json.dumps(dict(status='BOUNDED_OPERAND_FILES_COPIED',rank=rank),sort_keys=True))

def structure(report,expected):
    assert report['schema']=='GLM53_MOE_SAVED_OPERANDS_STRUCTURE_V2' and report['status']=='PASS_SAVED_OPERAND_STRUCTURE'
    assert len(report['ranks'])==4 and {r['rank'] for r in report['ranks']}==set(range(4))
    for row in report['ranks']:
        assert row['status']=='COMPLETE_SAVED_OPERAND_STRUCTURE' and row['records']==2818 and row['transfers']==784
        assert row['payload_bytes']==3564480 and row['producer_identity']==expected['ranks'][str(row['rank'])]
    assert report['numerical_graph_model_performance_equivalence']=='UNASSESSED'
    return report

def read_saved(reader,root,plan,expected):
    # No rewriting plan.capture_root: producer digest covers its remote path.
    assert set(expected)=={'schema','ranks'} and expected['schema']=='GLM53_MOE_OPERAND_EXPECTED_PRODUCERS_V1'
    assert set(expected['ranks'])=={'0','1','2','3'}
    assert root.is_dir() and not any(p.is_symlink() for p in (root,*root.parents))
    assert {p.name for p in root.iterdir()}=={'rank-'+str(i) for i in range(4)}
    reports=[reader.rank(root/('rank-'+str(i)),plan,expected['ranks'][str(i)],i) for i in range(4)]
    assert all(r['semantics']==reports[0]['semantics'] for r in reports),'CROSS_RANK_REQUEST_POSITION_MISMATCH'
    for r in reports:del r['semantics']
    return dict(schema='GLM53_MOE_SAVED_OPERANDS_STRUCTURE_V2',status='PASS_SAVED_OPERAND_STRUCTURE',ranks=reports,
        original_producer_plan_sha256=reader.contract.digest(plan),reader_sha256=reader.sha(Path(reader.__file__).read_bytes()),
        expected_identity_scope='Independent candidate cgroup identity snapshots before/after requests',
        archive_root=str(root),original_capture_root=plan['capture_root'],numerical_graph_model_performance_equivalence='UNASSESSED')

def first_cohort_reader(reader):
    """Retain the actual full record/operand parser; shorten only its cohort tail."""
    import inspect
    source=inspect.getsource(reader.rank)
    tail="    complete = take('capture_complete')\n"
    assert source.count(tail)==1
    prefix=source.split(tail)[0]
    for old,new in (("len(encoded.splitlines()) == 2818","len(encoded.splitlines()) == 705"),
                    ("for unused in range(16):","for unused in range(4):")):
        assert prefix.count(old)==1;prefix=prefix.replace(old,new)
    prefix+='''    assert steps == {c['label']:(4 if c['label']=='14k-c1' else 0) for c in plan['cohorts']}
    assert cursor == len(rows) == 705 and offset == len(binary) == 356448 and transfer == 196
    return dict(schema='GLM53_MOE_FIRST_COHORT_PARTIAL_V1',status='PARTIAL_FIRST_COHORT_ONLY',
        rank=rank_id,records=len(rows),transfers=transfer,payload_bytes=len(binary),
        complete_steps=4,marked_layers_per_step=42,selected_operand_layers=[3,24,44],
        producer_identity=identity,semantic_sha256=contract.digest(semantics),
        file_sha256={n:sha(regular(path/n)) for n in ('operands.bin','records.jsonl')},
        full_capture_completeness='UNASSESSED',numerical_graph_performance='UNASSESSED')
'''
    namespace=dict(reader.__dict__);exec(compile(prefix,'<actual-reader-first-cohort-only>','exec'),namespace)
    return namespace['rank']

def partial_query(plan_path,reader_path,reader_sha,identity,rank,dest):
    import hashlib,importlib.util,json,os
    from pathlib import Path
    import sys
    sys.dont_write_bytecode=True
    assert Path('/proc/sys/kernel/random/boot_id').read_text().strip()==identity['boot']
    def born():return int(Path(f"/proc/{identity['pid']}/stat").read_text().rsplit(')',1)[1].split()[19])
    assert born()==identity['birth']
    assert hashlib.sha256(Path(reader_path).read_bytes()).hexdigest()==reader_sha
    spec=importlib.util.spec_from_file_location('partial_actual_reader',reader_path)
    reader=importlib.util.module_from_spec(spec);spec.loader.exec_module(reader)
    plan=reader.parse(reader.regular(Path(plan_path),65536));path=Path(plan['capture_root'])/('rank-'+str(rank))
    def signatures():
        return {n:(lambda s:(s.st_dev,s.st_ino,s.st_size,s.st_mtime_ns))( (path/n).stat()) for n in ('operands.bin','records.jsonl')}
    before=signatures();report=first_cohort_reader(reader)(path,plan,identity,rank)
    assert before==signatures() and born()==identity['birth'],'PARTIAL_WRITER_CHANGED_DURING_IDLE_READ'
    with Path(dest).open('x') as f:json.dump(report,f,sort_keys=True);f.write('\n');f.flush();os.fsync(f.fileno())
    print(json.dumps(dict(status='PARTIAL_FIRST_COHORT_ONLY',rank=rank),sort_keys=True))


def arm(label):
    assert re.fullmatch('codex-moe-operand-capture-v2[a-z0-9_-]*',label)
    stage_binding();parent=load('moe_reviewed_numeric_lifecycle',BASE)
    baseline=parent.candidate_env('0')  # Includes the reviewed PM4 bootstrap.
    out=G/'runs'/label;assert not out.exists() and not any(p.is_symlink() for p in (out,*out.parents))
    environment_expected=scheduler_config_expected(candidate_env(baseline,out))
    producer=load('moe_bound_producer',ASSETS/'producer.py');plan=source_contract();plan['capture_root']=CAPTURE_ROOT
    plan['request_fixture']=dict(path=str(out/'src/requests.json'),sha256=FIXTURE_SHA)
    producer.validate_plan(plan)
    parent.__file__=__file__;parent.NUMERIC,parent.NUMERIC_SHA=REQUEST,REQUEST_SHA
    parent.RUNTIME,parent.SERVE,parent.SERVE_BIN_SHA=RUNTIME,SERVE,SERVE_BIN_SHA
    parent.candidate_env=lambda adaptive:candidate_env(baseline,out) if adaptive=='0' else (_ for _ in ()).throw(AssertionError('STATIC_ONLY'))
    def prepare_capture(actual,args):
        assert actual==out and args.adaptive=='0'
        Path(CAPTURE_ROOT).mkdir(mode=0o700);(out/'captures').mkdir(mode=0o700)
        with (out/'operand-plan.json').open('x') as f:json.dump(plan,f,sort_keys=True,indent=2);f.write('\n')
        shutil.copy2(BUILD,out/'src/build-result.json');shutil.copy2(STAGE,out/'src/stage-result.json')
        for n in PINS:shutil.copy2(ASSETS/n,out/'src'/n)
        request=load('moe_helper_to_copy',REQUEST)
        for src in request.SOURCE_ASSETS:shutil.copy2(src,out/'src'/src.name)
    def candidate_snapshot(run,name):
        rows={}
        for host,rank in RANKS.items():
            dest=out/(name+'-'+host+'.json')
            code=inspect.getsource(selected_environment)+'\n'+inspect.getsource(identity_query)+'\nidentity_query('+repr(str(dest))+','+str(rank)+','+repr(environment_expected)+')\n'
            run([*parent.SSH,host,shlex.join(['sudo','-n',parent.PYTHON,'-B','-c',code])],name+'-'+host+'.jsonl',15)
            rows[host]=json.loads(dest.read_bytes())
        identities(rows,environment_expected);return rows
    def before_capture(run):
        rows=candidate_snapshot(run,'candidate-before');parent.capture_candidate_before=rows
        return rows
    def first_capture(run):
        expected=identities(parent.capture_candidate_before,environment_expected);reports={}
        for host,rank in RANKS.items():
            dest=out/('partial-'+host+'.json')
            code=inspect.getsource(first_cohort_reader)+'\n'+inspect.getsource(partial_query)+'\npartial_query('+repr(str(out/'operand-plan.json'))+','+repr(str(out/'src/read-operands.py'))+','+repr(PINS['read-operands.py'])+','+repr(expected['ranks'][str(rank)])+','+str(rank)+','+repr(str(dest))+')\n'
            run([*parent.SSH,host,shlex.join(['sudo','-n',parent.PYTHON,'-B','-c',code])],'partial-'+host+'.jsonl',15)
            report=json.loads(dest.read_bytes())
            assert report['schema']=='GLM53_MOE_FIRST_COHORT_PARTIAL_V1' and report['status']=='PARTIAL_FIRST_COHORT_ONLY'
            assert report['rank']==rank and report['producer_identity']==expected['ranks'][str(rank)]
            assert (report['records'],report['transfers'],report['payload_bytes'])==(705,196,356448)
            assert report['complete_steps']==4 and report['marked_layers_per_step']==42 and report['selected_operand_layers']==[3,24,44]
            assert report['full_capture_completeness']=='UNASSESSED'
            reports[host]=report
        assert len({r['semantic_sha256'] for r in reports.values()})==1,'PARTIAL_CROSS_RANK_REQUEST_POSITION_MISMATCH'
        with (out/'partial-first-cohort.json').open('x') as f:json.dump(dict(status='PARTIAL_FIRST_COHORT_ONLY',ranks=reports,full_capture_completeness='UNASSESSED'),f,sort_keys=True);f.write('\n')
        return reports
    def collect_capture(run,helper,actual,since):
        assert actual==out
        after=candidate_snapshot(run,'candidate-after');assert after==parent.capture_candidate_before,'CANDIDATE_PROCESS_IDENTITY_CHANGED'
        expected=identities(after,environment_expected)
        with (out/'producer-identities.json').open('x') as f:json.dump(expected,f,sort_keys=True);f.write('\n')
        for host,rank in RANKS.items():
            code=inspect.getsource(copy_rank)+'\ncopy_rank('+repr(str(Path(CAPTURE_ROOT)/('rank-'+str(rank))))+','+repr(str(out/'captures'/('rank-'+str(rank))))+','+repr(str(out/('fetch-'+host+'.json')))+','+str(rank)+')\n'
            run([*parent.SSH,host,shlex.join(['sudo','-n',parent.PYTHON,'-B','-c',code])],'fetch-'+host+'.jsonl',45)
        # Public rank API preserves the original remote plan digest while
        # independently reading the bounded snapshot; all-rank checks below.
        code=(inspect.getsource(read_saved)+'\n'
              'import importlib.util,json,os\nfrom pathlib import Path\n'
              'p=Path('+repr(str(out/'src/read-operands.py'))+')\n'
              'spec=importlib.util.spec_from_file_location("saved_reader",p);reader=importlib.util.module_from_spec(spec);spec.loader.exec_module(reader)\n'
              'plan=reader.parse(Path('+repr(str(out/'operand-plan.json'))+').read_bytes())\n'
              'expected=reader.parse(Path('+repr(str(out/'producer-identities.json'))+').read_bytes())\n'
              'value=read_saved(reader,Path('+repr(str(out/'captures'))+'),plan,expected)\n'
              'with Path('+repr(str(out/'operand-structure.json'))+').open("x") as f:json.dump(value,f,sort_keys=True);f.write("\\n");f.flush();os.fsync(f.fileno())\n')
        run([parent.PYTHON,'-B','-c',code],'operand-read.jsonl',180)
        return structure(json.loads((out/'operand-structure.json').read_bytes()),expected)
    parent.prepare_capture,parent.before_capture,parent.first_capture=prepare_capture,before_capture,first_capture
    parent.forced_journals=collect_capture
    parent.measurement_argv=lambda src,actual,phase,first_sha=None:[parent.PYTHON,'-B',str(src/'numeric-check.py'),'--run','--phase',phase,'--out',str(actual)]+(['--first-sha256',first_sha] if phase=='remaining' else [])
    source=inspect.getsource(parent.execute)
    replacements={
      "        before = snapshot('before')\n":"        before = snapshot('before')\n        assert snapshot('before-repeat') == before, 'INITIAL_PRODUCTION_IDENTITY_CHANGED'\n",
      '    for source in (helper.ORIGINAL, helper.PARSER, helper.FORCED):\n        shutil.copy2(source, src / source.name)\n':'    # Pinned request assets were copied before the helper module load.\n',
      "    helper = module('adaptive_numeric_helper', src / 'numeric-check.py')\n":"    prepare_capture(out,args)\n    helper = module('adaptive_numeric_helper', src / 'numeric-check.py')\n",
      "        support.wait_idle(out / 'idle-candidate.json')\n":"        support.wait_idle(out / 'idle-candidate.json')\n        before_capture(run)\n",
      "        run(measurement_argv(src, out), 'session.jsonl', 900)\n":
        "        run(measurement_argv(src, out, 'first'), 'session-first.jsonl', 600)\n        first_raw = (out / 'session-first.json').read_bytes()\n        first = json.loads(first_raw)\n        first_sha = hashlib.sha256(first_raw).hexdigest()\n        assert first['status'] == 'COMPLETE_REQUESTS' and not first['errors']\n        support.wait_idle(out / 'idle-after-first.json')\n        first_capture(run)\n        run(measurement_argv(src, out, 'remaining', first_sha), 'session.jsonl', 2400)\n",
      "out / 'forced-coverage.json'":"out / 'operand-structure-checked.json'",
      "            checks['same_four_boots_and_dropins'] = True\n":"            assert snapshot('after-repeat') == after, 'FINAL_PRODUCTION_IDENTITY_CHANGED'\n            checks['same_four_boots_and_dropins'] = True\n",
      "            checks['restored_strict_idle'] = True\n":"            assert snapshot('after-idle') == after, 'FINAL_IDLE_IDENTITY_CHANGED'\n            checks['restored_strict_idle'] = True\n",
}
    changed=source
    for old,new in replacements.items():assert changed.count(old)==1;changed=changed.replace(old,new)
    parent.reused_execute_original,parent.reused_execute_source=source,changed
    exec(compile(changed,'<moe-eager-request-capture-with-reviewed-restoration>','exec'),parent.__dict__)
    return parent

def local_plan():
    assert sha(BASE)==BASE_SHA and sha(TEMPLATE)==TEMPLATE_SHA and sha(STAGE_TEMPLATE)==STAGE_TEMPLATE_SHA
    assert sha(REQUEST)==REQUEST_SHA and sha(FIXTURE)==FIXTURE_SHA and sha(NIX_SITE)==NIX_SITE_SHA
    value=None if PINS is None else source_contract()
    requests=load('moe_local_request_plan',REQUEST).plan()
    return dict(status='LOCAL_PLAN_ONLY',**binding_status(),source_pins=PINS,fixture_sha256=FIXTURE_SHA,
      producer_plan=value,requests=requests,runtime=RUNTIME,launcher=SERVE,stage_sha256=STAGE_SHA,
      outer_seconds=SECONDS,launch_seconds=720,request_seconds=2400,fetch_seconds_per_rank=45,reader_seconds=180,
      first_cohort_seconds=600,partial_writer_seconds_per_rank=15,partial_writer_queries=4,extra_idle_allowance_seconds=50,
      removal_seconds=360,restoration_seconds=600,identity_seconds_per_host=15,identity_rounds=2,
      production_snapshot_rounds=5,production_snapshot_seconds_per_host=12,rank_map=RANKS,
      lifecycle_idle_seconds=50,owned_command_maximum=41,owned_cleanup_seconds_per_command=19,
      original_primary_plus_idle_and_cleanup_envelope_seconds=5534,
      added_conservative_envelope_seconds=600+60+95+50,
      primary_plus_idle_and_cleanup_envelope_seconds=6339,setup_headroom_seconds=261,
      hard_deadline_scope="Outer enforces6600s; filesystem setup has no universal duration guarantee",
      independent_expected_producer_identities='Required before/after through serving cgroups with 29 fixed scheduler environment hashes',
      first_cohort_gate='PARTIAL only: four steps, all42 marks and three selected operand bundles per step on all4 ranks',
      NIX_PYTHONPATH='Explicit empty launch assumption; exact scheduler absence expected after pinned Nix site pop; no old shadowing cause claim',
      nix_site_source=dict(path=str(NIX_SITE),sha256=NIX_SITE_SHA),
      original_production_PIDs_may_change_during_restart=True,final_identity_repeat_required=True,
      source_only_no_lease_child_GPU_HTTP_SSH_service=True,numerical_graph_performance='UNASSESSED')
def main():
    p=argparse.ArgumentParser();p.add_argument('--run',action='store_true');p.add_argument('--campaign-lock-held',action='store_true')
    p.add_argument('--adaptive',choices=('0',),default='0');p.add_argument('--label',default='codex-moe-operand-capture-v2');args=p.parse_args()
    if not args.run:print(json.dumps(local_plan(),sort_keys=True,indent=2));return 0
    stage_binding();assert args.campaign_lock_held
    return arm(args.label).execute(args)
if __name__=='__main__':raise SystemExit(main())
