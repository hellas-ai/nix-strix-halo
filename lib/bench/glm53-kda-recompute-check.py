#!/usr/bin/env python3
"""Local-first derivative of the completed trained-safe-gate fixture.

Only an explicit run under the existing guardian initializes HIP. The two
recompute lanes share exact conv/QKV/gate/state bytes and diagonal fusion.
This is a numerical discriminator, with no timing or model-equivalence claim.
"""
import argparse
import ast
from contextlib import contextmanager
import faulthandler
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import shutil
import sys
from types import SimpleNamespace as NS

sys.dont_write_bytecode = True
G = Path('/mnt/Home/src/nixos-config/artifacts/glm53-campaign')
ORIGINAL = G / 'prefill/codex/safe-gate-fixture-v4'
ORIGINAL_MANIFEST = 'e4201d9f5f2f9c82f388568797045c4c672dba397cb4af3b35da34ef7d4b7399'
BASE_SHA = 'ab4550dd95b2d9e8f054d2574724a242f8cb7b238a98882a6da8e6f2f22a7f89'
GUARDIAN_SHA = '9f9a00fc7abf33b195e5bde4cc91ae9e8ae5aa66889478ab7a2d1aefbee76d58'
RUNTIME = '/nix/store/96558ww9zkpjw9igr00m6lhabva6xjj2-sglang-rocm-gfx1151-0.5.20'
LENGTHS = (1024, 1277, 539)
LIMIT = 1 << 30


def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def fresh(path):
    path = Path(path).absolute()
    for p in (path, *path.parents):
        if p.is_symlink(): raise RuntimeError('Output symlink refused')
    if path.exists(): raise RuntimeError('Existing output refused')
    if path.is_relative_to(ORIGINAL) or path.is_relative_to(Path('/nix/store')):
        raise RuntimeError('Protected output refused')
    return path


def write(path, value):
    with Path(path).open('x') as stream:
        json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write('\n'); stream.flush(); os.fsync(stream.fileno())


def check_memory(result):
    for key in ('memory_allocated','memory_reserved','max_memory_allocated','max_memory_reserved'):
        if type(result[key]) is not int or result[key] < 0:
            raise RuntimeError('Invalid allocator receipt')
    if result['max_memory_allocated'] >= LIMIT or result['max_memory_reserved'] >= LIMIT:
        raise RuntimeError('Fixture allocator exceeded strict1GiB bound')
    return result


def original():
    assert sha(ORIGINAL / 'manifest.json') == ORIGINAL_MANIFEST
    manifest = json.loads((ORIGINAL / 'manifest.json').read_bytes())
    for name, pin in manifest['files'].items():
        assert sha(ORIGINAL / name) == pin
    assert sha(ORIGINAL / 'remote-helper.py') == BASE_SHA
    assert sha(ORIGINAL / 'remote-guardian.py') == GUARDIAN_SHA
    return json.loads((ORIGINAL / 'plan.json').read_bytes())


def plan():
    p = original()
    here = Path(__file__).parent
    metadata_source = here / 'kda-recompute-wrapper/check-metadata.py'
    metadata_receipt = here / 'results/glm53-kda-recompute-metadata-cpu-v1.json'
    metadata = json.loads(metadata_receipt.read_bytes())
    assert metadata['status'] == 'ACTUAL_SOURCE_CPU_METADATA_PASS' and metadata['GPU_initialized'] is False
    assert len(metadata['cases']) == 5
    p.update(schema='GLM53_KDA_RECOMPUTE_DIAGNOSTIC_V1',
             remote_helper_sha256=sha(__file__), reused_helper_sha256=BASE_SHA,
             original_manifest_sha256=ORIGINAL_MANIFEST, lengths=list(LENGTHS),
             diagonal_policy='Native default per length, held identical across recompute lanes; checkpoint reference fixes the full1277 diagonal=False',
             cold_split=[1024, 576, 448],
             different_arithmetic_criterion='Finite errors only; no tolerance PASS for recompute on/off',
             same_arithmetic_criterion='Checkpoint and cold/split state/history/output bits exact; wrong valid snapshot/window must differ',
             CPU_metadata_proof=dict(source_file='check-metadata.py', source_sha256=sha(metadata_source),
                                     receipt_file='metadata-cpu.json', receipt_sha256=sha(metadata_receipt),
                                     actual_installed_CPU_cases=5, GPU_initialized=False),
             bounds=dict(fixture_seconds=600, guardian_seconds=630, parent_seconds=660,
                         max_allocated_bytes=LIMIT, max_reserved_bytes=LIMIT),
             scope='Synthetic activations with original trained layer0/22/44 TP0 bytes; KDA/conv sources equal ixij. No full-model or performance claim.')
    return p


def base(plan):
    path = Path(plan['_bundle']) / 'trained-base.py'
    assert sha(path) == BASE_SHA
    spec = importlib.util.spec_from_file_location('trained_recompute_base', path)
    module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    return module


def source_contract(plan):
    package = Path(plan['runtime']) / 'lib/python3.13/site-packages/sglang'
    assert plan['runtime'] == RUNTIME and plan['lower_bound'] == -5.0
    assert plan['layers'] == [0, 22, 44] and plan['lengths'] == list(LENGTHS)
    for name, rec in plan['source_inventory'].items(): assert sha(package / name) == rec['sha256']
    tree = ast.parse((package / 'kernels/ops/attention/fla/kda.py').read_text())
    calls = [n for n in ast.walk(tree) if isinstance(n, ast.Call)
             and isinstance(n.func, ast.Name) and n.func.id == 'chunk_kda_fwd_intra']
    assert len(calls) == 1
    kw = {n.arg: n.value for n in calls[0].keywords}
    for k in ('fuse_recompute', 'fuse_diagonal'):
        assert isinstance(kw[k], ast.Name) and kw[k].id == '_small_grid'
    return {'native_call_count': 1, 'native_diagonal_selector': '_small_grid',
            'native_recompute_selector': '_small_grid', 'runtime_sources_pinned': True}


@contextmanager
def forced_recompute(module, enabled, records, *, diagonal=None):
    """Override a Python dispatch keyword, never the installed kernel source."""
    original_fn = module.chunk_kda_fwd_intra
    def dispatch(*args, **kwargs):
        if args or type(kwargs.get('fuse_recompute')) is not bool or type(kwargs.get('fuse_diagonal')) is not bool:
            raise RuntimeError('Unsupported native fusion dispatch contract')
        if kwargs.get('safe_gate') is not True or kwargs.get('chunk_size') != 64:
            raise RuntimeError('Unsupported native safe-gate/chunk contract')
        q = kwargs['q']; chunks = kwargs['chunk_indices'].shape[0]
        if q.shape[0] != 1 or q.shape[-2:] != (16, 128):
            raise RuntimeError('Unsupported native QKV geometry')
        expected = chunks * 16 <= 256
        if kwargs['fuse_diagonal'] != expected or kwargs['fuse_recompute'] != expected:
            raise RuntimeError('Native selector no longer matches qualified source')
        forwarded = dict(kwargs); forwarded['fuse_recompute'] = bool(enabled)
        if diagonal is not None: forwarded['fuse_diagonal'] = bool(diagonal)
        records.append(dict(tokens=q.shape[1], chunks=chunks, native_diagonal=expected,
                            effective_diagonal=forwarded['fuse_diagonal'],
                            native_recompute=expected, effective_recompute=bool(enabled),
                            scope='Host Python dispatch, not GPU execution count'))
        return original_fn(**forwarded)
    module.chunk_kda_fwd_intra = dispatch
    try: yield
    finally: module.chunk_kda_fwd_intra = original_fn


def verify(p):
    assert sha(__file__) == p['remote_helper_sha256']
    assert p['reused_helper_sha256'] == BASE_SHA
    source_contract(p)
    for name, key in [('source_file', 'source_sha256'), ('receipt_file', 'receipt_sha256')]:
        assert sha(Path(p['_bundle']) / p['CPU_metadata_proof'][name]) == p['CPU_metadata_proof'][key]
    m = base(p); m.parameter_verify(p)
    return m


def prepare(out):
    out = fresh(out); out.mkdir()
    p = plan()
    shutil.copy2(__file__, out / 'remote-helper.py')
    shutil.copy2(ORIGINAL / 'remote-helper.py', out / 'trained-base.py')
    shutil.copy2(ORIGINAL / 'remote-guardian.py', out / 'remote-guardian.py')
    here = Path(__file__).parent
    shutil.copy2(here / 'kda-recompute-wrapper/check-metadata.py', out / 'check-metadata.py')
    shutil.copy2(here / 'results/glm53-kda-recompute-metadata-cpu-v1.json', out / 'metadata-cpu.json')
    for rec in p['parameters']: shutil.copy2(ORIGINAL / rec['file'], out / rec['file'])
    write(out / 'plan.json', p)
    parent = Path(__file__).with_name('kda-recompute-wrapper') / 'parent-arm.py'
    text = parent.read_text()
    for key, value in [('UNSEALED_BUNDLE', str(out)), ('UNSEALED_HELPER', sha(out / 'remote-helper.py')),
                       ('UNSEALED_PLAN', sha(out / 'plan.json'))]:
        assert text.count(key) == 1; text = text.replace(key, value)
    (out / 'parent-arm.py').write_text(text)
    pp = dict(p, _bundle=str(out))
    verify(pp)
    write(out / 'cpu.json', dict(status='CPU_SOURCE_FUSION_BINDING_PASS', source_contract=source_contract(pp),
                                 trained_parameter_byte_hashes_verified=True, GPU_initialized=False,
                                 scope='Source and immutable bytes only; native numerical results not measured'))
    manifest = dict(schema='GLM53_KDA_RECOMPUTE_BUNDLE_V1', runtime=RUNTIME,
                    files={v.name: sha(v) for v in out.iterdir() if v.is_file()},
                    status='PREPARED_SOURCE_CPU_ONLY_GPU_NOT_RUN', bounds=p['bounds'])
    write(out / 'manifest.json', manifest)
    return manifest


def gpu_run(p, output):
    m = verify(p); progress = m.Progress(output)
    faulthandler.dump_traceback_later(60, repeat=True)
    try:
        with progress.stage('torch-import'): import torch
        torch.set_num_threads(1)
        tile = {k: int(os.environ.get(k,v)) for k,v in {'SGLANG_GDN_CHUNK_H_BV':32,
                'SGLANG_GDN_CHUNK_H_NUM_WARPS':4,'SGLANG_GDN_CHUNK_H_NUM_STAGES':2}.items()}
        if list(tile.values()) != [32,4,2]: raise RuntimeError('Unqualified tile environment')
        with progress.stage('cuda-initialization'):
            torch.cuda.init(); torch.cuda.reset_peak_memory_stats(0)
            arch = torch.cuda.get_device_properties(0).gcnArchName
            if arch.split(':')[0] != 'gfx1151': raise RuntimeError('Unqualified GPU architecture')
        with progress.stage('kernel-import'):
            import sglang
            from sglang.kernels.ops.mamba.causal_conv1d_triton import causal_conv1d_fn
            from sglang.srt.layers.attention.linear.kernels.kda_triton import TritonKDAKernel
            from sglang.kernels.ops.attention.fla import kda
            assert Path(sglang.__file__).resolve().parent == m.package(p)
        kernel = TritonKDAKernel(); device = torch.device('cuda:0')
        copy = m.method(p, 'srt/layers/attention/hybrid_linear_attn_backend.py', '_track_mamba_state_extend', {})
        def memory():
            result = {k: getattr(torch.cuda,k)(0) for k in ('memory_allocated','memory_reserved','max_memory_allocated','max_memory_reserved')}
            return check_memory(result)
        def bits(v):
            x = v.detach().cpu().contiguous()
            return dict(shape=list(x.shape),dtype=str(x.dtype),sha256=hashlib.sha256(x.view(torch.uint8).numpy().tobytes()).hexdigest())
        def compare(a,b):
            value = m.compare(torch,a,b,0,0)
            if not value['finite']: raise RuntimeError('Nonfinite positive compared tensor')
            value['errors'] = m.errors(torch,a,b)
            return value
        report = dict(status='RUNNING', runtime=p['runtime'], GPU_arch=arch, lower_bound=-5.,
                      original_manifest_sha256=ORIGINAL_MANIFEST, parameters=p['parameters'],
                      memory=dict(startup=memory(),limit_allocated_reserved_bytes=LIMIT), cases=[], splits=[],
                      scope=p['scope'], effective_tile_environment=tile, numerical_equivalence='UNASSESSED',
                      timing_claim=False, production_runtime_or_model_mutation=False)
        def persist(): output.write_text(json.dumps(report,indent=2,sort_keys=True,allow_nan=False)+'\n')
        persist()
        for layer in p['layers']:
            trained = m.load_trained(p,torch,layer)
            weights=trained['conv'].to(device); alog=trained['A_log'].to(device); bias=trained['dt_bias'].to(device)
            for dtype in ([torch.bfloat16,torch.float32] if layer == 0 else [torch.bfloat16]):
                for length in LENGTHS:
                    generator=torch.Generator().manual_seed(p['seed']+layer+length)
                    raw=(torch.randn(length,6144,generator=generator,dtype=torch.float32)*torch.tensor([.125,.5,1.,4.],dtype=torch.float32)[torch.arange(length)%4,None]).to(torch.bfloat16).to(device)
                    seed=(torch.randn(16,128,128,generator=generator,dtype=torch.float32)*32.).to(device)
                    history=(torch.randn(3,6144,generator=generator,dtype=torch.float32)*.5).to(torch.bfloat16).to(device)
                    a,b=m.controlled_gates(torch,trained,length,dtype);a=a.to(device);b=b.to(device)
                    label=f'layer{layer}-{str(dtype).split(".")[-1]}-T{length}'
                    def conv(values, initial_history, has_initial, prefix=0):
                        backing=torch.full((3,3,3,6144),19.,device=device,dtype=torch.bfloat16)
                        cs=backing[:,1];cs[0].copy_(initial_history)
                        _,meta,receipt=m.metadata(p,torch,[prefix],[len(values)],adaptive=False,track_rows={0},ceiling=1024)
                        if meta.has_mamba_track_mask:
                            cs[meta.conv_states_mask_indices.to(device)]=values[meta.track_conv_indices.to(device)]
                        y=causal_conv1d_fn(values.transpose(0,1),weights,None,conv_states=cs.transpose(-1,-2),
                            query_start_loc=torch.tensor([0,len(values)],device=device,dtype=torch.int32),
                            seq_lens_cpu=[len(values)],cache_indices=torch.tensor([0],device=device,dtype=torch.int32),
                            has_initial_state=torch.tensor([has_initial],device=device),activation='silu',validate_data=True).transpose(0,1)
                        if not bool((backing[:,[0,2]]==19).all() and (cs[2]==19).all()):
                            raise RuntimeError('Conv neighboring layer/slot canary changed')
                        if not meta.has_mamba_track_mask and not bool((cs[1]==19).all()):
                            raise RuntimeError('Untracked conv slot canary changed')
                        return y.clone(),cs[0].clone(),cs[1].clone() if meta.has_mamba_track_mask else None,receipt
                    with progress.stage('common-conv',label=label): common,final_history,conv_donation,conv_meta=conv(raw,history,True)
                    def extend(qkv, aa, bb, initial, prefix, mode, *, diagonal=None, wrong=None):
                        n=len(qkv); backing=torch.full((3,3,16,128,128),17.,device=device,dtype=torch.float32)
                        ss=backing[:,1];ss[0].copy_(initial)
                        fb,meta,metadata=m.metadata(p,torch,[prefix],[n],adaptive=False,track_rows={0},ceiling=1024)
                        for key,value in vars(meta).items():
                            if isinstance(value,torch.Tensor):setattr(meta,key,value.to(device))
                        track=torch.full((1,16,128,128),float('nan'),device=device,dtype=torch.float32) if meta.track_ssm_h_src.numel() else None
                        if wrong is not None:
                            if track is None: raise RuntimeError('Wrong snapshot negative has no interior source')
                            meta.track_chunk_idx[0]=wrong
                        q,k,v=[x.unflatten(-1,(16,128)).unsqueeze(0).clone() for x in qkv.split(2048,dim=-1)]
                        calls=[]
                        with forced_recompute(kda,mode,calls,diagonal=diagonal):
                            out,h=kernel.extend(q,k,v,aa.unflatten(-1,(16,128)).clone(),bb.clone(),ssm_states=ss,
                                cache_indices=torch.tensor([0],device=device,dtype=torch.int32),
                                query_start_loc=torch.tensor([0,n],device=device,dtype=torch.int32),A_log=alog,dt_bias=bias,
                                lower_bound=-5.,beta_is_raw=True,return_intermediate_states=True,track_state=track,
                                track_chunk_idx=meta.track_chunk_idx if track is not None else None)
                        if len(calls)!=1: raise RuntimeError('Missing/extra native intra dispatch')
                        if meta.has_mamba_track_mask:copy(NS(),fb,h,ss,meta,h_track_buf=track)
                        if not bool((backing[:,[0,2]]==17).all() and (ss[2]==17).all()):
                            raise RuntimeError('Layer/slot canary changed')
                        return NS(out=out.clone(),state=ss[0].clone(),checkpoint=ss[1].clone() if meta.has_mamba_track_mask else None,
                                  metadata=metadata,dispatch=calls[0],canaries='PASS')
                    with progress.stage('recompute-pair',label=label):
                        left=extend(common,a,b,seed,0,False);right=extend(common,a,b,seed,0,True)
                    rec=dict(label=label,layer=layer,length=length,raw_gate_dtype=str(dtype),
                             inputs={k:bits(v) for k,v in [('raw',raw),('common_QKV',common),('raw_a',a),('raw_beta',b),('initial_state',seed),('initial_history',history)]},
                             trained_loaded_hashes={k:bits(v) for k,v in [('conv_weights',weights),('A_log',alog),('dt_bias',bias)]},
                             dispatch_off=left.dispatch,dispatch_on=right.dispatch,
                             output_on_vs_off=compare(right.out,left.out),state_on_vs_off=compare(right.state,left.state),
                             checkpoint_on_vs_off=compare(right.checkpoint,left.checkpoint) if left.checkpoint is not None else None,
                             criterion='FINITE_ERRORS_ONLY_NO_TOLERANCE_OR_MODEL_EQUIVALENCE_PASS',canaries='PASS')
                    effective=trained['A_log'].double().reshape(1,1,16,1).exp()*(a.detach().cpu().double().unflatten(-1,(16,128))+trained['dt_bias'].double().reshape(1,1,16,128))
                    rec['gate_controls']=[dict(intended_sigmoid_argument=x,achieved_min=float(effective[:,i::5].min()),
                                                achieved_max=float(effective[:,i::5].max())) for i,x in enumerate((-10,-2,0,2,10))]
                    rec['raw_beta_controls']=[-10,0,10]
                    if length==1277:
                        positives=[];negatives=[]
                        with progress.stage('checkpoint-conv-reference',label=label):
                            ref_conv,ref_history,_,_=conv(raw[:1024],history,True)
                            conv_prefix=compare(common[:1024],ref_conv)
                            if not conv_prefix['exact_bits']:raise RuntimeError('Checkpoint conv prefix bits differ')
                        for mode,full in [(False,left),(True,right)]:
                            with progress.stage('same-arithmetic-checkpoint',label=label,recompute=mode):
                                ref=extend(common[:1024],a[:,:1024],b[:,:1024],seed,0,mode,diagonal=False)
                                pos=compare(full.checkpoint,ref.state)
                                if not pos['exact_bits']: raise RuntimeError('Same-arithmetic checkpoint bits differ')
                                indices=torch.tensor(full.metadata['conv_indices'],device=device,dtype=torch.int64)
                                if full.metadata['conv_indices']!=conv_meta['conv_indices']:raise RuntimeError('Conv/SSM source metadata diverged')
                                donor_history=conv_donation
                                hist=compare(donor_history,ref_history)
                                if not hist['exact_bits']:raise RuntimeError('Same-arithmetic checkpoint history bits differ')
                                bad_histories=[compare(raw[indices+d][0],donor_history) for d in (-1,1)]
                                if any(x['different_bits']==0 for x in bad_histories):raise RuntimeError('Wrong valid history window did not reject')
                                positives.append(dict(recompute=mode,state=pos,history=hist,conv_prefix=conv_prefix,
                                                      metadata=full.metadata,dispatch_reference=ref.dispatch,
                                                      wrong_valid_history_windows=bad_histories))
                                for wrong in (15,17):
                                    neg=extend(common,a,b,seed,0,mode,wrong=wrong)
                                    error=compare(neg.checkpoint,full.checkpoint)
                                    if error['different_bits']==0: raise RuntimeError('Wrong snapshot negative did not reject')
                                    negatives.append(dict(recompute=mode,snapshot_index=wrong,difference=error))
                            del ref,neg
                        rec['same_arithmetic_checkpoint_exact']=positives;rec['wrong_snapshot_negatives']=negatives
                    report['cases'].append(rec); del left,right
                    if length==1024:
                        zero=torch.zeros_like(seed);zero_history=torch.zeros_like(history)
                        with progress.stage('cold-split-common-conv',label=label):
                            cold,full_history,full_donor_history,_=conv(raw,zero_history,False)
                            first,first_history,_,_=conv(raw[:576],zero_history,False)
                            second,split_history,split_donor_history,_=conv(raw[576:],first_history,True,prefix=576)
                            conv_cmp=compare(cold,torch.cat((first,second)));hist_cmp=compare(full_history,split_history)
                            donated_history_cmp=compare(full_donor_history,split_donor_history)
                            if not all(v['exact_bits'] for v in (conv_cmp,hist_cmp,donated_history_cmp)):raise RuntimeError('Same-input conv split bits differ')
                        for mode in (False,True):
                            with progress.stage('cold1024-versus576plus448',label=label,recompute=mode):
                                full=extend(cold,a,b,zero,0,mode)
                                prefix=extend(cold[:576],a[:,:576],b[:,:576],zero,0,mode)
                                suffix=extend(cold[576:],a[:,576:],b[:,576:],prefix.state,576,mode)
                                state_cmp=compare(full.state,suffix.state);out_cmp=compare(full.out,torch.cat((prefix.out,suffix.out),dim=1))
                                donation=compare(full.checkpoint,suffix.checkpoint)
                                report['splits'].append(dict(label=label,recompute=mode,state=state_cmp,output=out_cmp,
                                    donated_state=donation,conv=conv_cmp,history=hist_cmp,
                                    donated_history=donated_history_cmp,
                                    dispatch=[full.dispatch,prefix.dispatch,suffix.dispatch],metadata=[full.metadata,prefix.metadata,suffix.metadata],
                                    exact_bits=all(v['exact_bits'] for v in (state_cmp,out_cmp,donation,conv_cmp,hist_cmp,donated_history_cmp)),
                                    criterion='SAME_ARITHMETIC_BITS_EXACT_NO_RELAXED_TOLERANCE',canaries='PASS'))
                            del full,prefix,suffix
                        del cold,first,second
                    report['memory']['current']=memory();persist()
                    del common,raw,a,b,seed,history
        report['same_arithmetic_status']='EXACT' if all(v['exact_bits'] for v in report['splits']) else 'DIFFERENCE_REQUIRES_REVIEW'
        report['status']='KDA_RECOMPUTE_ERRORS_REPORTED' if report['same_arithmetic_status']=='EXACT' else 'KDA_SPLIT_DIFFERENCE_REQUIRES_REVIEW'
        report['memory']['final']=memory();persist();progress.emit('END','runner',status=report['status'])
        return report
    except BaseException as e:
        failure=dict(status='FIXTURE_FAILED',error_type=type(e).__name__,GPU_numerical_qualification=False)
        if 'torch' in locals() and torch.cuda.is_initialized():
            failure['memory']={k:getattr(torch.cuda,k)(0) for k in ('memory_allocated','memory_reserved','max_memory_allocated','max_memory_reserved')}
        write(output.parent/'failure.json',failure)
        progress.emit('ERROR','runner',error_type=type(e).__name__)
        raise
    finally: faulthandler.cancel_dump_traceback_later()


def main():
    ap=argparse.ArgumentParser(description=__doc__);sub=ap.add_subparsers(dest='action')
    sub.add_parser('plan')
    p=sub.add_parser('prepare');p.add_argument('--out',type=Path,required=True)
    p=sub.add_parser('cpu');p.add_argument('--out',type=Path,required=True)
    p=sub.add_parser('run');p.add_argument('--plan',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    p.add_argument('--campaign-lock-held',action='store_true',required=True)
    args=ap.parse_args()
    if args.action in (None,'plan'):print(json.dumps(plan(),indent=2));return
    if args.action=='prepare':print(json.dumps(prepare(args.out)));return
    if args.action=='cpu':
        p=plan();p['_bundle']=str(ORIGINAL)
        # The original helper is named remote-helper.py; no copy or import is needed for this source-only receipt.
        assert all(sha(ORIGINAL/r['file'])==r['selected_sha256'] for r in p['parameters'])
        result=dict(status='CPU_SOURCE_FUSION_BINDING_PASS',source_contract=source_contract(p),
                    parameters_hashes_verified=True,
                    GPU_initialized=False,native_numerical_results='NOT_MEASURED')
        write(fresh(args.out),result);print(json.dumps(result));return
    output=fresh(args.out)
    for n in ('progress.json','progress.jsonl','progress.json.tmp','failure.json'):fresh(output.parent/n)
    p=json.loads(args.plan.read_bytes());p['_bundle']=str(args.plan.parent)
    if output.is_relative_to(args.plan.parent.resolve()):raise RuntimeError('Output inside source bundle refused')
    result=gpu_run(p,output)
    if result['status']!='KDA_RECOMPUTE_ERRORS_REPORTED':raise SystemExit(3)


if __name__=='__main__':main()
