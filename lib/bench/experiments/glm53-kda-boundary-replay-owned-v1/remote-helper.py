#!/usr/bin/env python3
"""Bound captured KDA replay, validated by stdlib before native imports."""
import argparse
import faulthandler
import json
import os
from pathlib import Path
import sys
import time

sys.dont_write_bytecode=True
HERE=Path(__file__).resolve().parent


def support():
    import importlib.util
    spec=importlib.util.spec_from_file_location('kda_replay_owned',HERE/'owned.py')
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);return module


def atom(path,value):
    raw=json.dumps(value,indent=2,sort_keys=True,allow_nan=False).encode()+b'\n'
    if len(raw)>32*1024**2:raise ValueError('REPORT_JSON_BOUND')
    temporary=Path(path).with_suffix(Path(path).suffix+'.tmp')
    with temporary.open('xb') as f:f.write(raw);f.flush();os.fsync(f.fileno())
    temporary.replace(path)


def libraries(owned):
    """Read loaded image identities; no dlopen, profiler or BLAS solution claim."""
    result=set()
    for line in Path('/proc/self/maps').read_text().splitlines():
        fields=line.split(maxsplit=5)
        if len(fields)==6 and fields[5].startswith('/') and Path(fields[5]).name.startswith('libamdhip64.so'):
            result.add(str(Path(fields[5]).resolve()))
    return [dict(path=p,sha256=owned.sha(p)) for p in sorted(result)]


def mapped_providers(owned):
    result={'HIP':set(),'HSA':set()}
    for line in Path('/proc/self/maps').read_text().splitlines():
        fields=line.split(maxsplit=5)
        if len(fields)!=6 or not fields[5].startswith('/'):continue
        p=Path(fields[5])
        for name,prefix in [('HIP','libamdhip64.so'),('HSA','libhsa-runtime64.so')]:
            if p.name.startswith(prefix):result[name].add(str(p.resolve()))
    return {name:[dict(path=p,sha256=owned.sha(p)) for p in sorted(paths)] for name,paths in result.items()}


def check_serving_provider(owned,marker):
    bootstrap=sys.modules.get('sitecustomize')
    owned.need(bootstrap is not None and getattr(bootstrap,'__file__',None) is not None
               and str(Path(bootstrap.__file__).resolve())==marker['bootstrap']['path']
               and owned.sha(bootstrap.__file__)==marker['bootstrap']['sha256'],'ACTUAL_LOADED_SERVING_BOOTSTRAP')
    owned.need(all(os.environ.get(k)==v for k,v in marker['launch_environment'].items())
               and not os.environ.get('NIX_PYTHONPATH'),'ACTUAL_SERVING_BOOTSTRAP_ENVIRONMENT')
    result=dict(bootstrap=marker['bootstrap'],launch_environment={k:os.environ[k] for k in marker['launch_environment']},
        mapped_libraries=mapped_providers(owned),observation_scope=owned.SERVING_MAPPING_SCOPE)
    owned.need(result==owned.serving_report_expected(marker),'ACTUAL_EXCLUSIVE_SERVING_HIP_HSA_PROVIDER')
    return result


def run(plan,out):
    deadline=float(time.monotonic()+600)
    owned=support()
    # Complete capture and every byte/source/provider/parameter pin first.
    component,reader,values,parameters,provider=owned.verify(HERE,plan)
    owned.need(Path(out).parent.is_dir() and not Path(out).exists(),'FRESH_OUTPUT')
    for rank in range(4):owned.need(not (Path(out).parent/('rank-'+str(rank))).exists(),'FRESH_RANK_OUTPUTS')
    refs=plan['bindings']['completed_capture'];capture_plan=values['capture_plan'];ids=values['identities']['ranks']
    packet=values['packet']
    progress_module=owned.load(HERE/'progress.py','kda_replay_original_progress')
    progress=progress_module.Progress(Path(out))
    summary=dict(schema='GLM53_KDA_BOUNDARY_REPLAY_OWNED_REPORT_V1',status='RUNNING',completed_ranks=[],ranks=[],
                 numerical_pass=False,model_quality='UNASSESSED',causal_attribution='UNASSIGNED',timing='NOT_COLLECTED',
                 capture_root_receipt_sha256=refs['packet']['sha256'],runtime=plan['runtime'],provider_environment=provider,
                 capture_source_runtime=capture_plan['runtime'],shared_fixture_seconds=600,
                 source_scope='Four TP source shards executed sequentially on one GPU, each isolated one-sequence suffix; original packed peer grid unreplicated')
    packed=plan['schema']==owned.PACKED_SCHEMA
    if packed:
        summary.update(schema=owned.PACKED_REPORT_SCHEMA,source_scope='Four TP shards sequentially on one GPU; captured logical all-peer primitives and matched isolated target whole/split controls. Original physical padding/cache bookkeeping unreplicated.')
    atom(out,summary)
    faulthandler.dump_traceback_later(60,repeat=True)
    writer=None;rank_report=None;rank_dir=None
    try:
        with progress.stage('torch-import'):
            import torch
            owned.need(str(Path(sys.executable).resolve())==str(Path(provider['python']['path']).resolve())
                       and owned.sha(sys.executable)==provider['python']['sha256'],'EXECUTING_PROVIDER_PYTHON')
            owned.need(str(Path(torch.__file__).resolve())==str(Path(provider['modules']['torch']['path']).resolve())
                       and owned.sha(torch.__file__)==provider['modules']['torch']['sha256'],'EXECUTING_TORCH_PROVIDER')
        if 'original_serving_provider' in plan:
            import triton
            owned.need(Path(triton.__file__).resolve()==Path(provider['modules']['triton']['path']).resolve()
                       and owned.sha(triton.__file__)==provider['modules']['triton']['sha256'],'EXECUTING_TRITON_PROVIDER')
            summary['original_serving_provider_before']=check_serving_provider(owned,plan['original_serving_provider'])
            atom(out,summary)
        torch.set_num_threads(1)
        with progress.stage('GPU-initialization'):
            torch.cuda.init();torch.cuda.reset_peak_memory_stats(0)
            owned.need(torch.cuda.device_count()==1 and torch.cuda.get_device_properties(0).gcnArchName.split(':')[0]=='gfx1151','SINGLE_GFX1151_GPU')
            hip=dict(path=str(Path(plan['HIP_library']['path']).resolve()),sha256=plan['HIP_library']['sha256'])
            owned.need(libraries(owned)==[hip],'ACTUAL_LOADED_HIP_PROVIDER')
            summary['loaded_HIP_before']=libraries(owned)
        with progress.stage('kernel-import'):
            import sglang
            import triton
            from sglang.kernels.ops.mamba.causal_conv1d_triton import causal_conv1d_fn,causal_conv1d_update
            from sglang.srt.layers.attention.linear.kernels.kda_triton import TritonKDAKernel
            from sglang.kernels.ops.attention.fla import kda
            owned.need(Path(sglang.__file__).resolve().parent==Path(plan['runtime'])/'lib/python3.13/site-packages/sglang','EXECUTING_PACKAGE_PATH')
            owned.need(Path(triton.__file__).resolve()==Path(provider['modules']['triton']['path']).resolve()
                       and owned.sha(triton.__file__)==provider['modules']['triton']['sha256'],'EXECUTING_TRITON_PROVIDER')
        def memory():
            row={key:getattr(torch.cuda,key)(0) for key in ('memory_allocated','memory_reserved','max_memory_allocated','max_memory_reserved')}
            owned.need(all(type(v) is int and 0<=v<1<<30 for v in row.values()),'STRICT_MEMORY_BOUND');return row
        summary['memory_startup']=memory();kernel=TritonKDAKernel()
        for rank in range(4):
            owned.need(time.monotonic()<deadline,'SHARED_600S_FIXTURE_DEADLINE')
            rank_dir=Path(out).parent/('rank-'+str(rank));rank_dir.mkdir(mode=0o700)
            directory=HERE/'capture'/owned.HOSTS[rank]
            # Recheck exact saved inputs immediately before consumption.
            with progress.stage('saved-reader-rank',rank=rank):
                data=reader.read_rank(directory,capture_plan,rank,ids[str(rank)])
                if packed:
                    component.packed_replay_inputs(data,capture_plan,reader=reader)
                else:
                    owned.need(reader.analyze_rank(data,capture_plan)['lifecycle_joins_exact'],'REQUIRED_JOIN_DRIFT')
            writer=component.SnapshotWriter(rank_dir/'replay.bin');rank_report={}
            def persist(value):
                value['snapshots']=writer.receipt();atom(rank_dir/'report.json',value)
            try:
                if packed:
                    component.native_packed_cases(torch,kernel,kda,causal_conv1d_fn,causal_conv1d_update,reader,data,capture_plan,
                        parameters[rank],progress,rank_report,persist,writer,memory,deadline,replay_plan=plan['packed_replay']['per_rank'][rank])
                else:
                    component.native_cases(torch,kernel,kda,causal_conv1d_fn,causal_conv1d_update,reader,data,capture_plan,
                                           parameters[rank],progress,rank_report,persist,writer,memory,deadline)
            finally:
                if writer is not None:
                    rank_report['snapshots']=writer.receipt();atom(rank_dir/'report.json',rank_report);writer.close();writer=None
            if packed:
                row=owned.validate_rank(rank_dir,rank_report,component,rank,packed_spec=plan['packed_replay']['per_rank'][rank],rank_data=data,capture_plan=capture_plan,reader=reader)
            else:
                row=owned.validate_rank(rank_dir,rank_report,component,rank)
            summary['ranks'].append(dict(**row,report_sha256=owned.sha(rank_dir/'report.json')))
            summary['completed_ranks'].append(rank);atom(out,summary)
            del data,rank_report
            rank_report=None;rank_dir=None
        summary.update(status='COMPLETE_FOUR_SHARD_DIAGNOSTIC_WITHOUT_NUMERICAL_PASS',memory_final=memory(),loaded_HIP_after=libraries(owned))
        if 'original_serving_provider' in plan:
            summary['original_serving_provider_after']=check_serving_provider(owned,plan['original_serving_provider'])
        owned.need(summary['loaded_HIP_after']==[hip] and time.monotonic()<deadline,'PROVIDER_AND_SHARED_FINAL_DEADLINE')
        atom(out,summary);owned.validate_output(Path(out).parent,component,plan,provider=provider,reader_report=values['reader_report'])
        progress.emit('COMPLETE','kda-boundary-replay');return 0
    except BaseException as error:
        summary.update(status='FAILED_REPLAY_WITH_PARTIAL_EVIDENCE',error_type=type(error).__name__)
        if rank_dir is not None:
            summary['partial_rank']=rank_dir.name
            if rank_report is not None:
                rank_report.update(status='FAILED_PARTIAL_REPLAY',error_type=type(error).__name__)
                if writer is not None:rank_report['snapshots']=writer.receipt()
                atom(rank_dir/'report.json',rank_report)
        atom(out,summary);atom(Path(out).parent/'failure.json',dict(error_type=type(error).__name__,partial_evidence_retained=True))
        raise
    finally:
        if writer is not None:writer.close()
        faulthandler.cancel_dump_traceback_later()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode',choices=('cpu','run'));parser.add_argument('--plan',type=Path,required=True)
    parser.add_argument('--out',type=Path);parser.add_argument('--campaign-lock-held',action='store_true');args=parser.parse_args()
    plan=json.loads(args.plan.read_bytes());owned=support()
    if args.mode=='cpu':
        owned.verify(HERE,plan)
        print(json.dumps(dict(status='CPU_BOUND_CAPTURE_PROVIDER_REPLAY_INPUTS_PASS',native_or_lease=False)));return 0
    owned.need(args.campaign_lock_held and args.out is not None,'EXISTING_OWNED_INTERFACE_REQUIRED')
    return run(plan,args.out)


if __name__=='__main__':raise SystemExit(main())
