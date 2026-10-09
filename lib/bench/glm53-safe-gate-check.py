#!/usr/bin/env python3
"""Freeze a trained-safe-gate KDA checkpoint and recurrence diagnostic fixture.

prepare uses stdlib only. cpu imports torch but creates CPU tensors only.
run requires a parent-owned campaign lock and a separately authorized GPU slot.
This helper does not contact the API, acquire the lock, or change services.
"""
import argparse
import ast
import faulthandler
import hashlib
import importlib.util
import json
import math
import os
import shutil
import struct
from datetime import datetime, timezone
import sys
import time
from collections import namedtuple
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace as NS

RUNTIME = "/nix/store/96558ww9zkpjw9igr00m6lhabva6xjj2-sglang-rocm-gfx1151-0.5.20"



class Progress:
    """Durable host-stage evidence; END means call returned, not GPU synchronization."""
    def __init__(self, output):
        self.directory = output.parent
        self.started = time.monotonic()
        self.sequence = 0
        self.emit("START", "runner", pid=os.getpid(),
                  timing_scope="Host stage position only; no kernel or model timing claim")

    def emit(self, event, stage, **details):
        self.sequence += 1
        record = {"schema": "GLM53_SAFE_GATE_PROGRESS_V1", "sequence": self.sequence, "event": event, "stage": stage,
                  "utc": datetime.now(timezone.utc).isoformat(), "wall_time_ns": time.time_ns(),
                  "host_elapsed_seconds": time.monotonic()-self.started, **details}
        line = json.dumps(record, sort_keys=True)+"\n"
        with (self.directory/"progress.jsonl").open("a") as stream:
            stream.write(line);stream.flush();os.fsync(stream.fileno())
        temporary = self.directory/"progress.json.tmp"
        with temporary.open("w") as stream:
            stream.write(line);stream.flush();os.fsync(stream.fileno())
        temporary.replace(self.directory/"progress.json")
        print("CHECKPOINT_PROGRESS "+line.rstrip(), flush=True)

    @contextmanager
    def stage(self, name, **details):
        self.emit("BEGIN", name, **details)
        try:
            yield
        except BaseException as error:
            self.emit("ERROR", name, error_type=type(error).__name__, error=str(error), **details)
            raise
        else:
            self.emit("END", name, **details)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def package(plan):
    return Path(plan["runtime"]) / "lib/python3.13/site-packages/sglang"


def verify(plan):
    if digest(Path(__file__)) != plan["remote_helper_sha256"]:
        raise RuntimeError("Frozen helper checksum mismatch")
    if plan.get("runtime")!=RUNTIME or plan.get("lower_bound")!=-5.0 or plan.get("layers")!=list(LAYERS):
        raise RuntimeError("Unsupported frozen safe-gate configuration")
    for relative, record in plan["source_inventory"].items():
        if digest(package(plan) / relative) != record["sha256"]:
            raise RuntimeError("Installed source checksum mismatch: " + relative)


def method(plan, relative, name, namespace):
    path = package(plan) / relative
    found = [node for node in ast.walk(ast.parse(path.read_text()))
             if isinstance(node, ast.FunctionDef) and node.name == name]
    if len(found) != 1:
        raise RuntimeError("Ambiguous installed method: " + name)
    node = found[0]
    node.decorator_list = []
    tree = ast.Module(body=[ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0), node], type_ignores=[])
    exec(compile(ast.fix_missing_locations(tree), str(path), "exec"), namespace)
    return namespace[name]


def metadata(plan, torch, prefixes, lengths, *, adaptive=True, track_rows=None, ceiling=4096, branches=None):
    """Execute actual scheduler boundary and backend index bodies on CPU."""
    entry = namedtuple("Track", "track_mask track_index track_seqlen")
    boundary = method(plan, "srt/managers/schedule_batch.py", "_mamba_radix_cache_v2_req_prepare_for_extend", {
        "glm53_adaptive_prefill": NS(ENABLED=adaptive, CACHE_GRID=1024, COLD_BUDGET=4096),
        "mamba_cache_chunk_size": lambda: 64, "mamba_checkpoint_grid": lambda p: math.lcm(64, p),
        "get_exec": lambda: NS(mamba=NS(enable_mamba_extra_buffer_lazy=False)), "_MambaRadixCacheV2TrackEntry": entry})
    batch = NS(tree_cache=NS(page_size=1024), model_config=NS(hf_text_config=NS(mamba_chunk_size=64, model_type="glm5_next_text")),
                 req_to_token_pool=NS(get_mamba_ping_pong_other_idx=lambda i: 1-i))
    markers, masks, depths = [], [], []
    for row, (prefix, length) in enumerate(zip(prefixes, lengths, strict=True)):
        req = NS(prefix_indices=range(prefix), extend_range=NS(length=length), mamba_branching_seqlen=None if branches is None else branches[row],
                 kv=NS(mamba_ping_pong_track_buffer=torch.tensor([len(lengths)+row, len(lengths)*2+row]),
                       mamba_next_track_idx=0, mamba_last_track_seqlen=None))
        result = boundary(batch, req)
        markers.append(result.track_seqlen); depths.append(req.kv.mamba_last_track_seqlen)
        masks.append(result.track_mask and (track_rows is None or row in track_rows))
    fb = NS(extend_seq_lens=torch.tensor(lengths), extend_prefix_lens=torch.tensor(prefixes),
            mamba_track_mask=torch.tensor(masks), mamba_track_indices=torch.arange(len(lengths), len(lengths)*2),
            mamba_track_seqlens=torch.tensor(markers))
    aligned = method(plan, "srt/model_executor/forward_batch_info.py", "mamba_track_aligned_lens", {"mamba_cache_chunk_size": lambda: 64})
    fb.mamba_track_aligned_lens = lambda: aligned(fb)
    # The installed index bodies do not receive or read an activation ceiling.
    # Exercise the real sizing policy separately; do not invent a backend field.
    buffer_ceiling = method(plan, "srt/arg_groups/glm53_adaptive_prefill.py", "buffer_ceiling",
                            {"ENABLED": adaptive, "COLD_BUDGET": 4096})
    allocated_ceiling = buffer_ceiling(ceiling)
    backend = NS(mamba_chunk_size=64, device="cpu", conv_states_shape=(len(lengths)*3, 6144, 3))
    init_ssm = method(plan, "srt/layers/attention/hybrid_linear_attn_backend.py", "_init_track_ssm_indices",
                      {"torch": torch, "Mamba2AttnBackend": type("Other", (), {})})
    indices = init_ssm(backend, torch.arange(len(lengths)), fb)
    start = torch.tensor([0, *list(_cumsum(lengths))])
    init_conv = method(plan, "srt/layers/attention/hybrid_linear_attn_backend.py", "_init_track_conv_indices", {"torch": torch})
    conv_indices = init_conv(backend, start, fb)
    meta = NS(has_mamba_track_mask=any(masks), track_chunk_idx=indices[0], track_ssm_h_src=indices[1],
              track_ssm_h_dst=indices[2], track_ssm_h_batch_src=indices[3], track_ssm_final_src=indices[4],
              track_ssm_final_dst=indices[5], track_ssm_recompute_dst=indices[8], track_conv_indices=conv_indices,
              conv_states_mask_indices=fb.mamba_track_indices[fb.mamba_track_mask])
    return fb, meta, {"prefixes": prefixes, "lengths": lengths, "depths": depths, "markers": markers,
                      "track_chunk_idx": indices[0].tolist(), "conv_indices": conv_indices.tolist(),
                      "configured_ceiling": ceiling, "actual_policy_ceiling": allocated_ceiling,
                      "index_method_has_ceiling_argument": False}


def _cumsum(values):
    total = 0
    for value in values:
        total += value
        yield total


def compare(torch, left, right, atol, rtol):
    a=left.detach().cpu().contiguous(); b=right.detach().cpu().contiguous()
    if a.shape!=b.shape or a.dtype!=b.dtype:
        raise RuntimeError("Comparison shape/dtype mismatch")
    bits=torch.int16 if a.dtype==torch.bfloat16 else torch.int64 if a.dtype==torch.float64 else torch.int32
    finite=bool(torch.isfinite(a).all() and torch.isfinite(b).all())
    diff=(a.float()-b.float()).abs()
    return {"elements":a.numel(),"dtype":str(a.dtype),"shape":list(a.shape),"finite":finite,
            "different_bits":int((a.view(bits)!=b.view(bits)).sum()),
            "max_abs":float(diff.max()),"rms":float(diff.square().mean().sqrt()),
            "exact_bits":finite and not bool((a.view(bits)!=b.view(bits)).any())}


def checkpoint_run(plan, output, progress, trained, layer):
    atol=rtol=0
    with progress.stage("source-verification"):
        verify(plan)
    with progress.stage("torch-import"):
        import torch
    with progress.stage("conv-import"):
        from sglang.kernels.ops.mamba.causal_conv1d_triton import causal_conv1d_fn
    with progress.stage("kda-import"):
        from sglang.srt.layers.attention.linear.kernels.kda_triton import TritonKDAKernel
        import sglang
        if Path(sglang.__file__).resolve().parent!=package(plan):
            raise RuntimeError("Wrong installed runtime imported")
    with progress.stage("cuda-availability"):
        if not torch.cuda.is_available():
            raise RuntimeError("Authorized runner has no HIP GPU")
    with progress.stage("kernel-constructor"):
        kernel=TritonKDAKernel()
    copy=method(plan,"srt/layers/attention/hybrid_linear_attn_backend.py","_track_mamba_state_extend",{})
    generator=torch.Generator(device="cpu").manual_seed(plan["seed"])
    device=torch.device("cuda:0")
    # Only fixture tensors are loaded. These are this process's allocator
    # statistics, not production allocations or the device's total use.
    def memory_receipt():
        return {"allocated_bytes":torch.cuda.memory_allocated(device),
                "reserved_bytes":torch.cuda.memory_reserved(device),
                "max_allocated_bytes":torch.cuda.max_memory_allocated(device),
                "max_reserved_bytes":torch.cuda.max_memory_reserved(device)}
    startup_memory=memory_receipt()
    def tensor_hash(value):
        raw=value.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()
        return {"sha256":hashlib.sha256(raw).hexdigest(),"shape":list(value.shape),"dtype":str(value.dtype)}
    def inputs_hash(values):return [tensor_hash(v) for v in values]
    def random(shape,dtype,scale=0.2):
        return (torch.randn(shape,generator=generator,device="cpu")*scale).to(dtype).to(device)
    weights=trained["conv"].to(device); alog=trained["A_log"].to(device)
    bias=trained["dt_bias"].to(device)
    def inputs(length):
        raw_a,raw_b=controlled_gates(torch,trained,length,torch.bfloat16)
        return (random((length,6144),torch.bfloat16),raw_a.to(device),raw_b.to(device))
    def slice_inputs(value,length):
        return value[0][:length].clone(),value[1][:,:length].clone(),value[2][:,:length].clone()
    def pools(states,histories,strided):
        n=len(states); ns=n*3
        backing_s=torch.full((ns,3,16,128,128),17.0,device=device,dtype=torch.float32) if strided else torch.full((ns,16,128,128),17.0,device=device,dtype=torch.float32)
        backing_c=torch.full((ns,3,3,6144),19.0,device=device,dtype=torch.bfloat16) if strided else torch.full((ns,3,6144),19.0,device=device,dtype=torch.bfloat16)
        ss=backing_s[:,1] if strided else backing_s; cs=backing_c[:,1] if strided else backing_c
        for i,(s,c) in enumerate(zip(states,histories,strict=True)):ss[i].copy_(s);cs[i].copy_(c)
        return ss,cs,backing_s,backing_c
    def evaluate(values,states,histories,prefixes,*,strided=False,tracking=False,override=None,
                 adaptive=True,ceiling=1024,branches=None,label="evaluate"):
        lengths=[v[0].shape[0] for v in values];n=len(values)
        progress.emit("BEGIN", "evaluate", label=label, prefixes=prefixes, lengths=lengths,
                      strided=strided, tracking=tracking, override=override)
        ss,cs,backing_s,backing_c=pools(states,histories,strided)
        raw=torch.cat([v[0] for v in values],dim=0).contiguous()
        a=torch.cat([v[1] for v in values],dim=1).unflatten(-1,(16,128)).contiguous()
        b=torch.cat([v[2] for v in values],dim=1).contiguous()
        loc=torch.tensor([0,*list(_cumsum(lengths))],device=device,dtype=torch.int32)
        idx=torch.arange(n,device=device,dtype=torch.int32)
        with progress.stage("metadata", label=label):
            fb,meta,receipt=metadata(plan,torch,prefixes,lengths,track_rows={n-1} if tracking else set(),
                                     adaptive=adaptive,ceiling=ceiling,branches=branches)
        for key,value in vars(meta).items():
            if isinstance(value,torch.Tensor):setattr(meta,key,value.to(device))
        with progress.stage("conv-checkpoint-copy", label=label):
            if tracking:
                cs[meta.conv_states_mask_indices]=raw[meta.track_conv_indices]
        with progress.stage("conv", label=label):
            conv=causal_conv1d_fn(raw.transpose(0,1),weights,None,conv_states=cs.transpose(-1,-2),
                                query_start_loc=loc,seq_lens_cpu=lengths,cache_indices=idx,
                                has_initial_state=torch.tensor([p>0 for p in prefixes],device=device),activation="silu",validate_data=True).transpose(0,1)
        q,k,v=[x.unflatten(-1,(16,128)).unsqueeze(0) for x in conv.split(2048,dim=-1)]
        track=torch.full((n,16,128,128),float("nan"),device=device,dtype=torch.float32) if tracking and meta.track_ssm_h_src.numel() else None
        if override is not None:meta.track_chunk_idx[n-1]=override
        with progress.stage("actual-kda-extend", label=label):
            out,h=kernel.extend(q,k,v,a,b,ssm_states=ss,cache_indices=idx,query_start_loc=loc,
                               A_log=alog,dt_bias=bias,lower_bound=-5.0,beta_is_raw=True,
                               return_intermediate_states=True,track_state=track,
                               track_chunk_idx=meta.track_chunk_idx if track is not None else None)
        with progress.stage("actual-ssm-checkpoint-copy", label=label):
            if tracking:copy(NS(),fb,h,ss,meta,h_track_buf=track)
        # No active/cache index addresses the last n slots. Envelope neighbors
        # emulate other layers in a layer-strided real pool view.
        if not bool((ss[2*n:]==17).all() and (cs[2*n:]==19).all()):
            raise RuntimeError("Unused pool slot canary changed")
        if strided and not bool((backing_s[:,[0,2]]==17).all() and (backing_c[:,[0,2]]==19).all()):
            raise RuntimeError("Neighboring layer envelope canary changed")
        if tracking and n>1 and track is not None and not bool(torch.isnan(track[:n-1]).all()):
            raise RuntimeError("Untracked snapshot row canary changed")
        progress.emit("END", "evaluate", label=label)
        return NS(ss=ss,cs=cs,track=track,conv=conv,out=out,receipt=receipt,
                  state_stride=ss.stride(),history_stride=cs.stride(),canaries="PASS")
    zero_s=torch.zeros((16,128,128),device=device);zero_c=torch.zeros((3,6144),device=device,dtype=torch.bfloat16)
    report={"status":"RUNNING","runtime":plan["runtime"],"seed":plan["seed"],"cases":[],
            "memory":{"startup":startup_memory,"expected_peak_allocated_below_bytes":1<<30,
                      "scope":"Only this fixture's Torch allocator; no model load; tensor-size estimate is not a measured peak until this run."},
            "weights":{name:tensor_hash(value) for name,value in (("conv_weights",weights),("A_log",alog),("dt_bias",bias))},
            "lower_bound":-5.0,"trained_layer":layer,
            "reference":"Identical input bytes/weights and cloned initial state/history, with matching KDA fusion/bucket modes. No model logits are measured.",
            "tolerance_role":"Advisory only: numerical equivalence requires explicit review whenever bits differ."}
    started=time.monotonic()
    output.write_text(json.dumps(report,indent=2)+"\n")
    for prefix,length,reference,tail_length in [(4096,3484,3072,413),(576,1024,448,253)]:
        with progress.stage("base-evaluate", prefix=prefix):
            base=evaluate([inputs(prefix)],[zero_s],[zero_c],[0],label=f"base-{prefix}")
        base_s=base.ss[0].clone();base_c=base.cs[0].clone();del base
        full_inputs=inputs(length);tail=inputs(tail_length)
        filler=inputs(448 if prefix==4096 else 640)
        # First packed448+576 seed: both packed and independent paths are fused.
        if prefix==576:
            slice_inputs_values=inputs(576)
            packed_base=evaluate([inputs(448),slice_inputs_values],[zero_s,zero_s],[zero_c,zero_c],[0,0],label="packed-first-seed")
            independent=evaluate([slice_inputs_values],[zero_s],[zero_c],[0],label="independent-first-seed")
            with progress.stage("compare-packed-first-seed"):
                report["packed_first_seed"]={"state":compare(torch,packed_base.ss[1],independent.ss[0],atol,rtol),"history":compare(torch,packed_base.cs[1],independent.cs[0],0,0)}
            del packed_base,independent
        layouts=[(False,False),(True,False),(True,True)] if layer==plan["layers"][0] else [(True,True)]
        for strided,row1 in layouts:
            vals=[filler,full_inputs] if row1 else [full_inputs]
            refs=[filler,slice_inputs(full_inputs,reference)] if row1 else [slice_inputs(full_inputs,reference)]
            seeds=[zero_s,base_s] if row1 else [base_s];hist=[zero_c,base_c] if row1 else [base_c]
            prefixes=[0,prefix] if row1 else [prefix];row=int(row1);destination=len(vals)+row
            def mode(value):
                chunks=sum((v[0].shape[0]+63)//64 for v in value)
                return {"chunks":chunks,"intra_fused":chunks*16<=256,"NT_BUCKET":0 if chunks<=32 else 1 if chunks<=128 else 2}
            full_mode,ref_mode=mode(vals),mode(refs)
            if any(full_mode[k]!=ref_mode[k] for k in ("intra_fused","NT_BUCKET")):
                raise RuntimeError("Numerical reference uses a different arithmetic mode")
            case_label=f"p{prefix}-strided{int(strided)}-row{row}"
            progress.emit("BEGIN", "case", label=case_label)
            full=evaluate(vals,seeds,hist,prefixes,strided=strided,tracking=True,label=case_label+"-full")
            ref=evaluate(refs,seeds,hist,prefixes,strided=strided,label=case_label+"-reference")
            progress.emit("BEGIN", "compare-checkpoint", label=case_label)
            result={"prefix":prefix,"length":length,"reference_length":reference,"strided":strided,"row":row,
                    "metadata":full.receipt,"state_stride":full.state_stride,"history_stride":full.history_stride,"canaries":full.canaries,
                    "arithmetic_modes":{"full":full_mode,"reference":ref_mode},
                    "immutable_inputs":{"full":inputs_hash(full_inputs),"reference":inputs_hash(slice_inputs(full_inputs,reference)),
                                        "suffix":inputs_hash(tail),"initial_state":tensor_hash(base_s),"initial_history":tensor_hash(base_c)},
                    "snapshot_vs_destination":compare(torch,full.track[row],full.ss[destination],0,0),
                    "state_vs_terminated_prefix":compare(torch,full.ss[destination],ref.ss[row],atol,rtol),
                    "history_vs_terminated_prefix":compare(torch,full.cs[destination],ref.cs[row],0,0),
                    "conv_common_prefix":compare(torch,full.conv[sum(v[0].shape[0] for v in vals[:row]):][:reference],ref.conv[sum(v[0].shape[0] for v in refs[:row]):][:reference],0,0)}
            progress.emit("END", "compare-checkpoint", label=case_label)
            suffix=evaluate([tail],[full.ss[destination]],[full.cs[destination]],[prefix+reference],strided=strided,label=case_label+"-suffix")
            suffix_ref=evaluate([tail],[ref.ss[row]],[ref.cs[row]],[prefix+reference],strided=strided,label=case_label+"-suffix-reference")
            with progress.stage("compare-suffix", label=case_label):
                result["suffix_state"]=compare(torch,suffix.ss[0],suffix_ref.ss[0],atol,rtol)
                result["suffix_output"]=compare(torch,suffix.out,suffix_ref.out,atol,rtol)
            if prefix==576:
                static=evaluate(vals,seeds,hist,prefixes,strided=strided,tracking=True,adaptive=False,
                                ceiling=1024,branches=[None,1024] if row1 else [1024],label=case_label+"-static")
                result["static_existing_branch_vs_adaptive"]={"metadata":static.receipt,
                    "state":compare(torch,static.ss[destination],full.ss[destination],0,0),
                    "history":compare(torch,static.cs[destination],full.cs[destination],0,0)}
                if any(result["static_existing_branch_vs_adaptive"][k]["different_bits"] for k in ("state","history")):
                    raise RuntimeError("Matched static/adaptive source metadata/copy paths differ")
            if not row1:
                result["negative_controls"]=[]
                chunk=full.receipt["track_chunk_idx"][row]
                for shift in (-1,1):
                    wrong=evaluate(vals,seeds,hist,prefixes,strided=strided,tracking=True,override=chunk+shift,label=case_label+f"-negative{shift}")
                    wrong_state=compare(torch,wrong.ss[destination],ref.ss[row],0,0)
                    wrong_history=compare(torch,full_inputs[0][reference-3+shift:reference+shift],ref.cs[row],0,0)
                    if not wrong_state["different_bits"] or not wrong_history["different_bits"]:
                        raise RuntimeError("Negative checkpoint/window control did not detect error")
                    result["negative_controls"].append({"shift":shift,"state":wrong_state,"history":wrong_history,"rejected":True})
            for name in ("snapshot_vs_destination","history_vs_terminated_prefix","conv_common_prefix"):
                if result[name]["different_bits"] or not result[name]["finite"]:
                    raise RuntimeError("Structural exact-copy/prefix requirement failed: "+name)
            report["cases"].append(result)
            report["memory"]["current"]=memory_receipt()
            if report["memory"]["current"]["max_allocated_bytes"] >= 1<<30:
                raise RuntimeError("Fixture exceeded expected <1GiB peak Torch allocation")
            report["wall_seconds"]=time.monotonic()-started
            output.write_text(json.dumps(report,indent=2)+"\n")
            progress.emit("END", "case", label=case_label, completed_cases=len(report["cases"]),trained_layer=layer)
            del full,ref,suffix,suffix_ref
            if "wrong" in locals():del wrong
            if "static" in locals():del static
    exact=all(r[key]["finite"] and not r[key]["different_bits"] for r in report["cases"] for key in ("state_vs_terminated_prefix","suffix_state","suffix_output"))
    exact=exact and all(r["finite"] and not r["different_bits"] for r in report["packed_first_seed"].values())
    report["status"]="EXACT_CHECKPOINT_COMPARISON" if exact else "NUMERICAL_DIFFERENCE_REQUIRES_REVIEW"
    report["structural_status"]="PASS"
    report["memory"]["final"]=memory_receipt()
    report["wall_seconds"]=time.monotonic()-started
    output.write_text(json.dumps(report,indent=2)+"\n")
    progress.emit("END", "runner", numerical_status=report["status"])
    return report



LAYERS=(0,22,44)
MODEL=Path('/models/GLM-5.3-Flash-FP8')
SOURCE_FILES=(
 'srt/models/glm5_next.py','srt/managers/schedule_batch.py',
 'srt/model_executor/forward_batch_info.py','srt/layers/attention/hybrid_linear_attn_backend.py',
 'srt/arg_groups/glm53_adaptive_prefill.py','srt/arg_groups/prefill_buffer_ceiling.py',
 'srt/layers/attention/linear/kda_backend.py','srt/layers/attention/linear/kernels/kda_triton.py',
 'kernels/ops/mamba/causal_conv1d_triton.py','kernels/ops/attention/fla/kda.py',
 'kernels/ops/attention/fla/chunk_delta_h.py','kernels/ops/attention/fla/chunk_intra.py',
 'kernels/ops/attention/fla/fused_sigmoid_gating_recurrent.py',
 'kernels/ops/attention/fla/l2norm.py','kernels/ops/attention/fla/fused_norm_gate.py',
 'kernels/ops/attention/fla/cumsum.py','kernels/ops/attention/fla/index.py',
 'kernels/ops/attention/fla/op.py','kernels/ops/attention/fla/utils.py',
 'srt/model_loader/weight_utils.py')


def read_parameter(model,index,key):
    """Read only the named safetensors tensor; never load a model or import torch."""
    path=model/index[key]
    with path.open('rb') as stream:
        size=struct.unpack('<Q',stream.read(8))[0]
        header=stream.read(size);record=json.loads(header)[key]
        begin,end=record['data_offsets']
        stream.seek(8+size+begin);raw=stream.read(end-begin)
    if len(raw)!=end-begin:raise RuntimeError('Truncated parameter: '+key)
    return raw,{"key":key,"checkpoint_file":str(path),"header_sha256":hashlib.sha256(header).hexdigest(),
                "checkpoint_tensor_sha256":hashlib.sha256(raw).hexdigest(),**record}


def freeze_parameters(out,model=MODEL):
    config=json.loads((model/'config.json').read_text())
    if config['text_config']['linear_attn_config']['gate_lower_bound']!=-5.0:
        raise RuntimeError('Wrong trained gate lower bound')
    index=json.loads((model/'model.safetensors.index.json').read_text())['weight_map']
    records=[]
    for layer in LAYERS:
        for suffix in ('A_log','dt_bias','q_conv1d.weight','k_conv1d.weight','v_conv1d.weight'):
            key=f'model.language_model.layers.{layer}.self_attn.{suffix}'
            raw,record=read_parameter(model,index,key)
            if suffix=='A_log':expected=('F32',[64]);start,end=0,16*4;shape=[1,1,16,1]
            elif suffix=='dt_bias':expected=('F32',[8192]);start,end=0,2048*4;shape=[2048]
            else:expected=('BF16',[8192,1,4]);start,end=0,2048*4*2;shape=[2048,4]
            if (record['dtype'],record['shape'])!=expected:raise RuntimeError('Wrong trained parameter shape/dtype: '+key)
            selected=raw[start:end]
            file=f'layer{layer}-{suffix.replace(".","-")}.bin';(out/file).write_bytes(selected)
            values=struct.unpack('<'+'f'*(len(selected)//4),selected) if record['dtype']=='F32' else [struct.unpack('<f',struct.pack('<I',x<<16))[0] for x in struct.unpack('<'+'H'*(len(selected)//2),selected)]
            if not all(math.isfinite(x) for x in values):raise RuntimeError('Nonfinite trained slice: '+key)
            records.append({**record,'layer':layer,'suffix':suffix,'file':file,'selected_shape':shape,
                'selected_dtype':record['dtype'],'selected_byte_range':[start,end],
                'selected_sha256':hashlib.sha256(selected).hexdigest(),'selected_bytes':len(selected),
                'selected_min':min(values),'selected_max':max(values),'TP_size':4,'TP_rank':0,
                'selection':'rank0 contiguous16/64 heads or2048/8192 channels; q,k,v shards independently then concatenated q,k,v; BF16 checkpoint conv casts to runtimeFP32'})
    return records


def parameter_verify(plan):
    for rec in plan['parameters']:
        p=Path(plan['_bundle'])/rec['file']
        if p.stat().st_size!=rec['selected_bytes'] or digest(p)!=rec['selected_sha256']:
            raise RuntimeError('Frozen trained parameter checksum mismatch: '+rec['file'])


def load_trained(plan,torch,layer):
    result={};conv=[]
    for record in plan['parameters']:
        if record['layer']!=layer:continue
        raw=bytearray((Path(plan['_bundle'])/record['file']).read_bytes())
        dtype=torch.float32 if record['selected_dtype']=='F32' else torch.bfloat16
        value=torch.frombuffer(raw,dtype=dtype).clone().reshape(record['selected_shape']).float()
        suffix=record['suffix']
        if suffix in ('A_log','dt_bias'):result[suffix]=value
        else:conv.append(value)
    result['conv']=torch.cat(conv,dim=0)
    if result['conv'].shape!=(6144,4) or len(conv)!=3:raise RuntimeError('Wrong runtime concatenated conv shard')
    return result


def controlled_gates(torch,trained,length,dtype):
    # All15 gate/beta pairs occur every15tokens. The raw a cast is intentional:
    # BF16 tests record its achieved sigmoid arguments; FP32 is a separate control.
    gates=torch.tensor([-10.,-2.,0.,2.,10.],dtype=torch.float64)
    x=gates[torch.arange(length)%5].reshape(1,length,1)
    a=(-trained['dt_bias'].double().reshape(1,1,2048)+x/torch.exp(trained['A_log'].double().reshape(1,1,16,1)).repeat(1,1,1,128).reshape(1,1,2048)).to(dtype)
    betas=torch.tensor([-10.,0.,10.]);b=betas[(torch.arange(length)//5)%3].reshape(1,length,1).expand(1,length,16).to(dtype).contiguous()
    return a.contiguous(),b


def fp64_delta_step(state,q,k,v,raw_a,raw_beta,alog,bias):
    """Small independent list reference: state[V,K], not kernel index arithmetic."""
    q=[float(x) for x in q];k=[float(x) for x in k];v=[float(x) for x in v]
    qn=math.sqrt(math.fsum(x*x for x in q)+1e-6);kn=math.sqrt(math.fsum(x*x for x in k)+1e-6)
    q=[x/qn for x in q];k=[x/kn for x in k]
    decay=[math.exp(-5/(1+math.exp(-math.exp(alog)*(a+d)))) for a,d in zip(raw_a,bias,strict=True)]
    beta=1/(1+math.exp(-raw_beta))
    decayed=[[x*d for x,d in zip(row,decay,strict=True)] for row in state]
    correction=[beta*(target-math.fsum(x*y for x,y in zip(row,k,strict=True))) for row,target in zip(decayed,v,strict=True)]
    result=[[x+c*y for x,y in zip(row,k,strict=True)] for row,c in zip(decayed,correction,strict=True)]
    output=[math.fsum(x*y for x,y in zip(row,q,strict=True))*len(k)**-.5 for row in result]
    return result,output


def reference_step(torch,state,q,k,v,a,b,alog,bias):
    """CPU FP64 direct delta recurrence; no chunk solve, gate cumsum, Triton, or snapshots."""
    q=q.double();k=k.double();v=v.double()
    q=q/(q.square().sum(-1,keepdim=True)+1e-6).sqrt()
    k=k/(k.square().sum(-1,keepdim=True)+1e-6).sqrt()
    decay=(-5*torch.sigmoid(alog.double().reshape(16,1).exp()*(a.double()+bias.double().reshape(16,128)))).exp()
    state=state*decay.unsqueeze(-2)
    correction=torch.sigmoid(b.double()).unsqueeze(-1)*(v-torch.matmul(state,k.unsqueeze(-1)).squeeze(-1))
    state=state+correction.unsqueeze(-1)*k.unsqueeze(-2)
    output=torch.matmul(state,q.unsqueeze(-1)).squeeze(-1)*128**-.5
    return state,output


def errors(torch,left,right):
    a=left.detach().cpu().double();b=right.detach().cpu().double()
    if a.shape!=b.shape:raise RuntimeError('Reference comparison shape mismatch')
    d=a-b;finite=bool(torch.isfinite(a).all() and torch.isfinite(b).all())
    return {'elements':a.numel(),'finite':finite,'max_abs':float(d.abs().max()),
            'rms':float(d.square().mean().sqrt()),'reference_max_abs':float(b.abs().max()),
            'relative_l2':float(torch.linalg.vector_norm(d)/torch.linalg.vector_norm(b)) if bool(torch.linalg.vector_norm(b)>0) else None,
            'assessment':'REPORTED_DIFFERENT_ARITHMETIC_PATH_NO_TOLERANCE_PASS'}


def recurrent_run(plan,output,progress,trained,layer,gate_dtype):
    import torch
    from sglang.kernels.ops.mamba.causal_conv1d_triton import causal_conv1d_fn,causal_conv1d_update
    from sglang.srt.layers.attention.linear.kernels.kda_triton import TritonKDAKernel
    device=torch.device('cuda:0');kernel=TritonKDAKernel();length=192
    generator=torch.Generator(device='cpu').manual_seed(plan['seed']+layer)
    def random(shape,dtype,scale):return (torch.randn(shape,generator=generator)*scale).to(dtype)
    scales=torch.tensor([.125,.5,1.,4.])[torch.arange(length)%4].reshape(length,1)
    raw=(random((length,6144),torch.float32,1)*scales).to(torch.bfloat16)
    # High but finite initial values test gate-conditioned attenuation. Synthetic,
    # not a sample of model activations; initial bytes cloned for each path.
    seed=random((16,128,128),torch.float32,32.);history=random((3,6144),torch.bfloat16,.5)
    a,b=controlled_gates(torch,trained,length,gate_dtype);weights=trained['conv'].to(device)
    raw_gpu=raw.to(device);a_gpu=a.to(device);b_gpu=b.to(device)
    with progress.stage('recurrent-full-conv',layer=layer,gate_dtype=str(gate_dtype)):
        full_cs=history.unsqueeze(0).clone().to(device)
        conv=causal_conv1d_fn(raw_gpu.transpose(0,1),weights,None,conv_states=full_cs.transpose(-1,-2),
             query_start_loc=torch.tensor([0,length],device=device,dtype=torch.int32),seq_lens_cpu=[length],
             cache_indices=torch.tensor([0],device=device,dtype=torch.int32),has_initial_state=torch.tensor([True],device=device),activation='silu',validate_data=True).transpose(0,1)
    conv_cpu=conv.cpu();ref_state=seed.double();ref_outputs=[];generic_outputs=[];pipeline_outputs=[];conv_updates=[];per_prefix=[]
    # Real layer-strided state/history pool envelopes and unaddressed slot canaries.
    backing_s=torch.full((6,3,16,128,128),17.,device=device,dtype=torch.float32)
    ss=backing_s[:,1];ss[0].copy_(seed);ss[1].copy_(seed)
    backing_c=torch.full((3,3,3,6144),19.,device=device,dtype=torch.bfloat16)
    cs=backing_c[:,1];cs[0].copy_(history)
    loc2=torch.tensor([0,1,2],device=device,dtype=torch.int32);idx2=torch.tensor([0,1],device=device,dtype=torch.int32)
    snapshots={};conv_history={};prefixes=(1,64,65,192)
    # Stream operations run only this fixture's current stream. CPU copies are
    # diagnostic boundaries, not performance measurements.
    for t in range(length):
        with progress.stage('generic-prefix',layer=layer,prefix=t+1,gate_dtype=str(gate_dtype)):
            own_conv=causal_conv1d_update(raw_gpu[t:t+1].contiguous(),cs.transpose(-1,-2),weights,activation='silu',validate_data=True)
            conv_updates.append(own_conv.cpu())
            mixed=torch.cat((conv[t:t+1],own_conv),dim=0)
            q,k,v=[x.unflatten(-1,(16,128)).unsqueeze(0) for x in mixed.split(2048,dim=-1)]
            result=kernel.decode(q,k,v,a_gpu[:,t:t+1].expand(1,2,2048).unflatten(-1,(16,128)).contiguous(),
                b_gpu[:,t:t+1].expand(1,2,16).contiguous(),A_log=trained['A_log'].to(device),dt_bias=trained['dt_bias'].to(device),
                ssm_states=ss,cache_indices=idx2,query_start_loc=loc2,lower_bound=-5.)
            current=result.cpu()[0];generic_outputs.append(current[0].clone());pipeline_outputs.append(current[1].clone())
            fq,fk,fv=[x.reshape(16,128) for x in conv_cpu[t].split(2048)]
            ref_state,ref_out=reference_step(torch,ref_state,fq,fk,fv,a[0,t].reshape(16,128),b[0,t],trained['A_log'],trained['dt_bias'])
            ref_outputs.append(ref_out)
            state_cpu=ss[:2].cpu()
            per_prefix.append({'prefix':t+1,'common_QKV_generic_state_vs_FP64':errors(torch,state_cpu[0],ref_state),
                'own_conv_generic_state_vs_common_QKV_FP64':errors(torch,state_cpu[1],ref_state),
                'common_QKV_generic_output_vs_FP64':errors(torch,current[0],ref_out),
                'own_conv_generic_output_vs_common_QKV_FP64':errors(torch,current[1],ref_out),
                'history_vs_exact_raw_window':compare(torch,cs[0],torch.cat((history,raw[:t+1]))[-3:].to(device),0,0)})
            if t+1 in prefixes:
                snapshots[t+1]=(state_cpu[0].clone(),ref_state.clone());conv_history[t+1]=cs[0].clone()
        if not all(per_prefix[-1][k]['finite'] for k in per_prefix[-1] if isinstance(per_prefix[-1][k],dict)):
            raise RuntimeError('Nonfinite recurrent reference/path result')
    extension=[]
    for prefix in prefixes:
        with progress.stage('extend-prefix-reference',layer=layer,prefix=prefix,gate_dtype=str(gate_dtype)):
            init=seed.unsqueeze(0).clone().to(device);q,k,v=[x[:prefix].unflatten(-1,(16,128)).unsqueeze(0) for x in conv.split(2048,dim=-1)]
            out,_=kernel.extend(q.clone(),k.clone(),v.clone(),a_gpu[:,:prefix].unflatten(-1,(16,128)).contiguous(),b_gpu[:,:prefix].contiguous(),
                ssm_states=init,cache_indices=torch.tensor([0],device=device,dtype=torch.int32),query_start_loc=torch.tensor([0,prefix],device=device,dtype=torch.int32),
                A_log=trained['A_log'].to(device),dt_bias=trained['dt_bias'].to(device),lower_bound=-5.,beta_is_raw=True,return_intermediate_states=True)
            generic_state,ref=snapshots[prefix]
            extension.append({'prefix':prefix,'state_extend_vs_generic_common_QKV':errors(torch,init[0],generic_state),
                'state_extend_vs_FP64':errors(torch,init[0],ref),
                'output_extend_vs_generic_common_QKV':errors(torch,out[0],torch.stack(generic_outputs[:prefix])),
                'output_extend_vs_FP64':errors(torch,out[0],torch.stack(ref_outputs[:prefix]))})
            # Conv fn and update are tested independently so KDA differences
            # above are attributable to KDA arithmetic with identical QKV bytes.
            check_cs=history.unsqueeze(0).clone().to(device)
            check_conv=causal_conv1d_fn(raw_gpu[:prefix].transpose(0,1),weights,None,conv_states=check_cs.transpose(-1,-2),
               query_start_loc=torch.tensor([0,prefix],device=device,dtype=torch.int32),seq_lens_cpu=[prefix],
               cache_indices=torch.tensor([0],device=device,dtype=torch.int32),has_initial_state=torch.tensor([True],device=device),activation='silu',validate_data=True).transpose(0,1)
            extension[-1]['conv_extend_vs_update']=compare(torch,check_conv,torch.cat(conv_updates[:prefix]).to(device),0,0)
            extension[-1]['conv_history_extend_vs_update']=compare(torch,check_cs[0],conv_history[prefix],0,0)
    canary=bool((backing_s[:,[0,2]]==17).all() and (ss[2:]==17).all() and (backing_c[:,[0,2]]==19).all() and (cs[1:]==19).all())
    if not canary:raise RuntimeError('Recurrent layer/slot canary changed')
    if any(row['history_vs_exact_raw_window']['different_bits'] for row in per_prefix):raise RuntimeError('Generic conv history does not match actual raw window')
    if any(row['conv_history_extend_vs_update']['different_bits'] for row in extension):raise RuntimeError('Conv history branch mismatch')
    effective=trained['A_log'].double().reshape(1,1,16,1).exp()*(a.double().unflatten(-1,(16,128))+trained['dt_bias'].double().reshape(1,1,16,128))
    result={'layer':layer,'lower_bound':-5.,'raw_gate_dtype':str(gate_dtype),'steps':length,'per_prefix':per_prefix,'extend_prefixes':extension,
       'all_QKV_common_source':'same exact causal_conv1d_fn BF16 output bytes for generic_common_QKV and extend; independent own-conv lane reported separately',
       'gate_controls':[{'intended_sigmoid_argument':x,'achieved_min':float(effective[:,i::5].min()),'achieved_max':float(effective[:,i::5].max())} for i,x in enumerate((-10,-2,0,2,10))],
       'raw_beta_controls':[-10,0,10],'QKV_input_scales':[.125,.5,1.,4.],'initial_state_scale':32.,'canaries':'PASS',
       'assessment':'NUMERICAL_ERRORS_REPORTED_NO_GENERIC_VS_EXTEND_EQUIVALENCE_OR_MODEL_CLAIM',
       'conv_all_outputs_extend_vs_update':compare(torch,conv,torch.cat(conv_updates).to(device),0,0),
       'output_generic_common_QKV_vs_FP64':errors(torch,torch.stack(generic_outputs),torch.stack(ref_outputs)),
       'output_generic_own_conv_vs_common_QKV_FP64':errors(torch,torch.stack(pipeline_outputs),torch.stack(ref_outputs))}
    output.write_text(json.dumps(result,indent=2)+'\n');return result


def cpu_checks(plan):
    verify(plan);parameter_verify(plan)
    import torch
    if torch.cuda.is_initialized():raise RuntimeError('CPU configuration check initialized GPU')
    if sys.flags.optimize:raise RuntimeError('CPU fixture requires assertions')
    receipts=[]
    for adaptive in (False,True):
        for prefix,length,chunk,conv,depth in ((4096,3484,48,[3069,3070,3071],7168),(576,1024,7,[445,446,447],1024)):
            _,meta,receipt=metadata(plan,torch,[prefix],[length],adaptive=adaptive,ceiling=4096 if adaptive else 1024)
            if receipt['track_chunk_idx']!=[chunk] or receipt['conv_indices']!=[conv] or receipt['depths']!=[depth]:raise RuntimeError('Actual0039GLM corrected metadata differs')
            receipts.append(receipt)
    fb,meta,packed=metadata(plan,torch,[0,576],[640,1024],track_rows={1})
    if packed['track_chunk_idx']!=[-1,7] or packed['conv_indices']!=[[1085,1086,1087]]:raise RuntimeError('Actual packed row provenance differs')
    states=torch.arange(6,dtype=torch.float32).view(6,1);tracked=torch.tensor([[float('nan')],[123.25]])
    copy=method(plan,'srt/layers/attention/hybrid_linear_attn_backend.py','_track_mamba_state_extend',{})
    copy(NS(),fb,torch.full((1,32,1),-9,dtype=torch.bfloat16),states,meta,h_track_buf=tracked)
    if states[3].item()!=123.25 or states[2].item()!=2:raise RuntimeError('Actual FP32 packed snapshot destination copy differs')
    calls=[]
    def captured(**kw):calls.append(kw);return ('out','h')
    dec=method(plan,'srt/layers/attention/linear/kernels/kda_triton.py','decode',{'fused_sigmoid_gating_delta_rule_update':captured})
    ext=method(plan,'srt/layers/attention/linear/kernels/kda_triton.py','extend',{'chunk_kda':captured})
    dec(NS(),1,2,3,4,5,A_log=6,dt_bias=7,ssm_states=8,cache_indices=9,query_start_loc=10,lower_bound=-5.)
    ext(NS(),1,2,3,4,5,A_log=6,dt_bias=7,ssm_states=8,cache_indices=9,query_start_loc=10,lower_bound=-5.,beta_is_raw=True,return_intermediate_states=True)
    if calls[0]['lower_bound']!=-5. or not calls[0]['is_kda'] or not calls[0]['use_qk_l2norm_in_kernel']:raise RuntimeError('Actual generic decode argument contract differs')
    if calls[1]['lower_bound']!=-5. or not calls[1]['beta_is_raw'] or not calls[1]['output_intermediate_states']:raise RuntimeError('Actual extend argument/return contract differs')
    reference=[]
    # Non-square state catches a V/K transpose mistake. Hand-solvable zero-state
    # one-hot update with beta=.5, gate−2.5 and q,k epsilon normalization.
    state=[[0.,0.],[0.,0.],[0.,0.]];q=k=[1.,0.];v=[2.,4.,6.]
    got,out=fp64_delta_step(state,q,k,v,[0.,0.],0.,0.,[0.,0.]);norm=math.sqrt(1+1e-6)
    expected=[[1/norm,0.],[2/norm,0.],[3/norm,0.]]
    if any(abs(a-b)>1e-14 for row,e in zip(got,expected) for a,b in zip(row,e)):raise RuntimeError('Independent analytic FP64 reference failure')
    expected_out=[x/(norm*norm)*2**-.5 for x in (1,2,3)]
    if any(abs(a-b)>1e-14 for a,b in zip(out,expected_out)):raise RuntimeError('Independent analytic output failure')
    for x in (-10.,-2.,0.,2.,10.):
        for beta in (-10.,0.,10.):
            st,oo=fp64_delta_step([[100.,3.],[-7.,20.],[2.,-1.]],q,k,v,[x,x],beta,0.,[0.,0.])
            if not all(math.isfinite(z) for row in st for z in row) or not all(math.isfinite(z) for z in oo):raise RuntimeError('FP64 range control nonfinite')
            reference.append({'sigmoid_argument':x,'raw_beta':beta,'state':st,'output':oo})
    # Check tensor reference against independent list equation, with trained
    # parameters and a nonsymmetric real-dimension state; CPU only.
    g=torch.Generator().manual_seed(plan['seed']);state=torch.randn(16,128,128,generator=g,dtype=torch.float64)
    q=torch.randn(16,128,generator=g,dtype=torch.float64);k=torch.randn(16,128,generator=g,dtype=torch.float64);v=torch.randn(16,128,generator=g,dtype=torch.float64)
    comparisons=[]
    for layer in plan['layers']:
        trained=load_trained(plan,torch,layer);a,b=controlled_gates(torch,trained,15,torch.bfloat16)
        for t in range(15):
            actual,actual_out=reference_step(torch,state,q,k,v,a[0,t].reshape(16,128),b[0,t],trained['A_log'],trained['dt_bias'])
            exp,expout=fp64_delta_step(state[0].tolist(),q[0].tolist(),k[0].tolist(),v[0].tolist(),a[0,t,:128].tolist(),float(b[0,t,0]),float(trained['A_log'].flatten()[0]),trained['dt_bias'][:128].tolist())
            diff=float((actual[0]-torch.tensor(exp,dtype=torch.float64)).abs().max());odiff=float((actual_out[0]-torch.tensor(expout,dtype=torch.float64)).abs().max())
            if diff>1e-12 or odiff>1e-12:raise RuntimeError('CPU tensor reference disagrees with independent list recurrence')
            comparisons.append({'layer':layer,'pattern_token':t,'max_state_abs_vs_independent_list':diff,'max_output_abs_vs_independent_list':odiff})
    if torch.cuda.is_initialized():raise RuntimeError('CPU check initialized GPU')
    return {'status':'CPU_SOURCE_AND_REFERENCE_PASS','GPU_run':False,'GPU_initialized':False,'metadata':receipts,'packed':packed,
            'actual_FP32_copy':'PASS','actual_generic_decode_extend_contract':'PASS','independent_analytic_reference':'PASS','range_controls':reference,
            'FP64_reference_CPU_crosscheck':comparisons,'scope':'Actual0039metadata/copy and CPU reference algebra only; no kernel/model numerical qualification'}


def gpu_run(plan,output):
    progress=Progress(output);faulthandler.dump_traceback_later(60,repeat=True)
    try:
        progress.emit('CONFIGURED','bounds',fixture_seconds=600,max_allocated_bytes=1<<30,no_model_load=True,
                      timing_scope='Host progress only; no performance claim')
        with progress.stage('source-and-parameter-verification'):verify(plan);parameter_verify(plan)
        with progress.stage('torch-import'):import torch
        torch.set_num_threads(1)
        tile={k:int(os.environ.get(k,v)) for k,v in {'SGLANG_GDN_CHUNK_H_BV':'32','SGLANG_GDN_CHUNK_H_NUM_WARPS':'4','SGLANG_GDN_CHUNK_H_NUM_STAGES':'2'}.items()}
        if list(tile.values())!=[32,4,2]:raise RuntimeError('Unqualified KDA tile environment')
        with progress.stage('cuda-initialization'):
            if not torch.cuda.is_available():raise RuntimeError('No authorized HIP GPU')
            # Integer-device allocator stats do not call _lazy_init in pinned Torch.
            torch.cuda.init()
            torch.cuda.reset_peak_memory_stats(0)
            arch=torch.cuda.get_device_properties(0).gcnArchName
            if arch.split(':')[0]!='gfx1151':raise RuntimeError('Unqualified GPU architecture')
        def memory():return {'allocated_bytes':torch.cuda.memory_allocated(0),'reserved_bytes':torch.cuda.memory_reserved(0),
                             'max_allocated_bytes':torch.cuda.max_memory_allocated(0),'max_reserved_bytes':torch.cuda.max_memory_reserved(0)}
        report={'status':'RUNNING','runtime':plan['runtime'],'GPU_arch':arch,'effective_tile_environment':tile,'lower_bound':-5.,'same_arithmetic_checkpoints':[],
                'generic_reference_reports':[],'memory':{'startup':memory(),'declared_max_allocated_bytes':1<<30},
                'parameters':plan['parameters'],'scope':'Direct synthetic activation kernel fixture with trained selected parameter bytes; no PM4/scheduler/full model claim',
                'normal_runtime_budget_flags_changed':False,'different_arithmetic_path_equivalence':'UNASSESSED_REPORT_ERRORS_ONLY'}
        output.write_text(json.dumps(report,indent=2)+'\n')
        for layer in plan['layers']:
            with progress.stage('trained-parameter-load',layer=layer):trained=load_trained(plan,torch,layer)
            checkpoint=checkpoint_run(plan,output.parent/f'checkpoint-layer{layer}.json',progress,trained,layer)
            report['same_arithmetic_checkpoints'].append(checkpoint)
            for dtype in ([torch.bfloat16,torch.float32] if layer==plan['layers'][0] else [torch.bfloat16]):
                recurrence=recurrent_run(plan,output.parent/f'recurrence-layer{layer}-{str(dtype).split(".")[-1]}.json',progress,trained,layer,dtype)
                report['generic_reference_reports'].append(recurrence)
            report['memory']['current']=memory()
            if report['memory']['current']['max_allocated_bytes']>=1<<30:raise RuntimeError('Fixture exceeded1GiB actual Torch peak allocation')
            output.write_text(json.dumps(report,indent=2)+'\n')
        exact=all(x['status']=='EXACT_CHECKPOINT_COMPARISON' for x in report['same_arithmetic_checkpoints'])
        report['status']='SAME_ARITHMETIC_CHECKPOINT_EXACT_REFERENCE_ERRORS_REPORTED' if exact else 'SAME_ARITHMETIC_CHECKPOINT_DIFFERENCE_REQUIRES_REVIEW'
        report['structural_status']='PASS';report['memory']['final']=memory()
        output.write_text(json.dumps(report,indent=2)+'\n');progress.emit('END','runner',checkpoint_status=report['status'],reference_equivalence='UNASSESSED')
        return report
    except BaseException as exc:
        failure={'status':'FIXTURE_FAILED','error_type':type(exc).__name__,'error':str(exc),'GPU_numerical_qualification':False}
        module=locals().get('torch')
        if module is not None and module.cuda.is_initialized():
            failure['memory']={'allocated_bytes':module.cuda.memory_allocated(0),'reserved_bytes':module.cuda.memory_reserved(0),
                              'max_allocated_bytes':module.cuda.max_memory_allocated(0),'max_reserved_bytes':module.cuda.max_memory_reserved(0)}
        (output.parent/'failure.json').write_text(json.dumps(failure,indent=2)+'\n')
        raise
    finally:faulthandler.cancel_dump_traceback_later()


def prepare(out):
    out.mkdir();helper=out/'remote-helper.py';shutil.copy2(Path(__file__),helper)
    plan={'schema':'GLM53_SAFE_GATE_FIXTURE_V1','runtime':RUNTIME,'seed':5301024,'layers':list(LAYERS),'TP_size':4,'TP_rank':0,
          'lower_bound':-5.,'remote_helper_sha256':digest(helper),'source_inventory':{},'parameters':freeze_parameters(out),
          'model_config_sha256':digest(MODEL/'config.json'),'model_index_sha256':digest(MODEL/'model.safetensors.index.json'),
          'bounds':{'fixture_seconds':600,'guardian_seconds':630,'parent_seconds':660,'max_allocated_bytes':1<<30},
          'generic_prefixes':[1,64,65,192],'sigmoid_arguments':[-10,-2,0,2,10],'raw_beta_arguments':[-10,0,10],
          'same_arithmetic_criterion':'state/history/suffix bit exact; positive destination + canaries, wrong valid snapshot/window ±1 must differ',
          'different_arithmetic_criterion':'finite/error reporting only; no arbitrary tolerance equivalence PASS or model claim',
          'progress':'typed schema/event/stage, monotonic sequence/elapsed andUTC timestamp; fsynced after every host stage; no kernel timing',
          'external_ownership':'Parent alone owns exclusive cluster lock, strict idle/API42 checks, same4PIDbirth/boots, bounded new session guardianWNOWAITcleanup; this helper never SSH/API/services'}
    for relative in SOURCE_FILES:
        path=package(plan)/relative
        plan['source_inventory'][relative]={'sha256':digest(path)}
    (out/'plan.json').write_text(json.dumps(plan,indent=2)+'\n')
    manifest={'schema':'GLM53_SAFE_GATE_BUNDLE_V1','helper_sha256':digest(helper),'plan_sha256':digest(out/'plan.json'),
              'runtime':RUNTIME,'status':'FROZEN_GPU_NOT_RUN','files':{p.name:digest(p) for p in out.iterdir() if p.is_file()},
              'bounds':plan['bounds'],'old_fixture_mutated':False}
    (out/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n');return manifest


def main():
    parser=argparse.ArgumentParser(description=__doc__);sub=parser.add_subparsers(dest='action',required=True)
    p=sub.add_parser('prepare');p.add_argument('--out',type=Path,required=True)
    for name in ('cpu','run'):
        p=sub.add_parser(name);p.add_argument('--plan',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
        if name=='run':p.add_argument('--campaign-lock-held',action='store_true',required=True)
    args=parser.parse_args()
    if args.action=='prepare':print(json.dumps(prepare(args.out)));return
    plan=json.loads(args.plan.read_text());plan['_bundle']=str(args.plan.parent)
    report=cpu_checks(plan) if args.action=='cpu' else gpu_run(plan,args.out)
    if args.action=='cpu':args.out.write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps({'status':report['status'],'out':str(args.out)}))
    if args.action=='run' and report['status']!='SAME_ARITHMETIC_CHECKPOINT_EXACT_REFERENCE_ERRORS_REPORTED':raise SystemExit(3)


if __name__=='__main__':main()
