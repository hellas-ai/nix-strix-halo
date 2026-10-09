#!/usr/bin/env python3
"""Freeze, CPU-check, then separately run an isolated KDA checkpoint fixture.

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
import sys
import time
from collections import namedtuple
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace as NS

RUNTIME = "/nix/store/nvfjxp4r2vkkx0pgnwalqwjyyfy2czdy-sglang-rocm-gfx1151-0.5.20"
SOURCE_PLAN = Path("/mnt/Home/src/nixos-config/artifacts/glm53-campaign/prefill/codex/checkpoint-numerics-plan.json")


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
        record = {"sequence": self.sequence, "event": event, "stage": stage,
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
    batch = NS(tree_cache=NS(page_size=1024), model_config=NS(hf_text_config=NS(mamba_chunk_size=64)),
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


def cache_gate_checks(plan, torch):
    """Run actual match-post, checkpoint prep, and both insertion assertions."""
    root = NS(mamba_value=None, parent=None)
    tree = NS(root_node=root, mamba_cache_chunk_size=64, device="cpu",
              full_lru_list=NS(reset_node_and_parents_mru=lambda *a: None),
              mamba_lru_list=NS(reset_node_mru=lambda *a: None))
    post = method(plan, "srt/mem_cache/mamba_radix_cache.py", "_match_post_processor",
                  {"torch":torch,"get_last_access_time":lambda:0,"MatchResult":NS})
    fresh = post(tree,NS(cow_mamba=False,req=None),[],root,0)
    kv_only = post(tree,NS(cow_mamba=False,req=None),[torch.arange(1024)],root,0)
    if fresh.mamba_branching_seqlen is not None or kv_only.mamba_branching_seqlen != 1024:
        raise RuntimeError("Actual match branching provenance differs")
    _,_,no_branch = metadata(plan,torch,[576],[1024],adaptive=False,ceiling=1024)
    _,_,branch = metadata(plan,torch,[576],[1024],adaptive=False,ceiling=1024,branches=[kv_only.mamba_branching_seqlen])
    if no_branch["depths"] != [1600] or branch["depths"] != [1024] or branch["track_chunk_idx"] != [7]:
        raise RuntimeError("Actual static branching override differs")
    class ReachedDonation(Exception): pass
    def donated(*args): raise ReachedDonation()
    rows=torch.arange(1600,dtype=torch.int32).unsqueeze(0)
    pool=NS(req_to_token=rows,mamba_pool=NS(),get_mamba_ping_pong_keep_idx=donated)
    cache=NS(enable_mamba_extra_buffer=True,disable=False,page_size=1024,
             mamba_cache_chunk_size=64,req_to_token_pool=pool,int8_ckpt_pool=None,
             _alloc_mamba_slot=donated,token_to_kv_pool_allocator=NS(free_segment=lambda *a,**k:None))
    functions={name:method(plan,"srt/mem_cache/mamba_radix_cache.py",name,{"torch":torch})
               for name in ("cache_finished_req","cache_unfinished_req")}
    receipts=[]
    for depth in (1600,1024):
        req=NS(origin_input_ids=list(range(1600)),output_ids=[],get_fill_ids=lambda:list(range(1600)),
               kv=NS(req_pool_idx=0,mamba_last_track_seqlen=depth,cache_protected_len=0))
        for name,fn in functions.items():
            try:
                fn(cache,req,kv_len_to_handle=1600) if name=="cache_finished_req" else fn(cache,req,chunked=True)
            except AssertionError:
                outcome="REJECTED_OFFGRID_BEFORE_DONATION"
            except ReachedDonation:
                outcome="ALIGNED_REACHED_DONATION"
            else:raise RuntimeError("Cache gate failed to reach expected guard")
            expected="REJECTED_OFFGRID_BEFORE_DONATION" if depth==1600 else "ALIGNED_REACHED_DONATION"
            if outcome!=expected:raise RuntimeError("Cache gate behavior differs: "+name)
            receipts.append({"method":name,"saved_depth":depth,"outcome":outcome})
    return {"fresh_match_branch":fresh.mamba_branching_seqlen,"kv_only_match_branch":kv_only.mamba_branching_seqlen,
            "static_no_branch":no_branch,"static_existing_kv_branch":branch,"cache_assertions":receipts}


def _cumsum(values):
    total = 0
    for value in values:
        total += value
        yield total


def cpu_checks(plan):
    verify(plan)
    import torch
    if torch.cuda.is_initialized():
        raise RuntimeError("CPU fixture unexpectedly has an initialized GPU context")
    checks = []
    if sys.flags.optimize:
        raise RuntimeError("Checkpoint/cache assertions must remain enabled for this fixture")
    checks.append({"actual_match_prepare_cache":cache_gate_checks(plan,torch),"python_optimize":sys.flags.optimize})
    for prefix, length, chunk, conv, depth in [(4096,3484,48,[3069,3070,3071],7168), (576,1024,7,[445,446,447],1024)]:
        for ceiling in (1024,4096):
            _, meta, receipt = metadata(plan, torch, [prefix], [length], ceiling=ceiling)
            if receipt["track_chunk_idx"] != [chunk] or receipt["conv_indices"] != [conv] or receipt["depths"] != [depth]:
                raise RuntimeError("Actual metadata differs from source plan")
            checks.append(receipt)
    _, _, static = metadata(plan, torch, [576], [1024], adaptive=False, ceiling=1024)
    if static["depths"] != [1600] or static["depths"][0] % 1024 == 0:
        raise RuntimeError("Expected static off-grid counterexample missing")
    checks.append({"static_offgrid_counterexample":static,"qualified":False})
    _, _, packed = metadata(plan, torch, [0,576], [640,1024], track_rows={1})
    if packed["track_chunk_idx"] != [-1,7] or packed["conv_indices"] != [[1085,1086,1087]]:
        raise RuntimeError("Packed snapshot row provenance mismatch")
    checks.append(packed)
    _,_,adaptive_partial=metadata(plan,torch,[576],[1024])
    _,_,static_branch=metadata(plan,torch,[576],[1024],adaptive=False,branches=[1024],ceiling=1024)
    for key in ("depths","markers","track_chunk_idx","conv_indices"):
        if adaptive_partial[key]!=static_branch[key]:raise RuntimeError("Matched static/adaptive metadata differs: "+key)
    checks.append({"matched_1k_static_existing_branch_vs_4k_adaptive_metadata":"PASS",
                   "static":static_branch,"adaptive":adaptive_partial})
    # Execute the actual destination copy, with deliberately wrong BF16 h.
    copy = method(plan, "srt/layers/attention/hybrid_linear_attn_backend.py", "_track_mamba_state_extend", {})
    fb, meta, _ = metadata(plan, torch, [0,576], [640,1024], track_rows={1})
    states = torch.arange(6,dtype=torch.float32).view(6,1)
    track = torch.tensor([[float("nan")],[123.25]],dtype=torch.float32)
    copy(NS(),fb,torch.full((1,32,1),-9,dtype=torch.bfloat16),states,meta,h_track_buf=track)
    if states[3].item()!=123.25 or states[2].item()!=2:
        raise RuntimeError("Actual copy did not use the FP32 tracked batch row")
    checks.append({"actual_fp32_destination_copy":"PASS","untracked_nan_not_copied":True})
    if torch.cuda.is_initialized():
        raise RuntimeError("CPU fixture initialized a GPU context")
    return {"status":"PASS","scope":"CPU actual installed scheduler/index/cache/copy methods; no GPU initialization",
            "gpu_initialized":False,"checks":checks}


def compare(torch, left, right, atol, rtol):
    a=left.detach().cpu().contiguous(); b=right.detach().cpu().contiguous()
    if a.shape!=b.shape or a.dtype!=b.dtype:
        raise RuntimeError("Comparison shape/dtype mismatch")
    bits=torch.int16 if a.dtype==torch.bfloat16 else torch.int32
    finite=bool(torch.isfinite(a).all() and torch.isfinite(b).all())
    diff=(a.float()-b.float()).abs()
    return {"elements":a.numel(),"dtype":str(a.dtype),"shape":list(a.shape),"finite":finite,
            "different_bits":int((a.view(bits)!=b.view(bits)).sum()),
            "max_abs":float(diff.max()),"rms":float(diff.square().mean().sqrt()),
            "within_explicit_tolerance":finite and bool(torch.allclose(a,b,atol=atol,rtol=rtol)),
            "atol":atol,"rtol":rtol}


def gpu_run(plan, output, atol, rtol):
    progress=Progress(output)
    # Fixture-only Python thread stacks: filenames/functions/lines, no locals,
    # environment or tensor contents. Do not leave the timer armed on exit.
    faulthandler.dump_traceback_later(60,repeat=True)
    try:
        progress.emit("CONFIGURED", "python-stack-diagnostic", interval_seconds=60,
                      content="Python thread stacks only; no local values")
        return _gpu_run(plan,output,atol,rtol,progress)
    finally:
        faulthandler.cancel_dump_traceback_later()


def _gpu_run(plan, output, atol, rtol, progress):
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
    with progress.stage("cuda-allocator-initialization"):
        torch.cuda.reset_peak_memory_stats(device)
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
    weights=random((6144,4),torch.float32); alog=random((1,1,16,1),torch.float32)
    bias=random((2048,),torch.float32)
    def inputs(length):
        return (random((length,6144),torch.bfloat16),random((1,length,2048),torch.bfloat16),random((1,length,16),torch.bfloat16))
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
                               A_log=alog,dt_bias=bias,lower_bound=None,beta_is_raw=True,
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
            "lower_bound":None,
            "reference":"Identical input bytes/weights and cloned initial state/history, with matching KDA fusion/bucket modes. No model logits are measured.",
            "tolerance_role":"Advisory only: numerical equivalence requires explicit review whenever bits differ."}
    started=time.monotonic()
    output.write_text(json.dumps(report,indent=2)+"\n")
    for prefix,length,reference,tail_length in [(4096,3484,3072,413),(576,1024,448,253)]:
        with progress.stage("base-evaluate", prefix=prefix):
            base=evaluate([inputs(prefix)],[zero_s],[zero_c],[0],label=f"base-{prefix}")
        base_s=base.ss[0].clone();base_c=base.cs[0].clone();full_inputs=inputs(length);tail=inputs(tail_length)
        filler=inputs(448 if prefix==4096 else 640)
        # First packed448+576 seed: both packed and independent paths are fused.
        if prefix==576:
            slice_inputs_values=inputs(576)
            packed_base=evaluate([inputs(448),slice_inputs_values],[zero_s,zero_s],[zero_c,zero_c],[0,0],label="packed-first-seed")
            independent=evaluate([slice_inputs_values],[zero_s],[zero_c],[0],label="independent-first-seed")
            with progress.stage("compare-packed-first-seed"):
                report["packed_first_seed"]={"state":compare(torch,packed_base.ss[1],independent.ss[0],atol,rtol),"history":compare(torch,packed_base.cs[1],independent.cs[0],0,0)}
        for strided,row1 in [(False,False),(True,False),(True,True)]:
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
            progress.emit("END", "case", label=case_label, completed_cases=len(report["cases"]))
    exact=all(r[key]["finite"] and not r[key]["different_bits"] for r in report["cases"] for key in ("state_vs_terminated_prefix","suffix_state","suffix_output"))
    exact=exact and all(r["finite"] and not r["different_bits"] for r in report["packed_first_seed"].values())
    report["status"]="EXACT_CHECKPOINT_COMPARISON" if exact else "NUMERICAL_DIFFERENCE_REQUIRES_REVIEW"
    report["structural_status"]="PASS"
    report["memory"]["final"]=memory_receipt()
    report["wall_seconds"]=time.monotonic()-started
    output.write_text(json.dumps(report,indent=2)+"\n")
    progress.emit("END", "runner", numerical_status=report["status"])
    return report


def main():
    parser=argparse.ArgumentParser(description=__doc__); sub=parser.add_subparsers(dest="action",required=True)
    prep=sub.add_parser("prepare");prep.add_argument("--out",type=Path,required=True)
    for action in ("cpu","run"):
        p=sub.add_parser(action);p.add_argument("--plan",type=Path,required=True);p.add_argument("--out",type=Path,required=True)
        if action=="run":
            p.add_argument("--campaign-lock-held",action="store_true",required=True)
            p.add_argument("--state-atol",type=float,default=0);p.add_argument("--state-rtol",type=float,default=0)
    args=parser.parse_args()
    if args.action=="prepare":
        plan=json.loads(SOURCE_PLAN.read_text());plan["runtime"]=RUNTIME;plan["seed"]=5301024
        args.out.mkdir();helper=args.out/"remote-helper.py";shutil.copy2(Path(__file__),helper)
        plan["remote_helper_sha256"]=digest(helper)
        for relative,record in plan["source_inventory"].items():
            if digest(package(plan)/relative)!=record["sha256"]:raise RuntimeError("Source changed: "+relative)
        (args.out/"plan.json").write_text(json.dumps(plan,indent=2)+"\n")
        manifest={"prepared":str(args.out),"runtime":RUNTIME,"helper_sha256":plan["remote_helper_sha256"],
                  "plan_sha256":digest(args.out/"plan.json"),"numerical_status":"GPU_NOT_RUN",
                  "execution_bound":"Parent-owned process group: fixture600s, guardian630s, parent660s; TERM then KILL bounded cleanup. Authorized cluster lock, idle gate and actual42 chat before release are external requirements.",
                  "progress":"progress.json + append-only progress.jsonl are fsynced at host stages; stage END does not imply GPU synchronization or give kernel/model timing."}
        manifest["stack_diagnostic"]="Fixture-only faulthandler every60s to stderr; Python thread filenames/functions/lines only, canceled finally."
        (args.out/"manifest.json").write_text(json.dumps(manifest,indent=2)+"\n")
        print(json.dumps(manifest));return
    plan=json.loads(args.plan.read_text())
    if args.action=="cpu":report=cpu_checks(plan);args.out.write_text(json.dumps(report,indent=2)+"\n")
    else:
        if not all(math.isfinite(x) and x>=0 for x in (args.state_atol,args.state_rtol)):parser.error("Tolerances must be finite and nonnegative")
        report=gpu_run(plan,args.out,args.state_atol,args.state_rtol)
    print(json.dumps({"status":report["status"],"out":str(args.out)}))
    if args.action=="run" and report["status"]!="EXACT_CHECKPOINT_COMPARISON":raise SystemExit(3)


if __name__=="__main__":main()
