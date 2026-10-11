#!/usr/bin/env python3
"""Existing NSR2 metrics + one original OMP cold request; no controller.

Default is a local plan. Root binds a fresh copy and invokes request/query modes
through the existing owned parent. This module never stages, starts, restores,
opens a lease, or launches another process.
"""
import argparse
import ast
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import re
import sys
import time
from types import SimpleNamespace
import urllib.request

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
G = Path('/mnt/Home/src/nixos-config/artifacts/glm53-campaign')
FIXTURE = G/'codex/omp-static-graph-fixture-v2'
NSR2 = '/nix/store/nsr2b0ff9ddc2zsgkgj0pyrf8i4jmz68-sglang-rocm-gfx1151-0.5.20'
PRODUCTION_SERVE = '/nix/store/y217sbfy6293ji4z1zc898186dlfd3v9-glm53-serve'
LOCK = G/'prefill/codex/fp8-route-transpose-graph-fixture-v1/parent-arm.py'
# Successful root source/stage/readback and fresh namespace bindings are pending.
# STAGE is an independently reviewed existing-runtime attestation, not a request
# to build/stage another runtime. The parent remains responsible for identities.
RUNTIME = SERVE = STAGE = STAGE_SHA = LABEL = None
# None preserves the original LABEL nonce; root may bind a common prompt nonce.
SEMANTIC_NONCE = None
# Explicit0/1 selects the same reviewed0016 overlay; None keeps plain NSR2.
MOE_WMMA = None
HOSTS = {'strix-3': (0,'192.168.23.25'), 'strix-4': (1,'192.168.23.26'),
         'strix-2': (2,'192.168.23.192'), 'strix-1': (3,'192.168.23.136')}
IDLE_KEYS = ('num_running_reqs','num_waiting_reqs','num_waiting_uncached_tokens',
             'num_used_tokens','num_total_tokens','num_active_tokens','num_prealloc_ready_tokens')
NAMES = {'sglang:forward_execution_seconds_total': 'category',
         'sglang:per_stage_req_latency_seconds_sum': 'stage',
         'sglang:per_stage_req_latency_seconds_count': 'stage',
         'sglang:prefill_effective_tokens_total': 'mode',
         'sglang:cuda_graph_passes_total': 'mode',
         'sglang:num_retracted_requests_total': None}
FLAGS = ('--enable-metrics','--enable-metrics-for-all-schedulers','--enable-cache-report')


def need(value, code):
    if not value:
        raise ValueError(code)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    value = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(value)
    return value


def effective_nonce():
    if SEMANTIC_NONCE is not None:
        need(type(SEMANTIC_NONCE) is str and
             re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]{0,127}', SEMANTIC_NONCE) is not None,
             'INVALID_SEMANTIC_NONCE')
    return LABEL if SEMANTIC_NONCE is None else SEMANTIC_NONCE


def plan():
    nonce = effective_nonce()  # Invalid explicit input refuses before source/lock/HTTP work.
    need(MOE_WMMA is None or (type(MOE_WMMA) is str and MOE_WMMA in ('0','1')), 'INVALID_MOE_WMMA_FLAG')
    value = json.loads((HERE/'source-plan.json').read_bytes())
    for path, pin in value['source_pins'].items():
        need(sha(path) == pin, 'SOURCE_PIN')
    bindings = {k: globals()[k] for k in ('RUNTIME','SERVE','STAGE','STAGE_SHA','LABEL','SEMANTIC_NONCE')}
    if MOE_WMMA is not None:
        bindings['MOE_WMMA'] = MOE_WMMA
    return dict(value, bindings=bindings,
                effective_semantic_nonce=nonce,
                live_work_performed=False)


def bound():
    plan()
    need(all(globals()[k] is not None for k in ('RUNTIME','SERVE','STAGE','STAGE_SHA','LABEL')), 'ROOT_BINDINGS_UNBOUND')
    need(re.fullmatch(r'codex-prefill-[a-z0-9-]+', LABEL), 'NSR2_FRESH_SCOPE')
    if MOE_WMMA is None:
        need(RUNTIME == NSR2 and SERVE == PRODUCTION_SERVE, 'NSR2_FRESH_SCOPE')
    else:
        need(RUNTIME != NSR2 and Path(RUNTIME).parent == Path(SERVE).parent == Path('/nix/store'),
             'MOE_WMMA_FRESH_OVERLAY_REQUIRED')
    need(sha(STAGE) == STAGE_SHA, 'ROOT_RUNTIME_ATTESTATION_PIN')
    if MOE_WMMA is not None:
        wmma_scope(Path(RUNTIME), Path(SERVE), Path(STAGE))


def wmma_scope(runtime, serve, stage_path):
    """Same-package source/build/stage proof, never a loaded/model qualification."""
    expected = plan()['optional_moe_wmma']['source_proof']
    package = runtime/'share/nsr2-forced-reference'
    proof_path, cpu_path = package/'correspondence.json', package/'installed-cpu.json'
    proof, cpu = (json.loads(p.read_bytes()) for p in (proof_path,cpu_path))
    need(proof['schema'] == 'GLM53_NSR2_FORCED_REFERENCE_PACKAGE_CORRESPONDENCE_V1'
         and proof['status'] == 'PASS_EXACT_STORE_OVERLAY_SOURCE_AND_BYTE_CLOSURE'
         and proof['baseline_runtime'] == NSR2 and proof['candidate_runtime'] == str(runtime)
         and proof.get('moe_wmma') == expected, 'MOE_WMMA_SOURCE_PROOF')
    site = 'lib/python3.13/site-packages/'
    changed = {site+n for n in expected['baseline_sources_sha256']} | {site+'sglang/'+n for n in
        ('srt/layers/sampler.py','srt/model_executor/model_runner.py','srt/sampling/sampling_batch_info.py')}
    if proof.get('admission_fix') is not None:
        changed.add(site+'sglang/srt/managers/scheduler.py')
    need(set(proof['changed_python_files']) == changed and set(proof['added_python_files']) ==
         {site+'sglang/srt/sampling/glm53_forced_decode_reference.py',site+'sglang/kernels/ops/moe/glm53_moe_wmma.py'},
         'MOE_WMMA_OTHER_SOURCE_CHANGES')
    need(cpu['schema'] == 'GLM53_NSR2_FORCED_REFERENCE_INSTALLED_CPU_V1'
         and cpu['status'] == 'PASS_INSTALLED_ACTUAL_METHOD_AND_EXACT_NSR2_SOURCE_CPU'
         and cpu['runtime'] == str(runtime) and cpu['baseline'] == NSR2
         and cpu['correspondence'] == proof and cpu['GPU_initialization_selection_sync_forbidden'] is True
         and cpu['moe_wmma']['status'] == 'PASS_ACTUAL_SOURCE_DISPATCH_CPU_STUBS_ONLY', 'MOE_WMMA_INSTALLED_CPU')
    required = {str(runtime/site/n):pin for n,pin in expected['patched_sources_sha256'].items()}
    required.update({str(p):sha(p) for p in (proof_path,cpu_path,serve/'bin/glm53-serve')})
    stage = json.loads(stage_path.read_bytes())
    source = json.loads((stage_path.parent/'source-plan.json').read_bytes())
    need(stage['schema'] == 'GLM53_NSR2_DIAGNOSTIC_RUNTIME_STAGE_RESULT_V1'
         and stage['status'] == 'PINNED_NSR2_DIAGNOSTIC_RUNTIME_STAGED' and stage['failures'] == []
         and stage['same_four_production_identities'] is True and stage['changes_to_serving'] is False
         and stage['GPU_or_RDMA_initialization'] is False and stage['copy_store_path'] == str(serve)
         and source['runtime'] == str(runtime) and source['copy_store_path'] == str(serve)
         and source['binding_plan_sha256'] == stage['binding_plan_sha256'], 'MOE_WMMA_COMPLETED_STAGE')
    pins = source['file_pins']
    need(all(pins.get(p) == pin and sha(p) == pin for p,pin in required.items()), 'MOE_WMMA_STAGE_SOURCE_PINS')
    need(set(stage['verified_hosts']) == set(HOSTS) and all(
         set(row['files']) == set(pins) and all(v is True for v in row['files'].values())
         for row in stage['verified_hosts'].values()), 'MOE_WMMA_STAGE_HOSTS')
    cleanup = stage['owned_closure']['cleanup']
    need(cleanup['status'] == 'PASS' and cleanup['remaining_owned_descendants'] == [], 'MOE_WMMA_STAGE_CLEANUP')
    initial = json.loads((stage_path.parent/'lease-acquired.json').read_bytes())
    closed = stage['owned_closure']['lease']
    need(initial == closed and all(lease['same_open_description_EX'] is True
         and lease['separate_shared_and_exclusive_opens_blocked'] is True
         and all(type(lease[k]) is int and lease[k] > 0 for k in ('device','inode','inherited_fd'))
         for lease in (initial,closed)), 'MOE_WMMA_STAGE_EX_CLOSURE')
    launcher = (serve/'bin/glm53-serve').read_bytes()
    original = Path(PRODUCTION_SERVE+'/bin/glm53-serve').read_bytes()
    need(launcher == original.replace(NSR2.encode(),str(runtime).encode()) and original.count(NSR2.encode()) == 1,
         'MOE_WMMA_LAUNCHER_REBASE')
    for name,pin in proof['library_bytes_identical'].items():
        need(sha(Path(NSR2)/name) == sha(runtime/name) == pin, 'MOE_WMMA_LIBRARY_CHANGED')
    return dict(source_proof=expected, same_package_runtime=str(runtime), flag=MOE_WMMA,
                native_dispatch_numerics_or_performance_qualified=False)


def instrumentation(enabled=False):
    need(type(enabled) is bool, 'TYPED_ENABLE')
    return ({'SGLANG_ENABLE_METRICS_DEVICE_TIMER':'1'}, list(FLAGS)) if enabled else ({}, [])


def samples(text, rank):
    """Allowlisted scalar exporter rows only; a missing native rank refuses."""
    need(type(rank) is int and 0 <= rank < 4 and len(text.encode()) <= 8*1024*1024, 'METRIC_BOUND')
    rows = {}
    for line in text.splitlines():
        match = re.fullmatch(r'([A-Za-z_:][A-Za-z_0-9:]*)(\{(.*)\})?\s+(\S+)(?:\s+\S+)?', line)
        if not match or match[1] not in NAMES:
            continue
        labels = {}
        remainder = match[3] or ''
        while remainder:
            label = re.match(r'([A-Za-z_][A-Za-z_0-9]*)=("(?:[^"\\]|\\.)*")(?:,|$)', remainder)
            need(label is not None and label[1] not in labels, 'METRIC_LABEL')
            labels[label[1]] = json.loads(label[2])
            remainder = remainder[label.end():]
        need(labels.get('model_name') == 'glm-5.3-flash' and labels.get('engine_type') == 'unified'
             and labels.get('tp_rank') == str(rank) and labels.get('pp_rank') == '0'
             and labels.get('moe_ep_rank') == '0' and labels.get('dp_rank','0') == '0', 'EXPORTER_NATIVE_RANK_SCOPE')
        selector = NAMES[match[1]]
        tag = labels.get(selector) if selector else ''
        need(selector is None or type(tag) is str, 'METRIC_SELECTOR')
        number = float(match[4])
        need(math.isfinite(number) and number >= 0, 'FINITE_METRIC')
        key = match[1] + '|' + tag
        need(key not in rows, 'AMBIGUOUS_METRIC_SERIES')
        rows[key] = number
    need(rows and any(k.startswith('sglang:prefill_effective_tokens_total|') for k in rows), 'NATIVE_RANK_METRICS_MISSING')
    return rows


def query(host):
    """Root runs once on that host through existing run_owned; read-only HTTP."""
    bound()
    need(os.uname().nodename.split('.')[0] == host, 'QUERY_MUST_EXECUTE_ON_EXPECTED_NODE')
    rank, ip = HOSTS[host]
    with urllib.request.urlopen(f'http://{ip}:31041/metrics', timeout=5) as response:
        raw = response.read(8*1024*1024 + 1)
    text = raw.decode('utf-8', errors='strict')
    return dict(schema='GLM53_PREFILL_NODE_METRICS_V1', host=host, rank=rank,
                node_local_exporter=True, captured_epoch_s=time.time(),
                values=samples(text,rank), response_sha256=hashlib.sha256(raw).hexdigest())


def original_messages(context, nonce):
    # Execute the actual frozen OMP first-message expression, not a chat template
    # invented here. The server still renders tools/reasoning normally.
    tree = ast.parse((FIXTURE/'glm53-session-check.py').read_bytes())
    choices = [n.value for n in ast.walk(tree) if isinstance(n,ast.Assign)
               and any(isinstance(t,ast.Name) and t.id=='messages' for t in n.targets)
               and isinstance(n.value,ast.List)]
    need(len(choices) == 1, 'ORIGINAL_INITIAL_MESSAGES')
    return eval(compile(ast.Expression(choices[0]), '<pinned-OMP-messages>', 'eval'),
                {'__builtins__':{}}, {'context':context,'nonce':nonce})


def cold_request(out):
    bound()  # Refusal precedes lock attestation, imports and HTTP.
    need(isinstance(out,Path), 'REQUEST_OUTPUT_REQUIRED')
    lock = load('prefill_existing_lock', LOCK)
    lock.lock_attested()  # Existing inherited caller EX attestation; opens no lease.
    need(not out.exists() and not any(p.is_symlink() for p in (out,*out.parents)), 'FRESH_OUTPUT')
    bench = load('prefill_original_omp', FIXTURE/'glm53-session-check.py')
    base = 'http://192.168.23.25:31041/v1'
    info = bench.get_json(base.removesuffix('/v1')+'/server_info', timeout=10)
    required = dict(tp_size=4,pp_size=1,dp_size=1,enable_metrics=True,
                    enable_metrics_for_all_schedulers=True,enable_cache_report=True,
                    context_length=131072,mem_fraction_static=.75,
                    chunked_prefill_size=1024,max_running_requests=4,
                    prefill_decode_interval=0,enable_mixed_chunk=False,
                    disable_overlap_schedule=False,disable_radix_cache=False,
                    page_size=64,
                    speculative_algorithm=None)
    need(all(k in info and type(info[k]) is type(v) and info[k] == v for k,v in required.items()),
         'OBSERVED_SERVER_ENVELOPE')
    graphs=info.get('cuda_graph_config')
    need(isinstance(graphs,dict) and graphs.get('prefill',{}).get('backend')=='disabled' and
         graphs.get('decode',{}).get('backend')=='full' and graphs['decode'].get('bs')==[1,2,4],
         'OBSERVED_EAGER_PREFILL_FULL_DECODE')
    pool = info.get('max_total_tokens',info.get('max_total_num_tokens'))
    need(type(pool) is int and pool == 131072, 'OBSERVED_POOL')
    raw_loads = bench.get_json(base+'/loads?include=core,spec', timeout=5)
    need(isinstance(raw_loads.get('loads'),list) and raw_loads['loads'] and
         all(type(r.get(k)) is int and r[k]==0 for r in raw_loads['loads'] for k in IDLE_KEYS), 'STRICT_IDLE')
    ids = []
    original = bench.observed_lines
    def tap(response, events, progress, started):
        for line in original(response,events,progress,started):
            if line.startswith(b'data:') and line[5:].strip()!=b'[DONE]':
                value = json.loads(line[5:])
                candidate = (value.get('sglext') or {}).get('input_ids')
                if candidate is not None:
                    need(isinstance(candidate,list) and 0<len(candidate)<=131072 and
                         all(type(x) is int and x>=0 for x in candidate), 'OBSERVED_INPUT_IDS')
                    need(not ids or ids==candidate, 'CHANGING_INPUT_IDS')
                    ids[:] = candidate
            yield line
    bench.observed_lines = tap
    args = SimpleNamespace(model='glm-5.3-flash',temperature=1.,top_p=.95,
                           reasoning_effort='low',max_tokens=1024,timeout=600)
    rid, salt = LABEL+'-cold', LABEL+'-cold-cache'
    started = time.monotonic()
    row = bench.request(base, original_messages((FIXTURE/'code115k.txt').read_text(),effective_nonce()),
                        'r0-main-t0',args,started,rid=rid,cache_salt=salt,n=1,
                        return_input_ids_in_sglext=True)
    need(row.get('ok') is True, 'ORIGINAL_OMP_REQUEST_FAILED')
    usage = row['usage']
    need(type(usage.get('prompt_tokens')) is int and len(ids)==usage['prompt_tokens'], 'PROMPT_USAGE_IDS')
    reserved=((len(ids)+1024+63)//64)*64
    need(reserved<=131072, 'PAGE_AND_OUTPUT_RESERVE')
    details = usage.get('prompt_tokens_details')
    # Source-proven omission under OBSERVED enable_cache_report=True + n=1:
    # _details_if_cached returns None iff count<=0; native count is nonnegative.
    cached = 0 if details is None else details.get('cached_tokens')
    need(type(cached) is int and cached>=0 and cached<=len(ids), 'CACHE_USAGE')
    need(math.isfinite(row['ttft_s']) and row['ttft_s']>0, 'TTFT')
    report = dict(schema='GLM53_PREFILL_COLD_REQUEST_V1',status='REQUEST_COMPLETED_METRICS_PENDING',
                  rid_sha256=hashlib.sha256(rid.encode()).hexdigest(),
                  cache_salt_sha256=hashlib.sha256(salt.encode()).hexdigest(),
                  input_ids_sha256=hashlib.sha256(json.dumps(ids,separators=(',',':')).encode()).hexdigest(),
                  prompt_tokens=len(ids),cached_tokens=cached,uncached_tokens=len(ids)-cached,
                  usage=usage,ttft_s=row['ttft_s'],request_wall_s=row['wall_s'],
                  configured_max_output_tokens=1024,finish_reason=row['finish_reason'],
                  page_rounded_prompt_and_output_reserve=reserved,pool_headroom_tokens=131072-reserved,
                  server_scope=required,source_helper_sha256=sha(FIXTURE/'glm53-session-check.py'),
                  cache_operation='fresh unique cache salt; no global flush',model_quality='UNASSESSED')
    with out.open('x') as stream:
        stream.write(json.dumps(report,indent=2)+'\n')
    return report


def assess(before, after, after_repeat, request):
    need(request['schema']=='GLM53_PREFILL_COLD_REQUEST_V1' and request['cached_tokens']==0,
         'EXACT_COLD_REQUEST_REQUIRED')
    need(set(before)==set(HOSTS)==set(after)==set(after_repeat), 'ALL_FOUR_NATIVE_EXPORTERS_REQUIRED')
    n = request['uncached_tokens']
    need(type(n) is int and 0<n<=131072 and n==request['prompt_tokens'], 'UNCACHED_COUNT')
    rows = []
    for host,(rank,_) in HOSTS.items():
        for packet in (before[host],after[host],after_repeat[host]):
            need(packet['schema']=='GLM53_PREFILL_NODE_METRICS_V1' and packet['host']==host and
                 type(packet['rank']) is int and packet['rank']==rank and packet['node_local_exporter'] is True,
                 'NATIVE_EXPORTER_IDENTITY')
        need(before[host]['captured_epoch_s']<after[host]['captured_epoch_s']<after_repeat[host]['captured_epoch_s'],
             'ORDERED_EXPORTER_CAPTURES')
        b,a = before[host]['values'],after[host]['values']
        need(a==after_repeat[host]['values'], 'COUNTERS_NOT_YET_STABLE')
        def delta(name,tag='',optional_before=False):
            key=name+'|'+tag
            need(key in a and (key in b or optional_before), 'REQUIRED_METRIC_SERIES')
            old=b.get(key,0) if optional_before else b[key]
            need(all(type(x) in (int,float) and math.isfinite(x) and x>=0 for x in (old,a[key])) and
                 a[key]>=old, 'METRIC_RESET_OR_INVALID')
            return a[key]-old
        need(delta('sglang:per_stage_req_latency_seconds_count','prefill_forward',True)==1,
             'ISOLATED_ONE_PREFILL_REQUIRED')
        host_s=delta('sglang:per_stage_req_latency_seconds_sum','prefill_forward',True)
        event_s=delta('sglang:forward_execution_seconds_total','extend',True)
        token_n=delta('sglang:prefill_effective_tokens_total','input')
        need(token_n==n, 'COLD_TOKEN_COUNTER_CORRESPONDENCE')
        need(all(delta('sglang:prefill_effective_tokens_total',tag)==0
                 for tag in ('device_hit','host_hit','storage_hit')), 'COLD_CACHE_COUNTERS')
        retract_key='sglang:num_retracted_requests_total|'
        # Counter children are created only on len(retracted_reqs)>0. Absent
        # from both complete native exporters means never incremented in this
        # pinned process generation, not an observed numeric zero sample.
        need(retract_key not in b or retract_key in a, 'RETRACTION_SERIES_DISAPPEARED')
        if retract_key in a:
            need(delta('sglang:num_retracted_requests_total',optional_before=True)==0,
                 'RETRACTION_INVALIDATES_SCOPE')
        batches=delta('sglang:cuda_graph_passes_total','prefill_none',True)
        need(batches==math.ceil(n/1024), 'ALL_EAGER_COLD_CHUNKS_REQUIRED')
        graph_key='sglang:cuda_graph_passes_total|prefill_cuda_graph'
        if graph_key in a:
            need(delta('sglang:cuda_graph_passes_total','prefill_cuda_graph',True)==0,
                 'PREFILL_GRAPH_SCOPE_CHANGED')
        need(graph_key not in b or graph_key in a, 'GRAPH_SERIES_DISAPPEARED')
        need(host_s>0 and event_s>0, 'POSITIVE_TIME')
        rows.append(dict(rank=rank,uncached_tokens=n,host_prefill_window_s=host_s,
                         summed_extend_model_event_s=event_s,input_tok_per_host_window_s=n/host_s,
                         input_tok_per_summed_model_event_s=n/event_s,eager_prefill_batches=batches,
                         retraction_series_observed=retract_key in a,
                         retraction_absence_interpretation='pinned lazy counter never incremented' if retract_key not in a else None))
    return dict(schema='GLM53_PREFILL_METRIC_DIAGNOSTIC_V1',status='FOUR_RANK_COUNTER_SCOPE_MATCHED',
                ranks=rows,ttft_s=request['ttft_s'],input_tok_per_ttft_s=n/request['ttft_s'],
                input_tok_per_slowest_accumulated_rank_event_s=n/max(r['summed_extend_model_event_s'] for r in rows),
                summed_TP_rank_time=False,critical_path_or_pure_GPU_busy_time_claim=False,
                event_queue_empty_observed=False,
                stable_counter_captures_per_rank=2,independent_process_identity_closure_required=True,
                queue_drain_basis='pinned existing copy_done synchronization then DeviceTimer._report; no added synchronization',
                raw_chunk_event_samples_available=False,model_quality='UNASSESSED',hardware_roofline_claim=False)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    mode=parser.add_mutually_exclusive_group()
    mode.add_argument('--request',action='store_true')
    mode.add_argument('--query-host',choices=HOSTS)
    mode.add_argument('--assess',action='store_true')
    parser.add_argument('--campaign-lock-held',action='store_true')
    parser.add_argument('--out',type=Path)
    parser.add_argument('--before',type=Path)
    parser.add_argument('--after',type=Path)
    parser.add_argument('--after-repeat',type=Path)
    parser.add_argument('--request-report',type=Path)
    args=parser.parse_args()
    if args.request or args.query_host:
        need(args.campaign_lock_held,'EXISTING_OWNED_PARENT_REQUIRED')
        result=query(args.query_host) if args.query_host else cold_request(args.out)
    elif args.assess:
        plan()
        need(all(isinstance(p,Path) for p in (args.before,args.after,args.after_repeat,args.request_report)),
             'SAVED_INPUTS_REQUIRED')
        result=assess(*(json.loads(p.read_bytes()) for p in
                        (args.before,args.after,args.after_repeat,args.request_report)))
    else:
        result=plan()
    print(json.dumps(result,indent=2))


if __name__=='__main__':
    main()
