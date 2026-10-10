#!/usr/bin/env python3
"""Reproduce compact local/source and completed-saved binding evidence only."""
import hashlib
import importlib.util
import json
from pathlib import Path

HERE=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('placement_binding_comparison',HERE/'compare-rows.py')
C=importlib.util.module_from_spec(spec);spec.loader.exec_module(C)
RUN=C.G/'runs/codex-bf16-projection-placement-v1'
FIXTURE=C.G/'codex/bf16-projection-placement-owned-fixture-v1'
PACKET=C.G/'codex/bf16-projection-placement-root-terminal-packet-v1.json'
PACKET_SHA='36014e09a4580ec7b66a951bdf7c16baf314f0adff4c1db77aa3742620068a9c'


def reference(path):return {'path':str(path),'sha256':C.file_sha(path)}


def audit():
    projection,outer,reader,pins=C.sources();terminal=C.completed(RUN,FIXTURE,PACKET,PACKET_SHA)
    plan=json.loads((FIXTURE/'plan.json').read_bytes());provider=json.loads((FIXTURE/'provider-evidence.json').read_bytes())
    runtime=Path(plan['runtime']);expected=Path('/nix/store/ixij0z28hx9j656rk2vw6l71aj4hi94d-sglang-rocm-gfx1151-0.5.20')
    C.need(runtime==expected,'REVIEWED_IXIJ_BINDING')
    wrappers={name:reference(runtime/'bin'/name) for name in ('sglang-python','.sglang-python-wrapped_','.sglang-python-wrapped','..sglang-python-wrapped-wrapped')}
    for ref in [provider['python'],*provider['modules'].values(),plan['bindings']['HIP_library']]:
        C.need(C.file_sha(ref['path'])==ref['sha256'],'LOCAL_PROVIDER_FILE_BINDING')
    historical=C.G/'codex/moe-observer-build-v2'
    resolution=json.loads((historical/'native-module-resolution-actual.json').read_bytes())
    C.need(resolution['status']=='PASS_ALL_FOUR_SCRIPT_RESOLUTION_WITHOUT_TORCH_TRITON_IMPORT'
         and resolution['all_four_module_and_interpreter_references_identical'] is True
         and resolution['GPU_or_native_import_performed'] is False,'PRIOR_PROVIDER_RESOLUTION_SCOPE')
    stage=C.G/'runs/codex-glm53-moe-observer-runtime-stage-v2'
    staged=json.loads((stage/'result.json').read_bytes());staged_plan=json.loads((stage/'source-plan.json').read_bytes())
    C.need(staged['status']=='PINNED_MOE_OBSERVER_RUNTIME_STAGED' and staged['failures']==[]
         and staged['copy_store_path']==staged_plan['copy_store_path'],'PRIOR_ALL_FOUR_STAGE')
    checked={}
    for host in ('strix-1','strix-2','strix-3','strix-4'):
        path=stage/('runtime-verified-'+host+'.json');row=json.loads(path.read_bytes())
        C.need(row['schema']=='GLM53_MOE_OBSERVER_RUNTIME_STAGE_VERIFY_V2'
             and set(row['files'])==set(staged_plan['file_pins'])
             and all(value is True for value in row['files'].values())
             and row['GPU_or_RDMA_initialization'] is False
             and row['serving_mutations'] is False,'PRIOR_STAGED_SOURCE_PINS')
        checked[host]=reference(path)
    gpu=json.loads((RUN/'gpu.json').read_bytes())
    weights=[]
    for rank in range(4):
        raw,receipt=projection.segment_bytes(projection.MODEL,rank)
        C.need(receipt==json.loads((FIXTURE/'projection-cpu.json').read_bytes())['checkpoint_shards'][rank],'CHECKPOINT_SOURCE_SHARDS')
        C.need(gpu['dispatches'][rank]['fused_weight_sha256']==receipt['fused_weight_sha256'],'COMPONENT_SHARD_PIN')
        weights.append(receipt);del raw
    manifest=json.loads((FIXTURE/'manifest.json').read_bytes())
    C.need(len(manifest['files'])==12 and manifest['helper_sha256']==pins['remote-helper.py'],'MINIMAL_FROZEN_INVENTORY')
    for name,pin in manifest['files'].items():C.need(C.file_sha(FIXTURE/name)==pin,'ACTUAL_FROZEN_FILE')
    launcher=Path(staged['copy_store_path'])/'bin/glm53-serve'
    return dict(schema='GLM53_BF16_PROJECTION_BINDING_EVIDENCE_V1',status='LOCAL_SOURCE_AND_COMPLETED_SAVED_BINDINGS_CHECKED',
        source_sha256=C.file_sha(__file__),runtime=str(runtime),numerical_execution_launcher=wrappers['sglang-python'],wrapper_chain=wrappers,
        provider=provider,HIP_library=plan['bindings']['HIP_library'],HIP_resolved_path=str(Path(plan['bindings']['HIP_library']['path']).resolve()),
        separate_historical_model_launcher=reference(launcher),
        model_launcher_scope='fwd550 observed/staged with 0wm MoE runtime; unused by numerical component. No new model launcher is required.',
        local_availability_checked=True,current_remote_availability_queried=False,
        historical_staging=dict(result=reference(stage/'result.json'),plan=reference(stage/'source-plan.json'),checked_hosts=checked,
            runtime=staged_plan['runtime'],copy_store_path=staged['copy_store_path'],
            provider_resolution=reference(historical/'native-module-resolution-actual.json'),
            direct_HIP_provider_file_was_in_28_stage_pins=False,
            scope='Prior four-host closure/source staging and CPU module resolution. New own-process mapped HIP/Torch metadata is separately saved by the completed component; no present fleet query.'),
        actual_completed_component=dict(terminal=reference(PACKET),fixture=reference(FIXTURE/'manifest.json'),
            report=reference(RUN/'gpu.json'),rows=reference(RUN/'rows.bin'),memory=gpu['memory'],
            loaded_libraries_before=gpu['loaded_provider_libraries_before'],loaded_libraries_after=gpu['loaded_provider_libraries_after']),
        numerical_input=dict(bytes=8192,sha256=projection.INPUT_SHA,source=reference(C.OWNED/'data/input-row-bf16.bin'),
            original_capture_complete_receipt=reference(C.CAPTURE_RECEIPT),all4_rank_inputs_same_bits=True,
            native_other_rows='The same captured row repeated; complete original temporal GEMM inputs are not reconstructed'),
        checkpoint_mapping=dict(index=reference(projection.MODEL/'model.safetensors.index.json'),config=reference(projection.MODEL/'config.json'),
            local_shape=[6416,4096],dtype='BF16',stride=[4096,1],raw_weight_bytes=52559872,shards=weights,
            formula='Q/K/V global row=rank*2048+segment-local channel; B rank*16; f_a/g_a replicated128. Fused offsets0/2048/4096/6144/6160/6288.'),
        minimum_private_manifest=dict(schema=manifest['schema'],files=manifest['files'],
            steps=['Copy only the 12 declared sources into a fresh private directory.',
                   'Bind plan runtime and provider/HIP references; refresh module/helper pins.',
                   'Bind guardian/runtime; parent BUNDLE,RUNTIME,HELPER_SHA,PLAN_SHA.',
                   'Run the actual wrapper helper cpu --plan plan.json and preserve its checked status as cpu.json.',
                   'Hash all 12 final files (including bound parent/guardian/plan/cpu), then create manifest.json.',
                   'Bind outer fixture/manifest/parent/runtime, preview locally, and execute only under actual inherited EX.'],
            no_self_hash_cycle='Manifest hashes parent; parent stores helper/plan hashes and bundle path, not manifest or its own hash.'),
        envelope=dict(fixture_seconds=600,guardian_seconds=630,launch_wait_seconds=635,parent_SSH_seconds=660,
            outer_runtime_copy_seconds=720,outer_parent_seconds=2100,
            guardian_effective_deadline='min(release_time+600,guardian_start+630-15)',
            signal_cleanup_grace_seconds=[3,10],
            memory_Torch_allocated_and_reserved_peaks_exclusive=1073741824,source_tensor_payload_bytes=77758464,
            raw_selected_output_file_bytes=615936,selected_rows=48,raw_and_metadata_checkpoint_before_following_call=True,
            unmeasured_allocation_scope='BLAS allocations outside the Torch allocator are not independently counted'),
        aggregate_cleanup_scope=dict(support=reference(C.G/'codex/serial-prefix-control-v4-supervisor-root-v2.py'),
            owned=reference(C.G/'codex/serial-prefix-control-arm-v4/src/owned.py'),ownership=reference(C.G/'codex/serial-prefix-control-arm-v4/src/ownership.py'),
            controller_positive_safety='Dedicated controller invariant: diagnostic_known starts empty and is populated only from exec-gated child/descendant identities. Outer controller is not inserted. Aggregate itself has no explicit self-PID exclusion.',
            anchor_reservation='NOT_ASSERTED; individual children preserve WNOWAIT proof'),
        source_correction_required=False,known_reference_gap='Only full6144 QKV was captured; raw fused tail272 lacks an equivalent reference.',
        exact_model_loaded_weights='UNOBSERVED',model_BLAS_solution='UNOBSERVED',model_quality='UNASSESSED',full_prefix_cause='UNASSIGNED',
        GPU_library_network_lease_or_fleet_action=False)


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--out',type=Path,required=True);args=parser.parse_args()
    result=audit();C.write_fresh(args.out,result,(RUN,FIXTURE));print(json.dumps({'status':result['status'],'runtime':result['runtime']}))
