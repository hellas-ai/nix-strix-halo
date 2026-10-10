"""Fresh source-only quality/budget supplement; no executable fleet parent."""
import argparse
import copy
import hashlib
import importlib.util
import json
from pathlib import Path

HERE=Path(__file__).resolve().parent
BINDINGS=dict.fromkeys(('runtime','launcher','provider_path_sha256','installed_source_correspondence',
    'staging','private_identity_PID_birth_boot_namespace','loaded_configuration','quality_dataset_output_seals',
    'quality_ledger_manifest','timing_driver_manifest','owned_parent_outer_actual_lease','root_execution_adapter'))
TIMING_LANE_SECONDS=900


def need(value,code):
    if not value:raise ValueError(code)


def module():
    spec=importlib.util.spec_from_file_location('whole_v3_quality_source',HERE/'quality_adapter.py')
    q=importlib.util.module_from_spec(spec);spec.loader.exec_module(q);return q


class TimingDeadlines:
    """Four distinct absolute deadlines; never pause a shared absolute clock."""
    def __init__(self,outer_start_ns):
        need(type(outer_start_ns)is int and outer_start_ns>0,'OUTER_START')
        self.outer_start=outer_start_ns;self.outer_deadline=outer_start_ns+17660*10**9
        self.records=[]

    def begin(self,phase,now_ns):
        need(type(phase)is int and phase==len(self.records) and phase<4,'FIXED_PHASE_ORDER')
        need(not self.records or 'ended_monotonic_ns' in self.records[-1],'PREVIOUS_COLLECTION_NOT_ENDED')
        need(type(now_ns)is int and self.outer_start<=now_ns<self.outer_deadline,'OUTER_DEADLINE')
        need(not self.records or now_ns>=self.records[-1]['ended_monotonic_ns'],'MONOTONIC_PHASE_ORDER')
        deadline=min(now_ns+TIMING_LANE_SECONDS*10**9,self.outer_deadline)
        self.records.append(dict(phase=phase,started_monotonic_ns=now_ns,absolute_deadline_monotonic_ns=deadline))
        return deadline

    def end(self,phase,now_ns):
        need(self.records and phase==len(self.records)-1 and type(phase)is int,'COLLECTION_PHASE')
        row=self.records[-1]
        need('ended_monotonic_ns' not in row and type(now_ns)is int and now_ns>=row['started_monotonic_ns'],'COLLECTION_END')
        row.update(ended_monotonic_ns=now_ns,within_predeclared_deadline=now_ns<=row['absolute_deadline_monotonic_ns'])
        return copy.deepcopy(row)  # preserve failed budget instead of extension


def plan():
    a=module();h,_=a.dependencies();old=copy.deepcopy(h.local_plan())
    components=copy.deepcopy(h.DEADLINE)
    components['all_timing_resets_warms_and_requests']=4*TIMING_LANE_SECONDS
    need(sum(components.values())+120==17660,'DERIVED_OUTER_BOUND')
    return dict(schema='GLM53_WHOLE_CLOCK_QUALITY_BUDGET_SOURCE_V3',status='UNBOUND_SOURCE_PROPOSAL_NOT_RUNNABLE',
        bindings=BINDINGS,phase_order=['OFF0','ON1','ON2','OFF3'],phase_cadence=4,prefill_decode_interval=4,
        timing=dict(ordinary_EOS=True,max_new_tokens=256,inputs='Same v2 exact ID derivative; no new tokenizer/corpus',
            samples_required_per_ON_rank_cohort=2,perturbation=old['perturbation'],
            original_shared_absolute_2400_is_feasible=False,
            reason='Absolute deadline runs through interleaved startups/restoration; it cannot pause',
            new_semantics='Four distinct fixed900s absolute lane deadlines; unused time not borrowed',
            lane_anchor='After startup and phase quality gates, immediately before first timing idle/reset',
            per_lane_collection_seconds=TIMING_LANE_SECONDS,total_active_collection_cap_seconds=3600,
            hard_absolute_process_timeout_required=True,result_dependent_extension_retry_or_replacement=False),
        deadline_components_seconds=components,outer_wall_seconds=17660,
        source_quality=dict(adapter=str(HERE/'quality_adapter.py'),
            helper_AST_changes=0,HTTP_payload_delta=['rid','cache_salt'],
            validation_body_calls_allocate_RIDs=False,deduplicated_warm_and_generation_salt_domain='Original prompt hash per corpus/phase',
            scores='320 outputs,310 after prefill; existing chosen-logprob controls unchanged',
            full='24 raw vectors and all12 exact generated-prefix points (positions1,3;6cases)',
            full_policy='Both OFF self controls; .002/.0005 floors,.02/.005 caps; TV<=tanh(calibrated full-LP bound); equal reconstructed support and greedy agreement',
            full_normalization_tolerance=.001,full_cutoff_ties_or_zero_margin_control='INCONCLUSIVE',
            sampled_law='Existing fixed5prefixes×1024requests, two arms0/1, fixed180+270s each; incomplete fails',
            static_quality_absolute_lane_caps_seconds=[300,250,150,500],
            static_quality_budget_semantics='Four distinct absolute phase deadlines; sum1200 active cap, no borrowing',
            law_budget_semantics='Distinct fixed180s C1 and270s C4 deadlines in phases0/1, no borrowing',
            diagnostic_ignore_eos='Existing quality helper exact-count diagnostics only; timing stays ordinaryEOS'),
        quality_schedule=[dict(phase=0,steps=['collect scores/full and self references','screen/select fixed four anchors','confirm/freeze OFF0 laws','draw C1/C4','seal output IDs before ON1']),
            dict(phase=1,steps=['collect scores/full; seal own output IDs','confirm fixed OFF0-selected anchors/freeze ON1 laws','draw C1/C4']),
            dict(phase=2,steps=['collect scores/full; seal own output IDs']),
            dict(phase=3,steps=['collect scores/full and self references','replay ON1 scores/full plus12 own-prefix points','replay ON2 scores/full plus12 own-prefix points','calibrate both OFF controls and assess both ON arms'])],
        required_before_numeric_assessment=['Exact source/config/provider/identity/lifecycle binding',
            'All generated suffix IDs and full traces sealed before respective forced references',
            'Both OFF control phase labels independently bound to owned ledgers/loaded settings',
            'No candidate-dependent anchor replacement or threshold widening',
            'Node phase publication bracket covers every sampled forward, including quality and warmups; narrower timing windows exclude them',
            'Any missed fixed quality/timing deadline makes completed arm invalid; independent restoration still attempted'],
        actual_timing_numeric_sampled_law_or_full_model_qualified=False,
        PM4_backend='UNASSESSED',clock='Raw queried rate only; no empirical fit correction',
        GPU_native_library_network_Nix_build_child_or_lease_opened=False)


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--execute',action='store_true');args=parser.parse_args()
    if args.execute:
        need(all(v is not None for v in BINDINGS.values()),'UNBOUND_EXECUTION')
        raise ValueError('OWNED_PARENT_NOT_IMPLEMENTED')
    print(json.dumps(plan(),sort_keys=True,indent=2,allow_nan=False))


if __name__=='__main__':main()
