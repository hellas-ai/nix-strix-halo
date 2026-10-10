# Whole-forward observer arm: unbound CPU handoff

This folder implements local preparation and protocol integration checks. It is
the bounded handoff alternative to a fleet parent, not an executable parent or a
restoration simulator. No runtime, provider, source correspondence, staging,
identity namespace, request driver, quality policy or ownership bundle is bound.
`--execute` refuses those missing bindings before source reads or file opens;
filling the nulls does not create an execution adapter. Nothing here opens a
lease, launches a child, submits a request or loads a native library.

The source references are checked by SHA256 before local preparation. They are
reuse references, not a newly frozen transport bundle. The observer/filter is
the unchanged sibling `glm53-phase-clock-cohorts-v3`, based on h6. A separately
built Nix observer package is not automatically a provider or execution binding.
Root must bind its actual installed gate, complete source correspondence,
launcher and loaded HIP evidence before implementing/finalizing the parent.

## Fixed timing experiment

The complete phase order is **OFF0, ON1, ON2, OFF3**. Each phase uses the same
ordinary target, width one, decode buckets 1/2/3/4, cadence 4, adaptive off,
reference off, cache-depth diagnostic off, geometry trace off and numerical
capture off. The only OFF/ON configuration difference is
`SGLANG_GLM53_PHASE_CLOCK=0/1`. ON uses cohort `whole`, cadence 64 and two captured
whole-forward markers; cadence does not remove captured marker launches.
`environment_proposal()` contains the exact proposed environment and
`launch_argv()` spells the reviewed `glm_arm.sh` invocation after bindings are
filled. Its paths remain parameters; no installer is executed by this folder.

Within each phase, run the following cohorts serially in this fixed order, with
a prescribed successful reset/strict-idle gate before each cohort and the listed
one-output warm requests before its measured native batch:

| Cohort | Native batch | Prompt lengths | Measured output cap | 64-page token bound |
| --- | ---: | --- | ---: | ---: |
| `14k-c1` | 1 | 14500 | 256 per peer | 14784 |
| `14k-c4` | 4 | 14500, 7586, 7586, 7586 | 256 per peer | 38400 |
| `long-c1` | 1 | 114998 | 256 per peer | 115264 |
| `long-c4` | 4 | 114998, 7583, 7583, 7583 | 256 per peer | 138880 |

`derive_requests(namespace, phase)` executes the original fixture's validator
and preserves every input ID, including identical main inputs between C1 and
C4. It changes only fresh request identities/cache salts and the output cap.
Each phase has ten sequential one-output warm requests and four measured native
batches containing ten peers. Across four phases there are 80 unique warm and
measured RIDs and 40 salts; each salt is shared only by its own warm/measure pair.
The namespace must be a fresh root-supplied 32-hex value. No tokenizer runs and
no existing request fixture is modified. The token bounds are source-level
request accounting, not measured residency or a physical-memory bound.

Timing requests use ordinary EOS. No request retries, replacement cohorts,
result-dependent repetitions or deadline extensions are allowed. The original
request driver limits responses to 64 outputs and retains final usage only:
it cannot implement this 256-output timing protocol unchanged. A pending
derivative must retain continuous cumulative committed `completion_tokens` and
per-event times, then use the pinned `common_decode_window` function. Chunk count
is not token throughput. Its per-request timeouts must consume the remaining
shared collection budget, including resets and warms.

For each ON rank/cohort require at least two **completed**, context-compatible
whole-forward samples in its independently recorded measured window. Actual
live and captured batch sizes must both be 1 or 4 as specified. An early EOS or
missing sample makes coverage invalid, even if the output cap was 256. The
coverage helper checks observed batch/context fields only; it does not bind
RIDs, state bytes, physical mappings or every projection's local geometry.
Prefill/warm/quality samples stay in the publication inventory and are excluded
from timing. Preserve tail/padded, dropped, partial, pending and unknown records
as invalid evidence; do not discard them to obtain coverage.

The proposed perturbation limits are 5% for median whole-graph HIP-event span
and common committed-token throughput, per fixed cohort and rank where
applicable. OFF/OFF or ON/ON drift above 5% is inconclusive. The final bound
policy must specify the exact matched-window statistic before execution; no
gain or corrected gain is produced here. Keep TTFT, host graph/runner submit
and raw timings. Whole-forward stamps exclude runner work outside the forward;
graph events have a different scope. Never sum rank spans or equate intervals
with physical GPU busy time, DRAM traffic or a roofline ceiling.

## Concrete node-side filter integration

The future root-owned node controller supplies a typed independent scheduler
PID, birth, boot, rank and expected capture keys from its cgroup/process/config
checks. Startup/capture, measurement and publication windows are separate
node-local monotonic brackets, with paired real-time endpoints for the bounded
journal query. The final publication grace is fixed at at most 30 seconds.
Do not predict a parent or scheduler PID and do not infer identity from logs.
This identity-reader recipe is for ON; the pending adapter must implement the
separate typed OFF-absence check rather than call an ON filter on an empty log.

Inside that owned controller, the concrete callable recipe is:

```python
envelope = handoff.collect_with_identity_file(
    phase_journal, independent_binding, windows,
    realtime_start_ns, realtime_end_ns,
    private_directory / f"identity-rank{rank}-pid{pid}.json", target_uid,
)
coverage = handoff.context_compatible_sample_coverage(
    envelope, request_plan["cohorts"], cohort_windows,
)
```

The reader walks directories with `O_NOFOLLOW`, requires a private target-UID
directory and a regular, single-link, target-owned 0600 file at the exact
rank/PID filename, and bounds identity input to 65536 bytes. It validates the
actual observer schema and canonical byte hash before the query. Its identity
must equal the one startup journal identity. A valid file cannot repair an
invalid filter report. The unchanged v3 filter performs a bounded node-side
query and emits only typed whitelisted records/hash-only rejection metadata;
raw journals, prompts, environment and unknown lines are not transported.

The root-owned adapter still needs durable query/controller PID-birth ledgers,
checked bounded transfer and exclusive output paths. The callable above is not
that adapter. Preserve the whole filter's startup inventory, exact cadence,
arm-to-completed-part associations and explicit final pending/drop/partial/
unknown/truncation outcomes before evaluating per-cohort coverage. OFF must
have no observer identity/capture/armed/part/drop records. The loaded HIP proof
must bind the helper and Torch allocation/capture/event APIs to one realpath,
SHA and ELF base in the scheduler process. `GLM_PM4=1` proves configuration only.
Native source/device code, two/four-copy behavior, slots and marker semantics
are unchanged. Preserve raw ticks and conversion by the actual queried rate
only (`delta * 1000 / kHz`); the report-only empirical fit does not authorize
corrected model timestamps or physical-clock accuracy.

## Numerical and sampled-law control

`quality_argv()` provides exact CLI recipes for the pinned existing score/full
collector, exact-ID replay, anchor selection/confirmation, law freezing, draws
and comparison helpers. CPU tests parse every recipe through the actual helper
entrypoints with handlers mocked; no collector executes. The old immutable
quality policy requires cadence 1. Its helpers can be reused, but its policy
does not qualify this cadence-4 arm.

Root must predeclare and bind a new cadence-4 policy/dataset and a fresh RID/salt
adapter. The existing quality collector does not implement this arm's explicit
fresh request namespace. Seal OFF0 measured ordinary score/full output IDs,
the fixed 32-prefix screen, first four eligible selected anchors and confirmation
inputs before any ON results. Keep those IDs/anchors across all later phases.
Do not select new anchors after a failure. Each phase collects the proposed
320 score outputs/310 post-prefill comparisons and 24 full raw vocabulary rows,
with 12 exact generated-prefix probes at positions 1 and 3. Compare the same
OFF0-sealed IDs against each phase using the OFF0 self-replay control; preserve
OFF3 reproducibility failures. Original scalar thresholds remain floor .002/
.0005 and cap .02/.005. Full-vector acceptance remains explicitly **unbound**.

The predeclared sampled-law arms are OFF0 and ON1, with five fixed prefixes and
1024 rounds per prefix in each arm: 10240 total draws. Existing C1/C4 budgets
are 180/270 seconds per arm, with family alpha .0002/.0008. Missing rounds,
unstable confirmation/support, insufficient anchors or missing actual C4
coverage cannot pass. The quality helper's `ignore_eos=True` is confined to
these fixed diagnostic counts; ordinary timing has no `ignore_eos`. Finite
categorical checks and full-vector diagnostics are not a global model-law or
long-context correctness proof. Existing cache/replay discrepancies must stay
visible; source preservation is not numerical qualification.

## Owned lifetime and proposed bounds

Reuse the pinned reviewed ownership/restoration bodies, with four independently
restoring lane parents under one actual inherited open exclusive outer lease.
Do not infer lease continuity from an inode or from a supplied boolean. Each
partial install/start/measurement/filter failure must still independently
attempt remove, readiness, exact untrimmed `42` with `finish_reason=stop`, seven
typed integer idle zeros, all four boot/main-birth/drop-in/source snapshots,
remote exact-identity cleanup and local owner/cleanup closure before lease
release. Existing invalid cleanup bytes remain invalid. No model/foreign
process signals, service mutations or restoration are implemented here.

`DEADLINE` enumerates the conservative maximum for all four startups and
restorations, the global timing/static-quality budgets, the two draw arms,
brackets/harvest/publication and all cleanup. `OUTER_SECONDS` is their sum plus
120 seconds of bounded bookkeeping. These are proposal bounds, not timers
enforced by an absent parent. Root must pass the remaining global budget to
each actual child and independently complete restoration attempts on failure.
No result-dependent collection extension is permitted.

## Local reproduction and outstanding bindings

```sh
python3 -B test_handoff.py
python3 -B handoff.py
```

Six focused CPU groups cover exact request IDs/fresh identities/bounds, default
unbound refusal before file work, mode-only environment/deadline accounting,
actual quality CLI parser integration, actual durable identity-file/filter
integration and missing/padded/invalid coverage controls. The identity fixture
uses real private local files with native/Torch/query calls mocked. This is
source/CPU qualification only. All eighteen bindings stay null, including the
provider/package evidence, source/stage/config/capture inventory, private output
ownership, the continuous-progress driver, the new quality policy/seal/RID
adapter and the actual reviewed execution/ownership parent. No runnable fleet
bundle is prepared or frozen.
