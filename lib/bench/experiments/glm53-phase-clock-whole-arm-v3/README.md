# Whole-clock v3: quality identities, vector policy and honest wall budgets

This is a fresh source supplement to v1/v2. Their files and receipts stay
unchanged. No runtime, launcher, HIP provider, identity namespace, dataset seal,
execution adapter or owned parent is bound. Default prints a local plan;
`--execute` refuses before source/provider/transport work. There is no runnable
fleet parent, staging, native load or model-quality result here.

## Small quality adapter

`quality_adapter.Adapter` wraps only the original pinned quality helper's body
builders and HTTP submission boundary. All numerical parsing, sampling,
vector metrics, anchor selection and law-check functions stay original. The
context manager restores the exact callable objects in `finally`.

Body validation calls allocate no RID. Actual submission adds only `rid` and
`cache_salt`, exclusively persists/fsyncs the intent first, validates the actual
returned RID, and persists a hash-only response or fixed failure receipt. A
body may be submitted once; non-draw label/role pairs submit once, draws have
the unchanged maximum 1024 fresh requests per label. Errors are not retried.
Transport/query errors become fixed messages after hash-only ledger recording.

Salts are scoped by fresh namespace, phase, corpus and **original prompt hash**.
Thus the helper's deduplicated one-output warm request warms every label sharing
that prompt. Warm/measure, suffix and point probes use the same domain in their
phase. `screen`/`confirm`/draws share the anchor domain; selected labels stay
unchanged for the existing selection/law recipes. RIDs differ by phase, stage,
label/role and ordinal, including every draw. Original IDs, temperatures, seeds,
penalties, route order and helper arguments do not change. This validates
submission metadata, not state content, realized cache hits or GPU geometry.

The adapter requires an explicit transport. The future parent must apply its
fixed remaining quality deadline and strict seven-counter idle/reset gates;
the old helper's two-counter monitoring alone is insufficient. The adapter
ledger uses v2's existing fresh protected-path guard and exclusive/fsynced
writer. Full numeric helper outputs remain in the usual separately sealed
quality artifacts; the new ledger contains only typed/hash metadata.

Quality diagnostics retain the existing exact-count `ignore_eos=True` recipe.
The **ordinary timing** driver still has ordinary EOS and max256, with no EOS
override. Quality results never substitute for its actual token-progress or
two completed C1/C4 phase-sample requirements.

## Cadence-four full-vector policy

Production `evaluate_full` fixes vocabulary154880, six original full cases with
submission groups1/1/4, four generated vectors each (24 total), and all twelve
position-major exact-prefix probes: positions1 and3 for every case. It checks
trace/replay SHA binding, plain target, complete inventory, finite normalized
vectors and committed-ID/logprob alignment. Input IDs/sampling must match both
OFF0 and OFF3 controls. The future parent must separately bind those phase labels
to loaded configuration/identity and durable ledgers; a label alone is no proof.

The two OFF self controls calibrate the largest full-vector maximum absolute
logprob error and absolute mean logprob error. Thresholds are respectively
`max(.002, 2*control_max +1e-5)` and `max(.0005, 2*control_mean +1e-5)`, with
unchanged caps.02/.005. Above-cap or unstable control is INCONCLUSIVE. These
are predeclared full-vector gates, separate from the existing310 chosen-score
checks, whose `PASS_RAW_LOGPROBS` is also required.

Every candidate point must satisfy those bounds, equal reconstructed strict
top-p.95 support, no cutoff tie/zero margin, and greedy committed-ID agreement
where applicable. Raw TV and same-support filtered TV must be at most
`tanh(max_abs_logprob_threshold)`. This conservative analytic bound follows from
log-weight differences in[-d,d]: normalization gives density-ratio bounds
exp[-2d,2d], hence TV≤tanh(d). It adds no empirical fit or physical precision
claim. Raw vector/control metrics are retained on numerical FAIL/INCONCLUSIVE.
Missing/corrupt structure is invalid, never numerical PASS.

Support/TV are float64 reconstructions from saved raw logits; they do not attest
GPU FP32 cutoff membership. The existing fixed five-prefix sampled-law checks
remain separately mandatory (1024 independent requests per prefix, arms0/1,
180s C1 plus270s C4, incomplete fails). Neither vector nor finite-law PASS
proves full-model distribution equality or long-context/coding reliability.

The predeclared quality order is:

1. OFF0: collect scores/full and self references; screen/select the original
   fixed four anchors; confirm/freeze laws and draw; seal all outputs before ON1.
2. ON1: collect/seal its own scores/full; confirm the same selected anchors,
   freeze its laws and draw. No replacement candidates.
3. ON2: collect/seal its own scores/full.
4. OFF3: collect its own scores/full/self controls; replay exact sealed ON1 and
   ON2 suffixes and their twelve point probes; assess both using both OFF controls.

No forced reference runs before its source IDs are sealed. Actual dataset and
loaded cadence-four configuration still need binding; the historical cadence-one
plan is a source/ID reference only, not an arm qualification. No tokenizer or
new dataset freeze is performed here.

## Fixed wall-clock design replaces the impossible shared2400 proposal

An absolute monotonic deadline continues through startup/restoration. It cannot
pause. V2's declared three inter-lane transition bounds alone total8250s before
quality/collection. The saved v1 HTTP lane took610.461623s, already above a naive
600s allocation; four repetitions exceed2400 even without transitions, new
resets or max256. This evidence establishes no guaranteed future runtime.

V3 prospectively replaces that budget with **four distinct fixed900s absolute
timing deadlines**, each anchored after startup/phase quality and immediately
before first timing idle/reset. Resets/warms/idle/requests all consume it. Unused
time is not borrowed. It is not a restarted shared2400 deadline. The existing
v2 collector accepts these smaller explicit deadlines unchanged; its default
v2 source plan remains historical and must not be called the v3 budget policy.
The fixed active timing cap is3600s. Any overrun remains invalid; no result-driven
extension, extra samples, cohort replacement or retry is allowed.

Static quality similarly uses distinct fixed per-phase absolute caps
300/250/150/500s (sum1200); law caps remain180/270s in OFF0/ON1. These are fixed
prospective bounds, not a promise all requests finish. The hard root-owned
process timers must enforce them. The retained outer lease has one absolute
**17660s** wall bound: the original complete deadline components plus1200s for
the changed timing cap, including all startup, harvest, independent restoration,
strict health/idle, owned cleanup and bookkeeping. The outer clock never pauses.
Every restoration attempt remains independent after any partial failure.

The whole node publication bracket must retain every sampled quality/warm/timing
forward so cadence is checkable; narrower measured-batch windows exclude quality
and warm samples from performance. Parent must bind those node-local brackets,
controller-clock mapping, same-process HIP identity and actual captured keys.
OrdinaryEOS/max256, phase cadence4, scheduler prefill-decode interval4, two whole
markers, ≥2 completed samples per ON rank/cohort and **5%** perturbation/drift
gates remain unchanged. Raw queried-rate conversions only: no empirical clock
fit correction, PM4 backend inference, physical busy-time, DRAM or roofline claim.

## CPU source checks

`python3 -B test_quality.py` runs six focused groups. Actual `collect`/body builders,
parsers and vector math execute with CPU transports: deduplicated warm salt
binding, added-field-only payloads, durable intents, copied/body reuse refusal,
suffix/point/draw identities, fixed caps, failure retention, callable restoration,
complete/corrupt vectors, both controls, production-vocabulary refusal and fixed
absolute-deadline semantics. Formula tests use a small synthetic vocabulary;
the public production policy refuses that fixture. No native, model, fleet,
network, lease or package execution occurs.
