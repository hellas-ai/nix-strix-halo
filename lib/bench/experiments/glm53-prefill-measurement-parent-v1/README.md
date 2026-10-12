# Current NSR2 prefill measurement

The user reported hallucinations and missed tool use after selecting MoE ON.
The subsequent inference investigation proved an always-thinking/template
versus tool-grammar mismatch that rejected GLM's reasoning closing token for
OMP's stale `reasoning_effort=none` request. Serving patches0066/0067 repair the
constraint and explicit-effort precedence without changing the measured
arithmetic kernels. The original failing request now closes; bounded real OMP
greeting, read-tool and objective-answer checks passed on `trex`. The actual
workstation is `fuckup`; its stale client profile is corrected. Fresh-client
greeting/read/arithmetic checks pass there. A low-effort delegated SVG
control completes the actual tool/file pipeline with prefix reuse, but exceeds
its requested character limit and falsely claims compliance. Three children
in the original four-output task were cancelled without final results. These
failures are retained. General answer/task accuracy remains unqualified, and numerical agreement with the FP8
baseline does not establish it. See the [current stack audit](../../../../docs/glm53-roofline-audit.md)
for the source, deployment, functional-check and failure scopes. Quantization
has not changed.

The cluster is for development. Run experiments sequentially: each sets up
what it needs, cleans up its owned processes, and leaves the cluster as-is.
The maintained parent and outer leave services as-is; they require neither
an old-runtime restore nor a restored `42` response or drop-in equality.
Within-run runtime/rank identities, counter deltas, cancellation and request
cleanup still determine whether a measurement is valid.

The active comparison uses original NSR2 plus only MoE patch0016 and fixed,
verified BN16 attention configurations. Same-package OFF/ON now match exactly
in the114990-input first-output test, all17571 fixed known-target scores, and
ordinary cap4 continuation on six frozen code cases plus six derived128-token
prefixes, each repeated. All96 corresponding continuation vocabulary vectors,
generated IDs and finish types agree; the fixed .002/.0005 limits are unchanged.
The short prefixes exercise actual four-request graph decode; the original long
four-request submissions execute as three then one. Ordinary EOS remains enabled.
The [independent continuation audit](/mnt/Home/src/nixos-config/artifacts/glm53-campaign/codex/nsr2-cache-depth-bridge-root/nsr2-fixed-bn16-moe-off-on-continuation-and-c4-independent-audit-astra-v1.json)
and [joined numerical qualification](/mnt/Home/src/nixos-config/artifacts/glm53-campaign/codex/nsr2-cache-depth-bridge-root/nsr2-fixed-bn16-moe-numerical-qualification-root-v1.json)
record source, identity, alignment, geometry and cleanup scope. This establishes
these numerical checks, not global task accuracy or speed. The historical
saved output class is not an accuracy gold; its original cause remains unresolved.
The earlier canonical MoE OFF1 timing arm was cancelled during prefill following the
user's correctness-first direction. No cold timing report was produced; owned
cleanup and all seven integer-zero load counters passed. The remaining three
arms never started. The cancellation receipt is
[retained outside Git](/mnt/Home/src/nixos-config/artifacts/glm53-campaign/codex/nsr2-cache-depth-bridge-root/direct-canonical-prefill-cancelled-for-correctness-v1.json).

The active performance comparison is direct cold-prefill MoE WMMA OFF/ON/ON/OFF
on that same minimal package. The [package recipe](/mnt/Home/src/nixos-config/artifacts/glm53-campaign/codex/nsr2-cache-depth-bridge-root/nsr2-original-fixed-bn16-moe0016-overlay-v1/default.nix)
and [four source bindings](/mnt/Home/src/nixos-config/artifacts/glm53-campaign/codex/nsr2-cache-depth-bridge-root/nsr2-fixed-bn16-moe-prefill-four-arm-source-root-v1.json)
are frozen outside Git. All four arms complete with matching114990 input IDs,
zero cache hits,113 eager chunks per rank and owned/EX cleanup. Pooled cold input
rate rises from297.540 to459.842 tokens/s (+54.55%); mean TTFT falls from386.469
to250.064 seconds (−35.30%). OFF rates range286.833–309.078 and ON459.079–460.607:
baseline variation is7.76%, so preserve the four measurements and their scope.
The [comparison source](/mnt/Home/src/nixos-config/artifacts/glm53-campaign/codex/nsr2-cache-depth-bridge-root/nsr2-fixed-bn16-moe-prefill-four-arm-compare-root-v1.py)
reuses the frozen assessor against all three counter snapshots per arm; its
[result](/mnt/Home/src/nixos-config/artifacts/glm53-campaign/codex/nsr2-cache-depth-bridge-root/nsr2-fixed-bn16-moe-prefill-four-arm-paired-root-v1.json)
links the numerical qualification separately and retains raw quality fields.
The final [selection driver](/mnt/Home/src/nixos-config/artifacts/glm53-campaign/codex/nsr2-cache-depth-bridge-root/nsr2-selected-fixed-bn16-moe-on-setup-root-v1.py)
requires both completed qualifications before selecting the unchanged measured
ON environment, checking stable four-rank identity and closing owned/EX cleanup.
It does no additional model scoring and leaves services as-is.
The selected ON setup now completes with the same measured package/launcher
and environment on all four ranks, nine child cleanup pairs and closed EX.
The [final result](/mnt/Home/src/nixos-config/artifacts/glm53-campaign/runs/codex-prefill-selected-fixed-bn16-moe-on-v1/result.json)
and [independent four-run audit](/mnt/Home/src/nixos-config/artifacts/glm53-campaign/codex/nsr2-cache-depth-bridge-root/nsr2-fixed-bn16-moe-prefill-four-arm-independent-audit-astra-v1.json)
retain the source and active-configuration evidence. The
[independent final-selection audit](/mnt/Home/src/nixos-config/artifacts/glm53-campaign/codex/nsr2-cache-depth-bridge-root/nsr2-selected-fixed-bn16-moe-on-independent-final-audit-astra-v1.json)
also verifies all four actual ON settings,12 imports and complete cleanup.
Future invocations need a
new source-bound namespace; completed results remain immutable.
Reuse the default
single-request mode (`REAL_OMP=False`, `NATIVE_FIRST_OUTPUT=False`), a common
semantic nonce, and fresh labels/cache salts. Preserve the fixed original
request, its 1024 output cap, TP4, context/pool131072, chunk1024 and memory .75.
Compare TTFT and existing all-rank prefill spans; require identical input-ID
hashes, zero cache hits and 113 eager chunks per rank. No OMP client session,
child task or coding oracle executes in this mode. Numerical consistency and
decode performance remain separate from the measured cold-prefill difference.

Following the user's October 12 scope correction, OMP engineering is parked.
V12 returned one completed review and successfully edited the target after it,
then refused a request with131301 input tokens before completing turn one.
Its independent oracle returned five errors; owned cleanup passed and no
ephemeral session trees remain. This failed task does not gate the direct
inference comparison.

The retained REAL
mode allows up to 4096 output tokens per provider request using the supported
SDK hook and final-wire SGLang tokenization. The hook fits the cap to the
remaining pages with64 tokens of headway, with a 1500-second session and
1560-second request allowance. Child600 and outer4200 remain hard limits;
ordinary/native requests retain 900 seconds and the prefill chunk remains1024.
The larger output allowance is distinct from a 4096-token prefill chunk.
The inference comparison changes MoE WMMA alone. mHC, static4096,
adaptive scheduling, speculation, KDA replays and fabric tuning are on hold.
The canonical Nix recipe keeps generic24 + GLM0001–0016 +0053, plus the
serving-only0066/0067 repairs described above. It preserves MSAR and defaults
MoE WMMA off. Campaign-only patches/checks and observer exports
are removed. The package and launcher build succeeded; all 29 pinned files
were verified on each of the four nodes. Model/task qualification remains
pending. Historical original-runtime task attempts used NSR2/y217.

Focused [canonical-package source and binding checks](/mnt/Home/src/nixos-config/artifacts/glm53-campaign/codex/nsr2-cache-depth-bridge-root/nsr2-canonical-direct-package-source-root-tools-v1.json)
pass. MoE OFF/ON will use the same package, launcher and staged files. V3 was
cancelled because dotted disk keys left intended SDK controls ineffective;
owned cleanup passed. Nested settings are fixed, the installed client confirms
compaction off. V4 failed with an aborted child and no file changes. Its
`--no-ui` option also suppressed the budget notifications required by the
message collector, masking callback errors. V5 enables RPC notifications,
allows the child 600 seconds, and preserves callback error codes and child
timestamps. The installed-client smoke run recorded six validated main
requests, one completed child and zero listener/protocol errors. All 62
measurement/parent CPU checks passed for V5. Its child completed in424 seconds,
but the main request was refused when the fixed4096 allowance no longer fit.
No files changed and the oracle retained its initial failure and error. V6
fits the output cap to exact remaining context, retains the131072 limit and
unchanged task, and joins returned usage to the applied cap. Complete task and
matched canonical-package MoE OFF/ON results remain pending.

V6's first response reached4096 output tokens without any tool call. It had
119206 input tokens, a valid admission/usage join, no callback errors, and no
file changes. The independent oracle retained its initial failure and error;
owned cleanup passed. The fixture embeds an old DeepSeek system prompt and
four unclosed reasoning markers. V7 preserves every fixture byte but frames
that block as archived reference data, with the active repair task before and
after it. This tests a possible prompt-confusion cause; it does not establish
that cause. Response metadata now records text/thinking/tool block counts and
sizes without retaining their contents.

V7 completed its child in 362 seconds, but made six main reads during the
child's lifetime and another afterward, with two read errors and no edits.
Its last tokenization refusal followed a server HTTP 200; the old receipt
cannot distinguish a 10-second timeout from another transport/body failure.
The oracle still failed and owned cleanup passed. V8 sets the installed
top-level `async.enabled` control to false so the task call blocks until its
review returns. The installed source uses a synchronous fallback for this
setting; the saved timing check must confirm completion before return and
no main request budgets or read/edit starts during that task interval.
Budget notifications retain host observation timestamps for this separate
diagnostic. Tokenization is bounded at 30
seconds and refusal metadata records stage, kind, HTTP status and elapsed
time. Read metadata distinguishes documented selectors and proc/agent/history
URIs without saving path text. Context/pool 131072 and the complete task remain
unchanged. A run still fails qualification on any tool error; recoverable
errors must not be confused with an independent oracle failure.

V8 failed without edits. Three target-basename reads grew input from 119337
to 127138 tokens; the last response exhausted its fitted 3839-token allowance.
All four main budget joins were valid, with no tokenizer refusal or callback
error. Its child was aborted after 0.08 seconds and reported `:max`, so blocking
review ordering remains unproven. The parent's CLI `low` setting does not pin
a child: the bundled task agent defaults to AUTO effort. That default alone
does not establish the cause of V8's `:max` readback. The maintained role
selectors now include `:low`, which takes precedence over the agent default,
and `task.maxEffort=low` caps caller escalation. A ceiling does not enforce
a low floor when the caller requests lower effort.
The strict request hook still refuses a different effort; this is a default
selection fix, not proof of a successfully executed child. Owned cleanup passed.
The narrow-read prompt diagnostic remains conditional on a completed review.

The [installed-client loopback check](/mnt/Home/src/nixos-config/artifacts/glm53-campaign/codex/nsr2-cache-depth-bridge-root/omp-low-child-loopback-smoke-v2.json)
passes default and requested-high child cases with the corrected settings.
Each dispatches three budgeted requests at low effort, completes one child's
terminal `yield`, and observes completion before task return and the parent's
next dispatch. The requested-high case exposes the effort parameter in test
configuration to exercise its ceiling. Each also makes a separately identified
1024-cap low-effort task-label request, which bypasses the session hook.
The fake provider/tokenizer validates installed control flow only; it is not
a coding oracle, real model, numerical or performance result. V9 retains the
full fixture, three prompts, existing task gates and context/pool limits.

V9 completed one low-effort child in 403.6 seconds, with its completion inside
the blocking task interval and no main request budgets or read/edit starts
during that interval. All three prompts completed and settled. It nevertheless
failed qualification: six tool errors, including its final edit, left every
file unchanged and the oracle at its original failure/error. Fifteen main
budget joins were valid, with no listener errors; the final output allowance
was 63 tokens. Owned cleanup passed. These results verify observed review
ordering, not coding success or model numerics.

Installed hashline edits take an `input` string, not a `path` field. Therefore
V9's edit `path_class=UNOBSERVED` does not identify an invalid argument shape;
future metadata records that shape separately. Synchronous temporary task
artifacts are removed on return, which is compatible with its failed `agent://`
reads. V10 adds one procedural reminder: use the returned review, apply the
first-turn repair with the documented hashline input/snapshot header, and use
narrow target reads for missing anchors. No solution or oracle feedback is
supplied. Run this clarification once; if editing fails again, stop prompt
adjustments and inspect bounded error categories/argument shape before another
full attempt. The full fixture, three prompts and every existing gate remain.
Failed tools now retain only a rejection category, error-text hash/byte count
and argument shape. Hashline categories distinguish argument validation,
grammar, missing/stale snapshot tags and unseen anchors; they do not attest
repair correctness. Raw tool contents remain excluded.

The [installed hashline-after-child smoke](/mnt/Home/src/nixos-config/artifacts/glm53-campaign/codex/nsr2-cache-depth-bridge-root/omp-hashline-after-child-loopback-smoke-v1.json)
passes default and requested-high cases using a scripted loopback provider.
The parent reads a synthetic one-line file, completes a child terminal yield,
edits with the exact returned snapshot tag, and verifies `VALUE = 1` became
`VALUE = 2`. Read/task/edit/read all return without errors. This verifies that
the parent's snapshot survives synchronous child cleanup and that the installed
strict hashline path can apply a valid patch. It supplies no repair or feedback
to the real benchmark and does not qualify GLM model/task correctness.

On October 12, canonical closures were missing from the controller and three
nodes. The surviving strix-2 copies restored the exact store paths; all 29 file
pins were reverified on four hosts. The [fresh stage receipt](/mnt/Home/src/nixos-config/artifacts/glm53-campaign/codex/nsr2-cache-depth-bridge-root/canonical-runtime-restage-20261012-v2.json)
supersedes the old availability observation for new candidate bindings. GC
roots now retain the active closures and controller sources. All 62 CPU checks
pass after restoration; services were unchanged during this staging recovery.

The latest original-runtime self-repeat does not reproduce the saved original
at the unchanged .002/.0005 limits. Across all154880 output logprobs, original
equals old WMMA-ON exactly, while original-repeat equals old WMMA-OFF exactly.
These two observed classes do not identify a cause or isolate a WMMA regression.
The [repeat comparison](/mnt/Home/src/nixos-config/artifacts/glm53-campaign/codex/nsr2-cache-depth-bridge-root/nsr2-native-first-original-repeat-saved-comparison-v1.json)
and [root evidence](/mnt/Home/src/nixos-config/artifacts/glm53-campaign/codex/nsr2-cache-depth-bridge-root/nsr2-native-first-original-repeat-root-tools-v1.json)
retain the fixed failure and saved-only equality check. Numerical differences
remain visible during diagnostic task comparisons; promotion needs meaningful
quality evidence. Historical procedures and receipts below keep their original
scope, including their former restoration checks.

The completed ordinary NSR2 baseline observation is **293.47 uncached input tokens/s by
TTFT**, with 114990 input tokens, zero cache hits and 391.825842s to first productive
output. Host-window throughput is 294.490864–294.491219 tok/s; per-rank accumulated
model-event throughput is 294.698529–294.864290 tok/s. Root independently closed
restoration, exact42/stop, seven zero loads, original boots/drop-ins, owned cleanup
and EX. Quality, timer perturbation and physical roofline remain unassessed.
See the [saved-rate note](../../../../docs/glm53-prefill-rate-saved-2026-10-11.md)
and [existing evidence JSON](../../results/glm53-prefill-rate-saved-2026-10-11.json)
for all unrounded values and scope.

The historical ixij/jf8 stack already measured **505.671195 tok/s** with later
MoE/mHC paths and 196608/.83/cadence4. The completed four-arm mHC sequence gives
**491.99 pooled ON / 432.40 pooled OFF tok/s**, a descriptive 13.8%
gain and 2.7% below that reference. All four arms restored and closed
owned/EX cleanup. The earlier common-package MoE ON result below was 437.437946 tok/s.
Historical runtime/configuration differences remain unisolated, and these
timing results do not qualify numerical compatibility or full OMP performance.

This is the single operational guide. The original six CPU groups retain their
historical source/lock/request scope, separate from the completed measurement.
The completed v3 invocation is retained in its source-binding receipt; its
occupied output namespace is historical evidence.

The v3 outputs are now closed evidence. Both run and outer dry-plan guards
refuse reuse of their occupied namespaces. For source-only preparation use
`python3 -B parent.py` in this directory; it opens no lease or child. Tracked
sources stay default-unbound. Any future root run requires fresh parent/outer
copies, the same fresh label in both, reviewed runtime/stage bindings and the
new parent hash bound into its outer. Root first executes that fresh outer
without `--run`, then adds `--run` only after its local plan qualifies. The
existing setup, measurement and owned-process functions are reused.

| Ordinary NSR2 baseline binding | Observed v3 value |
|---|---|
| Runtime | `/nix/store/nsr2b0ff9ddc2zsgkgj0pyrf8i4jmz68-sglang-rocm-gfx1151-0.5.20` |
| Original declarative launcher | `/nix/store/y217sbfy6293ji4z1zc898186dlfd3v9-glm53-serve` |
| Request/run label | `codex-prefill-current-nsr2-v3` |
| Bound parent SHA256 | `a3e50665cc413187213e66d4cb10032ab2d9dca0ddf60b8d3ed9792f39b4d7d7` |
| Bound outer SHA256 | `4f556a5ef23337c16b8c54ee79f64eaa31a148ae3128543f480a01798602e3c4` |
| Completed closure stage SHA256 | `cfc49703f9a4bfe0d09cf9bc25d4b1e570875c6762c76576bdbe28d83bc55c5f` |

The stage establishes closure availability, including y217's reference to NSR2.
It does not establish loaded-module or numerical equivalence. The diagnostic
ajv2 runtime is not selected. Exact bindings, source correspondence and local
dry pins are in [the v3 receipt](../../results/glm53-current-nsr2-prefill-source-binding-v3.json).

The completed v3 serving envelope was plain TP4/PP1/DP1, context/pool 131072, memory .75,
page 64, chunk 1024, cadence 0, four request capacity, overlap enabled, eager prefill
and full decode graphs [1,2,4]. The request uses the frozen initial OMP messages,
tools and `code115k.txt`, ordinary T1/top-p .95/low reasoning, with output
reserve 1024. No historical kernel opt-ins or PM4 bootstrap overrides are added.
Metrics/all-schedulers/cache-report flags and the existing device timer enable
observation. `SPT_NOENV=1` protects the external environment needed by the
identity guard; it changes process-title handling, not model arithmetic.

The frozen v3 outer held EX through ownership closure and restoration. Its
parent runner was unchanged for every command except the request. V3 derived
that pinned runner with only optional inherited descriptors and `pass_fds`
augmentation, forwarding the same open EX description to the request helper.
The helper keeps its original strong attestation. No lock is reopened or guard
weakened. Independent before/after identities and private local Prometheus
storage delimited each rank's counters. Historical restoration removed the experiment's99
and started the original Nix unit: no50 repair or old launcher installation.
Exact untrimmed42/stop, seven zero loads, original boots/drop-ins and actual owned
cleanup were required. The bound was4200 seconds, with3574 seconds of declared
command/cleanup/idle allowance and626 seconds for setup; the outer is the final
wall bound. The maintained workflow above does not repeat that restoration.

The unchanged helper assessment of completed v3 `cold.json` and its three
metric maps matches the native saved report exactly. Actual uncached tokens/TTFT,
each rank's host prefill window and accumulated EXTEND model-event span are
reported separately. Do not sum TP ranks into model token/s. Event sums
include enqueue gaps and dependent collective waits but exclude load_batch and
attention planning; they are not pure GPU busy time or the model critical path.
These measurements qualify neither model numerics nor a physical roofline.
The exact metric/export/cache predicates live in the
[measurement contract](../glm53-prefill-measurement-v1/README.md).

## Matched cold-prefill control — on hold

Reuse this parent/outer for fresh sequential OFF/ON/ON/OFF lanes. Keep the current
131072/.75/chunk1024/cadence0 C1 envelope, eager prefill, full decode [1,2,4],
ordinary T1/top-p .95, output reserve 1024, overlap and default PM4 in every lane.
The historical 196608/.83/cadence4 result is not the matched control.

| Lane | Runtime/launcher | MoE WMMA | Supported comparison |
|---|---|---:|---|
| OFF | Common NSR2-derived 0016 candidate and launcher | 0 | Candidate control. |
| ON | Exact same package and launcher | 1 | MoE WMMA increment at fixed runtime. |

The sole changed variable is `SGLANG_GLM53_MOE_WMMA`. Existing patch0016 changes
both gate/up and down; its rounding remains subject to numerical qualification.
The [source feasibility finding](/mnt/Home/src/nixos-config/artifacts/glm53-campaign/codex/nsr2-cache-depth-bridge-root/nsr2-moe-wmma-source-feasibility-v1.json)
shows that this patch applies exactly to NSR2 without the historical mHC patches.
The [actual package build](../../results/glm53-nsr2-moe-wmma-nix-build-actual-v1.json)
and [actual launcher build](../../results/glm53-nsr2-moe-wmma-launcher-build-actual-v1.json)
passed their installed CPU and independent byte/source gates. The
[completed common stage](../../results/glm53-nsr2-moe-wmma-runtime-stage-actual-v1.json)
verified 40 exact pins per node, unchanged production identities, strict idle
and owned/EX closure. The same closed stage is valid for both runtime flags.
Model dispatch and native cold-prefix compatibility remain unassessed; the
completed short OFF/ON numerical controls both failed, as recorded below.
Keep MoE AUTO tiles and all
other kernel opt-ins unchanged. The earlier four-lane ixij/mHC proposal is
superseded; historical runtime/results retain their original scope.

Fix the semantic nonce to `codex-prefill-current-nsr2-v3`, while fresh run labels,
RIDs, salts and output namespaces remain distinct. Set the existing parent's
`SEMANTIC_NONCE` binding to that value; `None` retains
the original LABEL nonce. The copied helper and dry plan retain both bindings.
An explicit nonce is 1–128 ASCII characters matching
`[A-Za-z0-9][A-Za-z0-9_.-]{0,127}`; invalid values refuse before lock/HTTP work.
Preserve the frozen OMP messages/tools/reasoning renderer and endpoint.
Require every returned full ID
array hash/count to equal the v3 reference: 114990 tokens, compact-JSON SHA256
`a5c49340e41f2cdb8bc6e6156ec75068f835abf0b412af59ad25fd703ff2219a`.
Text equality alone is insufficient; no invented chat template/native equivalence.
Page-rounded prompt plus output reserve 116032 leaves 15040 tokens in the pool.

Use fresh candidate processes/private counters, the same startup/graph capture
policy and no extra model warmup request. Measure first cold C1 with a unique
salt, no global flush and zero cache/tier hits. Retain all four stable exporter
brackets, 113 eager EXTEND batches/rank, independent identities and
Owned/EX closure. First-use JIT/weight-cache work remains in its
observed window; compiler-cache equality is unassessed. Timer/metrics/all-scheduler/
cache-report flags and `SPT_NOENV=1` stay identical. Report TTFT, host-window and
all four accumulated event rates separately; no rank summation or critical-path
claim. Single observations are descriptive, not sustained-speedup qualification.

Keep the shared launcher defaults. Strip unsupported residues only in a fresh
copy; ixij implements many flags absent from NSR2. Omit later dense/router tuning
(so dense 2–8/router<=8), grouped/zero-route/sparse/live-row/indexer/combine opt-ins,
GRAPH_TIMING diagnostics and spec-only residues. Adaptive/forced/cache-depth/
geometry defaults stay off; inherited values 1 must not leak. The source-qualified
inventory is in the saved-rate note; old frozen maps stay unchanged.

Current blocker: numerical agreement still exceeds the unchanged limits.
The admission correction was built and the later OFF controls completed real
C4 forced-score coverage on all four ranks; missing coverage is a historical
failure, not the current blocker. The
[latest paired control](../../results/glm53-nsr2-cache-depth-matched-control-actual.json)
and [packed capture](../../results/glm53-nsr2-kda-packed-bridge-actual-v1.json)
retain their numerical failures and independent production restoration.
No passing bridge or attribution is claimed. A bridge at 196608/.83/cadence1 also does not
qualify the matched 131072/.75/cadence0 envelope. Preserve .002/.0005 floors,
.02/.005 caps/calibration, positive DECODE coverage and full-vector diagnostics.
Known packed-prefix losses remain independent; exact conversion/native controls
and equal greedy outputs do not qualify changed reductions.

The existing helper/parent now accept an explicit `MOE_WMMA='0'|'1'` binding
only with exact package/launcher proof and a completed common-runtime stage.
Scheduler readback must match the flag and six identical AUTO tuning defaults;
unset bindings retain the original NSR2/y217 path. The
[four fresh source bindings](../../results/glm53-nsr2-moe-wmma-prefill-source-binding-actual-v1.json)
passed their single-lane local dry plans and binding-only AST checks.
The [completed matched sequence](../../results/glm53-nsr2-moe-wmma-prefill-matched-four-arm-actual-v1.json)
retains four descriptive observations in the prescribed order:

| Run | Input tok/s by TTFT | TTFT seconds |
|---|---:|---:|
| [OFF1](../../results/glm53-nsr2-moe-wmma-prefill-off-1-actual-v1.json) | 291.833670 | 394.025816 |
| [ON1](../../results/glm53-nsr2-moe-wmma-prefill-on-1-actual-v1.json) | 434.395578 | 264.712640 |
| [ON2](../../results/glm53-nsr2-moe-wmma-prefill-on-2-actual-v1.json) | 440.523230 | 261.030503 |
| [OFF2](../../results/glm53-nsr2-moe-wmma-prefill-off-2-actual-v1.json) | 295.357500 | 389.324801 |

Every run has the same actual 114,990 input-ID hash, zero cache hits and 113 eager
chunks per rank. All four independently passed saved metric assessment,
production restoration and owned/EX cleanup. Total input divided by total TTFT
within each flag gives 293.585011 OFF and 437.437946 ON: 48.9987% higher throughput.
OFF drift was 1.2075%; ON repeat differed 1.4106%. Common-OFF numerical neutrality,
ON model quality, executing kernel roles, compiler-cache effects and a full
multi-turn OMP improvement remain unqualified. Actual WMMA invocation was not
recorded. These timings do not establish a physical roofline or promotion.

The completed current-envelope shared-reference OFF and ON controls both retain
numerical FAIL, including every fixed first-token comparison. Saved CPU
reassessment exactly reproduces both results, and both independently restored
production and closed owned/EX cleanup. The
[NSR2 bridge guide](../glm53-nsr2-forced-reference-v2/README.md#current-shared-reference-wmma-control)
owns those compact outcomes and numerical gates. OFF's failure prevents assigning
these losses to WMMA; the short fixtures do not qualify the measured cold prefix.

Future invocation collection belongs in the existing opt-in kernel module and
quality-arm journal. Require both gate/up and down roles on every rank, joined to
an eager window and a normal return from the exact kernel call: Triton's AMD exit
callback runs before its launch-error check, and graph capture callbacks do not
observe replay. Such records establish successful host submission only.

Use fixed OFF/ON/ON/OFF order in four separate existing
single-lane outers; keep `adaptive=0` and retain both OFF drift and every loss.
Fresh derivatives retain the setup/measurement/Owned functions and4200-second
lane bound, and leave services as-is. Root alone binds and runs them.

## Original ordinary reference collection

The [completed original reference](../../results/glm53-nsr2-moe-wmma-quality-original-ordinary-seal-actual-v3.json)
retains 320 scores, 24 full outputs and the shared token seal in the current
envelope. Actual session10183 exited0. Independent root closure verified the
original fixtures/configuration, candidate identities, all four safe idle
ledgers, original boots/drop-ins, restored exact42/stop, seven integer-zero
loads, 20 inner/one outer owned pairs, 74 recorded process births and retained
EX. The final scores idle check took two samples; the other three took one.
This qualifies original unforced-token collection, with model quality and
performance still unassessed. Its consumed namespace must not be reused.
The historical collector retains its original `ecb6` bridge-source pin. The
current working bridge has changed; authentication refuses that stale working
path. Historical CPU controls use the authenticated original D3 archive and
also check the refusal. Any future reference collection needs reviewed archive
bindings; replacing the recorded expected hash with the current source would
change the reference's provenance. The native first-output branch below does
not select this historical collector.

The [reviewed optional collector](../../results/glm53-nsr2-moe-wmma-quality-original-ordinary-seal-source-actual-v1.json)
uses this existing parent and outer for one original NSR2/y217 scores/full
token seal in the current envelope. It preserves the original checker, fixtures,
sampling, warmups and groups: 320 score outputs and 24 full outputs. Two bounded
300-second owned children replace the cold measurement block; both attest the
same inherited EX before HTTP. Default cold measurement remains unchanged.

| Preserved attempt | Collection outcome | Independent closure |
| --- | --- | --- |
| [First](../../results/glm53-nsr2-moe-wmma-quality-original-ordinary-seal-failed-actual-v1.json) | Failed strict idle after scores collection and fixture validation returned. Traceback digests identify the gate; failing counter/type was not retained. No final trace or seal. | Production restored; 15 inner/one outer owned pairs closed. |
| [Second](../../results/glm53-nsr2-moe-wmma-quality-original-ordinary-seal-failed-actual-v2.json) | Validated scores retained as `PARTIAL_UNQUALIFIED`. Published loads had running=1 and used/total/active=4224; all seven fields were integers. No final reference or seal. | Production restored; 16 owned pairs, 66 recorded births and retained EX closed. |

The [reviewed observability correction](../../results/glm53-nsr2-original-ordinary-failure-observability-source-actual-v1.json)
retains unqualified partials and safe phase/counter evidence, including hashed
monitor errors. Two focused tests and independent source review passed. Published
cleanup can lag HTTP completion; the observed snapshot does not establish the
cause or exclude requests outside the campaign lease.

The [reviewed bounded-idle correction](../../results/glm53-nsr2-original-ordinary-bounded-idle-source-actual-v1.json)
reuses the pinned 15-second wait before/after each collector, with fresh sample
paths and all attempts retained. Every successful row still requires seven
exact integer-zero counters; persistent busy, float zero and boolean false fail.
Sample-ledger transport errors become type/hash/length records before persistence.
Four focused CPU controls plus two privacy/failure controls passed, with an
independent AST review. Generation requests, 300-second owned children,
150-second HTTP and4200-second outer bounds stayed unchanged in that historical correction.
This source correction does not qualify a reference seal or model numerics.

Root prints the plan with `parent.py --ordinary-seal-plan-template`, freezes
its bytes, and binds a fresh source copy's runtime, launcher, scope attestation,
label and `COLLECTION_PLAN/COLLECTION_PLAN_SHA`. The existing outer's local plan
must pass before `--run`. The paired `--ordinary-seal-plan` and
`--ordinary-seal-plan-sha256` options are forwarded to both copied children.
Keep the pinned current-envelope view unchanged through collection and closure;
archive its exact bytes with original path/hash provenance for later imports.
Completion records `ordinary-scores.json`, `ordinary-full.json` and
`ordinary-token-seal.json`; the current outer requires collection and owned cleanup.
It reports collection only; cold timing/metric files are not produced.

The [NSR2 bridge guide](../glm53-nsr2-forced-reference-v2/README.md) owns the
reviewed shared-reference import, fixed first-token gates and completed OFF/ON
numerical failures. Common-OFF ordinary neutrality and the 114,990-token cold
prefix remain unqualified. These short fixtures do not qualify full OMP
chat/EOS/tool behavior.

## Native cold-prefix first-output diagnostic

The existing helper and parent now have an explicit default-off
`NATIVE_FIRST_OUTPUT` branch. Bind `FIRST_OUTPUT_INPUTS/FIRST_OUTPUT_INPUTS_SHA`
to the immutable exact-ID artifact and leave `COLLECTION_PLAN=None`.
The [source qualification receipt](../../results/glm53-prefill-native-first-output-source-actual-v1.json)
binds all four frozen files, nine helper/fourteen parent CPU groups and independent
source review. It qualifies the opt-in source path only.
The [offline CPU reconstruction](/mnt/Home/src/nixos-config/artifacts/glm53-campaign/codex/nsr2-cache-depth-bridge-root/nsr2-cold114990-offline-tokenizer-cpu-v1.json)
reproduced all 114990 IDs and the original compact-list hash without a model
request. Bind the same `SEMANTIC_NONCE` in original NSR2, common OFF and common
ON source copies: it fixes the native RID and salt while run labels and output
namespaces stay fresh. Use the existing parent/supervisor and completed closure
attestations; no new builder, stager or operational controller is needed.

The native `/generate` request uses ordinary T1/top-p .95/EOS/penalties, one
output token, `return_logprob=true`, `logprob_start_len=-1`, top3 and all154880
vocabulary IDs with text disabled. It has no seed or forced-reference keys.
Output-only `-1` avoids prompt-wide vocabulary output. The helper retains the
600-second HTTP budget, existing 900-second owned child/inherited EX,
4200-second outer and conservative 116032-token admission reservation.

`cold.json` retains the complete finite normalized first-output vector and
selected-ID/top3 alignment. The existing `prefill-metrics.json` filename carries
an explicit native diagnostic completion schema, zero-cache/four-rank/113-chunk
checks and `timing_qualification=false`; it contains no throughput rate.
The current outer closes source/identity/ownership, the final seven integer-zero
session loads and EX, then leaves services as-is. Its generic historical completion
label must be interpreted with the saved diagnostic report.

The [completed three-arm receipt](../../results/glm53-nsr2-native-cold-first-three-arm-actual-v1.json)
records original NSR2, common WMMA OFF and common WMMA ON with identical input
IDs, request body, RID/salt and sampling policy. All three collected 113 eager
chunks per rank with zero cache hits, then restored production and closed
owned/EX cleanup. Saved-only CPU comparison indexed each vector at the original
arm's selected token; independently sampled IDs remain in the external reports.

| Comparison | Selected-token absolute logprob difference | Fixed .002/.0005 limits | Full-vector observation |
|---|---:|---|---|
| Original → OFF | .0389809012 | FAIL | Raw TV .0368461053; top-p TV .0427071706; top-p support 4 → 2. |
| Original → ON | 0 | PASS at this position | All 154880 returned logprobs match exactly. |
| OFF → ON | .0389809012 | FAIL | Same absolute difference and TV; top-p support 2 → 4. |

The three-pair result is FAIL because OFF differs. ON's exact first-distribution
match is a useful long-prefix result and does not supersede either short-fixture
numerical failure. TV, KL and full-vector maxima are diagnostics, with no new
acceptance gates or repeat calibration. A one-output native request differs
from the ordinary 1024-token output budget. It does not qualify positive
DECODE/C4, ordinary full sampling behavior, chat/EOS/tools, full OMP, timing,
actual WMMA invocation or physical roofline.

## Isolated mHC measurement

Use the existing helper/parent's optional `MHC_PREFILL='0'` or `'1'`, with
`MOE_WMMA='1'` in both arms. Omission preserves the prior plan and request path.
The [package](../../results/glm53-nsr2-mhc-prefill-nix-build-actual-v1.json) and
[launcher](../../results/glm53-nsr2-mhc-prefill-launcher-build-actual-v1.json)
builds add only0017 to the common package; no0019 single-part path is present.
Both arms bind `SGLANG_GLM53_MHC_PREFILL` and fixed
`SGLANG_GLM53_MHC_TILES=32,32,64,4`, including four-rank hashed readback.

The current 131072/.75/chunk1024/cadence0 envelope, identical rendered input
IDs and common semantic nonce must remain fixed. Source/CPU controls qualify
selection and saved stage proof only. The [actual four-host stage](../../results/glm53-nsr2-mhc-prefill-source-and-stage-actual-v1.json)
verified all 41 file pins per host, unchanged production identities, idle
counters and 16 owned child cleanups. Fresh source-bound parent/outer copies
were used for OFF1/ON1/ON2/OFF2. All four arms closed four-rank counters,
restoration and owned/EX cleanup, with respective input/TTFT rates
428.01/488.30/495.73/436.88 tok/s. Pooled input divided by pooled
TTFT gives 432.40 OFF / 491.99 ON tok/s (+13.8%). OFF and ON second-run
variation was 2.07% and 1.52%; instrumentation and JIT effects have not
been separated. The [saved-rate note](../../../../docs/glm53-prefill-rate-saved-2026-10-11.md)
owns the summary, unrounded values and all four root closure pins. The subsequent
native114990 first-output comparison failed the existing .002/.0005 limits in
all three pairs. Original-to-OFF/ON selected-position absolute differences are
.051375/.023645, with full-vector TV .059969/.029866. Both diagnostic arms
restored production and closed owned/EX cleanup. The current qualification
receipt pins the comparison and closures. OFF also differs from original, so
the loss is not assigned to enabling mHC alone. Actual mHC invocation, full
OMP, physical roofline and promotion remain unqualified; historical505.67 is
an unmatched performance reference.

Saved four-rank phase counters locate the mHC gain in EXTEND: each rank's mean
model-event span falls about 32.24 seconds. All arms have 114990 uncached input
tokens, 113 eager chunks and 13 graph decode forwards. Decode is about
44.3–44.6 ms per forward, with no gain established. The saved-rate JSON pins the
phase comparison and root verification. Model-event spans include peer waits
and host gaps; physical DRAM and actual kernel invocation remain unobserved.

Root may bind `PREFILL_CHUNK=4096` in a fresh source copy. `None` preserves the
historical effective1024 and default report keys; explicit selection accepts
only integers1024/4096. The parent seals scheduler environment hashes and the
helper checks typed server and saved-result readback. Cold/native counts become
113/29 for 114990 inputs. Ordinary collection remains fixed1024 and real OMP
cumulative requests use no single-cold ceiling. The selector passed CPU
controls; 4096 numerical quality and performance remain unqualified. Installed
source uses top8 of288 experts: automatic1024→4096 selects M32→64 and K128→64,
with N64 unchanged. Balanced-routing estimates predict more weight reuse and
113→29 prefill calls; actual routing, traffic, occupancy and gains need measurement.
Dense BF16 projections, mHC, attention and KDA also change batch geometry, so
quality must be checked before interpreting a larger-chunk speed result.

## Synthetic mHC component checks

Explicit `COMPONENT_CHECKS=True` uses the same parent and outer with the staged
8j7 package. The parent stops all four serving units and verifies unchanged
boots, zero main PIDs and empty unit cgroups before one existing guardian runs
the pinned scripts on strix-3. The serial sequence covers prefill sizes
32/33/63/65/302/1023/1024/1025, CPU-double reference checks with mHC OFF and ON,
and post/fallback checks. Each command has a 300-second bound; any failure stops
the sequence. Complete rows and all late PASS markers are required, and overall
completion also requires the guardian's cleanup PASS with zero descendants.

The current final checks require unchanged four-host boots and owned cleanup;
serving stays stopped after this component mode. This mode is
OFF by default and exclusive with native, real OMP and ordinary-seal requests.
The [source receipt](../../results/glm53-real-omp-maintained-source-cpu-actual-v1.json)
consolidated the historical 57 CPU controls and successful local component dry run.
The first GPU script exited0/PASS, but the parser rejected its fixed-width
`x 1.0` timing field and stopped the sequence before the other three commands.
Production restoration, owned cleanup and original EX closure passed. The
parser now accepts the pinned script's padding; its corrected fixed-width CPU
fixture and all 26 helper controls pass. The complete rerun passed all four
commands: 8 prefill, 22 reference-OFF, 22 reference-ON and 12 post/fallback rows,
including graph replay and the late fallback markers. The guardian and all
owned cleanup certificates passed with zero descendants; production was
restored with unchanged boots, empty drop-ins, exact42/stop and seven integer
zero load counters. Original local births and the outer EX were absent after
exit. The receipt retains the first parser failure and complete root closure.
This qualifies the tested synthetic geometry; trained model numerics, actual
model dispatch and performance need separate evidence.

## Real OMP coding workload

The existing parent and request helper support explicit `REAL_OMP=True` in a
fresh source-bound copy. The default remains the ordinary cold request. This
mode reuses installed OMP18.4.6 and its Python SDK inside the same owned request
subtree; it does not add another serving controller. The
[source and CPU receipt](../../results/glm53-real-omp-maintained-source-cpu-actual-v1.json)
records the historical 57 controls and actual independent baseline oracle run that
detects the known starting bug across 11 executed cases, with no skips.

The workload contains three fixed prompts over the long code context. The first
must complete one task subagent before the second starts; every prompt must
finish and settle. The editable workspace starts from fixed Git blobs, only
`update-python-wheels.py` may change, and the independent public oracle must
fail before client startup and pass after client shutdown. There is no external
test feedback or retry. The requested read-only child behavior remains
unattested; its SDK model identity/selector is checked separately from the
main client's provider/API/base URL readback. Session usage already includes
task results and must not be added twice.

The single-child workflow explicitly disables `task.batch`, advertising the
flat task schema and disabling batch speculative launch. Qualification requires
exactly one main task call in turn one and a successful returned child result
joined to that call and its completed lifecycle. A source-backed `isError=false`
task rejection with an empty result list cannot count as a review. The first
edit must follow child completion and occur in turn one; later turns cannot
delegate again, and turn three cannot edit. IDs are saved only as hashes.
Contradictory parent-call associations fail. These procedure checks supplement
the existing tool, model, request-budget and oracle gates.

The installed client can advertise a long synchronous review's full-output
handle after deleting its artifacts in sessionless mode. The request therefore
uses a fresh explicit session directory inside the isolated temporary tree,
retaining review artifacts until client shutdown. Python cleanup then removes
that session directory and records its verified absence. There is no session
continuation. The root post-terminal fallback is
`G/codex/nsr2-cache-depth-bridge-root/omp-session-postterminal-cleanup-v1.py LABEL`;
it requires the saved outer cleanup to pass, the exact run/lease join and an
absent outer process birth before deleting only immediate `omp-session-*`
directories. Ancillary writes outside the session subtree are not attested.
The installed-client synthetic control reproduces the dead handle in
sessionless mode and full review retrieval with temporary persistence; this
does not qualify the real model's coding task.

Client configuration and environment are isolated, with one local model and
fallback disabled. REAL allows up to4096 output tokens per provider request
using the source-pinned final-wire tokenization hook. The exact cap is
`min(4096,131072-ceil(input/64)*64-64-1)` and requests with no output room are
refused. The post-response check joins input and output to that admission
receipt. This does not select chunk4096.
The request bound is1560 seconds, session1500, child600 and outer4200.
Ordinary/native requests remain 900 seconds. Completion means the current coding oracle passed;
it does not qualify the original sampling distribution or hardware roofline.
The single-cold-prefill assessor is not applied to these multi-turn counters.
The first live NSR2/y217 attempt failed in preflight because a node metric query
validated controller-only OMP SDK sources. No task client, model request or live
oracle executed; production restored and owned/EX cleanup closed. The fixed
node query retains runtime, source, context and rank checks while local plans
and real requests validate all client sources. Current qualification is
linked above. The second original-runtime attempt reached the client, but its
first response ended with `length` after1024 output tokens and made zero tool
or child calls. The exact `REAL_OMP_FIRST_TURN_TASK_REQUIRED` guard failed. No
files changed; all 11 public cases ran before and after with the same one
failure and one error. The session took442.79s with119206 initial input tokens;
it is separate from the cold114990 rate. Production restoration, owned cleanup
and original outer EX closure passed. Task success and repeatable end-to-end
gain remain pending.

## Historical entrypoints and preserved evidence

| Entry or artifact | Status and use |
|---|---|
| `G/codex/prefill-current-nsr2-source-v1` | Obsolete launch: environment guard failed before a cold request. Preserve frozen source, original result and restoration receipt. |
| `G/codex/prefill-current-nsr2-source-v2` | Obsolete launch: request child lacked inherited EX, before HTTP. Preserve its source/result; root owns restoration and terminal evidence. |
| `G/codex/prefill-current-nsr2-source-v3` and run `codex-prefill-current-nsr2-v3` | Completed current measurement and restoration. Read-only evidence; output namespaces must not be reused. |
| `G/codex/omp-static-graph-fixture-v2/parent-arm.py` and its historical outer | Completed old ixij/jf8, larger-pool/cadence4 evidence. Do not use it as the current experiment entrypoint. |
| `G/codex/adaptive-session-supervisor-v1.py` | Historical OFF/ON workload evidence. ON restoration and later numerical qualification failed; no adaptive promotion. |
| Helper `measure.py --request` | Internal request primitive requiring the inherited descriptor. Use the reviewed parent, not a bare command or a new lock. |
| Saved rate doc/JSON, CPU receipts, source-plan and frozen G bundles | Retained evidence, not current operational entrypoints. No deletion or rewritten historical status. |

The [saved rate note](../../../../docs/glm53-prefill-rate-saved-2026-10-11.md)
reports older prompt/TTFT observations (static505.67 and experimental
adaptive589.32 input tokens/s), with their configuration and qualification
limits. Neither is a fresh GPU-only prefill measurement.
Focused local checks remain `python3 -B test.py` from this directory; `cpu.json`,
`cpu-v2.json` and `cpu-v3.json` retain their separate historical scopes.
