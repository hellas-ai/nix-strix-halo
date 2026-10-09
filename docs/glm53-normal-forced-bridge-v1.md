# Same-runtime ordinary versus forced DECODE bridge v1

The completed `codex-normal-forced-bridge-v1` run failed its unchanged numerical
limits. Production restoration finished at 23:35:42.325 UTC on October 9, 2026,
with all independent final health checks passing. The
[restored failure archive](../lib/bench/results/glm53-normal-forced-bridge-restored-failure-v1.json)
binds 89 sealed files, 59 frozen source files, exact inner/outer receipt hashes,
all 18 inner and eight outer zero-descendant cleanup pairs, unchanged four boots
and benign drop-ins, and root's fresh assessment recomputation.

Ordinary versus forced score differences reached .707530/.649518 for A/B;
the forced A/B difference itself reached .707530. Full-trace chosen-ID maxima
were .336877/.295775, with forced A/B .242271. These exceed the fixed .002 limit;
the .0005 mean-NLL limit and original .02/.005 caps were not widened. Both C1
score requests and the first request in each C4 group replayed exactly; the
other three C4 requests first differed at EXTEND position0. The numerical
failure therefore does not isolate an ordinary-request effect. Its cause is
unassigned, and NEXTN live qualification remains on hold. The earlier exact
duplicate-DECODE control retains its narrower qualification on its original IDs.

The [first-divergence audit](glm53-bridge-first-divergence-v1.md) verifies all
forced positions on every rank and reproduces the saved differences exactly.
Root independently reproduced its receipt byte for byte. Cache lengths match,
but prefill record order and some row placements differ; equal cache lengths
do not establish equal state contents or intermediate chunk geometry. The
[KDA source control proposal](../lib/bench/glm53-kda-partition-plan/README.md)
identifies a fusion threshold that an unrelated peer can cross while the target
sequence stays fixed. Its CPU audit also reproduced exactly. Native effects
and any connection to this model failure remain unmeasured.

This separate protocol compares ordinary plain generation with two prescribed
replays of its newly generated IDs. It uses the existing zm7/fz2 package and
the restored duplicate-DECODE v2 control's unchanged numerical limits. It
does not qualify NEXTN, a sampled law, performance, or fleet isolation.

`SGLANG_GLM53_FORCE_DECODE_REFERENCE=1` remains enabled for every phase.
Ordinary requests have **no custom parameter key**. A/B use prescribed IDs.
The scope is ordinary-versus-forced requests on this same hook-enabled
package, not switch0-to-switch1 behavior or equivalence to an older package.

The launch settings remain static196608/.83, context131072, chunk1024,
cadence1, max-running4, PM4=1, BF16 shadow minimum16, adaptive0, indexer0,
0060 off and `disable_overlap_schedule=false` (overlap enabled). The
source-derived WAR/sanitation/original-logprob presence, effective values and
defaults must match the calibrated control, without injecting new values.

The fixed original inputs, order and T1/.95 or greedy settings are inherited
from the immutable v2 bundle. Collect all320 score outputs and24 full-vector
outputs ordinarily. Seal **every** output ID before any forced replay, with
distinct deterministic A/B request identities. No token, prompt, position or
anchor is selected after collection.

Strict idle and an acknowledged cache reset precede NORMAL, A and B. Each
pass uses the same ordinary one-output unique-prefix warms and submission
groups. Two300-second collection phases per pass, three30-second resets,
a120-second seal and two60-second remote clock phases share a2130-second
collection deadline. Startup720, configuration120 per readback,
journals120, assessment300, removal360 and production chat600 retain their
existing independent bounds. Failure always enters the inherited restore
path, including actual42, final strict idle, unchanged four boot IDs and
owned-child cleanup. The root must run through a reviewed outer health
parent with independent four-node snapshots, benign drop-in equality and
exact owner/cleanup filename bijections; the inner driver alone does not
claim those extra gates.

The numerical gate compares NORMAL versus A **and** NORMAL versus B at
all310/18 positive output positions. Position0 is EXTEND and diagnostic.
The already qualified duplicate control supplies max-absolute and absolute
mean-NLL limits, currently .002/.0005. Floors .002/.0005, calibration
formulas and caps .02/.005 are unchanged. New A/B differences must also fit
the existing limits; they never recalibrate or widen them. Differences in
all12 full-vocabulary diagnostic points at positions1/3 report raw/top-p TV,
top1, cutoff margins and support overlap separately from the chosen-ID gate.
All vectors must be aligned, finite and normalized before comparison.

The ordinary **score phase** is bracketed by numeric monotonic marks from
every node. Require sampled0038 target DECODE graph records with actual
batch4 and4 live tokens on all four ranks within that bracket. This is
aggregate phase coverage with no ordinary request/position attribution;
there is no every-position C4 claim. The four-output full phase can have too
few steps for the every32 timing sampler and is not assigned a normal C4
coverage claim. Forced A/B retain exact688 unique positions/656 DECODE
positions on each rank, exact ID/sequence/mode/PID alignment, and positive
actual C4 DECODE records in every score group. Full forced C4 counts are
reported separately. External activity remains allowed: source/settings,
process identity, boots and restoration must stay unchanged, without an
exclusive-fleet or tensor-immutability claim.

Preparation operates only on local archives. It verifies the exact typed
outerv2 source, restored inner/outer receipts and sealed55-file inventory,
then independently re-executes the frozen coverage and numerical assessment
and checks saved all-node boot/drop-in snapshots and cleanup bijections.
It freezes private launch/rank guards and all inherited source pins into a
new namespace. It leaves every prior fixture, anchor, failed arm, threshold
and bundle unchanged.

```sh
python3 lib/bench/glm53-normal-forced-bridge-arm.py prepare \
  --base-bundle "$G/codex/forced-reference-arm-v2" \
  --control-run "$G/runs/codex-duplicate-decode-control-v2-repeat1" \
  --control-checks "$G/runs/codex-duplicate-decode-control-v2-repeat1-root-checks" \
  --control-outer "$G/codex/duplicate-decode-parent-extra-checks-v2.py" \
  --out "$G/codex/normal-forced-bridge-arm-v1"
```

No arm runs during preparation. A restored numerical PASS only establishes
this bridge on these exact generated traces and settings. NEXTN committed
VERIFY equivalence and a finite two-output joint-law test remain later,
separately reviewed dependencies.
