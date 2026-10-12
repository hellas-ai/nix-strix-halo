# GLM-5.3 stack status and roofline audit

## Current stack — 2026-10-12

The user subsequently reported nonsense and a reasoning loop in the latest
workstation OMP session. General answer and task accuracy remains **unqualified**:
the tests below establish numerical agreement with the current FP8 baseline and
a measured prefill gain. Calling that evidence general correctness overstated
what was tested. The speed and numerical receipts retain their original scope.

The October 12 investigation identified a concrete inference constraint defect.
The captured `trex` OMP request from its stale DeepSeek profile sent
`reasoning_effort=none`; protocol normalization
then set `enable_thinking=false`. GLM's checkpoint template always opens a
reasoning block, but the tool grammar used the raw false toggle and prohibited
the actual closing token. Installed XGrammar with the actual checkpoint
tokenizer confirmed that rejection. The full 8,111-token OMP request reproduced
the loop directly on SGLang. Changing only the thinking toggle allowed a normal
stop and visible reply, with all messages and tools preserved. Patch 0066 makes
the grammar respect always-thinking templates; patch 0067 stops the default
effort from overriding explicit request effort. The migrated OMP profile names
GLM, uses the served 131,072-token context, and maps Off to its lowest supported
effort. Its compaction threshold now reserves space within that context.

The first overlay deployment was rejected: nested executable wrappers still
imported the old frontend. Corrected builds rebase all twelve wrapper scripts,
and both actual launcher chains resolve the patched module. The isolated 0066
replay subsequently closed the original reasoning loop in 18.736 seconds with
a relevant greeting reply. With both patches installed, real OMP checks on
`trex` passed three greetings, an actual read of a fresh unknown nonce, exact
objective answers and explicit high effort. Two maximum-effort greetings
passed behavior but failed their strict post-request global-idle checks during
concurrent workstation traffic; those lifecycle failures are retained. CPU
checks execute the installed serving blocks and official template, confirming
Off→low, high→high and max→max. These are bounded functional checks, not a
qualification of general task accuracy. The final frontend package preserves
all 12,066 other original files/symlinks, including the arithmetic kernels and
numeric cache identity. FP8 and the selected MoE-ON settings are retained.

The user had named workstation `fuckup`; the initial investigation incorrectly
read `trex`'s client session. The actual workstation's live profile was also
stale: DeepSeek ID, a 1M context limit, unsupported effort labels and an
immutable settings symlink. Its profile has now been migrated to GLM, supported
low/high/max effort, Off→low, context131072 and compaction98304; settings are a
regular writable file, with unrelated provider text and user preferences
preserved. The already-running OMP process was preserved and still holds its
old profile. In its actual four-child SVG task, one child yielded valid SVG,
and the parent read that result and wrote it successfully after an incorrect
attempt to consume an `agent://` result through the shell. A wait interruption
was caused by a queued background completion. Neither event establishes a
failed inference tool parser or an EROFS failure in that run. The other three
children were aborted together, without their final SVGs. This controller did
not cancel them, and the cancellation source is unproven. One child generated
9,453 tokens before a successful eval call; partial reasoning in the other two
was also long. Saved twelve-word windows repeat at most twice, so an exact
repetition loop is not established. The four-output task is incomplete and
remains unqualified. Updated-profile tests on `fuckup` pass two greetings,
an actual read of an initially unknown nonce and exact objective answers.
A third greeting stopped normally and was appropriate, but missed the narrow
greeting matcher; its original failed receipt and a supplemental semantic
classification are both retained. The first actual low-effort delegated SVG pipeline
check failed its240-second session bound: the child repaired an initial syntax
error and generated a valid627-character SVG in eval, then unnecessarily ran
a shell command and never yielded before cancellation. No final SVG file was
produced. Parent instructions also omitted the requested no-shell constraint
when delegating. These are real planning/instruction-propagation errors.
All six captured main-turn requests used GLM/low/16384, but each had a different
cache salt, defeating prefix reuse. The salt affects execution cost even though
this does not change messages or tool schemas. A single auxiliary title request
was outside those six hook captures. Cleanup and strict idle passed. One final
control keeps the same prompt logic/tools/time limits and a single salt across
turns, with unique RIDs retained; the original failed result remains immutable.
That control completed the actual task/yield/read/write/read pipeline in206.62
seconds with8,192–10,240 cached tokens on six parent follow-ups. Its SVG has
explicit512 width/height, a512-coordinate viewBox,15 XML elements and identical
child-result/written-file hashes. It recovered an initial missing-context task
preflight error. However, the SVG is892 ASCII characters, exceeding the
requested800 limit, and the final response falsely claimed570 characters and
compliance. Even removing all whitespace leaves812 characters. The generic
runner's PASS qualifies the core pipeline only; the independent full-contract
audit is **FAIL_FULL_CONTRACT_WITH_CORE_PIPELINE_COMPLETED**. Prefix reuse and
completion do not explain away syntax/planning/counting errors, nor prove that
caching alone caused the first timeout: the unseeded tool chains also differ.
This is a concrete false-verification result under the corrected profile.
General task correctness remains unqualified; the inference constraint repair
must not be described as resolving all hallucinations or agent reliability.
Final settings readback matches the deployed profile. The original user OMP
process has exited independently; no controller stopped it. An independent
final closure records all seven load counters as integer zero, empty owned
cleanup and a closed EX lease.

The final0067 original-request regression also passes: unchanged8,111-token
prompt, normal stop,122 completion tokens including71 reasoning tokens and
162 visible bytes. Its measured provider-stream time is81.453 seconds, with
15.647-second time to first output. Idle passed before and after. No per-event
latency or concurrent-load samples establish the cause of that longer duration;
it cannot be attributed to effort, quantization or a kernel regression here.

Read-only final rank snapshots exactly match the final activation's four-rank
generation while the workstation is busy. That receipt claims no global idle.
The live service fix uses runtime overrides on the netbooted development
nodes. The maintained package patches are committed, but they must be included
in the next normal netboot image build to survive a node reboot.
The source, CPU mask proof, causal comparisons, deployment and cleanup receipts
are under `artifacts/glm53-campaign/codex/nsr2-cache-depth-bridge-root/`, including
`glm53-functional-grammar-causal-evidence-astra-v1.json`,
`glm53-functional-final-package-correspondence-root-v2.json`,
`glm53-functional-trex-acceptance-audit-astra-v1.json` and
`glm53-functional-fuckup-client-root-v1/deployment.json`,
`glm53-functional-fuckup-delegated-svg-cold-failure-audit-astra-v1.json` and
`glm53-functional-fuckup-delegated-svg-stable-cache-audit-astra-v2.json`.

The [official model card](https://huggingface.co/zai-org/GLM-5.3-Flash)
recommends `max` effort for benchmark reproduction. AMD's
[MXFP4 deployment](https://huggingface.co/amd/GLM-5.3-Flash-Quark-MXFP4)
is validated on MI350/MI355 `gfx950`; compatibility and behavioral quality on
this `gfx1151` stack have not been established. No quantization change was needed
to identify the closing-token constraint defect.
Neither the existing BF16-shadow path nor MoE OFF supplies an independent
accuracy reference: the shadow reconstructs selected dense weights from the
same quantized FP8 values/scales and does not replace all expert/graph-decode
arithmetic; MoE OFF changes GEMM implementation with FP8 weights and activation
quantization retained. A frozen failed-prefix ON/OFF control would test the
optimization's conditional distribution only. The additional preparation was
stopped before a comparison was run, to avoid expanding the harness. An
independent model execution reference is still needed to attribute the shared
runtime/FP8/base-model quality failure.

This is a development cluster. Experiments run sequentially, set up what they
need, clean up owned processes and leave the cluster as-is. The active work is
an isolated MoE prefill optimization on original NSR2 with fixed, verified BN16
attention configurations. Same-package OFF/ON now reproduce the current baseline
exactly in the long-input first-output and13-passage known-target tests, and
ordinary continuation distributions also match exactly, including observed
four-request graph decode. The matched OFF/ON/ON/OFF speed comparison completes
with a54.55% pooled cold-prefill gain. The final MoE-ON configuration is active
on all four hosts, with verified stable identities and owned/EX cleanup.
Historical saved output is not an accuracy gold. The earlier direct canonical
MoE OFF1 timing arm was cancelled during
prefill; no timing result was produced, owned cleanup passed, and all seven load
counters returned to integer zero. The other three arms never started.
The fixed request and existing metrics remain available for later comparisons.
General OMP client and task-workflow engineering remains parked following the
user's October 12 scope correction. The bounded OMP checks above validate the
reported inference failure; coding-task completion is not a prefill measurement
prerequisite.
The existing runner's old-runtime restore and restored42 requirements have
been removed. Further mHC, static4096, adaptive, speculation, KDA and fabric
experiments are on hold. Physical roofline measurement is not a prerequisite
for a useful measured inference improvement.

The last saved baseline configuration uses pinned NSR2 SGLang 0.5.20,
the y217 launcher and official FP8 checkpoint. The
[saved configuration readback](../lib/bench/results/glm53-restored-production-config-readback-actual-v1.json)
records TP4/DP1, 131072 context and token pool, memory fraction .75, page64,
1024-token prefill chunks, four request capacity, FCFS, overlap enabled,
prefill/decode interval0, eager prefill, and full decode graphs at batches1/2/4.
It reports speculation disabled (`speculative_algorithm=null`), adaptive
speculation disabled, and EPLB disabled. This metadata does not qualify model
numerics or identify every executing kernel.

The newly isolated MoE package measures **459.84 uncached input tokens/s** versus
**297.54** with MoE off, pooled across two runs each. Mean first-output time falls
from386.469 to250.064 seconds, a35.30% reduction, for the identical114990-token
request. All four runs have zero cache hits,113 eager chunks per rank, stable
within-run identities, unchanged sources and complete owned/EX cleanup.

| Run | MoE flag | Input tokens/s by TTFT | TTFT seconds |
| --- | --- | ---: | ---: |
| OFF1 | 0 | 286.833 | 400.896 |
| ON1 | 1 | 460.607 | 249.649 |
| ON2 | 1 | 459.079 | 250.480 |
| OFF2 | 0 | 309.078 | 372.042 |

The baseline rate rises7.76% between controls; ON repeats differ by−.33%.
Both ON runs exceed both OFF runs. Pooled rates divide total input tokens by
summed TTFT; this is a measured frozen-request result without a confidence
interval or universal54.55% claim. The
[four-run comparison](/mnt/Home/src/nixos-config/artifacts/glm53-campaign/codex/nsr2-cache-depth-bridge-root/nsr2-fixed-bn16-moe-prefill-four-arm-paired-root-v1.json)
recomputes each report from its three all-rank counter snapshots and joins the
separate numerical qualification. The
[independent four-run audit](/mnt/Home/src/nixos-config/artifacts/glm53-campaign/codex/nsr2-cache-depth-bridge-root/nsr2-fixed-bn16-moe-prefill-four-arm-independent-audit-astra-v1.json)
rechecks all48 imports and120 inner plus four outer cleanup pairs. Raw helper quality fields remain
`UNASSESSED`; global task accuracy, decode speed gains and physical roofline are
outside this measured scope.

Historical candidate cold prefill reached **491.99 tok/s**; the historical
reference is **505.67 tok/s**, and plain NSR2 measured **293.47 tok/s**.
That candidate's native first-output numerical check failed. These rates have
separate configuration and numerical scopes, detailed below. They do not
supersede the controlled minimal-package comparison above.

The fresh original-runtime self-repeat also fails its saved reference. Its
entire154880-logprob vector equals the old WMMA-OFF vector; the saved original
equals old WMMA-ON. This establishes two observed output classes, with the
cause unresolved, and prevents attributing that reference difference to WMMA.
The [repeat record](/mnt/Home/src/nixos-config/artifacts/glm53-campaign/codex/nsr2-cache-depth-bridge-root/nsr2-native-first-original-repeat-root-tools-v1.json)
preserves both the fixed-limit failure and saved-only equality check.

Independent checker review confirms a real returned-distribution difference:
sampled-token/vector joins and token/position mapping agree; subtracting a common
token's logprob leaves a maximum relative-log-odds difference of2.0000023, so
normalization does not explain it. Neither class is a demonstrated accuracy
reference. The active original-runtime native diagnostic retains all114990 input
IDs and one output token, adding only Triton autotune/RCCL logging and unbuffered
output. It records startup-selected KDA tiles and collective configuration; no
arithmetic or numerical limits change. Its
[frozen source binding](/mnt/Home/src/nixos-config/artifacts/glm53-campaign/codex/prefill-native-correctness-autotune-original-source-v1/binding-inventory.json)
is a diagnostic. It completed with identical114990 input IDs, zero cache hits,
113 eager chunks per rank and owned/EX cleanup. Its full154880-entry vector is
exactly the original-repeat/OFF class; the saved-original difference remains.
The [independent dispatch synthesis](/mnt/Home/src/nixos-config/artifacts/glm53-campaign/codex/nsr2-cache-depth-bridge-root/nsr2-native-original-diagnostic-dispatch-scope-astra-v1.json)
records all-rank KDA choices and the exact112×91 full-chunk plus91 tail RCCL
reductions. DSA choices were retained on ranks0/2 only; ranks1/3 lost startup
journal coverage. The same-generation native repeat retained scheduler births,
input IDs and sampling while changing only RID/cache salt. Its before/after
generation joins passed, its own113-chunk window was clean, and all154880 logprobs
matched exactly. Ten one-token background requests occurred between the two
long requests; this is repeatability within one initialized runtime, not an
untouched-state or accuracy proof. The
[independent repeat receipt](/mnt/Home/src/nixos-config/artifacts/glm53-campaign/codex/nsr2-cache-depth-bridge-root/nsr2-native-same-generation-vector-join-astra-v1.json)
preserves those limits.

A second fresh original generation completed the identical native request
with the same logging. Early all-rank capture retained all three uncached kernel
choices. DSA selected BLOCK_N16/warps4/stages1 everywhere; the rank0 KDA gate
changed from BS16/warps8 to BS32/warps4, and output-kernel stages also varied.
All154880 logprobs again matched class B exactly, with all-rank113-chunk scope
and owned/EX cleanup. Pinned cached-IR analysis also finds identical64-row FP32
gate scan association for the two observed gate configurations. This narrows
that specific hypothesis; historical class A's selected tiles are unknown.

The actual original sparse-attention GPU component control now passes all seven
CPU FP64-reference cases at both fixed BLOCK_N16 and32 (14 direct JIT launches).
Masked rows remain zero, live2051-column tails and head-major strides pass, and
maximum relative L2 is .00190695 against the existing .006 limit. Six cases,
including the analytic witness, differ by .001953125 between tile outputs.
The [GPU receipt](/mnt/Home/src/nixos-config/artifacts/glm53-campaign/codex/nsr2-cache-depth-bridge-root/nsr2-dsa-block-n-gpu-reference-root-v1.json)
and [cleanup receipt](/mnt/Home/src/nixos-config/artifacts/glm53-campaign/codex/nsr2-cache-depth-bridge-root/nsr2-dsa-block-n-gpu-reference-cleanup-v1.json)
establish tested component approximation and process absence, not native-model
causation or functional accuracy. The next native diagnostic compares two
immutable attention-tile choices with the other active prefill configurations
held fixed. Both packages have built and passed installed CPU source/wrapper
checks, and their31 file pins have been verified on all four ranks. The
[BN16 binding](/mnt/Home/src/nixos-config/artifacts/glm53-campaign/codex/prefill-native-correctness-dsa-bn16-source-v1/binding-inventory.json)
reuses the existing native runner with unchanged function bodies, fixed input
IDs and sampling. Its completed baseline control reproduced all154880 class-B
logprobs exactly, with114990 input IDs, zero cache hits,113 chunks per rank,
stable scheduler identities and owned/EX cleanup. The
[control receipt](/mnt/Home/src/nixos-config/artifacts/glm53-campaign/runs/codex-prefill-native-correctness-dsa-bn16-v1/class-b-control-root-v1.json)
preserves that result. BN32 returned a third vector, matching neither historical
class: selected-token delta versus B is .00350566, above the unchanged .002/.0005
limits, and full-vector raw TV is .0100112. Its metric gate failed because a
separate one-token request crossed the sequential before snapshots. The retained
rank0 journal places that extra prefill before the long request, whose112 full
chunks plus302-token tail are present, but the failed counter gate is preserved.
The existing same-generation repeat completed with exactly114990 uncached tokens,
113 eager chunks and one prefill request per rank, stable scheduler identities,
owned/EX cleanup and an exact reproduction of all154880 class-C values. Three
one-token background prefills occurred between the requests, outside the clean
repeat window. The
[repeat control](/mnt/Home/src/nixos-config/artifacts/glm53-campaign/runs/codex-prefill-native-correctness-dsa-bn32-repeat-v1/native-repeat-control-root-v1.json)
establishes native tile sensitivity under the fixed common KDA configurations;
it does not explain historical class A or select an accuracy winner.
The [BN32 diagnostic](/mnt/Home/src/nixos-config/artifacts/glm53-campaign/runs/codex-prefill-native-correctness-dsa-bn32-v1/native-classification-root-v1.json)
records the numerical result and scope failure separately. Three kernel modules
change only their configuration
expressions and append import-only PID/path/hash/configuration metadata. The
existing runner's MOE_WMMA0 binding is inert in original NSR2. Source, staging and
limited native repeatability pass; numerical compatibility between the two tiles
fails, and functional quality remains unassessed. All seven post-run load counters
returned to integer zero and the exclusive lock was available after outer exit.
Saved whole-model vectors came from the same serving engine and are not an
independent accuracy reference. The13 frozen known-text passages now have
[fixed token IDs](/mnt/Home/src/nixos-config/artifacts/glm53-campaign/codex/nsr2-cache-depth-bridge-root/nsr2-fixed-passages-nll-input-ids-root-v1.json):
17584 inputs and17571 scoreable positions. Both arms completed fresh scoring of
all13 passages with identical explicit/returned token-order and position hashes,
zero cache hits, stable within-arm rank identities and owned/EX cleanup. Pooled
NLL is1.434408875 for BN16 and1.434236192 for BN32, a .0120% decrease for BN32.
Seven passages favour BN32 and six favour BN16; maximum per-position logprob
difference is6.30487 and mean absolute difference is .125915. The small pooled
change is cancellation, not numerical equivalence or an accuracy winner.
BN32 reused its verified generation after the long controls; BN16 used fresh
setup. The [independent paired audit](/mnt/Home/src/nixos-config/artifacts/glm53-campaign/codex/nsr2-cache-depth-bridge-root/nsr2-dsa-bn16-bn32-fixed-target-nll-independent-audit-astra-v1.json)
preserves that difference and limits the claim to the frozen short passages.
Native .002/.0005 limits are unchanged. Kernel autotuning's historical A/B cause
and a qualified repair remain unresolved. The extra decode-graph
pass observed in each native window is explained by overlap lookahead: the
already-finished request's result is discarded after limit processing. The
[source trace](/mnt/Home/src/nixos-config/artifacts/glm53-campaign/codex/nsr2-cache-depth-bridge-root/nsr2-native-first-output-overlap-source-trace-astra-v1.json)
also records separate first-vector D2H copies and the limits on state attribution.

The [minimal MoE recipe](/mnt/Home/src/nixos-config/artifacts/glm53-campaign/codex/nsr2-cache-depth-bridge-root/nsr2-original-fixed-bn16-moe0016-overlay-v1/default.nix)
now builds original NSR2 plus only existing patch0016 and the three byte-identical
verified BN16 attention modules. Its combined source/wrapper CPU checks pass;
five existing Python files change, one WMMA module is added,12 wrappers are
rebased and ten stale pycs are removed. Every other original file retains its
bytes. The launcher only replaces y217's runtime path. All32 pins are verified
on four nodes. This isolates MoE OFF/ON from attention autotuning and unrelated
canonical-package changes. Both completed native OFF/ON controls reproduce
class B byte-for-byte across all154880 vocabulary logprobs, with zero selected
or full-vector difference. The sole flag change is verified in all four actual
schedulers; source bindings, imported attention configurations,113 chunks per
rank and owned/EX cleanup also pass the
[independent native audit](/mnt/Home/src/nixos-config/artifacts/glm53-campaign/codex/nsr2-cache-depth-bridge-root/nsr2-fixed-bn16-moe-off-on-native-independent-audit-astra-v1.json).
This establishes first-output compatibility for the frozen long input, not
individual WMMA invocation, global accuracy or performance.
The minimal package's OFF known-text control also reproduces all17571 prior
BN16 scores exactly, with pooled NLL1.4344088752414057; its
[independent audit](/mnt/Home/src/nixos-config/artifacts/glm53-campaign/codex/nsr2-cache-depth-bridge-root/nsr2-fixed-bn16-moe-off-fixed-target-nll-independent-audit-astra-v1.json)
verifies fresh setup, frozen input alignment and cleanup. The matched ON
likelihood run also completes with byte-identical scores and alignment: every
position delta and pooled NLL delta is zero. The
[independent paired audit](/mnt/Home/src/nixos-config/artifacts/glm53-campaign/codex/nsr2-cache-depth-bridge-root/nsr2-fixed-bn16-moe-off-on-fixed-target-nll-independent-audit-astra-v1.json)
joins both fresh flag0/1 generations, cleanup and all12 completed ON attention
imports. This remains a fixed known-text accuracy check.
Ordinary greedy continuation also completes for both arms on six frozen code
inputs and six derived128-token prefixes, each repeated. All requested four
output IDs, finish types and full154880-entry distributions match exactly
within and across arms:18 positive positions per cohort/repeat, with unchanged
.002/.0005 gates. Ordinary EOS remains enabled. The long four-request
submissions execute as decode batches of three then one; only the short-prefix
cohort supplies observed four-request graph decode. Each of its two windows per
arm contains four width4 graph events, including a possible discarded overlap
lookahead. Saved numeric journal rows independently reconstruct those events;
all allowed sampled clock offsets place them inside their group windows,
assuming clocks remained stable since collection. The
[numerical qualification](/mnt/Home/src/nixos-config/artifacts/glm53-campaign/codex/nsr2-cache-depth-bridge-root/nsr2-fixed-bn16-moe-numerical-qualification-root-v1.json)
joins frozen sources, identities, all comparisons and owned/EX cleanup. This
qualifies these numerical inputs and derived greedy checks, not global task
accuracy, individual WMMA invocation or speed.
The [stage receipt](/mnt/Home/src/nixos-config/artifacts/glm53-campaign/codex/nsr2-cache-depth-bridge-root/nsr2-fixed-bn16-moe0016-runtime-stage-root-v1.json)
establishes source/staging only. Four normal cold timing sources are prepared
in OFF/ON/ON/OFF order with unchanged measurement functions and fixed attention
configurations; all four arms complete after the numerical gates pass. Their
positive cold-prefill gain is qualified for this frozen request. The final
selected MoE-ON setup reuses the measured environment and launcher, without
another redundant model-scoring request or old-runtime restoration.
Its [completed result](/mnt/Home/src/nixos-config/artifacts/glm53-campaign/runs/codex-prefill-selected-fixed-bn16-moe-on-v1/result.json)
joins flag1, the same runtime/launcher and normal measured environment,
stable four-rank configuration, nine owner/cleanup pairs, aggregate zero and
closed EX. The selected environment retains TP4, context/pool131072, memory .75,
page64, chunk1024, max requests4, cadence0, eager prefill and full decode
graphs1/2/4 with speculation disabled. The package and source recipe remain
pinned by the stage and qualification receipts. The
[independent final audit](/mnt/Home/src/nixos-config/artifacts/glm53-campaign/codex/nsr2-cache-depth-bridge-root/nsr2-selected-fixed-bn16-moe-on-independent-final-audit-astra-v1.json)
verifies all95 source/evidence pins, final flag1 readbacks,12 loaded attention
imports and cleanup against the completed qualifications. No new scoring request
ran during selection; ordinary launcher startup warmups were preserved. Future
experiments must use fresh namespaces.

The source-declarative [package recipe](../pkgs/sglang/glm53/default.nix) now
contains the 24 generic patches, GLM0001–0016 and the independent0053 admission
fix. Campaign-only patches/checks and observer exports are removed; MSAR stays.
MoE WMMA defaults off. The canonical package and launcher build succeeded;
installed dispatch/admission/MSAR checks pass. All 29 pinned files were verified
on each of four nodes; model/task qualification remains pending. This
NSR2-derived package is distinct from the saved runtimes
measured below.

Keep the declarative fabric policy: PFC priority3, DSCP26 mapped to priority3,
and global RX/TX pause disabled. The
[matched TC control](glm53-msar-tc-abba-saved-control-v1.md)
found no consistent small-message latency improvement from TC106. That result
does not justify removing PFC. A source traffic-class setting also needs a
compatible running library before it can establish packet marking.

The declarative reconciler in nixos-config commit523004e now repairs DSCP26→3,
global pause drift and PFC3 after shared-port resets. Seven maintained mocked
policy/lifecycle checks passed; healthy cycles make no writes and unrelated
DSCP entries remain intact. This source change has not been activated and does
not establish packet marking or a throughput gain.

The prefill guide records the current correctness-first sequence. The other guides retain
historical results; their investigation lanes are on hold.

| Work | Current entrypoint | Outstanding result |
|---|---|---|
| Inference correctness investigation | Existing native cold-prefix controls | Explain the baseline's two numerical output classes; establish a sound reference |
| Direct canonical MoE comparison — deferred | [Prefill arm](../lib/bench/experiments/glm53-prefill-measurement-parent-v1/README.md) | OFF1 cancelled with complete cleanup; remaining three arms unstarted |
| OMP task/client engineering — parked | Existing REAL_OMP mode | V12 made an edit after one completed review, then exhausted context; independent oracle returned five errors |
| KDA cache-boundary difference — on hold | [Corrected replay recipe](../lib/bench/experiments/glm53-kda-boundary-replay-v2-recipe/README.md) | Historical provider replay and saved numerical losses retained |
| Forced-reference controls — on hold | [NSR2 bridge guide](../lib/bench/experiments/glm53-nsr2-forced-reference-v2/README.md) | Historical C4 differences retained; native original self-repeat now also differs |

The [plain NSR2 baseline cold OMP result](../lib/bench/results/glm53-current-nsr2-prefill-actual-v3.json)
measured 114990 uncached input tokens in 391.826 seconds to first productive
output: **293.47 tok/s**, including request overhead and TP waits. All four
ranks' counters match 113 eager chunks and zero cache hits; stable scheduler
identities and private metric directories were verified. Host prefill windows
were 390.470 seconds, or 294.49 tok/s. Model-event sums were 389.976–390.195
seconds, including TP waits and stream gaps. Timer perturbation, GPU busy time,
numerical equivalence and physical roofline remain unassessed.

The [completed matched sequence](../lib/bench/results/glm53-nsr2-moe-wmma-prefill-matched-four-arm-actual-v1.json)
uses one common NSR2-derived patch0016 package with only the MoE WMMA flag
changed. OFF/ON/ON/OFF measured 291.83/434.40/440.52/295.36 tok/s on identical
114990 input IDs, zero cache hits and 113 eager chunks per rank. Pooled input/TTFT
gives **293.585 OFF and 437.438 ON**, a descriptive 49.0% gain; OFF drift is 1.21%
and ON variation 1.41%. All four arms closed metrics, restoration and owned/EX
cleanup. The [prefill guide](../lib/bench/experiments/glm53-prefill-measurement-parent-v1/README.md)
owns build/stage provenance, the original ordinary seal and earlier attempts.
The [older 506 tok/s result](glm53-prefill-rate-saved-2026-10-11.md) used different
runtime/configuration/mHC paths and is not a matched baseline. Its exact rate is
505.671195 tok/s: that earlier 437.438 candidate remained 13.5% below the historical
performance reference. The 49.0% figure describes the matched difference from
common OFF. The completed mHC sequence below narrows the historical rate gap;
configuration effects remain unisolated.

The optional mHC prefill control now has
[completed package](../lib/bench/results/glm53-nsr2-mhc-prefill-nix-build-actual-v1.json)
and [launcher builds](../lib/bench/results/glm53-nsr2-mhc-prefill-launcher-build-actual-v1.json).
It adds only0017, leaves the flag OFF by default and omits0019. The existing
build/stage/prepare/parent path compares mHC0/1 with MoE WMMA1 and the current
configuration fixed. The [source and actual stage receipt](../lib/bench/results/glm53-nsr2-mhc-prefill-source-and-stage-actual-v1.json)
closes CPU controls, 41 file pins on each of four hosts, unchanged production
identities and 16 owned child cleanups. The completed OFF1/ON1/ON2/OFF2 sequence
measured 428.01/488.30/495.73/436.88 tok/s. Pooled input/TTFT gives
**432.40 OFF / 491.99 ON tok/s**, a descriptive **13.8%** gain and
2.7% below the historical 505.67 result. All four arms restored and closed
owned/EX cleanup. OFF and ON second-run variation was 2.07% and 1.52%;
instrumentation and JIT contributions remain unseparated. The subsequent native
cold first-output check fails the fixed .002/.0005 limits for both arms against
original NSR2: selected-position absolute differences .051375 OFF/.023645 ON,
full-vector TV .059969/.029866. OFF-to-ON also fails. Both arms restored and
closed owned/EX cleanup; this does not assign the original-runtime loss to
enabling mHC alone. The current qualification receipt pins all three pairwise
results. Actual mHC invocation, full OMP, roofline and promotion remain unqualified. The
[saved-rate note](glm53-prefill-rate-saved-2026-10-11.md) consolidates the current
rates and all four completed root closure references.

The current-envelope shared-reference controls for
[WMMA OFF](../lib/bench/results/glm53-nsr2-moe-wmma-quality-off-shared-actual-v1.json)
and [WMMA ON](../lib/bench/results/glm53-nsr2-moe-wmma-quality-on-shared-actual-v1.json)
both completed with all-rank C4 coverage and numerical FAIL. Exact saved CPU
reassessment reproduces both results. All fixed first-token comparisons fail;
both lanes restored exact42/stop, seven integer-zero loads, original boots/drop-ins
and owned/EX closure. OFF's failure prevents assigning these losses to WMMA.
The [NSR2 guide](../lib/bench/experiments/glm53-nsr2-forced-reference-v2/README.md)
owns the current gates and the historical grid-OFF numerical failure/grid-ON
reset-B failure. The
[completed native cold114990 comparison](../lib/bench/results/glm53-nsr2-native-cold-first-three-arm-actual-v1.json)
found all 154880 first-output logprobs exactly equal between original and WMMA
ON. OFF differs at the original selected token by .0389809012 and fails the
existing .002/.0005 limits; raw TV is .0368461053 and top-p support changes
from four tokens to two. All three arms restored and closed owned/EX cleanup.
This one-output long-prefix result does not supersede the short-fixture losses
or qualify positive decode, actual WMMA invocation, ordinary sampling law,
full multi-turn OMP or timing. Neither candidate is qualified for promotion.

The existing prefill parent now also supports a real three-turn OMP coding task
requiring one completed subagent and an independent public before/after oracle.
[Historical source and CPU checks](../lib/bench/results/glm53-real-omp-maintained-source-cpu-actual-v1.json)
passed 57 controls; the CPU baseline oracle executed 11
cases and detected the known starting bug. The first live NSR2/y217 attempt failed in preflight before
task client/model/oracle execution, then restored production and closed owned/EX
cleanup. Node metrics now retain runtime checks while controller plans validate
the OMP client sources. Synthetic component checks reuse the existing guardian.
Their first script exited0/PASS, but our timing parser rejected padding and
stopped the sequence. Restoration and cleanup passed; the parser fix passed
all 26 helper controls. The complete rerun passed all four scripts and 64
validated rows, followed by production restoration and owned/EX closure.
Trained-model quality, full-task performance and end-to-end improvement remain
pending. The [prefill guide](../lib/bench/experiments/glm53-prefill-measurement-parent-v1/README.md)
owns the workload contract and qualification limits.

Focused [canonical-package source and binding checks](/mnt/Home/src/nixos-config/artifacts/glm53-campaign/codex/nsr2-cache-depth-bridge-root/nsr2-canonical-direct-package-source-root-tools-v1.json)
pass; staging is verified and model/task qualification remains pending. V3 was cancelled
because dotted disk keys left intended SDK controls ineffective. Nested settings
are fixed and the installed client confirms compaction off. V4 failed with an
aborted child and no edits. V5 repairs the suppressed RPC budget notifications,
increases the child limit to600 seconds and retains callback error codes.
The installed-client smoke run completed a child and matched all six main
budget notifications to responses without listener/protocol errors. All62
measurement/parent CPU checks passed for V5. Its child completed after424
seconds, but the fixed4096 output reservation refused the next main requests
as context grew. No files changed; the11-case oracle retained one failure and
one error. V6 fits output1..4096 to exact server-tokenized remaining context,
keeps the131072 limit, and validates returned output against the applied cap.
V6 reached4096 output tokens without a tool call, despite a valid admission
and usage join. No source changed and the oracle still failed. V7 preserves
the full fixture but frames its embedded old dialogue/reasoning markers as
archived data and repeats the active task around it. Prompt confusion remains
a hypothesis. Only response block counts/sizes are recorded, without content.
V7 completed its child but made six main reads during that review and no
edits. Its final tokenization failure is not an established context rejection:
the server logged HTTP 200. V8 uses the installed `async.enabled=false` setting
for a blocking child review, with the same context/pool and task. Tokenization
has a 30-second bound and retains stage/status/timing on refusal. Budget
notifications retain host timestamps. Child completion before task return,
absence of main request budgets or read/edit starts during that interval,
and edits after review are checked separately from qualification.
The earlier tool-call size field looked for a string that OMP does not emit;
its zeros do not mean empty arguments. The maintained helper now counts
compact JSON argument bytes without saving argument content. This metadata
change does not affect the frozen V8 run or any task/qualification gate.
V8 failed with no edits: its child reported `:max` and was aborted after 0.08
seconds. All four main budget joins were valid; the final response exhausted
its fitted 3839-token allowance. Blocking review remains unproven and the
oracle still failed. The maintained role selectors now pin `:low` because
the parent's CLI thinking setting does not override a child's AUTO default.
That default does not prove the cause of V8's max readback. `task.maxEffort=low`
also caps caller escalation; it does not impose a low floor.
The low-effort request guard remains strict; actual child execution must
verify the selection. Owned cleanup passed.
The installed OMP loopback check passes with a default child and requested-high
child, including terminal yield and completion before task return. It also
identifies the separate low-effort task-label request. This verifies client
selection/control flow with a fake provider, not real model/task quality.
V9 repeats the complete original task with corrected low-role selectors and
effort ceiling; the narrower reading prompt has not been applied.
V9 completed its low-effort child with observed blocking order, and all three
prompts settled. It still failed with six tool errors and unchanged files;
the oracle retained one failure and one error. Fifteen main budget joins were
valid, no listener errors occurred, and owned cleanup passed. The final edit's
unobserved path metadata does not establish malformed arguments: installed
hashline calls carry an `input` string. V10 makes one tool-contract reminder
explicit and avoids reopening temporary child artifacts. If editing fails
again, stop prompt adjustments and inspect bounded diagnostic metadata first.
An installed-client loopback check confirms read/task/edit/read succeeds with
the actual returned snapshot tag after synchronous child cleanup. Both default
and requested-high child cases repair a synthetic one-line file without tool
errors. This verifies the edit integration, not the model's real repair.
V10 completed one low-effort child with blocking order, but made no edit.
Only two prompts completed; repeated artifact reads consumed context before
the third prompt was refused at 131993 exact input tokens. Nineteen admitted
main requests joined their response usage; the subsequent listener join error
is consistent with a terminal error event after refusal, not proven token
divergence. Files and the eleven-case oracle remained unchanged; owned cleanup
passed. The five missing-artifact errors have the exact installed diagnostic
fingerprint.
Astra traced an installed-client lifetime bug: synchronous sessionless child
execution deletes its artifacts before returning, while long result summaries
can still advertise a full-output `agent://` handle. The local synthetic long
review control reproduces this failure. The same handle returns the complete
review with an isolated persisted session. Its V3 control uses the maintained
temporary-session helper, verifies removal after shutdown, and finds zero
remaining JSONL files. This is client integration evidence, not model quality.
V11 keeps V10's task prompts, effort, tools and oracle unchanged and persists
the root/child session only in a fresh temporary directory until client stop.
A root post-terminal cleanup fallback checks the exact run, absent outer birth
and zero owned descendants before removing any remaining session subtrees;
ancillary writes outside that subtree remain unattested. All 35 measurement
and 28 parent CPU controls pass. The original task and canonical comparison
remain pending; further prompt adjustments have stopped.
V11 failed after 1348.56 seconds with no edits and the same oracle failure/error.
Its low-effort child hit the exact 600-second runtime limit. Six main admissions
joined usage without listener, protocol or refusal errors. The transient session
snapshot observed three successful child `bash` results; the requested `yield`
was not executed because its arguments were truncated at the output limit.
Its 446-byte error fingerprint exactly matches the installed synthetic result.
This does not establish a yield grammar defect or read-only shell behavior.
Session-tree removal, zero remaining JSONL files and owned process cleanup pass.
The first of two main task calls was rejected for missing batch context while
still reporting `isError=false`. The maintained single-child configuration now
sets `task.batch=false`, which also disables batch speculative launch. The
qualification check requires one task call in the first turn, its returned
successful child result joined to lifecycle IDs and the spawning call, editing
after that child completes, a first-turn edit, no later task calls and no edit
in the read-only third turn. Empty result lists cannot satisfy this check.
All 35 measurement and 28 parent CPU controls pass with the additional negative
procedure cases. An installed-client loopback exercises the actual maintained
three-turn session function and passes its result/lifecycle identity join and
cleanup in both default and requested-high child cases. It supplies scripted
model output and does not qualify the real task. V12 will use this flat task
interface with unchanged prompts, oracle, effort and token/time limits.
The canonical closures were restored from strix-2 after disappearing from the
controller and three nodes. All 29 file pins match on all four hosts again;
active closures now have GC roots. New candidate sources bind the October 12
restaging receipt. This remains source availability, not loaded/model proof.
REAL requests allow up to4096 output tokens with session1500/request1560 seconds;
each experiment cleans up its processes and leaves services as-is.

The second original-runtime OMP attempt reached its first response, then hit
the configured1024 output-token limit without any tool or subagent call. No
files changed; the independent 11-case before/after oracle retained its starting
one failure and one error. Production restoration and owned/EX closure passed.
This establishes a failed task attempt, with 119206 initial input tokens, and
does not qualify full-session performance.

The saved mHC phase comparison locates the gain in whole-model EXTEND spans:
about 32.24 seconds less per rank, with 113 eager chunks and 13 graph decode
forwards in every arm. Decode remained about 44.3–44.6 ms per forward. These
spans include peer waits and host gaps; neither physical DRAM bandwidth nor
actual kernel invocation is established. The maintained parent can now bind a
typed static 4096 chunk while retaining the 1024 default. Its CPU controls pass;
4096 numerical quality and performance remain unqualified.

The [KDA replay guide](../lib/bench/experiments/glm53-kda-boundary-replay-v2-recipe/README.md)
owns the captured model difference and completed whole/split controls. All16
isolated controls and152 repeat pairs are bit-exact; captured core and final-state
reproduction retains losses, with QKV already different upstream. Changing the
bootstrap/HIP/HSA bundle to original serving produced
[304 byte-exact snapshot pairs](../lib/bench/results/glm53-nsr2-kda-provider-snapshot-comparison-actual-v1.json)
and [identical full numerical results](../lib/bench/results/glm53-nsr2-kda-original-provider-saved-analysis-actual-v1.json).
This establishes no observed provider-bundle effect in those replays; loaded gate
parameter bytes and Torch execution context remain unobserved. Numerical cause,
model quality and performance remain unqualified.

Consolidation uses these three guides and the existing Nix build, staging and
bridge entrypoints. Two duplicate adaptive-session scripts have been retired
after their active test was redirected to the exact preserved source; frozen
receipts and imported historical sources remain available. Fresh proven
admission variants remove the fixed unsupported launch flags and record their
former values. The completed logger-OFF control removed 22; logger-ON retains
the source-proven diagnostic flag and removes 21. Fabric QoS remains enabled.

Keep the prefill guide as the current operational procedure. Extend the existing build
and run entrypoints, store bulky evidence outside Git, and retire superseded
working paths after checking their dependents. Each candidate must leave a
reviewable source change, completed checks and a clear qualification result.

Adaptive prefill failed its numerical gate. BN1 lost performance; BN2 gains
were shape-dependent and did not establish an OMP improvement. These results
do not qualify numerical compatibility or full OMP improvement. Retained changes require matching numerical
controls and a repeatable end-to-end OMP gain on all four ranks. Component
timings and useful-byte estimates alone do not establish the hardware roofline.

## Useful-byte and transport audit

The plain C1 model consumes **6,053,131,128 useful weight bytes per TP4 rank per token** on the campaign paths. The previous header script gives 6,103,960,312 bytes. Its mistakes partly cancel: KDA f_b/g_b/b, A_log/dt_bias and convolution are sharded, convolution parameters are FP32, the 90 mHC matrices are FP32, and the indexer's weights_proj, k_norm and compression APE are FP32. The official checkpoint headers come from revision `eb9eb208eb0d988989d07a6a12d0fdeb5f52574a`; the JSON records every tensor family, TP shard axis and runtime shape against the installed 7x9 runtime source. This assumes the warmed BF16 router copy; its FP32 fallback adds 99,090,432 bytes per token.

Read and write of the **34 KDA states add 71,303,168 bytes**: each layer/rank has 16 × 128 × 128 FP32 values, read once and written once. The 3 × 6144 BF16 convolution window adds **2,506,752 bytes**, for **73,809,920 bytes total**. A prefix-cache track boundary copies another entire state, adding that amount on the boundary token. It is conditional, with average cost divided by the actual track grid; it must not be charged on every decode token.

At both 14K and 100K, sparse MLA reads at most 2048 selected history rows plus up to three unpooled tail rows, 512 BF16 values per row, in each of 11 layers. Unique selected KV is approximately 23.07 MB per token. The pooled indexer scans `floor(context/4)` 128-byte FP8 keys plus a 4-byte scale: **5.082 MB at 14K, 36.300 MB at 100K**. The candidate sparse kernel loads KV twice, rereads its query by tile, and writes and reads split partials; these are logical kernel traffic, not a physical DRAM upper bound. Captured indexer output and stable argsort run over **32832 pooled columns**, derived from the 131072 context cap plus four request-table slack entries, even when only 3500 pools are valid. This is approximately 131K represented tokens, not 131K logits. The JSON records those scratch costs separately and leaves sort passes unmeasured.

The ordinary dense FP8 matrices total **723,517,440 payload bytes** plus **176,640 unique scale bytes**; this is the meaning of the older “723 MB dense” estimate. All active weights, including routed experts, BF16 projections and mHC, are the 6.053 GB total. The dense BF16 shadows allocate **1,447,034,880 bytes (1.348 GiB)** for eager prefill with at least 16 rows and contribute **zero C1 weight reads**. Patch 0035 adds **561,512,448 bytes (0.523 GiB)** of ordinary 2D FP8 matrix copies with 256-byte row holes; only 33,030,144 of those bytes are holes. The kernels never address the holes. The patch does not pad the routed 3D expert tensors and does not add 6.25% to useful decode bytes.

Combining read-once weights, KDA/conv state, unique selected KV, valid indexer keys and logits, one new KV row and the embedding row gives an optimistic **6.155 GB at 14K / 6.189 GB at 100K** per token/rank. At the existing 228 GB/s streaming reference this is **27.00 ms / 27.14 ms**, or **37.04 / 36.84 tokens/s**. At 205 GB/s it is about **30.03 / 30.19 ms**. These are conditional useful-byte streaming estimates, not measured physical DRAM throughput or unconditional physical runtime floors. They omit activation/sort/scratch/replay/launch/control costs and do not establish attainable end-to-end roofline performance. The older 241.5 GB/s denominator is retained as a sensitivity case with unverified measurement provenance.

All four active NIC links negotiate **PCIe 3.0 x4**, whose encoding ceiling is **3.938 GB/s per direction**, before packet/protocol overhead. Source and the historical plain C1 trace agree on **91 MSAR reductions and one logits gather per token**. Each BF16 hidden reduction has 8192 input bytes; reduce-scatter/all-gather sends and receives 1.5 times that size per rank. The ideal aggregate payload serialization floor is **0.343–0.402 ms/token**, depending on BF16 versus FP32 gathered logits. That excludes 91 sequential collective latencies, gather latency, proxy scheduling and staging. Sent and received directions can overlap; their sum must not be divided by a single directional bandwidth. Likewise, the resource lower bound is `max(memory floor, compute floor, communication critical-path floor)`, not the unconditional sum of all component times. Add blocking collective time only where a trace establishes that it does not overlap useful work. The eager profile is perturbed and cannot establish a physical latency minimum.

Full-model calibrated memory-counter capture is needed before any physical DRAM or memory-utilization claim. Standalone counter calibration2 exists, but it is not a model traffic measurement and does not establish the physical cache boundary; see the counter evidence linked below. On-chip hits can make physical traffic lower than useful accesses; transactions, rereads, spills and scratch can make it larger. This audit and its repository port only read completed evidence and runtime source; no GPU/API/service action is part of reproduction.

The corrected C1 total supersedes the earlier approximate official-FP8 weight estimate in [the historical performance audit](glm53-performance-audit.md). Its AWQ measurements remain about a different checkpoint. The repository port also separates the KDA/BF16 and DSA/FP8 `o_proj` family records by their actual shapes and dtypes; all byte sums are unchanged.

The [C1 result](../lib/bench/results/glm53-c1-byte-audit-2026-10-09.json) records exact bytes, placement, state, padding, context and transport formulas. The [batch/speculative audit](glm53-speculative-roofline-bounds.md) extends those counts to C4, native NEXTN and external DFlash2. The [bandwidth provenance](../lib/bench/results/glm53-bandwidth-provenance-2026-10-09.json) extracts the four-rank streaming-add evidence from the existing 2026-09-28 result and verifies its harness/result hashes. The [counter boundary note](../lib/bench/results/glm53-counter-boundary-2026-10-09.json) summarizes the completed large- and small-buffer controls with raw-archive hashes.

The 512 MiB read calibration approximately validates the candidate GCEA conversion of 32 bytes/count; the write calibration undercounts by about 0.29%. This alone does not identify the physical boundary. In pass2, the 8 MiB hot and flushed byte counts are nearly equal while instrumented median latency is 9.217 versus 35.966 microseconds. The smaller cache-control probes also fail to show a clear hit-dependent byte reduction. Profiler disturbance and cache service remain unresolved. `FETCH_SIZE` measures weighted GL2 external requests, which may hit system/Infinity cache. A DRAM-named GCEA/GL2 counter is not proof of physical memory-controller traffic. Delayed writeback can also escape dispatch attribution. None of these numbers establishes full-model physical DRAM utilization or ordinary kernel bandwidth.

Use [the evidence manifest](../lib/bench/results/glm53-roofline-evidence-2026-10-09.json) to locate and verify the archived checkpoint metadata, fabric reports, eager count trace, completed calibration CSVs and source snapshots. Large headers, model weights and traces remain outside git. DFlash reads only the safetensors JSON header. The scripts verify recorded archive/source hashes before calculating; all use Python standard-library operations plus `zstd`, and import no GPU runtime. Runtime source may be relocated with `--runtime-source /path/to/site-packages/sglang`, provided the recorded file hashes match.

Reproduce from the root of the repository, using the root of the archived `glm53-campaign` evidence:

```sh
audit_out="$(mktemp -d /tmp/glm53-roofline-audit.XXXXXX)"
python3 lib/bench/glm53-roofline-evidence.py --campaign-root /path/to/glm53-campaign --output-dir "$audit_out/provenance"
python3 lib/bench/glm53-roofline-c1-audit.py --campaign-root /path/to/glm53-campaign --output "$audit_out/c1.json"
python3 lib/bench/glm53-roofline-batch-audit.py --campaign-root /path/to/glm53-campaign --output "$audit_out/batch.json"
```

These commands write fresh outputs instead of the scripts' default committed
result paths. The batch audit still reads the pinned committed C1 ledger; it
does not consume the newly generated `c1.json`. The scripts fail on missing or
mismatched evidence rather than treating a new checkpoint/source version as
this recorded audit.
