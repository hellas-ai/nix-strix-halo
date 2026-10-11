The historical **505.67 tok/s** result remains the performance reference. The
completed four-arm mHC sequence gives **491.99 pooled ON tok/s**, 2.7% below
it. These are cold input-token/TTFT rates; full multi-turn OMP performance
remains pending.

| Stack / observation | Cold input tok/s | Status |
|---|---:|---|
| Historical ixij/jf8 | 505.67 | Different runtime and configuration |
| Current candidate, MoE WMMA1 / mHC1 | 491.99 | Timing closed; native first-output numerical FAIL |
| Same package, MoE WMMA1 / mHC0 | 432.40 | Pooled two-run result; all four arms closed |
| Earlier common package, MoE WMMA1 | 437.44 | Pooled two-run result |
| Original NSR2/y217 | 293.47 | Closed baseline |

The OFF1/ON1/ON2/OFF2 sequence used identical 114990 uncached input IDs and fixed
current settings. Individual rates were 428.01/488.30/495.73/436.88
tok/s. Summed input tokens divided by summed TTFT within each flag group gives
**432.40 OFF / 491.99 ON tok/s**, a descriptive **13.8%** gain. All
four arms passed four-rank counter scope, restoration and owned/EX cleanup.
Second-run rates were 2.07% higher for OFF and 1.52% higher for ON; this
variation has not been separated from instrumentation or JIT effects.
Saved rank counters locate the gain in EXTEND: each rank's mean prefill
model-event span fell about 32.24 seconds (12.2%). Every arm processed 114990
uncached tokens in 113 eager chunks and 13 graph decode forwards. Decode
remained about 44.3–44.6 ms per forward; these short runs establish no decode
gain. Model-event spans include peer waits and host gaps, so they do not measure
physical DRAM traffic or establish a roofline.
The subsequent original-runtime self-repeat also fails against the saved
original (.0389809012 selected absolute logprob difference; raw TV .0368461053).
Saved full vectors form two exact classes: original/old WMMA-ON and
original-repeat/old WMMA-OFF. Baseline reproducibility is therefore unresolved;
the earlier ON match and OFF failure do not isolate optimization correctness.
The [repeat evidence](/mnt/Home/src/nixos-config/artifacts/glm53-campaign/codex/nsr2-cache-depth-bridge-root/nsr2-native-first-original-repeat-root-tools-v1.json)
keeps thresholds unchanged and assigns no cause.
The native cold first-output check now fails the existing .002/.0005 limits
for both mHC arms against original NSR2. Selected-position absolute logprob
differences are .051375 OFF and .023645 ON; full-vector TV is .059969 and
.029866. OFF-to-ON also fails, so this does not assign the original-runtime
difference to enabling mHC alone. Both arms restored production and closed
owned/EX cleanup. The [current qualification receipt](../lib/bench/results/glm53-real-omp-maintained-source-cpu-actual-v1.json)
pins this comparison. Actual invocation, full OMP, physical roofline and
promotion remain unqualified. The
[existing evidence JSON](../lib/bench/results/glm53-prefill-rate-saved-2026-10-11.json)
includes all four completed root closures and unrounded values. Historical
configuration differences have not been causally isolated. The first real OMP
live attempt failed in preflight before any task client, model request or oracle
execution. Restoration and owned/EX closure passed. The maintained fix and
component mode passed the historical 57 CPU controls. The prior full62 inventory
(31 helper, 28 parent, three unchanged guardian) remains retained. The
[current root evidence](/mnt/Home/src/nixos-config/artifacts/glm53-campaign/codex/nsr2-cache-depth-bridge-root/nsr2-real-omp-nested-settings-root-tools-v1.json)
adds two focused changed-path tests, without a full rerun, and installed RPC
readback of compaction=false, one local model and cap4096 with zero model prompts.
Child runtime limits remain unattested.
The original-runtime full-task rerun
reached the task client but failed after its first response hit the 1024 output
limit: zero tool calls, zero subagents and no changed files. All 11 public tests
executed before and after with the same starting one failure and one error.
The historical restoration and owned/EX closure passed. This task used 119206
initial input tokens, so its client timings are a separate workload. A typed
static chunk selector preserves the 1024 default and can bind
4096 in a fresh copy; that lane is on hold. The active task repair increases
the REAL output budget to4096 using a final-wire tokenization hook, with
1500/1560-second session/request limits; child180 and outer4200 remain fixed.
Ordinary/native requests retain 900 seconds. V3 was cancelled because dotted
disk keys left the intended controls ineffective; owned/EX closure passed.
The nested-settings fix is applied and V4 is running, with task outcome pending.
The canonical MoE-only package and launcher build succeeded; staging and
model/task qualification remain pending. These output-budget changes are
distinct from prefill chunk size. Future development experiments run
sequentially and leave the cluster as-is, with owned-process cleanup and
within-run measurement checks. The next result is a complete original-runtime
task before one MoE-only candidate comparison.
The first component GPU script exited successfully, but a padded timing field
failed our parser. Production and owned/EX cleanup passed. The parser and its
fixture are corrected, with all 26 helper controls rerun successfully; the
complete rerun passed all four scripts with 64 validated rows, including
reference, graph-replay and fallback cases. Production restoration and owned/EX
closure passed again; trained-model quality and full OMP remain unqualified.

The original NSR2/y217 baseline measured **293.47 uncached input tokens/s by
TTFT**: 114,990 input tokens, zero cached tokens and 391.825842 seconds to first
productive output. The independent root archive confirms completed measurement,
restored exact42/stop, seven zero load counters, original four boots/drop-ins,
owned cleanup and EX closure. This is one cold initial OMP request, not a
multi-turn session or numerical-quality qualification.

The completed cold measurement used plain TP4/PP1/DP1, context/pool 131072, memory .75,
page 64, chunk 1024, cadence 0, maximum 4 requests, overlap enabled, eager prefill and
full decode graphs [1,2,4]. It uses ordinary T1/top-p .95/low reasoning, the frozen
OMP messages/tools and coding context, a fresh cache salt and output reserve 1024.
The rendered input IDs determine the numerator; 13 output tokens end with a
file-tool call. Existing metrics and the device timer are enabled. Their timing
perturbation has not been measured.

The saved helper independently reproduced the metric report exactly.
All four native exports show 114990 input tokens, zero device/host/storage hits,
113 eager prefill batches and one whole host prefill window. Candidate scheduler
and unit identities, runtime/timer values and each private Prometheus directory
remain identical before and after; the two postrequest scalar maps are equal.

| TP rank / host | Host prefill window s | Input tokens/host s | Summed EXTEND model-event s | Input tokens/event s |
|---|---:|---:|---:|---:|
| 0 / strix-3 | 390.470518 | 294.490864 | 390.116849 | 294.757840 |
| 1 / strix-4 | 390.470046 | 294.491219 | 390.112497 | 294.761129 |
| 2 / strix-2 | 390.470154 | 294.491138 | 390.195364 | 294.698529 |
| 3 / strix-1 | 390.470130 | 294.491156 | 389.976013 | 294.864290 |

The host window measures first admission through the final prefill CPU result;
TTFT also includes request processing and delivery. Model-event sums cover
model/logits execution on the measured stream, including enqueue gaps and
dependent TP collective waits. They exclude load_batch and attention planning.
The slowest accumulated-rank diagnostic is 294.698529 input tokens/s. It is not
a per-chunk critical path or pure GPU busy rate, and TP ranks must not be summed
into model throughput. No raw chunk-event samples or physical byte counters were
retained. These observations do not establish a hardware roofline.

Earlier saved cold observations remain:

| Lane | Prompt tokens | TTFT s | Prompt tokens/TTFT s |
|---|---:|---:|---:|
| Static OMPv2 | 115002 | 227.424463 | 505.671195 |
| Adaptive OFF | 114999 | 242.171728 | 474.865505 |
| Adaptive ON | 115000 | 195.139880 | 589.320849 |

These are different ixij-runtime observations at pool 196608, memory .83 and
cadence 4, with decode buckets [1,2,3,4]. Static and OFF use 1024-token cold chunks;
ON selects 4096 when no decoder is present. Unlike the current result, their
separate uncached-work counters and full EXTEND event spans were unavailable:
reported cache details are null and the retained legacy prefill counters are
zero. Different rendered prompt counts remain as observed.

The historical stack also configured ixij's MoE prefill WMMA and mHC
prefill/single-part/combine-norm paths; those branches are absent from NSR2's
source, which uses FP32 F.linear for its mHC projection. Both launchers default
to BF16 shadow threshold 16, fused QKVBFG, MSAR, router GEMV, KDA no-sync, WMMA
GEMV and Triton RMSNorm, and use the same default PM4 library paths. Missing
explicit entries in the current expected-env file do not mean those defaults
are disabled. These are confirmed source/configuration differences, not a
measured attribution of the rate difference. Actual retained PM4 execution is
unattested in both scopes; this is not a matched A/B comparison.

Static OMPv2 and adaptive OFF restored successfully. Adaptive ON's workload
completed but its restoration failed during reported fleet boot activity;
subsequent numerical checks failed unchanged limits. Older static packed-prefix
numerical differences remain separately retained. None of these rates promotes
adaptive flags or establishes model-quality equivalence.

Older 14.5K instrumented EXTEND traces and standalone GPU kernel samples do not
supply current whole-model prefill throughput. Historical OMP graph samples cover
DECODE. The current native sums improve the observed timing scope while retaining
the limits above. All unrounded values, original evidence pins, completed root
receipt/closure references and source comparison pins are in
[the existing saved-rate JSON](../lib/bench/results/glm53-prefill-rate-saved-2026-10-11.json).
The [current entrypoint/status guide](../lib/bench/experiments/glm53-prefill-measurement-parent-v1/README.md)
identifies the completed run and fresh-run requirements.

Historical ixij source anchors (source-only, not new measurements):

The exact runtime examined for the superseded four-lane proposal is
`/nix/store/ixij0z28hx9j656rk2vw6l71aj4hi94d-sglang-rocm-gfx1151-0.5.20`;
its launcher is `/nix/store/jf8bjmfcrhx743nf38cphzl0ady67cm7-glm53-serve`.
Launcher executable SHA256 is
`18f7024b657d9f35523392ed441d059eafc65b53be87f2daaa09fd9260b53237`;
y217's is `f444b04aae87fd95e7442ef0d223a390a904bbbaa4b7dcd16c66a213b59f97ec`.
Their executable bytes differ only by NSR2 versus ixij's runtime store hash.
Both use the same frozen node script and default retained-PM4 provider. This
source comparison does not attest a future process or its loaded modules.

The [current prefill guide](../lib/bench/experiments/glm53-prefill-measurement-parent-v1/README.md)
records the common NSR2-derived patch0016+0017 package and completed four-arm
mHC timing sequence. The historical anchors below explain old source
differences; numerical compatibility and actual invocation require separate
qualification.

Future fresh derivatives should use a small explicit environment rather than
copy the old all-opt-ins map. Removing an unsupported variable from NSR2 is
not evidence that it is inert in ixij:

| Environment group | Matched policy from installed source |
|---|---|
| Shared launcher defaults | Keep fused QKVBFG, WMMA GEMV, expert GEMV max rows 16, router GEMV, KDA NOSYNC, BF16 shadow min M=16, RMSNorm and MSAR defaults. Keep the same NIC/provider policy. These are effective source defaults. |
| Later dense/router tuning | Omit `WMMA_GEMV_MIN_ROWS/MAX_ROWS/TUNED`, `WMMA_PAD_WEIGHTS`, `ROUTER_GEMV_MAX_ROWS` overrides. ixij then retains dense 2–8/router<=8 rather than the historical 1–32/tuned policies. |
| Other later arithmetic/graph paths | Keep `MOE_GROUPED`, `MOE_SKIP_ZERO_ROUTES`, `SPARSE_MLA_RDNA`, `LIVE_ROWS`, `INDEXER_16K_GRAPH`, `MHC_COMBINE_NORM` off/default in all lanes. These have effective ixij implementations; removing old values 1 deliberately changes that historical envelope. |
| Disabled diagnostics/scheduling | Omit explicit default 0 adaptive, forced-reference, cache-depth and geometry flags; omit `GRAPH_TIMING*` as a group. Source defaults are off; inherited values 1 must not leak through. No old decode-journal collection. |
| Spec-only residues | Omit `MTP_VERIFY_WIDTHS` and `HIP_*SPEC_SAMPLING`; speculative_algorithm is observed null. Their presence does not enable MTP/EAGLE and is unnecessary here. |

These shortened names all use the original `SGLANG_GLM53_` prefix, including
`HIP_SPEC_SAMPLING` and `HIP_PARALLEL_SPEC_SAMPLING`. Keep `GLM_KEEP_ENV`
preservation consistent with the actual selected environment. Never strip the launcher defaults wholesale
or edit an old frozen bundle to apply this policy.

Installed-source anchors below are relative to the ixij `sglang` directory:

| Source and boundary | SHA256 |
|---|---|
| `kernels/ops/moe/glm53_moe_wmma.py:39–77`: flag, AUTO alignment, weight/block eligibility | `9ed1a9a2bc0bb10ffa3ed6906e68b5e2d5c874e68edf51d5e2e2a281a4e145e7` |
| `srt/layers/moe/moe_runner/triton_utils/fused_moe.py:479–490`: both projections and num_tokens>expert GEMV bound | `34ce699bc8ca85a23a786ff8d093151ce4515d7d7b5c2c0a741abf5dccaad10f` |
| `kernels/ops/layernorm/mhc.py:1884,1936,2013–2032`: flag, once-cache finite/BF16 exactness test, >32-row dispatch | `48bd2b8a5629ae60576fcd7b1441efd4fdfdeb5a263aa882915c7ba0aeea4727` |
| `kernels/ops/layernorm/glm53_mhc_combine.py:15–35`: <=32-row combine/norm predicate | `457fec71ec8ee113ef3b792de12d9c6ed2c6ee2f36035245f6ad84bffcef6499` |

NSR2 lacks the two added MoE/combine modules; its mHC source is
`1c65bd324c0de4d868015317b84b1eb44339da3c1729f5b3aba86a55695a3ccf`.
The eager runner, DeviceTimer, metrics collector and request time stats are
byte-identical across NSR2/ixij, with their hashes already in the helper's
source-plan. `metrics_reporter.py` differs only by the speculative proposed-draft
denominator import/call: NSR2 hash `17c040d8375a61c0dd68e757e2242fcdbc9b89fe90c659d43f4f9aa1cfa6840d`,
ixij hash `4940b44a5274ab6d0929555e22702c7ca2165c46b284f6557160d3486df5ddb9`.
That leaves its plain prefill emission unchanged, but does not replace review
and rebinding of the remaining ixij request/cache/result source dependencies.

Root commit `d81e4dca296563d51b8eb81e0d9d929f1a796fdc` records the later
NSR2 bridge-v2 failure: no required real-C4 forced score groups, numerical losses
above unchanged limits, and the actual-source pre0053 admission regression.
Later 0053 controls completed real-C4 coverage and retained numerical FAIL; the
[current NSR2 guide](../lib/bench/experiments/glm53-nsr2-forced-reference-v2/README.md)
binds those actual outcomes and restoration. This earlier admission failure
remains historical. These anchors do not prescribe an effective new baseline
or establish numerical/performance compatibility.
