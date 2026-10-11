# GLM-5.3 stack status and roofline audit

## Current stack — 2026-10-11

The restored production baseline is the pinned NSR2 SGLang 0.5.20 runtime
with the y217 launcher and official FP8 checkpoint. The
[saved production readback](../lib/bench/results/glm53-restored-production-config-readback-actual-v1.json)
records TP4/DP1, 131072 context and token pool, memory fraction .75, page64,
1024-token prefill chunks, four request capacity, FCFS, overlap enabled,
prefill/decode interval0, eager prefill, and full decode graphs at batches1/2/4.
It reports speculation disabled (`speculative_algorithm=null`), adaptive
speculation disabled, and EPLB disabled. This metadata does not qualify model
numerics or identify every executing kernel.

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

There are three current investigation entrypoints. Each guide owns its
current procedure, status and acceptance gates; older frozen sources and saved
receipts retain their historical scope.

| Work | Current entrypoint | Outstanding result |
|---|---|---|
| Matched NSR2+0016 prefill | [Prefill arm](../lib/bench/experiments/glm53-prefill-measurement-parent-v1/README.md) | Matched OFF/ON/ON/OFF complete and restored; combined 293.59→437.44 tok/s (+49.0%); two reference attempts failed post-collection idle and restored, quality pending |
| KDA cache-boundary difference | [Corrected replay recipe](../lib/bench/experiments/glm53-kda-boundary-replay-v2-recipe/README.md) | Original-provider replay closed; all 304 wheel/provider snapshots byte-exact; full saved analysis running, model numerical FAIL retained |
| NSR2 numerical self-control | [NSR2 bridge guide](../lib/bench/experiments/glm53-nsr2-forced-reference-v2/README.md) | Grid OFF completed with real C4 coverage but failed numerical agreement; grid ON stopped at reset-B HTTP 400; both independently restored and closed |

The [current cold OMP result](../lib/bench/results/glm53-current-nsr2-prefill-actual-v3.json)
measured 114990 uncached input tokens in 391.826 seconds to first productive
output: **293.47 tok/s**, including request overhead and TP waits. All four
ranks' counters match 113 eager chunks and zero cache hits; stable scheduler
identities and private metric directories were verified. Host prefill windows
were 390.470 seconds, or 294.49 tok/s. Model-event sums were 389.976–390.195
seconds, including TP waits and stream gaps. Timer perturbation, GPU busy time,
numerical equivalence and physical roofline remain unassessed.

The [older static cold OMP run](glm53-prefill-rate-saved-2026-10-11.md)
measured about 506 input tokens/s (115002 tokens /227.424 seconds to first
productive output). Its ixij/jf8 runtime and 196608/.83/cadence4 settings differ
from current NSR2/y217 and 131072/.75/cadence0. It enabled later custom MoE WMMA
and mHC prefill paths absent in NSR2. These are confirmed differences; their
individual contributions to the rate difference require a matched control.
The current prefill guide uses one common NSR2-derived patch0016 runtime for
OFF/ON, with only the MoE WMMA flag changed. The actual
[runtime build](../lib/bench/results/glm53-nsr2-moe-wmma-nix-build-actual-v1.json),
[launcher build](../lib/bench/results/glm53-nsr2-moe-wmma-launcher-build-actual-v1.json)
and [four-node stage](../lib/bench/results/glm53-nsr2-moe-wmma-runtime-stage-actual-v1.json)
passed CPU, exact source/byte and ownership gates without historical mHC
patches. Staging verified 40 pins per node, unchanged production identities,
strict idle and complete owned/EX closure. The
[completed matched sequence](../lib/bench/results/glm53-nsr2-moe-wmma-prefill-matched-four-arm-actual-v1.json)
measured OFF/ON/ON/OFF at 291.83/434.40/440.52/295.36 tok/s with identical 114,990
input IDs, zero cache hits and 113 eager chunks per rank. All four independently
closed saved metrics, production restoration and owned/EX cleanup. Total input
divided by total TTFT gives 293.585 OFF and 437.438 ON: a descriptive 49.0% gain,
with 1.21% OFF drift and 1.41% ON variation. Actual kernel invocation remains
unobserved. Common OFF compatibility, ON numerical checks and full multi-turn
OMP qualification remain pending. The earlier
four-lane historical-runtime proposal is superseded.
The [source integration receipt](../lib/bench/results/glm53-nsr2-moe-wmma-source-integration-actual-v1.json)
binds the frozen source, CPU checks, independent reviews and completed stages.
The [quality flag preparation receipt](../lib/bench/results/glm53-nsr2-moe-wmma-quality-flag-source-actual-v1.json)
binds the reviewed `--moe-wmma 0|1` API in the existing preparer. It preserves
the completed stage plan and default OFF; shared token seals and current-envelope
model quality remain outstanding.
The [reviewed current-envelope option](../lib/bench/results/glm53-nsr2-moe-wmma-quality-current-envelope-source-actual-v1.json)
adds explicit `--quality-envelope current-nsr2` preparation and typed resolved
configuration readbacks through the same paths. Its CPU/source checks passed;
actual shared-seal quality controls remain pending.
The [reviewed original ordinary collector](../lib/bench/results/glm53-nsr2-moe-wmma-quality-original-ordinary-seal-source-actual-v1.json)
reuses the same prefill parent/outer to retain one original NSR2/y217 scores/full
token seal. Focused CPU checks and independent review passed, including a corrected
plan-forwarding defect. The [first actual reference attempt](../lib/bench/results/glm53-nsr2-moe-wmma-quality-original-ordinary-seal-failed-actual-v1.json)
failed the post-collection strict-idle gate after scores collection and fixture
validation returned. Exact traceback digests identify the gate; the failing load
counter or type was not retained. No scores/full trace or shared seal was saved.
Independent closure passed restoration, exact42/stop, seven idle counters,
15 inner and one outer owner-cleanup pairs, and retained EX through cleanup.
The [reviewed failure-retention correction](../lib/bench/results/glm53-nsr2-original-ordinary-failure-observability-source-actual-v1.json)
passed focused CPU checks and independent review through the same collector;
shared-reference import and numerical controls remain pending.
The [second reference attempt](../lib/bench/results/glm53-nsr2-moe-wmma-quality-original-ordinary-seal-failed-actual-v2.json)
retained validated scores as unqualified partial evidence. Its published
post-collection load snapshot showed one running request and 4224 active tokens;
all seven counter types were integers. Restoration, 16 owned pairs, 66 recorded
process births and retained EX independently closed. A successful reference
seal remains absent; the snapshot does not assign the cause or exclude external
requests. The [reviewed bounded idle wait](../lib/bench/results/glm53-nsr2-original-ordinary-bounded-idle-source-actual-v1.json)
requires the same seven exact integer-zero counters within 15 seconds and retains
safe sample evidence. CPU/source checks passed; actual seal qualification is
still outstanding. The current prefill guide owns this procedure.
The default cold path and restored production stay intact.

The [latest paired outcome](../lib/bench/results/glm53-nsr2-cache-depth-matched-control-actual.json)
binds the completed grid-OFF control and the incomplete grid-ON control.
Both candidates completed their Nix build, source staging and sealed-bundle
preparation through the existing entrypoints. OFF retained all six traces and
119 real C4 DECODE records per required score group on every rank. It failed
the unchanged numerical limits: maximum positive chosen-ID differences were
.420 for scores and .0777 for full traces. C1 forced A/B is bit-exact;
NORMAL agrees closely with B, while C4 differences from A begin during prefill.
ON completed NORMAL and A, then its reset-B flush returned HTTP 400. B,
assessment and completed C4 qualification are absent; ON numerical and cache
metadata qualification remain unassessed. Both lanes independently restored
the pinned production baseline, exact `42` with stop, seven idle counters at
zero, stable identities/boots/drop-ins and complete recorded owned cleanup.
Neither candidate is qualified for promotion or establishes a performance gain.

OFF's typed cache records are valid and show no observed depth/key mismatch.
The paired outgoing tracked depths are null/zero; positive unmatched insertions
are aligned. The observed requests never exercise the positive off-grid
donation trigger. Outgoing tracking does not describe incoming matched state,
so these records cannot assign the numerical difference to cache contents.
The separately reproduced checkpoint defect and its
[CPU-qualified correction](../lib/bench/results/glm53-nsr2-checkpoint-grid-nix-build-actual.json)
remain valid source evidence, but are not model-qualified by this pair.

The [completed NSR2 packed capture](../lib/bench/results/glm53-nsr2-kda-packed-bridge-actual-v1.json)
retains the 797-token suffix as one span versus spans of 256 and 541. All four
ranks collected 18 packets each, with exact selected state/history joins and
common executed peer layouts: 716+256, 541+448 and 797+192 rows. The selected
A/B initial state/history are byte-exact. QKV already differs at position3072,
before convolution or recurrence; the later differences therefore do not
isolate KDA arithmetic. All three geometries source-infer the same fused
selector, whose original execution remains unobserved. The existing replay
now supports identical-operand whole/split controls through the
[current replay procedure](../lib/bench/experiments/glm53-kda-boundary-replay-v2-recipe/README.md).
Its explicit packed mode preserves the existing owned lifecycle and derives
the output inventory from saved geometry. The
[actual component replay](../lib/bench/results/glm53-nsr2-kda-packed-replay-actual-v1.json)
completed session65902/exit0: 304 snapshots, 908,722,176 raw bytes and independent
source/raw/provider, production-health, owned-process and original EX closure
checks. The
[completed saved numerical analysis](../lib/bench/results/glm53-nsr2-kda-packed-replay-saved-analysis-actual-v1.json)
has16/16 bit-exact isolated whole797/carried256+541 controls and152/152 matching
repeat snapshot pairs. Captured convolution/history reproduce exactly; all24
core comparisons and44/48 final-state comparisons retain losses. The fixed-input
isolated split does not reproduce the original model difference in this case.
Upstream projection differences and incomplete core reproduction keep causal
attribution unassigned and model numerical FAIL unchanged. Source follow-up
found custom PM4 HIP/HSA presence in original serving versus wheel HIP in the
completed replay, while observed FP32 state strides agree. The
[reviewed provider-only correction](../lib/bench/results/glm53-nsr2-kda-original-serving-provider-source-actual-v1.json)
extends the same preparer/guardian/helper and requires explicit custom library
readbacks; its focused CPU and independent source review passed. The
[actual original-provider control](../lib/bench/results/glm53-nsr2-kda-original-serving-provider-native-actual-v1.json)
completed all four shards and independently closed raw/source/provider,
production-health and owned/EX gates. The
[completed saved provider comparison](../lib/bench/results/glm53-nsr2-kda-provider-snapshot-comparison-actual-v1.json)
found all 304 snapshot pairs byte-exact across 128 role/case/field groups.
Changing the bootstrap/HIP/HSA bundle together did not change these replay
outputs or states; it does not isolate either library independently. Full saved
numerical analysis is still running, and the original model FAIL remains.
Original mapping exclusivity,
Torch execution context and loaded gate-parameter bytes remain unobserved.
No quality or performance qualification follows.
The [completed source/preparation receipt](../lib/bench/results/glm53-nsr2-kda-packed-replay-source-preparation-actual-v1.json)
binds final implementation bytes and all 53 private files without a production
promotion.
The capture retained numerical FAIL and independently closed restoration,
exact42/stop, seven idle zeros, stable production identities and owned cleanup.
The ON reset failure is consistent with
the server's stricter idle predicate, but its missing response body prevents
identifying the rejecting state. The existing NSR2 guide owns these evidence
links and the current procedure. The earlier
[admission-only outcome](../lib/bench/results/glm53-nsr2-admission-normal-forced-bridge-actual.json)
and [saved diagnosis](../lib/bench/experiments/glm53-nsr2-forced-reference-v2/results/admission-bridge-saved-diagnostics.json)
remain historical provenance.

Consolidation uses these three guides and the existing Nix build, staging and
bridge entrypoints. Two duplicate adaptive-session scripts have been retired
after their active test was redirected to the exact preserved source; frozen
receipts and imported historical sources remain available. Fresh proven
admission variants remove the fixed unsupported launch flags and record their
former values. The completed logger-OFF control removed 22; logger-ON retains
the source-proven diagnostic flag and removes 21. Fabric QoS remains enabled.

Keep one current operational procedure per lane. Extend the existing build
and run entrypoints, store bulky evidence outside Git, and retire superseded
working paths after checking their dependents. Each candidate must leave a
reviewable source change, completed checks and a clear qualification result.

Adaptive prefill failed its numerical gate. BN1 lost performance; BN2 gains
were shape-dependent and did not establish an OMP improvement. These results
do not qualify a production promotion. New defaults require matching numerical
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
