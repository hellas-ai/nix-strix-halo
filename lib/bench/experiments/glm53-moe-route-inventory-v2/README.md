Saved MoE route inventory, source-only v2
=======================================

This analyzer has no bound capture namespace. Import and the default CLI use
only local source files; they initialize no GPU and make no network requests.
It is intended for a completed, fetched operand capture after the root arm has
closed, not a live producer directory.

Before aggregation it runs the pinned operands-v3 strict reader on all four
complete ranks using the exact original plan and independently supplied
producer PID/birth/boot identities. It never obtains expected identities from
the producer records themselves. The original plan's capture_root remains
unchanged when the files are relocated to a local snapshot: its canonical digest
must still match every source record. The CLI additionally requires the caller's
raw-file SHA256 pins for both the original plan and expected identities.

Example for root execution later, with explicit completed inputs:

```sh
python3 -B lib/bench/experiments/glm53-moe-route-inventory-v2/analyze.py \
  --analyze --root COMPLETED_SNAPSHOT --plan ORIGINAL_PLAN_JSON \
  --plan-sha256 ORIGINAL_PLAN_SHA256 --identities INDEPENDENT_IDENTITIES_JSON \
  --identities-sha256 INDEPENDENT_IDENTITIES_SHA256 --out FRESH_RESULT_JSON
```

Each TP rank has 672 forward/layer records: 42 layers × four steps × four
cohorts. Each record retains its own captured TopK IDs and nonzero-weight masks,
active slot count, expert multiplicity, and request-specific sets. An active
slot has a nonnegative expert ID and a nonzero FP32 router weight. Within-forward
sharing counts distinct request identities using an expert; two duplicate slots
in one request do not constitute sharing. Four-step windows report per-layer
union, adjacent intersection/new/dropped experts and per-RID reuse, even if the
request rows change order. Rank routes are never assumed equal. Totals preserve
the distinction between expert IDs in different layers.

The conditional storage contract is derived from the pinned FP8 allocation
method, TP partition source and all 72,576 matching expert tensor headers
(42 layers × 288 experts × six weight/scale tensors). Header shapes describe
the unpartitioned checkpoint; standard EP1/TP4 serialized FP8, gated, nonpacked,
non-AITER layout gives these per-rank tensors:

| Tensor | Shape | Bytes per expert |
| --- | --- | ---: |
| Gate/up FN weight | [288,1024,4096] | 4,194,304 |
| Gate/up FP32 block128 scales | [288,8,32] | 1,024 |
| Down FN weight | [288,4096,512] | 2,097,152 |
| Down FP32 block128 scales | [288,32,4] | 512 |
| Combined conditional expert storage | | 6,292,992 |

The captured gate/up branch directly checks its shapes. Down shapes and storage
are source/header-derived; this capture does not observe down weights or attest
their loaded identity. The contract retains source/header hashes and the CPU
shape-only execution scope. EPLB, packing, offload or alternate padding/layout
requires a different contract.

Distinct inventories multiply the relevant expert union by this storage size.
No-cross-step-reuse references sum each step's distinct sets; no-reuse-per-slot
references multiply active slots. These describe logical storage references,
not measured loads, memory transactions, residency, cache savings, physical DRAM
traffic, bandwidth, roofline or speed. No dense/attention/mHC or other fixed
model contribution is added. Numerical/model/graph/performance equivalence
remains unassessed.

Focused local qualification:

```sh
python3 -B lib/bench/experiments/glm53-moe-route-inventory-v2/test.py -v
```

Seven tests use the unchanged producer callbacks and Writer with CPU-backed
tensor packet surrogates to produce four temporary complete ranks. They check
different per-rank route overlap, negative IDs, zero weights, duplicate slots,
per-RID reuse across row permutations, header/source shape derivation, snapshot
relocation, caller pins and strict-reader corruption/missing-capture refusals.
They do not execute tensor math, emit a fake native result or inspect a live
namespace. The large expert tensors are shape-only objects with no payload
allocation. All temporary captures are deleted.

Fresh v2 only rebases the saved reader/template dependency to operands-v3 and labels the resulting inventory V2. Its producer and reader dependencies are byte-identical; the template now binds 24 source pins including both exact eager-copy paths and the declared ForwardBatch packet field. Aggregation, storage source/header contract and CPU fixtures remain unchanged. No capture namespace, producer identity or runtime execution is bound. The unchanged conditional storage contract is valid only for the explicit standard layout conditions; it is not a loaded-weight or physical-traffic attestation.
