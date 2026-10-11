# Focused KDA boundary saved reader

This is a source-only, stdlib reader for the separately reviewed layer-0 producer
`fa85ab929a257a790610135b147637aba4c7bb38`. It imports no Torch/Triton, loads no
native library and performs no network, GPU, lease or service operation. The
default invocation reports `LOCAL_SOURCE_ONLY_UNBOUND`. No actual capture or
model numerical result is asserted by the CPU receipt.

The producer bytes are pinned to
`8a8ee1e95c85b89e948a30508b4918e1e4e87382c9b273364ba9a643eccfb91a`;
the original plan is
`23355aad7e094c0ba1f770900c1005362ed20392d7c9e82987737fbd205d43e5`.
A bound plan changes its own file and canonical hashes; the parent supplies that
actual installed plan rather than asserting the historical plan hash.

```
python3 -B read.py --plan /immutable/bound-plan.json --plan-sha256 PLAN_SHA \
  --capture /completed/local/captures \
  --identities /independent/scheduler-identities.json --identities-sha256 ID_SHA \
  --out /fresh/saved-analysis.json
```

There are no transitive reader assets. The independent identity file has exact
schema `GLM53_KDA_BOUNDARY_EXPECTED_PRODUCERS_V1` and keys `schema`, `ranks`, with
string rank keys `0`..`3`, each containing exactly positive integer `pid`,
positive integer Linux process `birth`, and canonical UUID `boot`. Those values
must come from the parent's independent scheduler queries; the producer header
cannot supply its own expected identity. Parent before/after equality and
terminal ownership/EX/restoration evidence remain separate requirements.

The fetched capture root contains exactly four `strix-*` directories (ranks
3/2/0/1 for hosts 1/2/3/4 respectively), or exactly `rank-0`..`rank-3`. Each
directory contains `samples.bin`, `samples.jsonl` and the unchanged capture-v4
fetcher's `fetch.json`. The reader checks the third file's stable-copy, size,
SHA and source-inode metadata rather than rejecting or discarding it. Producer
directories themselves contain only the first two files.

Each rank must contain exactly source + 42 packets + completion: 27 positive
packets and 15 actual-index packets, 56,892,864 positive payload bytes, at most
65,536 index bytes, at most 64 MiB total, and at most 8 MiB per packet. Every
field extent, original selected-view address/span, hash and finite flag is
reconciled. Nonfinite observations are retained; they are not discarded or
converted to a numerical success criterion. Original address metadata is an
observation supplied by the producer, not an independent pointer attestation.

The reader requires all seven semantic cases and all observed forward peers,
including unmarked peers. It joins complete invocation metadata, semantic
suffix IDs/positions 1024..1276, actual query row boundaries, pool indices,
track mask/slot/depth, immutable tracked peer metadata and donor keep slot,
CoW source/destination and addressed request slots, with transfer chronology.
It records decoded bounded index values as well as their raw hashes.

Per rank, 26 mandatory state/history correspondences check track→donor,
donor→CoW source, CoW source→destination and restored→suffix initial. The first,
second and fourth require matching original selected-view addresses *and* raw
bytes; CoW copying requires raw-byte equality at the independently joined
source/destination slots. Equal slot numbers alone qualify nothing. The report
also preserves all six target pairs at projection/initial/conv/core (24
comparisons, 60 fields), and all six donor pairs at depth 1024. It reports raw
bit differences, NaN position/payload/sign, signed zero, finite-pair value
errors and representable-step distances. It neither proves GPU happens-before
nor attests cache insertion acceptance or unseen state.

Output schema is `GLM53_KDA_CACHE_BOUNDARY_SAVED_ANALYSIS_V1`. Structurally complete
data with all required byte/address joins produces
`COMPLETE_TYPED_COLLECTION_AND_EXACT_REQUIRED_JOINS`,
`collection_complete=true`, `required_lifecycle_joins_exact=true`, exit 0.
Structurally complete data with a failed required correspondence produces
`INVALID_REQUIRED_LIFECYCLE_JOIN_WITH_DIFFERENCES_RETAINED`, the same collection
flag, join flag false, and exit 1. Missing, malformed, mismatched or truncated
structure refuses analysis. The parent may gate collection on that exact
schema/status/flags, with its own terminal/identity/health evidence. Neither
status means model quality, causal attribution or timing passed.

CPU checks execute the actual pinned producer `Writer` against a frozen CPU-byte
tensor protocol, then run the actual reader. The numeric addresses and identity
are synthetic/local CPU evidence; no GPU tensor or live producer is involved.
Checks cover complete packet closure, independently mismatched birth,
missing/duplicate completion, invocation and unmarked-peer changes, dishonest
finite flags, a hash-consistent wrong donor index, same-slot/wrong-address,
raw NaN state corruption, special values and fresh protected output paths.

```
python3 -B test-reader.py --producer /path/to/pinned/producer.py
```

## Later recurrence replay, explicitly unbound

Use the existing reviewed safe-gate component functions after this capture is
complete and its root packet is authenticated. The smallest first lane uses
one captured suffix's 253 post-conv QKV rows and captured initial FP32 state
with actual forget/beta bytes; each Extend, Generic and independent FP64
reference starts from independent Q/K/V, gate, beta and state clones. In
particular, V storage may be mutated by the Extend implementation. A separate
conv lane starts from captured pre-conv QKV and initial BF16 history.

The actual h6 layer-0 backend has local mixed QKV 6144 = Q2048 + K2048 + V2048,
16 local heads × 128, FP32 state `[1,16,128,128]` with state `[V,K]`, BF16
history `[1,3,6144]`, and BF16 pre-norm core `[1,253,16,128]`. Its source pin
for the pre-observer `srt/layers/attention/linear/kda_backend.py` is
`314aea6fa5b845db41aa91e953fc848c4d7427b3fe749083fba9a3f0a44241e6`;
the collector plan pins its observer-applied source to
`79d41bcfc72a64746b330cd76988be7a6d3cfffeb6b0b8731b3bc4164c529dae`.
The backend dispatches actual `A_log`, `dt_bias`, lower bound and raw-beta mode;
these trained bytes, convolution weights/bias and their true TP mapping require
separate checkpoint/source bindings. They are not in this capture and must not
be invented. Hold kernel bodies and source selectors fixed, preserve full
per-position output/state errors and repeats without tolerance-based PASS.

The capture contains initial state, checkpoint state/history and suffix core;
it does not contain the actual model's final suffix recurrent state. A replay
final-state comparison can therefore compare replay lanes/reference, but cannot
assert equality with an uncaptured model final state. After saved review, any
crossed operand/state diagnostic needs predeclared cases and a bounded native
parent; this reader creates neither a runnable replay nor a quality gate.
