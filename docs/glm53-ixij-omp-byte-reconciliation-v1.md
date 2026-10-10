# ixij / OMPv2 decode byte reconciliation

The old target C1/C4 decode ledger still describes the source paths selected by
the frozen static OMPv2 plan. All **17** source pins in the nvfj batch audit are
byte-identical in ixij. The receipt compares 47 files across 7x9/nvfj/ixij and
also verifies canonical AST equality for `prepare_for_decode` and the three
Mamba cache/checkpoint/track-grid accessors. No model or GPU execution occurred.

The source-derived C1 read-once weight proxy remains **6,053,131,128 bytes**;
including the old 14K state/attention assumptions gives **6,155,419,176 bytes**.
The 123 dense FP8 modules still contain 723,517,440 payload bytes, and KDA weights
remain 2,396,744,320 bytes. Padding holes are not addressed. Eager BF16 shadows
do not apply at C1/C4 or during capture. The BF16 router-copy assumption retains
its 99,090,432-byte FP32-fallback sensitivity.

For C4, gate/up still uses the original per-route BN2/KG16 scalar kernel; down
uses grouped WMMA with 16-row tiles. With eight valid nonzero routes per row,
the ideal unique-weight interval is **6.053–12.396 GB**, while the phase load
reference is **10.282–12.396 GB** because gate/up streams each route separately.
These are different accounting models. Actual expert overlap, zero routes,
shared history aliases and physical cache misses are unmeasured.

The significant policy qualifications are:

| Item | OMPv2 source/config consequence |
| --- | --- |
| Indexer short graph | Disabled; sparse decode uses 32,832 pooled columns at nominal context 131,072, including at 14K. The 4,096-column estimate is inapplicable. |
| Graph buckets | Exactly 1/2/3/4; no C3-to-C4 bucket rounding. Live-row and zero-route guards are enabled. |
| mHC / carry changes since 7x9 | Change conversion, activation or launch work, without changing C1/C4 weight shapes/dtypes. Decode mHC still reads FP32 matrices. |
| Checkpoint correction | Changes GLM prefill snapshot depths; decode tracking methods remain identical. Mamba capacity 128 is not a track interval; prefill budget 1024 is not a proven checkpoint grid. |
| Collectives | Same source gives 91 reductions plus one full-vocabulary gather per plain forward. C4 increases payload, rather than multiplying the call count to 364. MSAR remains the two-shot implementation. |
| Graph timing | Every 32 replays, eight event pairs. The event span excludes postgraph sampling and does not attest retained PM4. |

The 6.155 GB C1/14K proxy must **not** be used for 115K prefill. Prefill reuses
weights across rows, changes projection/recurrence selectors, and can use eager
BF16 shadows. OMP decode attention accounting needs each actual request length
and routing/history overlap. No fresh loaded-checkpoint payload attestation was
performed; reuse of the historical header ledger is conditional on that checkpoint.

Exact source/config/input hashes and byte formulas are in
[`glm53-ixij-omp-decode-byte-reconciliation-v1.json`](../lib/bench/results/glm53-ixij-omp-decode-byte-reconciliation-v1.json).
The saved native stream archive is only a useful-byte component reference; it
does not supply physical DRAM traffic, a full-model bandwidth ceiling, numerical
equivalence or model quality qualification.
