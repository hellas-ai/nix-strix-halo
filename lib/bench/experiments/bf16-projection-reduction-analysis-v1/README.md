This saved-only analyzer consumes the completed strict BF16/FP32 component,
the authoritative root terminal packet, its independent closure receipt,
the frozen fourteen-file fixture and the original layer-input capture. It
reuses the existing numerical validator and completion gate. It performs no
native import, library load, network, GPU, lease or model operation.

The actual root session 69078 exited 0 (chunk d2a634); archive 44875 exited 0
(chunk 4b239d). The terminal packet SHA is
`3d1fc973e5f3a0c64493b1d4a624c2bbb34575625ed54981834acfcbfae97375`;
the independent closure SHA is
`ffc5db74c5b52040ad83bd004c5176f017a62f187ac9268a4be3c64a1825ae9f`.
Those bind unchanged production identities, exact untrimmed `42`/stop, seven
integer-zero idle counters and completed owned cleanup/EX closure. This
analysis independently checks the reusable saved completion envelope; the
broader query-ledger audit is bound to the separate root closure receipt.

All 24 calls and 72 raw snapshots are validated, including each offset/hash,
selected-column/full-row overlap, restored backend flags, source-input/weight
pins and balanced call order. `phase-rows.bin` contains 1,316,352 bytes, SHA
`8ca916090062cc1662d536cae7b1ea2daa44c064842bf08d54483b9e74159741`.
Each call retains selected channels across all 1024 positions and complete
6416-element rows 447 and 1023. The full M1024 output hash is producer evidence;
its full matrix and the FP32 intermediate are not archived.

The original settings were reduced-precision reduction=true, split-K=true,
TF32=false. Explicit strict(false,false) produced exactly the same archived
selected values and complete rows as default, in both balanced repetitions.
Their producer full-output hashes also match. Every lane repeats exactly in
the archived values; all 12 producer repeat hashes match. This records the
effect of these getters/settings on this component, not their HIP mechanism.

| TP rank | Original changed channels | Default/strict selected row classes | FP32-cast classes | FP32-cast changed channels correctly rounded at every row |
| --- | ---: | ---: | ---: | ---: |
| 0 | 3 | 7 | 1 | 3 |
| 1 | 9 | 8 | 1 | 6 |
| 2 | 5 | 6 | 1 | 5 |
| 3 | 4 | 4 | 1 | 4 |

Default/strict row 447 versus 1023 differs in 3/9/5/4 QKV words by rank, exactly
matching the original captured placement observation. In every repetition,
default/strict row 1023 matches all 6144 original cold QKV words; row 447 matches
all 6144 seed and packed QKV words. The fused tail 272 has no original raw
capture for comparison. All archived selected values are finite.

All observed default/strict selected-vector transitions lie on multiples of
128, with boundary GCD 128. Rank 0 has range [0,256), then successive 128-row
classes; rank 1 has eight 128-row classes; rank 2 has [0,256), [256,512), then
successive 128-row classes. Rank 3 reuses one class at [0,128) and [384,640),
with distinct classes at [128,384), [640,768), [768,1024). These are exact
finite 1024-row classes. They do not establish a kernel tile, stationary
period, BLAS algorithm or hardware cause.

FP32 `F.linear` with TF32 disabled followed by BF16 cast makes all 21 original
changed channels row-invariant, as well as all 9 unchanged controls per rank.
It matches correctly rounded exact dyadic dot products in 18/21 changed
channels, and all 36 unchanged controls. Rank 1 channels 3691/5415/5962 remain
1/5/3 BF16 representable steps from their correctly rounded references. The
exact input/weight product sum is not a GPU FP32 reduction emulation.

The FP32 lane changes additional channels outside the selected original 21:
its full QKV difference counts against default row 1023 are 6/11/11/9, and
against row 447 are 7/8/8/7. Neither selected-channel invariance nor improvement
toward exact dots implies a bit-preserving replacement. No performance,
model quality or sampling-law qualification is present. Actual model-loaded
weight and BLAS-solution identity remain UNOBSERVED; mechanism is UNASSIGNED.
Other GEMM inputs are repetitions of the one captured row, not reconstructed
temporal model rows.

The full report retains per-lane/rank/repetition word classes, exact class
ranges, all cohort comparisons, exact unrounded dot residual metrics,
BF16 word-step distances, signed-zero/nonfinite distinctions, original
capture comparisons and 47 evidence hashes. Existing artifacts are unchanged.

Three focused CPU groups check exact finite class coverage and rational
residuals (including signed zeros/nonfinite exclusions), refusal of an invalid
root packet before numerical reads, and real reused-validator rejection of
corrupted raw data and strict-setting metadata. They execute no GEMM.

```sh
python3 -B lib/bench/experiments/bf16-projection-reduction-analysis-v1/test-analysis.py
python3 -B lib/bench/experiments/bf16-projection-reduction-analysis-v1/analyze.py \
  --run /mnt/Home/src/nixos-config/artifacts/glm53-campaign/runs/codex-bf16-projection-reduction-v1 \
  --fixture /mnt/Home/src/nixos-config/artifacts/glm53-campaign/codex/bf16-projection-reduction-owned-fixture-v1 \
  --completion /mnt/Home/src/nixos-config/artifacts/glm53-campaign/codex/bf16-projection-reduction-root-terminal-packet-v1.json \
  --completion-sha256 3d1fc973e5f3a0c64493b1d4a624c2bbb34575625ed54981834acfcbfae97375 \
  --out /tmp/fresh-projection-reduction-analysis.json
```

`--out` must be fresh and outside the source, run and fixture trees. The saved
report is `lib/bench/results/glm53-bf16-projection-reduction-saved-analysis-v1.json`,
SHA `7e2ac0f113f4bdc4ce5a8b07c3a402b299d4b59b8b46b204d764b37403509bec`.
Its status is SAVED_NUMERICAL_OBSERVATIONS_WITHOUT_PASS.
