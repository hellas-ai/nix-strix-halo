This fresh, source-only control preserves the original placement-v1 sources,
fixture and 48 raw rows. It calls the same row-contiguous BF16 checkpoint
projection `[6416,4096]` with the captured input row repeated 1024 times. Four
TP shards are independent single-node cases, not a distributed model execution.
Other original temporal input rows are not reconstructed.

The three lanes are untouched-process-default BF16 `F.linear`, BF16 with
`allow_bf16_reduced_precision_reduction=(False,False)`, and FP32 `F.linear` with
TF32 disabled followed by a BF16 cast. The strict tuple disables both reduced
precision reduction and split-K at the exposed Torch API. A simple `False`
keeps split-K enabled in this exact installed API. The effect of either flag on
HIP implementation choices is unobserved. Both reduction getters and TF32 are
recorded before, during and after each call; the original tuple and TF32 value
are restored in `finally`. The fresh runner must not inherit the old numerical
runner's unconditional TF32 setter before recording the original settings.

Each rank uses two predeclared balanced orders: default/strict/FP32 and
FP32/strict/default. There are 24 calls, no timings and no numerical tolerance
PASS. From the original capture, the control selects all changed QKV channels
plus nine representative unchanged channels (three per Q/K/V segment). Counts
are 12/18/14/13 per rank. Selection and exact dyadic dot references are frozen
prospectively in `channel-references.json`, independent of new native outcomes.
The references sum the original BF16 input/weight products exactly as rational
integers and round nearest-even to BF16. They do not emulate a GPU reduction.

The preceding saved component's row associations are exact. For its 21 changed
channels, M1024 row1023 matches the exact dot rounding in 4 channels; row447 and
M448 row447 in 13. Neither matches in the remaining four channels. Those counts
describe the original default BF16 results, not the older 5/16 counts of which
value is closer to the exact dot.
They neither assess the new lanes nor attest model-loaded weights or a BLAS
solution. The fresh reference generator binds the completed root terminal
packet and authoritative saved row comparison.

Every new call copies its complete BF16 output to the CPU before another call.
The report retains a full-output hash and NaN/Inf/signed-zero counts. Raw
selected-channel values for all 1024 positions, and full 6416-element rows447
and1023, are saved exclusively into `phase-rows.bin`: 72 snapshots totalling
1,316,352 bytes. The file is fsynced before offsets, hashes, phase histograms,
observed periods, exact-dot errors and repeat comparisons are persisted.
Only then can settings restoration, a memory check or another call proceed.
FP32 intermediate values are not archived; the reported FP32 lane output is
the BF16 cast. Partial records and setting-restoration failures remain failed
collection evidence.

Peak source-visible device tensor payload, including simultaneous BF16/FP32
weights, inputs and outputs, is 222,265,344 bytes. The existing owned runner must
enforce allocated and reserved Torch peaks each below 1 GiB, a 600-second native
limit, guardian630 and parent SSH660. BLAS allocations outside the Torch
allocator remain unmeasured. There is no new ownership or GPU lifecycle here.

Default CLI is stdlib CPU source inspection; `--run` refuses before dependencies
or native imports. Runtime, provider, HIP identity, private manifest and parent
bindings remain None. Six CPU groups exercise actual installed pure API
getter/setter code, exact rounding/special values, predeclared selections,
phase/raw mapping, exclusive persistence through an actual-call protocol
failure, and unbound refusal. The protocol tensor stub performs no GEMM.

```sh
python3 -B lib/bench/experiments/bf16-projection-reduction-control-v1/test-control.py
python3 -B lib/bench/experiments/bf16-projection-reduction-control-v1/component.py
```

The next separate owned adapter must reuse the reviewed placement-v1 lifecycle
and provider unchanged while updating only the numerical schema, 24-call/
72-snapshot validator, dependency bindings and raw transfer bounds. The old
32-call/48-row validator cannot validate this new variant. No native run,
library load, fleet operation, model quality or performance qualification has
occurred while preparing this source.
