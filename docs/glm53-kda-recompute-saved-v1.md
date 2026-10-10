# KDA recompute component: completed saved evidence

The bounded component completed on gfx1151 with synthetic single-sequence
activations and the original trained layer 0/22/44 TP0 parameter bytes. The saved
results agree exactly for the checkpoint and cold/split positive controls, and
the wrong-index controls differ. Recompute OFF/ON also agrees exactly in these
cases; this is a diagnostic observation, not a general equivalence result.

The self-contained [archive](../lib/bench/results/glm53-kda-recompute-saved-independent-v1.json)
has SHA256 `8a51c48af266cd43e2dbf47f61aadd0f95c85177f51627f9c559cd280775449d`.
Its campaign copy is
`artifacts/glm53-campaign/codex/kda-recompute-saved-independent-final-v1.json`.
The [saved-only extractor](../lib/bench/glm53-kda-recompute-saved-archive-v1.py)
reproduces it without Torch imports, GPU initialization or network operations:

```sh
python3 -B lib/bench/glm53-kda-recompute-saved-archive-v1.py --out /tmp/kda-saved-fresh.json
```

The output must be fresh. The extractor verifies hashes, coverage, recorded
metric consistency, selectors, source correspondence and supervision. Full GPU
output/state arrays were not saved, so it cannot independently recompute their
bit differences or error metrics.

| Saved comparison | Coverage | Result |
|---|---|---|
| Recompute OFF/ON, diagonal held fixed | 12 cases: lengths 1024/1277/539; layer 0 BF16 and FP32 raw gates, layers 22/44 BF16 | 32 output/state/checkpoint metrics exact |
| Interior checkpoint against matched prefix | Eight comparisons at full length 1277, checkpoint depth 1024 | 24 state/history/conv-prefix metrics exact |
| Cold 1024 versus 576+448 | Eight comparisons, zero initial FP32 state/history | 48 state/output/donated-state/conv/history/donated-history metrics exact |
| Wrong valid state snapshot | Indices 15 and 17 around correct 16, both recompute modes, four cohorts | All 16 controls differ in all 262144 state elements |
| Wrong valid conv history | Windows one token before/after the correct window | All 16 controls differ in 18420–18429 of 18432 elements |

The `different_bits` field counts elements whose stored bit patterns differ; it
is not a Hamming bit count. The helper's FP64 error calculation subtracts the
two compared GPU tensors after widening; it is not an independent FP64 recurrence
reference. All recorded compared tensors are finite and neighboring layer/slot
canaries passed.

The native selector receives 16, 20 and 9 chunks for lengths 1024, 1277 and 539.
Diagonal fusion is respectively enabled, disabled and enabled in both
recompute lanes. The full-1277 checkpoint reference explicitly holds diagonal
fusion disabled at prefix 1024. These receipts observe host dispatch arguments,
not GPU execution counts. The 576+448 split uses 9+7 chunks and enabled diagonal
fusion, with the actual extracted metadata selecting final depth 1024.

The archive verifies three exact copies of the 23-file fixture plus manifest,
all 20 pinned installed 96558 source files, and byte equality of the 14 KDA/conv
kernel and attention-layer sources against ixij. It independently reconstructs
the nine loaded FP32 parameter hashes from fifteen saved source tensors,
including BF16-to-FP32 widening and the q/k/v convolution concatenation.
GPU result SHA256 is
`fc257f196aff9641e701781cb699c91d53b7c28de7a3790194f3be3cf656b255`;
fixture manifest SHA256 is
`dc605e0e44fec3acd515e042a4dd7c9284f2b11cb4a62dbb2cda2d7432e4835b`.

The component, supervisor and preceding runtime-stage inventories contain
143, 13 and 61 files. Nineteen component-local child receipts, one supervisor
child and ten runtime-stage children have paired PASS/zero cleanup. The remote
guardian reports completed exit 0 and zero remaining owned descendants. The
outer retained the same open exclusive lease through cleanup, then closed it;
the preceding stage copied and verified the pinned runtime without changing
serving. Aggregate receipts retain their `NOT_ASSERTED` anchor-reservation scope.

All four production PID/birth/boot/drop-in snapshots agree before, after and
after chat. The final untrimmed chat is `42` with finish reason `stop`, and all
seven final integer idle counters are zero. The first post-chat sample records
one running request and 64 active/used/total tokens; the next sample is clear.
All 104 progress records are preserved. Recorded fixture allocator maxima are
388526592 allocated and 641728512 reserved bytes, below the strict 1 GiB bound;
these exclude production residency and do not measure total physical memory.

This component does not qualify model cache/request behavior, model quality,
sampled law, performance, physical DRAM utilization, other layers/shapes, or
global arithmetic equivalence. It neither explains nor resolves the separate
full-model numerical discrepancy.
