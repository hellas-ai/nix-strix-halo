# Layer-0 BF16 projection placement diagnostic

This unbound source component compares the same captured BF16 input row at
physical rows 447 and 1023 of **one M1024 F.linear call**, against M448 row447
and repeats of each shape. It collects numerical differences, not timings or
a numerical quality PASS. Native execution has not occurred.

All other rows repeat the same input row too. This isolates placement/shape
with fixed operands, but does not reproduce the original complete temporal
GEMM inputs or prove what caused the saved model divergence.

The six layer-0 checkpoint tensors are available in
`model-00002-of-00062.safetensors`. The unchanged actual
`MergedColumnParallelRepeatedLinear.weight_loader` maps TP4 shards as
Q2048, K2048, V2048, beta16, replicated f_a128, replicated g_a128.
Concatenating these raw BF16 rows produces the original row-contiguous
`[6416,4096]` weight. There is no transpose, layout change, FP8 conversion,
dequantized shadow, scale change or missing weight transform. The CPU receipt
pins the header, index, complete per-rank assembled weight hash and each
segment's selected rows/bytes. The actual loader body is executed with CPU
recording tensors for all four ranks to validate those destinations.

The saved input is 8192 bytes, SHA
`f28c8f14e396240e3d9beb0d8bfcaf1ca54c6a1c26630f05cb2a2ac705aced67`.
It is the shared all-rank layer-0 `attn_input:hidden` sample at position1023
in the completed capture-v4. `provenance.json` binds the original records,
binary, saved localization receipt and its checkpoint-row references.
Original sources, captures and completed fixtures remain unchanged.

Four independent rank weight shards run serially on the existing reviewed
single-node BF16 component lifecycle, **not as a distributed model**.
Orders are `(1024,448),(448,1024),(448,1024),(1024,448)` per rank:
32 F.linear calls, 16 between-shape comparisons, 4 within-call comparisons
per rank, plus repeats against the first result of each geometry. Each selected
output row is detached, copied to CPU and cloned before the next call.
Output shape and original fused stride `[6416,1]` are checked. GPU weight raw
bits must match the assembled checkpoint before and after calls. All output
BF16 bits, NaN payloads, signed zeros and segment differences are reported;
differences remain evidence rather than a tolerance-based PASS/FAIL.

The explicit tensor payload is 77,758,464 bytes at its largest (one weight,
both inputs and one M1024 output). BLAS workspace and allocator reserve are
unmeasured until execution. The reused native memory guard plus explicit
allocated/reserved checks require each to remain below1GiB. No pressure
buffer, capture/event graph, timing or reference weight copy is added.

Default `python3 -B component.py` only inspects source/checkpoint bytes.
`--run` refuses before any native import or output write. All provider,
identity, private manifest and owned-parent bindings are `None`. Root must
adapt `native_cases` into the existing reviewed BF16 parent/guardian with
fresh immutable bindings; this folder has no new lifecycle or staging code.
The reference BF16 component SHA is
`845fc61b2aa1c6b89daaece718540de70496f33981c21cf9e907fc33d7f1f774`.

The source-selected model path is fused, unquantized BF16 F.linear for the
saved settings. Original checkpoint values do **not** attest the model's
actual loaded weights or selected HIP BLAS solution. Those identities remain
UNOBSERVED. A later component result attests only its own copies/operations;
runtime provider and loaded-library evidence must come from the reviewed
owned runner. A native kernel/solution identifier would require additional
permitted runtime evidence. No model cause, full-state equivalence or quality
promotion follows from this experiment.

Run the four meaningful source CPU controls with
`python3 -B test_component.py`: actual loader mapping, snapshot freshness,
BF16 bit-class comparison and actual unbound CLI refusal. There is no GPU,
Torch, Triton, HIP-library loading or fleet action in these checks.
