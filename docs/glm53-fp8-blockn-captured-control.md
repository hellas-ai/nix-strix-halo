# Original BLOCK_N2 versus BLOCK_N4 captured component control

This is an **unsealed, source-only draft**. Nineteen CPU tests pass; native equality, graph support, memory use and timing have not been measured. No installed patch, default or completed campaign bundle changes. The draft parent has deliberately invalid `UNSEALED` pins and rejects invocation before touching the campaign lease or fleet. A later freeze and live run belong to the root agent after independent review.

The candidate uses the same pinned original per-route FP8 kernel as the baseline, with gather OFF and KG16 in both lanes. Its launch adapter changes positional argument13 from BLOCK_N2 to4 and changes the N grid from N/2 toN/4. Pointer arguments, activation-scale strides, route masks,128-element dots, ascending scale/group accumulation, BF16 store and W4/S1 stay the same. The CPU tests extract and execute the actual frozen native helper's nested launch function, so its legacy hardcoded BLOCK_N2 cannot silently survive in the candidate. Returned compiled-kernel metadata supplies shared memory through the stock Triton/AMD launcher; full N1024/K4096 submissions must report128 bytes for2 and256 bytes for4. No fixed128-byte allocation is imposed by this adapter.

The native gate retains all91 previous comparisons and adds four untimed M4/M8 shared/distinct N1024/K4096 cases. These use power-of-two expert and128-row scales with independently known cancellation outputs; deliberately rotating the128-row scale index or moving the small group before cancellation must fail. Repeated scalar wrong-index diagnostics, invalid/zero routes and output canaries remain required. All95 identities, non-NaN bits and NaN positions/sign/payloads must match; changed-input/scales graph replay, cancellation negatives and compiled dispatch metadata must pass before timing. FP64 errors remain descriptive and cannot relax that bit gate. Host dispatch counters record eager submissions and capture-time calls, **not per-replay GPU execution counts**.

Timing retains the reviewed external-event graph code unchanged: M1/2/4/8, shared8/distinct routes, warm and256MiB pressure,16 AB/BA pairs plus four AA and empty controls in each group. Actual graph topology, retained event identity, output-sentinel overwrite and one read per completed replay remain required. Empty and four-launch controls stay raw. Captured elapsed time includes graph/event/device scheduling; pressure does not establish DRAM-cold traffic. There is no physical roofline, official288-expert routing, fleet exclusivity, full-model quality or speedup claim.

The source-reuse receipt proves19 unchanged helper/parent functions and byte-identical guardian/native/graph dependencies. The CLI bridge executes actual `parent.main`, `guardian.main/guard`, and `helper.main/run` using only owned CPU forks, mocked fleet/tensor work and synthetic comparison rows. A changed BLOCK_N plan rejects before GPU work while cleanup/final checks still run. These are contract tests, not native arithmetic or health evidence. The source/IR audit remains structurally incomplete for full lane/LDS-address equivalence, so the live bit gate is essential.

Source: `lib/bench/glm53-fp8-blockn-graph.py`, `lib/bench/fp8-blockn-wrapper/`. CPU commands:

```sh
python3 -B lib/bench/test-glm53-fp8-blockn-graph.py
python3 -B lib/bench/fp8-blockn-wrapper/test-parent-helper.py
python3 -B lib/bench/fp8-blockn-wrapper/source-reuse-audit.py --out /tmp/fresh-blockn-source-receipt.json
```

The last command requires a fresh output. Committed receipts are `lib/bench/results/glm53-fp8-blockn-draft-source.json` and `glm53-fp8-blockn-draft-qualification.json`. The independently reproduced offline feasibility receipt remains separate; it supports selection of this experiment, not its outcome.
