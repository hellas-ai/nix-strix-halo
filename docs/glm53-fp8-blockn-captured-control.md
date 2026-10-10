# Original BLOCK_N2 versus BLOCK_N4 captured component control

The independently reviewed private bundle completed as `codex-fp8-blockn-graph-v1`: all95 native comparisons passed exactly, captured events were supported, and all four production PID/birth/boot/drop-in identities stayed unchanged. BLOCK_N4 benefits repeated shared experts but regresses distinct-expert M2/M4; it is not an unconditional upgrade. The repository parent remains an unsealed source template; root sealed only the helper and plan pins in the private bundle after19 source and51 frozen CPU checks.

The [root saved-byte audit](../lib/bench/results/glm53-fp8-blockn-root-final-v1.json), SHA256 `4457b28960f055eb9edc3c7badd1b483676e6de736b6a44a51b7e19b80cccfee`, verifies139 run files, three exact21-source fixture copies,25 launch pins, all95 identities and2043 NaN outputs with zero payload/sign differences. Full-size cancellation, scale-row/group-order negatives, repeated wrong-index controls, output canaries and masks passed before timing. Returned full-size compiled shared-memory metadata was128/256 bytes. All32 graphs,16 timing groups and124 progress records passed; peak allocation/reservation was537757696/564133888 bytes. Nineteen local cleanup pairs and remote cleanup reported zero descendants; exact untrimmed42 with stop and final seven-counter idle passed.

Raw median elapsed microseconds below retain all16 AB/BA pairs. AA drift and empty controls are archived and were not subtracted.

| Rows | Expert routes | Warm BN2 → BN4 | Pressure BN2 → BN4 |
| --- | --- | ---: | ---: |
| 1 | distinct | 167.195 → 155.054 | 188.674 → 204.133 |
| 1 | shared | 166.895 → 153.415 | 183.533 → 210.633 |
| 2 | distinct | 341.629 → 364.228 | 342.768 → 361.387 |
| 2 | shared | 279.670 → 238.812 | 319.369 → 320.910 |
| 4 | distinct | 661.557 → 697.177 | 660.458 → 699.756 |
| 4 | shared | 514.982 → 396.447 | 562.221 → 500.923 |
| 8 | distinct | 1295.016 → 1294.976 | 1293.737 → 1304.556 |
| 8 | shared | 1068.684 → 870.371 | 1104.403 → 930.709 |

Shared M4/M8 improved in all16 pairs in both cache modes. Distinct M4 regressed in15/16 warm and14/16 pressure pairs. Distinct M8 warm split8/16 with paired median−0.340µs inside observed AA drift; it establishes no gain. The M1 shared/distinct cases have the same expert geometry. The separate [saved ISA demand audit](../lib/bench/results/glm53-fp8-blockn-static-demand-root-v1.json) reproduces byte-for-byte under root review: wider tiles reduce some normalized static activation/conversion/reduction work while increasing VGPR102→127 and lowering compiler occupancy12→10. These static tradeoffs do not assign the measured regression to a particular stall or traffic cause.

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

The last command requires a fresh output. Original draft receipts are `lib/bench/results/glm53-fp8-blockn-draft-source.json` and `glm53-fp8-blockn-draft-qualification.json`; the root frozen CPU and complete-source review receipts are retained separately. These component results leave full-model quality, official288-expert routing, physical roofline and retained PM4 replay unassessed.
