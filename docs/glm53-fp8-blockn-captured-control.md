# Original BLOCK_N2 versus BLOCK_N4 captured component control

The completed gfx1151 component run passes all 95 direct comparisons, graph-support checks and production-health checks. **BLOCK_N4 is not an unconditional upgrade:** shared-expert M4/M8 cases improve in all 16 warm and pressure pairs, while distinct M2/M4 cases regress. Distinct M8 warm is mixed 8/16 and its −0.340µs paired median is small relative to the recorded AA drift. Keep BLOCK_N2 as the default; routing/cache-specific selection remains an experiment with unmeasured selection cost and full-model route frequencies.

The actual captured intervals for shared M4 warm are 514.982→396.447µs (paired median −118.397µs), and shared M8 warm 1068.684→870.371µs (paired −200.974µs). The table reports **candidate minus baseline paired medians**, preserving the distinction from subtracting the two separate lane medians.

| Rows | Routing | Warm paired delta, µs | Pressure paired delta, µs | Candidate faster pairs, warm / pressure |
|---|---|---:|---:|---:|
| 1 | distinct8 | −12.699 | +16.059 | 16/16 / 0/16 |
| 1 | shared8 | −14.299 | +26.680 | 16/16 / 0/16 |
| 2 | distinct16 | +24.439 | +18.859 | 2/16 / 2/16 |
| 2 | shared8 | −41.279 | −0.080 | 16/16 / 8/16 |
| 4 | distinct32 | +36.199 | +40.698 | 1/16 / 2/16 |
| 4 | shared8 | −118.397 | −61.338 | 16/16 / 16/16 |
| 8 | distinct64 | −0.340 | +8.820 | 8/16 / 5/16 |
| 8 | shared8 | −200.974 | −171.055 | 16/16 / 16/16 |

The archive keeps every raw AB/BA pair, AA pair, empty interval, first replay, pre-capture interval and four-launch control. AA controls occur after the comparison pairs and do not remove drift. For distinct M8 warm, AA second-minus-first ranges +2.440…+28.239µs (median +14.560µs); no numerical noise threshold converts this into a speedup PASS. Captured elapsed includes graph/event/device scheduling. No control subtraction, pure busy-time, physical DRAM, roofline, static-occupancy cause, fleet exclusivity, full-model quality or end-to-end speedup is assigned. The 256MiB pressure lane does not prove DRAM-cold traffic.

All 95 identities match exactly in non-NaN bits and NaN positions/sign/payload; 2,043 compared NaN outputs have zero payload differences. Four finite full N1024/K4096 M4/M8 shared/distinct controls include canaries, invalid/zero routes, independently known cancellation outputs, four wrong 128-row-scale-index rejections, four additional group-order rejections and 24 repeated scalar wrong-index rejections. The three earlier cancellation negatives also remain required. FP64 reference errors are descriptive, not a tolerance-based substitute for lane equality. Both actual lanes retain gather OFF and KG16. Saved native JIT receipts verify candidate BLOCK_N4 grids and returned fullN shared-memory metadata 256 versus baseline 128 bytes before timing. The recorded call counts are host eager/capture-time submissions, not per-replay GPU execution counts.

The local-only archive independently verifies 139 completed saved files, three exact 21-file source copies, 25 launch pins, 32 graph topologies, 16 timing groups, 124 ordered progress records with all 18 added direct stages complete before timing, 19 local owner/cleanup pairs and zero remote descendants. Four service PID/birth/boot/drop-in maps remain unchanged, strict seven-key idle passes and the final untrimmed response is exactly 42 with finish_reason stop. Torch peak allocation 537,757,696 bytes and reservation 564,133,888 bytes are below 1GiB; accounting excludes production and driver residency. No service change occurred in this component arm.

Frozen manifest: e5847d6f71d858747a361aef90d31d93ff3c6e2f5b657d9787b2a4d3b35345a4. GPU report: dc3a139eecbce4bee2831a093b08026b0f95da3124f641c3431b9a5989019b1f. Root final receipt: 4457b28960f055eb9edc3c7badd1b483676e6de736b6a44a51b7e19b80cccfee. The separate VK saved-byte receipt is bound by SHA a87ec678478231e949ed87f8e06e1b97851af122569604857511b6106ee85c2c. The archived report is `lib/bench/results/glm53-fp8-blockn-captured-actual-gpu-v1.json`; its source assessor is `lib/bench/fp8-blockn-wrapper/archive-saved-run.py`. Thirteen mutation/reproduction tests reject fake/CPU provenance, missing or repeated identities, weakened bit/negative controls, wrong candidate grids/shared metadata, stale graphs, lost pairs, premature timing, unsealed source files, wrong native exec, failed health and overwritten outputs.

The preceding source-only draft passed 19 CPU checks; root later sealed the separate 21-source bundle and ran 51 frozen CPU tests before the bounded native arm. Repository parent draft pins remain deliberately UNSEALED; no applied patch/default is changed by the fixture or archive. Completed/frozen evidence remains unchanged. The following source design describes what the actual run qualified at component scope.

The candidate uses the same pinned original per-route FP8 kernel as the baseline, with gather OFF and KG16 in both lanes. Its launch adapter changes positional argument13 from BLOCK_N2 to4 and changes the N grid from N/2 toN/4. Pointer arguments, activation-scale strides, route masks,128-element dots, ascending scale/group accumulation, BF16 store and W4/S1 stay the same. The CPU tests extract and execute the actual frozen native helper's nested launch function, so its legacy hardcoded BLOCK_N2 cannot silently survive in the candidate. Returned compiled-kernel metadata supplies shared memory through the stock Triton/AMD launcher; full N1024/K4096 submissions must report128 bytes for2 and256 bytes for4. No fixed128-byte allocation is imposed by this adapter.

The native gate retains all91 previous comparisons and adds four untimed M4/M8 shared/distinct N1024/K4096 cases. These use power-of-two expert and128-row scales with independently known cancellation outputs; deliberately rotating the128-row scale index or moving the small group before cancellation must fail. Repeated scalar wrong-index diagnostics, invalid/zero routes and output canaries remain required. All 95 identities, non-NaN bits and NaN positions/sign/payloads must match; changed-input/scales graph replay, cancellation negatives and compiled dispatch metadata must pass before timing. FP64 errors remain descriptive and cannot relax that bit gate. Host dispatch counters record eager submissions and capture-time calls, **not per-replay GPU execution counts**.

Timing retains the reviewed external-event graph code unchanged: M1/2/4/8, shared8/distinct routes, warm and256MiB pressure,16 AB/BA pairs plus four AA and empty controls in each group. Actual graph topology, retained event identity, output-sentinel overwrite and one read per completed replay remain required. Empty and four-launch controls stay raw. Captured elapsed time includes graph/event/device scheduling; pressure does not establish DRAM-cold traffic. There is no physical roofline, official288-expert routing, fleet exclusivity, full-model quality or speedup claim.

The source-reuse receipt proves19 unchanged helper/parent functions and byte-identical guardian/native/graph dependencies. The CLI bridge executes actual `parent.main`, `guardian.main/guard`, and `helper.main/run` using only owned CPU forks, mocked fleet/tensor work and synthetic comparison rows. A changed BLOCK_N plan rejects before GPU work while cleanup/final checks still run. These are contract tests, not native arithmetic or health evidence. The source/IR audit remains structurally incomplete for full lane/LDS-address equivalence, so the live bit gate is essential.

Source: `lib/bench/glm53-fp8-blockn-graph.py`, `lib/bench/fp8-blockn-wrapper/`. CPU commands:

```sh
python3 -B lib/bench/test-glm53-fp8-blockn-graph.py
python3 -B lib/bench/fp8-blockn-wrapper/test-parent-helper.py
python3 -B lib/bench/fp8-blockn-wrapper/source-reuse-audit.py --out /tmp/fresh-blockn-source-receipt.json
```

The last command requires a fresh output. Committed receipts are `lib/bench/results/glm53-fp8-blockn-draft-source.json` and `glm53-fp8-blockn-draft-qualification.json`. The independently reproduced offline feasibility receipt remains separate; it supports selection of this experiment, not its outcome.

Root independently replayed all13 archive mutation tests and reproduced the saved archive byte-for-byte after source review. The [root final audit](../lib/bench/results/glm53-fp8-blockn-root-final-v1.json) and [root frozen CPU receipt](../lib/bench/results/glm53-fp8-blockn-root-frozen-cpu-v1.json) remain separate evidence. The [saved ISA demand audit](../lib/bench/results/glm53-fp8-blockn-static-demand-root-v1.json) also reproduces byte-for-byte under root review: wider tiles reduce some normalized static activation/conversion/reduction work while increasing VGPR102→127 and lowering compiler occupancy12→10. Software FN conversion, cross-lane/LDS reductions and32 ordered accumulator updates are work omitted by a useful-weight bandwidth-only bound. These static observations do not assign the measured regression to a particular stall or physical traffic cause.
