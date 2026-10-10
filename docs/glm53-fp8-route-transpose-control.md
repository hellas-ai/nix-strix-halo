# Route-axis transpose of original BLOCK_N2

The smallest candidate changes exactly two source integers: `route = tl.program_id(1)` becomes `(0)`, and the N tile uses `(1)` instead of `(0)`. Its matching launch adapter must turn the legacy `[N/2,routes]` grid into `[routes,N/2]`. BLOCK_N2, KG16, gather OFF, W4/S1, original route/output addresses, invalid/zero-route masks, the exact FN decoder, BF16 store, dot128 and ascending32-group accumulation remain unchanged. It adds no sort, scatter, route permutation or extra kernel.

An explicit gfx1151/wave32 offline compile succeeded with Torch initialization/selection forbidden and both Triton driver `active/default` properties trapped. Neither GPU initialization nor driver selection occurred. The actual target is N1024/K4096, compact scales and skipOFF. Complete TTIR, TTGIR and LLVM IR are identical after undoing only the two axis IDs and the debug source filename. The preceding dot/reduction/scale-order and ISA contracts also pass. Both compiled lanes use102VGPRs, compiler occupancy12, code10168 bytes, dynamic shared128 bytes, zero spills/private memory and matching static instruction counts. SGPR use is54 versus52; this allocation difference is not an observed bottleneck or a gain prediction.

The transpose preserves the logical workgroup/output-address bijection. Each route writes its original disjoint output row; permutation independence requires outputs not to alias read inputs. Native fixture outputs are separate. Source equality applies to the whole module, including FN/NaN behavior and scale diagnostics; the offline lowering proof covers only the declared specialization. Required native checks cover all other masks, strided scales and smaller K shapes. Complete normalized IR equality still does not substitute for actual native bit equality.

The rationale is to test launch scheduling as a separate variable after scale-gather, KG8 and BLOCK_N4 showed routing/cache-dependent behavior. No source evidence guarantees hardware workgroup order, improved cache locality or physical memory traffic. Workgroup count and useful weight numerator remain unchanged:512 groups and4MiB logical weights per route at N1024/K4096. The potential tradeoff is changing interleaving of route reads versus contiguous N tiles. Both the benefit and harm are unmeasured.

A later bounded component control should retain the existing95 original native comparisons and16 captured M1/2/4/8 shared/distinct warm/256MiB-pressure groups. It must prove both candidate program IDs and the actual transposed grid before timing, preserve returned shared128 metadata, exact non-NaN and NaN payload bits, fullN negatives/canaries, changed-input graph replay, retained event handles and raw AB/BA/AA/empty/four controls. Routing labels and all original logical pointers must survive the adapter. The parent remains deliberately UNSEALED; root owns any freeze and live run. There is no runtime/default change, hardware-order guarantee, model-quality, end-to-end or physical-roofline claim.

Sources are `lib/bench/experiments/glm53-fp8-route-transposed-kernel.py`, `glm53-fp8-route-transpose-contract.py`, `glm53-fp8-route-transpose-offline.py` and `audit-fp8-route-transpose-offline.py`. Saved unsealed CPU artifacts are `G/prefill/codex/fp8-route-transpose-offline-v1`; the committed local-read feasibility receipt is `lib/bench/results/glm53-fp8-route-transpose-offline-feasibility.json`.

Root independently replayed all seven source/IR mutation tests and reproduced the saved feasibility receipt byte for byte. A separate explicit CPU compile in `G/codex/fp8-route-transpose-offline-root-v1` also passed the complete IR contracts with GPU initialization and driver selection trapped. All six baseline/candidate TTIR, TTGIR and LLVM files match the author's compilation after normalizing only the reproduction directory; both lanes retain the same resource reports. The [root review](../lib/bench/results/glm53-fp8-route-transpose-offline-root-review-v1.json), SHA256 `02d52a0c69ba7af6c717a48c1adec1b650f2224e347c98c7dac353d6ea4a3c04`, binds the separate compile inventory and [root feasibility audit](../lib/bench/results/glm53-fp8-route-transpose-offline-root-feasibility-v1.json). This remains source/compile evidence with native equivalence and performance unmeasured.

```sh
python3 -B lib/bench/experiments/test-audit-fp8-route-transpose-offline.py
python3 -B lib/bench/experiments/audit-fp8-route-transpose-offline.py --artifacts /mnt/Home/src/nixos-config/artifacts/glm53-campaign/prefill/codex/fp8-route-transpose-offline-v1 --out /tmp/fresh-transpose-audit.json
```


The subsequent **unsealed source-only draft** is `lib/bench/glm53-fp8-route-transpose-graph.py` with `lib/bench/fp8-route-transpose-wrapper/`. Its parent has two deliberately invalid UNSEALED pins and refuses before touching the campaign lease or fleet. No bundle was frozen or sent to a host. Twenty CPU checks pass:16 helper/adaptor controls and4 actual parent→guardian→helper CLI controls using owned CPU forks, mocked fleet/tensors and explicitly fake comparison rows.

The adapter executes the actual retained native helper's nested launch. All16 positional arguments and W4/S1 survive unchanged; only the candidate's physical grid transposes. Actual source AST expressions for route/expert selection, activation row, N columns and both output-address paths execute in CPU correspondence tests, including128-row boundaries and first/last routes. An axis swap without the matching source changes writes different addresses and is rejected. Plan axis order/type, source arithmetic tampering, original mask/scale/cancellation negatives, fullN metadata128, sidecar freshness, native95 gates and early timing are checked. The source-reuse receipt proves21 unchanged boundary/lifecycle functions, byte-identical guardian/native/graph dependencies and only lane-report labels changed in the three numerical implementations/gates. Neither CPU mocks nor the source/IR result qualify native equality.

```sh
python3 -B lib/bench/test-glm53-fp8-route-transpose-graph.py
python3 -B lib/bench/fp8-route-transpose-wrapper/test-parent-helper.py
python3 -B lib/bench/fp8-route-transpose-wrapper/source-reuse-audit.py --out /tmp/fresh-transpose-source-review.json
```

Draft receipts are `lib/bench/results/glm53-fp8-route-transpose-draft-source.json` and `glm53-fp8-route-transpose-draft-qualification.json`. All previous frozen/completed artifacts and applied defaults remain unchanged; root owns any later bounded native run.
