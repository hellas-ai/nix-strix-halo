# Captured gate/up replay and route-axis component

This is a prospective eager component for the exact observer package
`0wm0d9hfnj9fz6kkr3l18a6hir5h5z47`. It has not executed a numerical kernel.
The checked plan leaves capture, identity, actual scope readback, native
environment and four-rank baseline receipts unbound. The default entrypoint
refuses these inputs before importing Torch or Triton.

The source generator extracts the installed gate/up GEMV and FN decoder. The
candidate exchanges only the two program-ID axes. Reversing those two constants
must reproduce the entire baseline function AST; the decoder AST is identical.
Both calls retain M=1/4, N=1024, K=4096, top-K=8, BN=2, KG=16, skip-zero enabled,
four warps and one stage. The original route IDs, output rows and arithmetic
remain fixed.

Before a native run, the CPU reader requires the complete four-rank capture,
including all route, peer, dispatch, semantic and completion records. It extracts
48 selected packets per rank: layers 3/24/44, four DECODE steps and four cohorts.
The cohort labels allow the OMP fixture's mixed main/agent context lengths;
they do not imply equal peer depths. The separate checkpoint reconstruction
contract pins TP slicing, gate/up order, storage bytes, scales and package
provenance. Root must provide actual AITER/EPLB/offload scope evidence and native
interpreter/module identities. Source assumptions alone cannot satisfy that
readback gate.

For each packet, selected checkpoint bytes populate their **original expert
slots** in full `[288,1024,4096]` FP8 storage, with `[288,8,32]` FP32 scales.
Compact source row zero can therefore populate expert 256, never expert zero.
At most 32 active slots are populated for the current packet. Other slots may
retain earlier packet bytes, but are unreachable through the validated current
active IDs; the original skip-zero/negative-ID branch remains intact. Captured
FP8 A, logical scales with their original strides, IDs and weights are replayed
without requantizing BF16 inputs. Only one packet's operands are resident at a
time. The tensor allocation bound, including a 256 MiB conditioning buffer, is
1,481,113,856 bytes, below 2 GiB. This excludes compiler/runtime and other process
allocations; the native path also checks Torch's measured peak allocation.

The first stage runs all 48 baseline packets locally and requires their captured
BF16 C bytes to match exactly. Candidate mode additionally requires sealed PASS
baseline receipts for **all four ranks**, binding all 192 packet identities.
It repeats its local baseline checks, then checks all 48 candidate outputs before
timing. Any mismatch or missing rank prevents candidate timing. No numerical
PASS is assigned by the CPU schema fixtures.

After root binds and reviews the inputs, the component CLI is:

```sh
python -B component.py --plan /absolute/bound-plan.json --plan-sha256 SHA \
  --rank 0 --mode baseline --out /absolute/fresh-baseline-rank-0 --run
python -B component.py --plan /absolute/candidate-plan.json --plan-sha256 SHA \
  --rank 0 --mode candidate --out /absolute/fresh-candidate-rank-0 --run
```

Root must execute all ranks under its existing exclusive lease and owned-child
lifecycle, and assemble the hash-bound `baseline_all_ranks` manifest after all
four baseline reports pass. This folder supplies no fleet runner, lease or
restoration machinery. The 450-second in-process deadline is checked between
operations; an owned parent still needs a hard timeout and failure cleanup.

Timing retains eight ABBA quartets per packet and condition, four same-kernel AA
pairs, four empty event spans, every raw duration and every output comparison.
The two conditions are warm and writes to a 256 MiB buffer before the event span.
Those writes do not prove physical DRAM traffic or a cold cache. This eager
component cannot establish captured-graph, OMP, model-quality or roofline
equivalence. Every loss remains in the report.

The saved CPU receipt covers the actual complete writer/reader fixture,
192 packet extractions, original-slot mapping, output-address bijection and 18
refusal controls. It records no real Torch/Triton import or GPU execution. Recheck
locally with:

```sh
python -B test-component.py --out /absolute/fresh-cpu-receipt.json
```

`prepare.py` writes fresh generated kernel modules and an unbound plan using
exclusive creation. Existing generated files and historical producers are
preserved; preparation is not a binding or a runtime build.

Fresh v2 is an explicit source/runtime rebase for operands-v3 and the successful observer build receipt `57681128…`. It uses the v3 strict reader/template (24 source pins) and fresh checkpoint observer plan (same TP slice/storage transform). The native runner and both generated kernels remain byte-identical to v1; only dependency paths/hashes, runtime and the required build-receipt pin change. Capture plans, independent producer identities, root scope readback, native environment, all-rank baseline receipts and outputs remain unbound. No GPU run or native equality is claimed. Historical v1 evidence is preserved.
