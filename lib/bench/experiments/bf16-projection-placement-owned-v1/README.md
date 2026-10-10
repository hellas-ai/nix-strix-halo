# Unbound owned BF16 projection placement adaptation

This fresh source folder adapts the reviewed BF16 layout parent, guardian and
outer supervisor. Original layout files, completed fixtures and placement-v1
remain unchanged. No bundle has been prepared, frozen, staged or run.

`projection.py` is placement-v1 with only a raw-row callback and preservation
of the startup/current/final memory dictionary. Its numerical operation,
weights, original layout, inputs, selected rows and 32-call order are unchanged.
Every selected full BF16 row is saved in exclusive `rows.bin` before the next
call. There are 48 rows × 6416 × 2 bytes = 615,936 bytes, with contiguous offsets,
whole-row and Q/K/V/QKV hashes. This permits later CPU comparison with the
actual saved cold/seed QKV samples; the outer validator recomputes all
within-call, between-shape and repeat comparisons from those bytes. Differences
are retained without a tolerance-based numerical PASS. The binary is fsynced
before the row callback returns; its offsets/hashes and the call record are
then atomically checkpointed before memory checks or any following call.

**Other GEMM rows repeat the same captured input row.** The original complete
temporal GEMM input is not reconstructed. All four rank weight shards run
serially on strix-3, not as a distributed model. Raw checkpoint BF16 weight
bits are checked before and after the calls. Model-loaded weights, BLAS
solution identifiers and model cause remain UNOBSERVED/UNASSIGNED.

The guardian keeps its original 600s fixture/630s total/635s launch-wait bounds;
parent SSH remains 660s. The original outer keeps 720s closure-copy and 2100s
parent bounds, the actual same-open exclusive lease, exec-gated owned children,
exact cleanup, four production identities/drop-ins, untrimmed `42` + `stop` and seven
integer-zero idle checks. No service change or restart is added. All ownership,
signalling, cleanup, snapshot, idle and chat function bodies are unchanged.
Parent changes are only frozen inventory/binding verification, nested data
copying and inclusion of `rows.bin` in the existing evidence fetch. Guardian
changes are only an unbound runtime and refusal before IO. Outer changes are
source bindings/labels and the numerical report validator.

The explicit tensor payload remains 77,758,464 bytes. Actual allocated and
reserved Torch memory, including measured peaks, must each stay below 1GiB.
BLAS allocations outside the Torch allocator are not independently measured.
No timing graph, pressure buffer, profiler, hardware counter or new library
loading code is added. `remote-helper.py` uses only the existing native
initializer/progress/memory helpers. `/proc/self/maps` yields a narrow loaded
HIP/hipBLAS/rocBLAS path+hash inventory after Torch initialization/calls; the
expected HIP image must be the sole matching HIP image. This is an image
identity check, not BLAS solution or actual model identity.

The historical source evidence
`G/codex/moe-observer-build-v2/native-environment.json` has SHA
`eab1625f33e11f4edf55825b21f6c7346e97509c4293877ff76889feb2cb70e0`.
Its four-host resolution receipt has SHA
`bd0cf476172dcbea3ce93c78bd600c78acca87e347f713a813b1d1d785b3eae8`.
It identifies Python wj1…3.13.15 and Torch/triton in the 78y… wheel. The ixij
BF16 runtime wrapper references those same provider paths. This is source
compatibility with a prior observed resolution, not a new loaded-process proof.
The future native process must verify interpreter/module paths and hashes,
actual gfx1151, and the root-bound HIP image. Actual model-loaded weights and
chosen BLAS algorithm are not attested by those checks.

Root's binding steps, after source review, are explicit:

1. Choose/review the execution runtime and its `sglang-python` wrapper; fill
   `plan.runtime`, parent/guardian/outer `RUNTIME`, and the two provider binding
   references. The environment binding points to the unchanged
   `provider-evidence.json`; the HIP binding is an exact real file path+SHA.
2. Use a fresh private source bundle containing the 12 `FROZEN_FILES`, with
   `plan-unbound.json` renamed/bound to `plan.json`, and a new `cpu.json` whose
   status is `CPU_SOURCE_PROVIDER_AND_PLACEMENT_PASS`. Fill parent BUNDLE,
   HELPER_SHA/PLAN_SHA. Its manifest schema is
   `GLM53_BF16_PROJECTION_PLACEMENT_BUNDLE_V1`; all file hashes, parent hash and
   guardian hash are checked. The original `projection-cpu.json` stays intact.
   Obtain the bound CPU status from the actual helper's `cpu --plan plan.json`
   entrypoint under the chosen wrapper; the source-only receipt here is not a
   substitute for that binding check. The executable helper hash and every
   module hash must be refreshed after any intentional source substitution.
3. Bind the outer LANES fixture/manifest/parent hashes and fresh labels. It
   refuses before opening a lease while any of those values or runtime is None.
   The parent refuses before IO/lease; guardian refuses before IO; helper
   refuses before output/native imports. No parent PID or fleet identity is
   predicted here. Root owns the actual initial snapshot, lease and execution.

`test-adaptation.py` provides focused stdlib controls against actual adapter
entrypoints, unchanged lifecycle ASTs, historical provider source compatibility,
durable bounded row writing and the actual 32-call source body with recording
CPU tensors. These tests do not perform a GEMM or native numerical comparison.
Provider/lifecycle binding, native collection and model quality remain pending.

Run the nine focused checks with the pinned stdlib interpreter:

```sh
/nix/store/wj1f56qky4pmjc7l0r6b6l7whnnw7hp6-python3-3.13.15/bin/python3.13 -B lib/bench/experiments/bf16-projection-placement-owned-v1/test-adaptation.py
```

The byte tensors deliberately return differing output rows; the producer and
validator must preserve those differences. The tests cover the actual CPU
provider binding verifier, exclusive output/symlink refusal, wrong call/row/
hash/provider/memory records, and a memory failure immediately after the first
raw snapshot. Torch/Triton imports are trapped; the inherited ctypes imports
receive a library-load-refusing stub. No GEMM or native numerical comparison
is performed. `source-cpu.json` binds these checks and unchanged source copies.
