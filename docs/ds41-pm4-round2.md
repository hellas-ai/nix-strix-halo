DS4 retained-PM4 integration, 2026-10-15
=====================================

This branch starts at the fleet's DS4 pin, `9a55d701`, and imports the retained-PM4
packages from `65ce8a9c` and `eb89e2ed`. `DS41_PM4=1` loads the packaged HIP/HSA
pair before Torch. The default remains `0` pending current model measurements.
The SGLang runtime and ordinary DSpark profile are unchanged.

`ds41-node.override { modelSnapshotUuid = "..."; }` pins the storage snapshot
at build time. Its default retains the original September snapshot. The October
fleet uses `3a8e9583-55bb-400d-b2d8-e0eda67d36f3`; the DS4 model manifest, config,
index, revision, size and per-file checks remain unchanged. No storage check is
disabled. Both the native experiment wrapper and the fleet gateway wrapper
build with the October storage pin, and read-only preflight passes on all four
nodes.

Validation so far:

- Launcher checks pass, including missing PM4 environment, invalid flag,
  opt-in propagation and preservation of an existing Python path.
- All ten storage/DSpark CPU checks pass.
- The built runtime imports Torch without initializing a GPU and maps exactly
  the intended single HIP/HSA pair when PM4 is enabled.
- The ordinary package, native experiment wrapper, and gateway worker build.

The matched experiment uses the fleet's adaptive DSpark profile and 1M/2M
context/token capacity, with external Mooncake absent from both timing arms.
Its sequence is off/on/on/off, code5k/code16k, temperature0 and temperature1
with top-p.95, C1/C4, one warmup and three timed repeats per cell. Rates use
actual streamed completion-token counts over the interval common to every
request; SSE events are not treated as individual tokens. Greedy logprobs are
retained separately from timing-only repeats.

The experiment holds `nixos-config/artifacts/glm53-campaign/cluster.lock`,
records boot IDs and service/runtime identities, uses temporary units on a
private forwarded port, and restores `glm53-serve` after stopping those units.
Initial attempts produced no timing evidence: SSH user/multiplexing setup,
the stale snapshot pin, and a missing transient-unit memory-lock limit were
corrected before collecting measurements. Their failed receipts are retained.

Artifacts and the experiment controller are in `artifacts/perf-round2/` in this
worktree. No new throughput or model-quality claim has been established yet.
