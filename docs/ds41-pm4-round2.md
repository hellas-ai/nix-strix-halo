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

The four-arm run completed and restored GLM on all four hosts. Boot identities
remained unchanged. The [result](../lib/bench/results/ds41-pm4-round2-2026-10-15.json)
is **INCONCLUSIVE_NUMERICAL_CONTROL**, so PM4 remains off by default.

The 16K prompt used matching cold-prefill geometry in all four arms. These are
arithmetic means of the retained per-repeat rates, in tokens/s per request:

| Requests / sampling | Stock | PM4 requested | Change |
| --- | ---: | ---: | ---: |
| C1 greedy | 45.05 | 49.14 | +9.1% |
| C4 greedy | 21.98 | 21.33 | -2.9% |
| C1 T1/top-p .95 | 41.32 | 44.35 | +7.3% |
| C4 T1/top-p .95 | 18.62 | 19.55 | +5.0% |

The slow 16.64 tok/s PM4 C4 greedy repeat remains in the result. Excluding it
after seeing the data would overstate the gain. Different continuations and
DSpark acceptance lengths also contribute to timing; this experiment does not
isolate submission overhead.

The first PM4 arm's 5K prompt overlapped SGLang's automatic startup chat. That
changed its cold-prefill chunks and cached state; all its 5K results are excluded
from a matched comparison. A successful HTTP readiness response alone is not a
sufficient startup barrier. Future runs must wait for the automatic warmup to
finish before resetting or warming the measured prompts.

Even with matching 16K chunks, stock/stock greedy C1 continuations diverged after
30 common tokens, with maximum common-prefix logprob delta 0.3451. PM4/PM4
diverged after 14, delta 0.2884. Stock/PM4 shared only six initial tokens in the
first comparison. Comparing these different-length shared prefixes cannot qualify
the entire continuation or attribute the difference to PM4. Server random seeds
also differed between starts and are recorded. A prospective fixed-prefix
comparison with repeatable controls is needed before promotion; the predeclared
gate has not been relaxed to accommodate these observations.

Historical bit-identical evidence applied to the 8.1%- and 98.3%-retained PM4
variants, not PM4 versus stock HIP. This run verifies the requested flag and
mapped HIP/HSA pair, but does not independently measure retained submission
coverage. The packaged gateway builds, while live Mooncake/gRPC compatibility
remains untested.

Raw responses, token counts, journals, source seal, service receipts and the
experiment controller are in `artifacts/perf-round2/pm4-abba-20261015-v5/`.
The result supports retaining a usable opt-in package and doing a stronger
numerical comparison next; it does not support changing the deployed default.
