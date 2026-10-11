The single native execution entrypoint is the
[corrected v2 replay](../glm53-kda-boundary-replay-v2-recipe/README.md).
This folder is its saved-data analyzer, not another execution controller.

# Saved captured KDA replay analysis

This is a CPU-only reader for the **completed** owned replay. The default prints
`LOCAL_SOURCE_ONLY_UNBOUND`; it does not open a lease, make a request, import a
native framework, load a library or create output. A root-observed terminal and
independent closure are mandatory for full numerical analysis. The proposed
completion binding remains null until root archives the actual run.

```sh
python3 -B analyze.py \
  --fixture /absolute/root-bound-fixture \
  --manifest-sha256 ACTUAL_MANIFEST_SHA \
  --run /absolute/completed-parent-run \
  --root-receipt /absolute/root-actual-receipt.json \
  --root-receipt-sha256 ACTUAL_ROOT_RECEIPT_SHA \
  --out /absolute/fresh-analysis.json
```

The root receipt schema is `GLM53_KDA_BOUNDARY_REPLAY_ROOT_ACTUAL_V1`. Its actual
fields are `actual_tool_session`, `actual_tool_exit`, `checks`, `bound_manifest`,
`parent_result`, `outer_result`, `independent_closure`, `actual_tool_terminal`
and `actual_tool_chunks`. References contain absolute `path` and `sha256`.
`run` and `fixture`, when included, must match the arguments. The terminal uses
the existing `{actual_tool_session, actual_exit_observation}` shape; the flat
historical tool terminal is also understood. Session, final chunk and exit zero
must agree; concatenated chunk output must equal the saved outer result.
No files alone imply completion. Missing, failed or corrupt receipts refuse full
analysis, leaving partial native bytes and failures untouched.

The independent closure preserves its actual `checks`, `actual_tool_session`,
`actual_exit_code` (or `actual_tool_exit`) and `evidence_file_sha256`. Every pinned
file is rehashed, including source manifest, all four raw files/reports, original
health records and cleanup receipts. The actual parent checks, outer retained EX
and zero cleanup, remote completion, unchanged four production identities,
untrimmed `42`/`stop` and seven integer zero load keys are checked. These are saved
claims, not a new process absence observation. The root's historical parent has
four idle-key checks; the reader separately checks the seven keys saved in the
authoritative load response.

Before numerical reads, the reader reuses the exact owned adapter `owned.py`
(SHA `579d98b25e519e1933a07a5b31db6f315f0122d16ae61d97dd5fb754b966fb26`),
its full `verify`, the checked fetch inventory and `validate_output`. This
rechecks private assets, 12 arithmetic pins, original completed capture,
trained checkpoint TP slices, provider/runtime file pins, original strict
reader and 104 lifecycle joins. All four rank reports and **92 snapshots/rank**
must match their semantic order, dtype, shape, byte extent and hashes:
137,822,208 bytes/rank; **551,288,832 bytes / 368 snapshots** overall.

The fresh output contains no tensor arrays. It records raw references/hashes and
recomputes:

- Whole/update convolution versus each other and captured convolution; final
  history versus the last three captured pre-convolution rows; repeat differences.
- Extend versus Generic, both versus saved CPU FP64 outputs/final states, both
  versus the original captured core for matched cases, and repeat differences.
- All ten predeclared cross-cohort contrasts in Extend, Generic and CPU FP64,
  including the two cloned state/operand swaps. Convolution/history effects stay
  separate from recurrence consuming captured post-convolution operands.
- Every output comparison over all 253 suffix positions, first bit/value
  divergence, finite-pair maximum/RMS/relative L2 errors, NaN/Inf/sign-zero
  observations and same-dtype representable-step distances. Cross-dtype bit and
  payload equivalence is unassessed, rather than treated as false or equal.

Error sums are independent CPU serial FP64 sums; their last bits need not equal
the producer's GPU reduction metrics. Every producer metric remains alongside
the recomputation, including losses. There is no tolerance-based numerical PASS.
Output is exclusive and must be outside the source/fixture/run trees. The JSON
has a fixed 128 MiB bound and explicitly encodes any overflowing aggregate as a
string rather than emitting nonstandard JSON infinity/NaN.

**Prefix states64/128/192 were not archived.** Their comparisons are explicitly
producer metrics, not independently recovered states. Raw final253 states are
available and independently compared. The original model's suffix final state
and other packed peer operands/states were not captured. The isolated replay
therefore cannot establish full packed execution equivalence or original final
state accuracy. Model-loaded trained-weight storage and model BLAS identity
remain `UNOBSERVED`; quality, adaptive-prefill law and causality remain unassessed.

Focused CPU controls:

```sh
python3 -B test-analysis.py
```

Seven groups cover hand-computed finite/nonfinite/signed-zero/cross-dtype metrics,
all253 positions and first divergence, raw hash/extent/dtype/shape corruption,
actual nested tool/chunk/health completion gates, unbound and protected-output
refusal, and semantic joins using the existing adapter's actual92-snapshot CPU
fixture. That last group stubs the numeric comparison only to exercise joins;
the numerical kernel is independently exercised by the hand-computed controls.
The actual `assess` entrypoint also checks all four producer identity selections
from the strict reader's `{schema,ranks}` wrapper. The initial saved v2 analysis
stopped before numerical reads because it looked up numeric rank keys at the
top level; the correction uses `identities['ranks'][str(rank)]`, matching the
unchanged strict capture reader. No native or frozen bytes changed.
The first complete numerical pass then exceeded the unchanged 128 MiB output
bound when pretty-printed. Publication now uses compact JSON without dropping
positions, producer metrics or losses; the same bound and exclusive-write guard
remain. The actual CLI CPU control re-parses its compact output and verifies
the unchanged limit. Those failed attempts created no numerical result file.
No actual native replay or numerical result is qualified by these tests.
