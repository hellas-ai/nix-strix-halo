Current root-owned execution is the
[corrected v2 replay](../glm53-kda-boundary-replay-v2-recipe/README.md).
This source folder is reused by v2. Its name does not designate an active v1
run; the failed original fixture and partial native receipt remain unchanged.

# Captured layer-0 KDA replay component, unbound

`component.py` is a source-only numerical component for the focused cache-boundary
capture. It creates no controller, network request, lease, service change or
native import. Its CLI only reports `LOCAL_SOURCE_ONLY_UNBOUND`. The execution
bindings in `plan.json` are all null. The completed capture, independent scheduler
identities, root terminal/closure packet, real trained parameter binding,
execution runtime/provider, private manifest and owned parent must be bound and
verified before the existing parent imports Torch or initializes HIP.

Reuse the reviewed single-host `kda-recompute-fixture-v1` parent/guardian listed
and hash-pinned in the plan. Their original files remain unchanged. A later root
adapter must replace their old 96558 runtime/helper/source bindings, fetch the
raw replay file, call `native_cases(...)`, and preserve their ownership, actual
EX lease, strict idle, unchanged four production identities, exact `42`/`stop`,
failure evidence and cleanup checks. The component is **not** a runnable bound
parent. The actual loaded HIP/Torch provider and loaded model parameters remain
unobserved here. A non-null declaration is not execution authority.

The API consumes the strict reader's complete rank data and actual capture plan,
the root-bound trained raw bytes, the actual h6 `TritonKDAKernel` and conv functions,
the existing progress/persistence and memory callbacks, an exclusive
`SnapshotWriter`, and one absolute deadline supplied by the owned helper. It
requires all captured lifecycle byte/address joins before cloning operands.
Default source inspection and tests do not read an unfinished capture.

For each TP shard, replay all 253 suffix rows with the original forget/beta bytes
and initial FP32 state. There are six fixed cohorts: cold, aligned cached, branch
cached and packed cached matched inputs/state; cold operands with packed state;
and packed operands with cold state. Each cohort runs Extend and Generic twice,
in opposite orders. The independent CPU FP64 direct delta recurrence runs once
per cohort. All native repeats, full 253 output positions, final states and
Generic state checkpoints at relative 64/128/192/253 are compared. Six matched
case pairs plus four cold/packed swap contrasts report first-repeat effects in
each arithmetic lane. No difference is converted to a tolerance-based PASS.

Convolution is a separate four-case, two-repeat comparison of the unchanged
whole `causal_conv1d_fn` and 253 sequential `causal_conv1d_update` calls against
the captured conv output. Both start from cloned captured pre-conv rows and
history. Final history is compared with the exact final three input rows.
The recurrent lanes use the captured **post-conv** QKV, so conv-path rounding
does not enter their Extend-versus-Generic comparison. Matched recurrent output
is also compared with captured pre-norm KDA core. Norm-gate and later normalized
projection arithmetic are outside this replay.

Every lane clones Q, K and V into independent storage: Extend writes output
into V. Gates, beta, state and history are independently cloned as well. Result
outputs and final states are cloned to CPU before later calls. State and history
use layer-strided private pools with addressed slot 1 and unaddressed canaries;
these new slots do not purport to reproduce physical model cache addresses.
The native chunk selector is observed without overriding it and restored in
`finally`. A single 253-token sequence is four 64-token chunks × 16 heads, so
both native intra fusion flags must be true. The actual captured peer metadata
is retained by the reader, but the other peers' operands/states are absent.
Consequently this isolated replay cannot attest the original packed launch
geometry, its strides or every source dispatch. It tests the captured values
with a declared local geometry.

The h6 arithmetic module hashes are explicit, as are the unchanged source
loader paths. All 12 pinned arithmetic module files are byte-identical and
AST-identical to the reviewed 96558 safe-gate runtime; this is source reuse,
not compiled code or native execution qualification. `reference.py` contains byte-extracted, AST-identical
`fp64_delta_step` and `reference_step` bodies from reviewed safe-gate-v4 helper
`ab4550dd…`; they use state `[V,K]`, Q/K L2 norm with epsilon `1e-6`, scale
`128**-.5`, trained safe gate lower bound `-5`, and raw sigmoid beta. The Generic
and Extend methods are called from the pinned installed code, not rewritten.
Intermediate chunk state `h` is separately identified and never labeled final
pool state. The final actual-model suffix state was not captured; final-state
comparisons concern replay lanes/reference only.

Actual checkpoint parameter source evidence covers all four TP shards of target
layer 0. The constructor uses `attn_tp_rank`: 16 of 64 A_log heads after the
loader's `(1,1,64,1)` view, and 2048 of 8192 dt_bias channels. Q/K/V conv tensors
are three distinct BF16 `[8192,1,4]` checkpoint keys, independently sliced by
2048 channels, cast to FP32 and concatenated Q/K/V into `[6144,4]`, bias absent.
Every source header, full small tensor, selected byte range and selected SHA is
recorded. Selected bytes total 57,408 per rank, 229,632 across four ranks. The
root must bind actual `attn_tp_rank == capture rank`, the matching checkpoint
and cloned parameters; this source evidence does not attest loaded model bytes.
There is no synthetic gate/weight fallback.

Bounds retain the existing 600-second helper / 630-second guardian / 660-second
parent envelope, without result-dependent extension. Each rank has 12 Extend,
3036 one-step Generic, eight whole-conv and 2024 one-step conv calls, six CPU
FP64 sequences and 12 observed Extend selectors. Allocated/reserved and their
peaks must all remain strictly below 1 GiB. A conservative incremental tensor
estimate is 128 MiB, excluding actual compiler/library/allocator behavior;
observed peaks and duration are unqualified until a root-owned run. Process
only one validated rank's capture at a time if all four shards share the helper.

Per rank, 92 full raw output/final-state/history snapshots total exactly
137,822,208 bytes, below a 256 MiB exclusive file bound. Each snapshot is fsynced
and added to the report before subsequent lanes; partial bytes and partial
inventory stay invalid on failure. FP64 outputs/final states are archived too.
Prefix-state error metrics are retained, but those intermediate arrays are not
archived. NaN position/payload/sign, infinities, signed zeros, raw hashes and all
finite-pair errors are reported, with no subtraction, timing or model-law claim.
`COMPLETE_DIAGNOSTIC_COLLECTION_WITHOUT_NUMERICAL_PASS` means fixed collection
completed, not arithmetic or quality equivalence.

```
python3 -B test-component.py
python3 -B component.py
```

The seven stdlib CPU groups compare exact reviewed reference ASTs, execute the
actual h6 Generic/Extend/chunk selector methods with callback stubs, exercise
independent Q/K/V mutation and observer restoration, verify all real checkpoint
slices and a wrong-slice negative, exercise the actual exclusive snapshot writer
including failure, and test unbound/deadline/memory refusal plus the actual conv
API keyword contract. No Torch/Triton/native code is imported or executed.

The first owned replay (root session72414) failed at the installed conv-update
validation prelude: `conv_state_indices` with `validate_data=True` also requires
`intermediate_state_indices`, even when no intermediate window is requested.
The source correction passes the same slot1 index as both arguments. It does
not disable validation or supply any intermediate window, accepted-token or tree
buffer. The installed kernel reads this extra index only under
`SAVE_INTERMEDIATE`, which remains false for this call. Frozen failed-v1 bytes
and receipts are unchanged; root must bind a fresh fixture for any later run.

`python3 -B test-api-fix.py` runs two targeted CPU groups against the exact
installed9ff arithmetic files. It reproduces the omission assertion, accepts
the actual corrected caller arguments, rejects wrong index shape/history stride,
and executes the full Python conv/Generic/Extend frontends with metadata and
launch callbacks. These controls check argument/flag forwarding, not GPU
arithmetic. All12 arithmetic pins, clones, canaries,92 raw records and
600/630/660-second bounds are unchanged. No new native execution is qualified.
