This is an **unexecuted standalone calibration proposal**, not a model package
or rebase. The earlier ixij phase hooks in commit4eb6c33c remain unchanged.
No library was loaded, generated code executed, GPU selected, fleet queried,
lease acquired, bundle frozen or source package changed by this preparation.

The exact archived HIP helper compiled offline with SDK53gwy's pinned wrapper,
for gfx1151. `offline-compile.json` is the byte-identical compiler receipt:
source/compiler/333 actual header dependencies, command lines, ELF20,184B,
exports/dynamic dependencies and logs are pinned. The ELF is at
G/codex/phase-clock-offline-build-v1/phase-clock.so, SHA
8aa9d28ce32b0d764512ec0db8ca7ef60f7b7b00b895ebcb719b095b11347d55.
`elf-inspection.json` binds the separately extracted device object and static
metadata: targetgfx1151, VGPR3, SGPR34, zero fixed LDS/scratch/spills, wave32.
Enabled code contains a realtime-counter message and one64-bit store; the
disabled path still loads the control word and branches. No time, occupancy,
memory traffic or event semantics can be inferred from these static facts.

The new component reuses the original PhaseClock Python manager unchanged and
the successful BF16 prefill fixture's native initialization/progress/memory and
captured-event API/linear-chain validation. Parent/guardian lifetime, gated
owned execution, subreaper, PID birth, WNOWAIT cleanup, inherited exclusive
lease and independent final production checks stay unchanged. Only source and
inventory bindings,90/120/150s bounds and exact42+stop health acceptance differ.
`parent-arm.py` intentionally has unbound helper/plan hashes: it refuses before
fleet work. Root must review, prepare/freeze/bind the fresh source and own any
execution. Old frozen fixtures and measurements stay immutable.

There are12 graph controls: empty and a tiny fixed integer-add payload, each
with0/2/128/512/2048/4096 marker nodes. Actual external start/end event identity
and a linear event→kernels→event chain must match the exact captured node count.
Stamps/events use the actual Torch capture stream. Replay/select/snapshot use
the actual current forward/replay stream. The disabled/enabled lanes use the
same retained graph. A separate zero-marker graph is the trace-disabled lane.

For each control,8 repetitions alternate three-mode order forward/reverse,
retaining288 raw records. Zero-marker requested flag modes are explicitly
NOT_APPLICABLE (no transport), not fabricated enabled measurements. Records keep:

- Captured external-event graph span: marker launches/write effects plus graph
  and event scheduling remain.
- Outer event span around select(clear/H2D), graph replay and snapshot(reset/D2H)
  when enabled. Disabled lanes exclude transport. No assumed cost is subtracted.
- Host enqueue span, completed-event/read-before-reuse proof, finite strictly
  increasing wall-clock endpoints and unused-endpoint zeros.

Every payload replay overwrites a fresh output sentinel; exact integer output,
input bits, output pointer and guard canaries must survive all three modes.
Control-zero4096-marker replay must leave all ring endpoints zero. A four-slot
backpressure control withholds **host query visibility**, not GPU progress:
all four frames are retained, the fifth sample is refused, actual underlying
completion is queried, then all slots are drained. This tests publication and
reuse under deliberate delayed polling; natural GPU backpressure is unassessed.
The manager's sample/drop records remain preserved, not silently discarded.

The helper ELF needs libamdhip64.so.7. On execution, before/after loaded mappings
must contain exactly the same one pinned Torch HIP ELF. `dladdr` must resolve29
helper launch/copy/register, Torch capture/event, and graph-inspection APIs to
that exact realpath/hash/base. A different/duplicate HIP runtime is refused.
This is a dependency/API identity check, not retained-PM4 replay proof; the
experiment remains a standalone HIP graph control with PM4 backend unassessed.
The original successful fixture's API/header hashes remain mandatory.

Known explicit storage is256KiB device+pinned timestamps,24B selector storage
and17KiB integer tensors. Graph/event/driver allocations are not inferred;
existing actual Torch peak allocated/reserved limits remain below1GiB.
One full control is bounded to90s, guardian120s and parent SSH150s; each
completion poll has its own5s cap within the outer bound. No services, model
requests (apart from reused parent health42), NIC/PFC settings, GPU counters,
activity callbacks, ioctls or resets are introduced. Whole-model OFF/ON timing
and independent numerical qualification remain required after native calibration.

Local checks (safe, no native load):

```
python3 -B lib/bench/experiments/glm53-phase-clock-calibration-v1/component.py
python3 -B lib/bench/experiments/glm53-phase-clock-calibration-v1/test_source.py
```

Root-only prospective preparation, after source review, is `component.py prepare
--out FRESH_PATH`. It copies the fixed helper ELF/receipt and original modules,
writes a source-bound plan/CPU result, and leaves the bundle unsealed. Root owns
binding the parent hashes/manifest, copying exact Nix dependencies if needed,
the inherited EX lease and actual GPU invocation. This preparation has not been
called by the agent.
