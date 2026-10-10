This is the unexecuted v2 standalone calibration proposal. It preserves commit
68efddf6 and the prepared phase-clock-calibration-fixture-v1. The prospective
path is G/codex/phase-clock-calibration-fixture-v2; plan and bundle schemas are
GLM53_PHASE_CLOCK_CALIBRATION_PLAN_V2 and
GLM53_PHASE_CLOCK_CALIBRATION_BUNDLE_V2. Parent helper/plan pins remain unbound,
so this source cannot launch a fleet arm. No preparation or freeze was performed.

The native source/ELF, original PhaseClock manager, captured-event inspector,
initialization/progress helpers and ownership/restoration machinery are reused.
The parent changes only its bundle path and bundle schema from v1; the guardian
is byte identical. The existing offline ELF is
8aa9d28ce32b0d764512ec0db8ca7ef60f7b7b00b895ebcb719b095b11347d55,
with compiler receipt
832abc3dbc8ae309e2d903fc54064f450addf61c1b5644a374d079c953c11426.
The v1 README describes the unchanged runtime identity, memory and lifetime
requirements. The 90/120/150-second limits remain unchanged.

The tiny integer payload now follows an even central marker. Its following odd
marker closes that same published pair. A zero-marker payload graph remains a
separate control. Each validated captured topology is saved immediately, before
instantiation; successful instantiation is saved separately. Earlier captures
survive a later capture/instantiate failure. Failure records carry one of the
fixed INITIALIZE/CAPTURE/TIMING/CONTROL/COVERAGE/FINALIZE stage names and bounded
numeric/mode context.

Every enabled chain must satisfy the predeclared empirical guard:

- Chain duration must be at most the HIP-event interval plus
  max(1 microsecond, two reported RTC ticks).
- At 512 or more markers, chain/event duration ratio must also be in [0.8,1.05].

All 80 timed enabled chains require containment; 48 also require the ratio gate.
The four queued backpressure replays each retain a distinct replay-only event
pair and must satisfy both gates. Raw durations, ratios, allowances and rejected
records are retained. Final COMPLETE requires all 84 enabled-chain assessments,
not just monotonic ticks or completed publication. The explicit assessment is
PASS_EMPIRICAL_PREDECLARED_GUARDS; physical clock precision remains UNASSESSED.
The unchanged manager's COMPLETE sample-part status attests publication only.
No event, launch, copy or empty-chain duration is subtracted.

There are still 12 controls and 288 balanced raw timing records. Disabled and
enabled measurements share a retained graph; trace-disabled uses the separate
zero-marker graph. Existing output freshness, input bits, pointers, canaries,
control-zero writes, four-slot retention and fifth-slot refusal remain required.
Markers launch on every replay irrespective of sampling cadence. No model,
retained-PM4, physical busy-time or DRAM conclusion follows from calibration.

CPU checks use actual Timer.submit with 1,000-times high/low rates, actual Timer
capture with stubbed graph operations for all six payload positions, and actual
incremental topology publication with a later mocked instantiate failure. No
Torch import, HIP/library load, GPU selection, network, lease or service action:

```
python3 -B lib/bench/experiments/glm53-phase-clock-calibration-v2/test_source.py
python3 -B lib/bench/experiments/glm53-phase-clock-calibration-v2/component.py
```

Root owns any later preparation, immutable binding, native execution and
whole-model disabled/enabled perturbation measurement. Native clock and event
semantics are unqualified until that execution completes.
