This is an unexecuted REPORT_ONLY source draft. The frozen v2 calibration and
its failed 1-microsecond containment assessment remain unchanged. The prospective
path is G/codex/phase-clock-rate-diagnostic-fixture-v1, with versioned
GLM53_PHASE_CLOCK_RATE_DIAGNOSTIC_PLAN_V1/BUNDLE_V1 schemas. Parent helper/plan
hashes remain unbound; no preparation, freeze or native execution occurred.

The exact v2 native helper, ring, captured external events, payload placement,
single-HIP-ELF API identity, inspector, canaries and publication controls remain.
Guardian bytes and owned/lease/restoration functions are unchanged. Parent changes
only its path/schema bindings and report interpretation text. Existing
90/120/150-second and memory limits remain. It requires neither new native code
nor a native build. Default execution is local source/CPU inspection.

Fixed marker counts are 2/512/2048/4096. Each of empty and payload cohorts has four
repetitions; count and three-mode order alternate forward/reverse. Repetition 0
finishes all counts before repetition 1, and both finish before 2/3. A zero-marker
graph per payload is captured only as the trace-disabled control. This gives ten
captured graphs, eight timing groups and 96 raw timing records: 32 enabled samples
plus four separately timed backpressure samples and one explicit busy-slot drop.
The source-implied publication inventory is 1,096 parts and 1,133 clock records.

The unchanged v2 queried-rate policy is evaluated and retained for every enabled
sample. Disagreements are observations; they do not abort collection. Missing,
reversed or stale endpoints, incomplete events, invalid topology, changed output
or pointers, canary damage, wrong runtime, slot reuse and incomplete coverage still
abort. Raw ticks, queried rate, event spans, ratios, allowances, disagreement
status and publication records are preserved. No rate is substituted into raw
records, and no event or empty-control time is subtracted.

The affine model is graph_us = intercept_us + slope_us_per_RTC_tick * tick_delta.
Training is declared before execution: empty payload, counts 2/512/2048,
repetitions 0/1 (six observations). All four empty 4096-marker observations are
held out, as are six later empty observations and all sixteen payload observations.
The later empty six-point fit reports coefficient changes relative to training.
Predictions and residuals are diagnostic model outputs, not corrected timestamps,
physical clock drift proof or a new calibration acceptance rule. No observation
is removed and no repetition or cohort changes based on its result.

Terminal success means PHASE_CLOCK_RATE_DIAGNOSTIC_RECORDED. Calibration remains
NOT_QUALIFIED_REPORT_ONLY; physical clock precision, model quality, retained PM4
and physical busy/DRAM remain UNASSESSED. The unchanged manager's COMPLETE parts
mean completed publication only. Structural failures retain stage/topology/raw
evidence and remain INCOMPLETE under the original owned cleanup lifecycle.

`v2-saved-rate-evidence.json` binds the original failed result and local primary
source chain. HIP's rate comes from cached HSA agent/driver nominal frequency;
HIP event profiling timestamps use GPU-to-system clock translation. The loaded
HIP header documents approximately 1-microsecond event resolution. A retrospective
fit of the 24 earlier v2 chains gives an effective 99,995.41 kHz and 4.74493 us
intercept, predicting the excluded failed 2048 span within 0.272 us. This explains
a concrete conversion-mismatch hypothesis; it does not establish which clock is
physically accurate. The stock CLR/ROCr source files are pinned, but their compiled
correspondence to the loaded wheel ELF has not been established by this analysis.
The historical fit is separate from the prospective training declaration.

Focused checks reuse v2's CPU stubs and the actual new Timer.submit/backpressure,
schedule and summary: wrong rates retained; structural failure refused; fixed
ordering/cohorts; an independent known affine relation, held-out residuals and
later-cohort changes; missing/duplicate inventory refused; v2 preservation and
unchanged lifetime functions. No Torch import or native library load:

```
python3 -B lib/bench/experiments/glm53-phase-clock-rate-diagnostic-v1/test_source.py
python3 -B lib/bench/experiments/glm53-phase-clock-rate-diagnostic-v1/component.py
```

Root owns source review, any future preparation/freeze and all execution. The
previous calibration validator cannot qualify this diagnostic report; a future
supervisor must explicitly preserve its REPORT_ONLY scope and permit retained
queried-rate disagreements without asserting calibration success.
