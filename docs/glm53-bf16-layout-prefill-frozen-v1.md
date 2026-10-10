The fresh local-only larger-M bundle is
`G/codex/bf16-layout-prefill-fixture-v1`: 11 source/data files plus its manifest.
Manifest SHA is
`8ec61f65fb64ddae790294cbd5aae157d671a3505b3ee214fb734fc9ad1baf48`.
It is bound to ixij on strix-3, with M32/128/512/1024 for `[6416,4096]`.
Twelve native numerical cases must precede 16 warm/256-MiB-pressure timing
groups with one/four complete-call captures. Output arithmetic differences
are reported; model quality and physical roofline remain unassessed.

The local prospective outer entrypoint is
`G/codex/bf16-layout-prefill-supervisor-v1.py`, SHA
`f6eb35857c6865199263474a48b843456b998146d79e365bdc775f253c270aac`.
The repository source is `lib/bench/glm53-bf16-layout-prefill-supervisor.py`.
Default invocation validates its local plan only. `--run` is for root after
review and after the active campaign arm releases its exclusive lease; it
was called by root on 2026-10-10 after the stream arm released its lease.
The same reviewed support pin, same actual exclusive
lease, runtime-copy and owned child machinery are retained. No model patch
is wired into Nix by this work.

Relative to the completed BF16 bundle, seven dependency/guardian files are
byte-identical. Parent function bodies differ only in `verify_manifest`'s
schema; helper/plan/path constants are rebound. The outer supervisor differs
only in bindings, title and `validate_report`'s shape/row/count/status literals.
Its complete `run`, health, cleanup and ownership bodies are unchanged.
The original successful bundle, supervisor and saved run are untouched.

Focused source validation compiles the bound sources, checks the reused
captured-event CPU contract, runs the default local supervisor plan and
reuses the original report-refusal controls with the new coverage. Missing
or duplicate cases, missing reference/freshness records, partial captures,
missing or nonfinite timing, memory at the limit and quality claims refuse.
Receipt `lib/bench/results/glm53-bf16-layout-prefill-frozen-cpu-v1.json` has
SHA `65c34fd2feeb5c1ca20df5250e8c7a179a4d9cf3e8ed25ed3f1faa19e19a737e`.
The identical external copy is
`G/codex/bf16-layout-prefill-frozen-cpu-v1.json`.
No GPU initialization, fleet staging, remote process, model request or
production change occurred during this preparation.

The native arm subsequently completed all 12 numerical cases and 16 timing
groups. The archive is
`lib/bench/results/glm53-bf16-layout-prefill-native-2026-10-10.json`, SHA
`98da887edcf5a0878365ec0b211bfa9a880b98aee2296c0eea2e433948c52573`.
It includes raw paired timings, A/A and empty controls, complete-call graph
receipts and the numerical comparisons. Both layouts captured one library
kernel per call at every tested M, with exactly four for four-call captures.
Input and weight bits matched; output arithmetic differences are reported.

Column layout was faster at M32 (about 7–9%), M512 (22–26%) and M1024
(5–13%) using median baseline/candidate ratios across warm and pressure,
one/four-call groups. At M128 it was slower by 2–4% in all four groups, with
zero of 16 pairs faster in each. The archive separately records medians of
paired percentage changes. M1024 warm versus pressure timings varied
substantially, so these measurements do not establish a hardware ceiling.
The shape-specific candidate requires full-workload evaluation rather than
a blanket layout claim. Default-OFF model patch 0065 remains unwired,
unbuilt and undeployed; trained-model numerical quality is unassessed.

Peak allocated/reserved Torch memory was 628564992/660602880 bytes. The
all-rank production identities remained unchanged, exact `42`/`stop` and
seven-zero idle checks passed, and local/remote owned descendants closed.
The supervisor retained actual EX through aggregate cleanup and closed
its fd afterward. Original source preparation and smaller-M results remain
separate evidence.
