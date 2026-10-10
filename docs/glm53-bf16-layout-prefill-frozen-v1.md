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
has not been called. The same reviewed support pin, same actual exclusive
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
