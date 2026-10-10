This stdlib analyzer reads saved bytes only. It does not submit requests, import
Torch/Triton, acquire a lease, probe processes, or qualify physical bandwidth.
The original v2 replay's tool exit 1 and parent `owned_zero=false` remain failures.
Its numerical/timing records can be reported only as diagnostic results from that
completed failed parent; the original statuses and failure arrays are retained.

Root supplies the pinned terminal packet at
`G/codex/moe-observer-build-v2/captured-replay-tool-terminal.json`:

- schema `GLM53_MOE_REPLAY_ROOT_TERMINAL_V1`;
- status `ROOT_OBSERVED_FAILED_COMPLETED`, integer session 1459 and exit 1;
- complete raw `actual_tool_result` from the terminal tool poll, whose exit code
  matches and whose parsed output equals the saved supervisor result;
- exact run path, hashed `parent_result`/`supervisor_result` references;
- absolute source-path → SHA256 map, including the original bound plan, reviewed
  v2 parent/outer/helper/guardian, complete component-v3 dependencies/native/
  kernels/template, and reused Ops/ownership sources.

An optional hashed `independent_closure` reference is included in the inventory
without implying this analyzer requalifies that separate root assessment.

Future invocation, with root's actual published hashes substituted:

```sh
python3 -B lib/bench/experiments/glm53-moe-replay-analysis-v1/analyze.py \
  --terminal-receipt /mnt/Home/src/nixos-config/artifacts/glm53-campaign/codex/moe-observer-build-v2/captured-replay-tool-terminal.json \
  --terminal-sha256 ROOT_TERMINAL_SHA256 \
  --plan /mnt/Home/src/nixos-config/artifacts/glm53-campaign/codex/moe-observer-build-v2/captured-route-axis-bound-plan-v3.json \
  --plan-sha256 ORIGINAL_BOUND_PLAN_SHA256 \
  --out /mnt/Home/src/nixos-config/artifacts/glm53-campaign/codex/moe-replay-abba-diagnostic-v1.json
```

Output must be fresh and outside input/source namespaces. Partial or numerical/
health failures refuse. The specific recorded aggregate selector failure is the
only failed-parent diagnostic path. All four baseline and candidate native report
copies, progress hashes/order, 48 keys/rank, every sampled bitwise comparison,
132 ordinary command cleanup pairs, eight remote closures, stable production
snapshots, strict idle, exact untrimmed42/stop, outer closure and retained EX
attestations remain required. This does not replace the independently observed
birth-absence assessment of the original aggregate's false selection.

The report retains 384 per-case groups: rank/cohort/layer/step/condition, eight
raw ABBA quartets, all four raw AA pairs and four empty intervals, A/B means,
quartet paired differences/ratios, drift and every loss. There is no removal,
control subtraction or performance threshold. Native zero event durations remain
valid; a ratio with a zero denominator is null. Pooled raw-sample summaries are
explicitly diagnostic across ranks/layers/steps, separate from per-case effects.
Eager HIP intervals may include host enqueue and scheduling gaps. The report
assigns no model, end-to-end, cache, physical-DRAM, roofline or causal claim.

`python3 -B .../test.py` runs five focused, synthetic in-memory CPU controls for
raw outlier/loss/control preservation, partial/corrupt rejection, actual terminal
output matching, failed-completion scope and key-domain refusal. These fixtures
are never emitted as an actual passing native run. Actual saved analysis awaits
root's completed terminal packet.
