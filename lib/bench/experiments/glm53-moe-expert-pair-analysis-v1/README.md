This fresh saved-only analyzer is a derivative of the reviewed repeat16 graph
analysis. Its execution bindings remain null. It reads local files only and
imports no Torch/Triton, loads no native library, opens no lease and starts no
process. Historical captures, failed runs and analysis files remain unchanged.

Root must copy `binding-unbound.json` to a fresh path and bind its six fields
only after the actual experiment and independent outer cleanup finish:
`run_dir`, hashed `terminal_receipt`, hashed `original_plan`, hashed
`outer_source`, integer `actual_tool_session`, and exact `input_id`. All other
source and policy fields must remain identical. The default invocation checks
source hashes without reading a run; `--analyze` rejects a null binding before
any run read. A failed, partial or unclosed run is refused.

```sh
python3 -B lib/bench/experiments/glm53-moe-expert-pair-analysis-v1/analyze.py
python3 -B lib/bench/experiments/glm53-moe-expert-pair-analysis-v1/analyze.py \
  --binding /absolute/root-bound-analysis.json \
  --binding-sha256 ROOT_BINDING_SHA256 --analyze \
  --out /absolute/fresh-expert-pair-analysis.json
python3 -B lib/bench/experiments/glm53-moe-expert-pair-analysis-v1/summarize.py \
  --analysis /absolute/fresh-expert-pair-analysis.json \
  --analysis-sha256 ANALYSIS_SHA256 --out /absolute/fresh-expert-pair-compact.json
```

The terminal schema remains `GLM53_MOE_REPLAY_ROOT_TERMINAL_V1` with
`ROOT_OBSERVED_COMPLETED`, integer session/exit0 and the full actual root tool
result. Its raw JSON output must equal the saved outer result, including FD
closure. Hashed parent and outer paths must be inside the bound run namespaces.
Its `source_pins` must cover the pinned dependency profile, actual outer and
original bound plan. The independently pinned previous analyzer is provenance
for reused closure logic, rather than a native-run source requirement.

The source and saved-input checks reuse the actual component CPU preflight:
complete captured operand inventory, installed producer/kernel identities,
checkpoint/source reconstruction contract, all original expert slots and scope
provenance. Online reload and loaded object state stay UNATTESTED. Saved
capture, source, native environment and per-rank scope evidence hashes are
retained. No weight/object equivalence is inferred from those hashes.

Actual pair-parent validators require all four 48-packet eager and graph
baselines before the global192 gate; each candidate rank repeats its own
baseline checks and both48 candidate cohorts before its own timing. They check
96 baseline or5284 candidate progress records/rank, source/API/timing metadata,
2GiB allocation bound, finite bitwise output reports, pair-map ownership,
sentinels and typed graph topology. C1 B retains16 original baseline kernels
(18 nodes/17 edges). C4 B includes16 metadata plus16 paired projections
(34 nodes/33 edges), representing16 logical calls. A retains16 kernels.

Four cloned-route synthetic controls per rank are retained separately. They
compare against the original baseline on modified resident routes; they do
not qualify captured padding, a model configuration or C3-to-C4 graph replay.
Raw copied GPU maps and output arrays are not persisted by the native report;
the analysis checks native-reported hashes/ownership/bitwise results against
the exact saved capture and source contract. Intermediate repeat outputs are
UNOBSERVED; final sentinels and maps are checked.

The reviewed closure body is retained with only parent-folder relocation. It
requires132 local owner/cleanup counterparts, positive controller identity,
eight remote zero closures, independent outer zero, retained actual EX,
19 unchanged production identity/dropin snapshot sets, strict seven-integer
idle zeros and exact42/stop. Incomplete or failed evidence is preserved by
refusal; the analyzer never repairs run files or fabricates a terminal.

The full output preserves384 cases: every8 ABBA quartets,4 AA pairs,4 empty
intervals and the first measured sample/loss. Whole spans and span/16 are
separate. A's divisor means one baseline kernel/call; C4 B's divisor means a
metadata-plus-projection call, not one kernel. Empty repeat0 has null average;
no subtraction, outlier removal or gain threshold is applied. Constructor
first replays were not persisted and cannot be reconstructed. One pressure
write precedes the whole graph, so it does not make each of16 calls cold.

The compact output has32 rank/cohort/condition pools of12 layer/step cases,
with all controls represented and the full analysis hash. Pooling is
explicitly descriptive; ranks/steps/layers are not independent replications.
Compiler specialization rows retain `n_regs`, `n_spills`, `shared` and
`num_warps`, explicit unavailable values and bounded ISA/HSACO references.
Artifact hashes and sizes are validated under each native-output directory.
These host attributes do not establish actual occupancy. There is no
physical-DRAM, bandwidth, model, OMP or roofline-gain inference.

`test.py --out /absolute/fresh-cpu-receipt.json` runs seven focused controls
with native imports/library loads/processes/network forbidden. The reviewed
CPU fixture constructor supplies artificial byte/schema markers only. Tests
exercise the actual pair-parent parser, both16/32-kernel topologies, metadata
and synthetic-control refusal, compiler artifact bounds, first-sample/loss
retention,384-to32 pooling, terminal/health refusal and source/output safety.
Temporary synthetic documents never become actual tool/native evidence.

Actual session69463 is complete (exit0), with four candidate native reports,
all numerical/control checks and production/owned closure validated. The first
saved analyzer invocation failed at `.items()` on the reader's rank list and
created no output. That invocation stays preserved. The narrow correction
checks the real four-rank list/order and both file hashes/rank. An eighth CPU
group executes the exact completed component preflight and rehashes all eight
sealed capture files; schema/order/count corruption controls refuse.

The corrected agent invocation produced fresh campaign files:

- `codex/moe-observer-build-v2/expert-pair-saved-analysis-agent-v2.json`, SHA
  `91590bb4121b45662be086e5f6e6a9f5b0c59a170476f8d057a00bc2803e509a`.
- `codex/moe-observer-build-v2/expert-pair-saved-compact-agent-v2.json`, SHA
  `00ee94e330da9fe236720928a8933a75a4875f95bf6c46bfaeea537bb56c4464`.

All384 cases,3072 quartets,1536 AA pairs and1536 empty samples remain included.
Warm C4 raw pooled mean spans divided by16 are below. B includes metadata plus
projection; the whole spans, rather than these diagnostic averages, are timed.

| Rank | Cohort | A→B span/16 µs | Mean decrease | Faster/slower quartets | Max absolute AA drift/16 µs |
|---|---|---:|---:|---:|---:|
|0|14k|627.95→558.87|11.00%|96/0|6.06|
|1|14k|676.14→605.77|10.41%|96/0|44.04|
|2|14k|688.31→621.51|9.70%|96/0|36.34|
|3|14k|769.43→710.58|7.65%|96/0|27.74|
|0|long|655.83→647.08|1.33%|78/18|6.19|
|1|long|703.99→698.50|0.78%|72/24|30.81|
|2|long|700.99→699.12|0.27%|55/41|39.03|
|3|long|769.97→778.50|−1.11%|23/73|32.26|

The pressure condition is consistent with the short-context direction:
7.65–11.00% warm and8.28–10.94% pressure decreases, all96 short-C4 paired
quartets faster on each rank. Long pressure means decrease1.54/1.43/0.54% on
ranks0/1/2 and increase1.16% on rank3. Some individual long cases lose on every
rank. AA drift exceeds the small long effects; no formal independent-sample or
causal claim follows. C1 B is the identical baseline kernel, with warm ratios
0.99997–1.01583, mixed paired signs and visible noise. No C1 gain is established.

Ordinary compiled host metadata is identical across ranks: baseline101,
paired159 and metadata31 registers; zero spills,128 shared bytes and4 warps
for each. Saved ISA/HSACO sizes/hashes validate; occupancy remains UNASSESSED.
The decision is **no general promotion**: the captured short-C4 component is
promising, but long rank3 loses, C1 is unchanged, actual padded model routing
is not captured, and model/OMP performance and quality remain unqualified.
The compact completion receipt binds actual terminal, source, corrected
invocation, outputs and root-attributed independent closure without rerunning
native work or upgrading historical failures.
