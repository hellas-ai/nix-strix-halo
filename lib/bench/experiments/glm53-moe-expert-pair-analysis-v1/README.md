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
