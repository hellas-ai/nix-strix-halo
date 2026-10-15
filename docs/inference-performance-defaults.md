# Inference performance defaults

The integration target is the fastest numerically qualified defaults for GLM
and DS4. Failed or inconclusive experiments are excluded from integration;
their saved results remain available as evidence. This is not an experimental
profile menu or a request to revisit failed candidates.

GLM keeps the production FP8 runtime and fixed BN16 attention configurations.
Its launcher defaults to the validated MoE prefill path, block M `auto`, group
M 8 and one stage, mamba capacity 32, prefill/decode interval 0 and decode graph
batches 1/2/4. These settings already run in the fleet. The same-package MoE
OFF/ON numerical comparison has exactly matching selected scores and full
vocabulary vectors in its frozen corpus; cold prefill increased from 297.54
to 459.84 input tokens/s. See [qualification and timing](glm53-roofline-audit.md).
This consolidation claims no additional speedup over that deployed profile.

DS4's packaged launcher adopts the deployed v14 environment from the gateway:
adaptive DSpark 4/4/2/2, native prefill/decode kernels, grouped MXFP4 experts,
BF16 prefill projections, Engram caching, bounded SWA replay and MSCCL++ with
a dedicated proxy core. The existing v14 comparison passed its frozen
logprob gate (maximum 0.312, limit 0.558) and improved C1/C4 decode by 9.8/9.2%
over v13. Source evidence is
`nixos-config/artifacts/claude-handover-20261002/AA-next/v14/REPORT.md`;
the earlier kernel and replay gates are recorded in the gateway settings and
their linked campaign records. These are their original bounded numerical
comparisons, not a claim of bitwise equality or general model accuracy.

GLM native MTP/DFlash and the failed KDA column layout are not included in the
runtime patch list. DS4's inconclusive retained-PM4 addition is removed from
the launcher. Half-prefill overlap and other unqualified variants stay out of
the default profile. Existing qualified GLM PM4 is a separate model/runtime
qualification and remains in its production launcher.

Both packages build. Actual wrapper execution up to the server boundary
confirms the validated GLM defaults and all 34 DS4 fleet performance settings.
The GLM runtime remains `9n8kdi9yln2km16q6vfcwl5xd8cmk05k`; DS4 remains
`kmbcnjjhzxx3plpwr8d1sanhxi5711jx`. The two existing runtime/toolchain pins are
preserved on `codex/inference-perf-integration` (GLM) and
`codex/ds41-performance-defaults` (DS4). DS4 model/launcher CPU checks pass.
Fleet pin integration and final effective-configuration checks are in progress.
