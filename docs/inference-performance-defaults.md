# Inference performance defaults

The integration target is the fastest numerically qualified defaults for GLM
and DS4. Failed or inconclusive experiments are excluded from integration;
their saved results remain available as evidence. This is not an experimental
profile menu or a request to revisit failed candidates.

GLM keeps the production FP8 runtime and fixed BN16 attention configurations.
Its launcher defaults to the validated MoE prefill path, block M `auto`, group
M 8 and one stage, mamba capacity 32, prefill/decode interval 0 and decode graph
batches 1/2/4 in the original qualification. The November 2 restoration
candidate extends admission and graph capture to eight requests; its new
qualification is recorded separately below. The same-package MoE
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

The November 2 branch includes corrected native MTP infrastructure (patches
0075–0077) with speculation disabled by default. The October 16 fixed-prefix
qualification supersedes the earlier MTP numerical failure: its unchanged
0.002/0.0005 limits passed on the uncensored checkpoint, and all 57 recorded raw
artifact hashes were independently rechecked. This establishes the reported
C1/C4 numerical scope, not C8 MTP or a performance win. See
`lib/bench/results/glm53-mtp-indexer-fix-qualification-2026-10-16.json`.
MTP plus Mooncake patch 0078, expert reuse, and KDA column layout remain
excluded because their combined model validation was incomplete. DFlash is
not qualified by the shared speculative infrastructure. DS4's inconclusive retained-PM4 addition is removed from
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


## November 2 clean GLM restoration branch

`codex/glm53-validated-c8-20261102` starts from fleet pin `5822e74c` and
integrates only the corrected MTP math and its maintained-package wiring.
The checkpoint remains `GLM-5.3-Flash-Uncensored-FP8` revision
`150bd5e3a957db747db1224cc4f8891bcfa7a7f0`. Ordinary decode remains the default;
GLM_MAX_REQUESTS defaults to 8 and graph batches are 1/2/4/8.
The recurrent-state pool is 40 slots: runtime readback showed that the old
32-slot pool capped capacity at six because each request needs five slots. The fleet retains
its 1M context/token pool, BF16 KV and Mooncake configuration.

`qualification/c8/test_kernels.py` passed all 30 synthetic same-arithmetic
cases on each of the four gfx1151 APUs. These cover dense projections at
C1/2/4/8, eager/graph execution and direct C8 MoE versus C4 controls; they do
not qualify whole-model accuracy or complete 288-expert dispatch. HTTP,
actual batch-eight, cache and performance results must be recorded separately.
The stdlib acceptance client checks streamed results, tool continuation,
worker configuration and sustained scheduler occupancy, preserving failures.

The native all-reduce is already built by Nix. `glm53-wmma-aot` additionally
compiles seven fixed dense WMMA projection shapes without a GPU, producing
13 unique Triton entries (14 shape/kernel pairs). Captured GPU cache keys and
HSACO hashes match the offline compiler's output; the Nix artifact passed a
reproducibility rebuild. This is a bounded AOT subset, not a full-model AOT
claim. The launcher verifies and stages it in a writable namespace keyed by
the seed derivation, leaving unmatched shapes/environment settings to JIT.
`GLM_AOT=0` or an explicit `TRITON_CACHE_DIR` provides the ordinary cache path.
Graphs still capture after model loading. See `pkgs/sglang/glm53/aot/README.md`.

`glm53-cache-seed` separately exports and verifies warmed caches with exact
runtime identity, file hashes and relocated absolute group paths. It rejects
corruption, incompatible identities, symlinks and external group children.
CLI round-trip tests include a real captured cache. Cache reuse and startup
savings require live measurement; binary correspondence alone is not a
performance result.
