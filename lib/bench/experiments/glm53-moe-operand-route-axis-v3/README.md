This fresh v3 permits a truthful **conditional** checkpoint-reconstruction
experiment for captured gate/up operands from the `0wm…` observer. Historical
v2 stays unchanged. `native.py`, both kernels, every timing policy and every
bitwise numerical gate are byte-identical or source-identical to v2. The default
plan remains unbound and refuses before native imports.

Root supplies `GLM53_MOE_ROOT_CONDITIONAL_SCOPE_V2` with status
`CONDITIONAL_CAPTURE_AND_SOURCE_CONTRACT`, the exact runtime/capture-plan/identity
hashes, and `unattested=["online_reload","loaded_object_state"]`. Each rank has
`identity`, exact reconstruction-v3 `SCOPE`, exact `SCOPE_PROVENANCE`, and a
hash-bound evidence reference. The evidence distinguishes directly captured
branch/layout/producer identity, observed config/environment and source/config
transform derivations. It is not a live metadata/parameter-object readback.
[The saved-only source proof](../glm53-moe-scope-source-v1/audit.py) and its receipt
document the source-generated dropin, trivial identity metadata and remaining
gaps. The publisher remains root-owned; this folder fabricates no live attestation.

Baseline mode accepts this conditional contract to test the actual reconstruction
hypothesis. All48 packets on each of four ranks must match their captured C bytes
exactly: **192 mandatory comparisons**. Candidate mode still requires the sealed
all-rank gate, repeats every local baseline, and compares all48 candidate outputs
before timing. All source/packet/route/stride/hash/finite/completeness checks,
original 288-expert slot identities, the2GiB bound and balanced timing controls
remain unchanged. There is no loaded-weight identity, no-reload, model/graph,
quality, OMP, physical-DRAM or performance-equivalence claim.

The source-only CPU fixture adds refusals for the old readback schema, invented
no-reload evidence, metadata-None, labeling a derivation as an object readback,
and omitted unassessed fields. It still exercises the complete writer/reader
and all-rank baseline failure gates without executing a GPU kernel. Use
`python -B test-component.py --out /absolute/fresh-cpu.json` and
`python -B check-scope-delta.py --out /absolute/fresh-delta.json` for local checks.

Native CLI/API remains unchanged: `component.py --plan /absolute/bound.json
--plan-sha256 SHA --rank 0 --mode baseline --out /absolute/fresh-output --run`.
Root owns any future four-rank lease, launch, cleanup and production restoration;
all bindings in `plan-unbound.json` remain `None`.
