# Current NSR2 prefill measurement

This is the current operational entrypoint for one cold initial OMP prompt.
Source-v3 is bound and its local dry plan passes; a completed native measurement
has not been supplied. The six CPU groups establish source, lock forwarding and
request/parser behavior with controlled inputs, not model speed or health.

Root runs the fresh reviewed outer after the previous arm has restored and
released its lease:

```sh
/nix/store/d64q19q1xjdwfhqx6czvrjgrhq0n3lcc-python3-3.14.7/bin/python3 -B /mnt/Home/src/nixos-config/artifacts/glm53-campaign/codex/prefill-current-nsr2-source-v3/supervisor.py --run
```

Omit `--run` for the local plan. It opens no lease or child. The tracked
`parent.py` and `supervisor.py` remain default-unbound templates; use the bound
source-v3 copies for this attempt. Existing output paths are refused. Future
attempts need a fresh root-bound label and source copy, not reuse of this run.

| Binding | Current value |
|---|---|
| Runtime | `/nix/store/nsr2b0ff9ddc2zsgkgj0pyrf8i4jmz68-sglang-rocm-gfx1151-0.5.20` |
| Original declarative launcher | `/nix/store/y217sbfy6293ji4z1zc898186dlfd3v9-glm53-serve` |
| Request/run label | `codex-prefill-current-nsr2-v3` |
| Bound parent SHA256 | `a3e50665cc413187213e66d4cb10032ab2d9dca0ddf60b8d3ed9792f39b4d7d7` |
| Bound outer SHA256 | `4f556a5ef23337c16b8c54ee79f64eaa31a148ae3128543f480a01798602e3c4` |
| Completed closure stage SHA256 | `cfc49703f9a4bfe0d09cf9bc25d4b1e570875c6762c76576bdbe28d83bc55c5f` |

The stage establishes closure availability, including y217's reference to NSR2.
It does not establish loaded-module or numerical equivalence. The diagnostic
ajv2 runtime is not selected. Exact bindings, source correspondence and local
dry pins are in [the v3 receipt](../../results/glm53-current-nsr2-prefill-source-binding-v3.json).

The serving envelope remains plain TP4/PP1/DP1, context/pool131072, memory .75,
page64, chunk1024, cadence0, four request capacity, overlap enabled, eager prefill
and full decode graphs [1,2,4]. The request uses the frozen initial OMP messages,
tools and `code115k.txt`, ordinary T1/top-p .95/low reasoning, with output
reserve1024. No historical kernel opt-ins or PM4 bootstrap overrides are added.
Metrics/all-schedulers/cache-report flags and the existing device timer enable
observation. `SPT_NOENV=1` protects the external environment needed by the
identity guard; it changes process-title handling, not model arithmetic.

The outer holds EX through ownership closure and restoration. The original
parent runner remains unchanged for every command except the request. V3 derives
that pinned runner with only optional inherited descriptors and `pass_fds`
augmentation, forwarding the same open EX description to the request helper.
The helper keeps its original strong attestation. No lock is reopened or guard
weakened. Independent before/after identities and private local Prometheus
storage delimit each rank's counters. Restoration removes the experiment's99
and starts the original Nix unit: no50 repair or old launcher installation.
Exact untrimmed42/stop, seven zero loads, original boots/drop-ins and actual owned
cleanup remain required. The bound is4200 seconds, with3574 seconds of declared
command/cleanup/idle allowance and626 seconds for setup; the outer is the final
wall bound. Historical decode-journal collection is omitted.

After root supplies the completed run and independent closure, assess its saved
`cold.json` and three metric maps with the unchanged helper. Report actual
uncached tokens/TTFT, each rank's host prefill window and accumulated EXTEND
model-event span separately. Do not sum TP ranks into model token/s. Event sums
include enqueue gaps and dependent collective waits but exclude load_batch and
attention planning; they are not pure GPU busy time or the model critical path.
These measurements qualify neither model numerics nor a physical roofline.
The exact metric/export/cache predicates live in the
[measurement contract](../glm53-prefill-measurement-v1/README.md).

## Historical entrypoints and preserved evidence

| Entry or artifact | Status and use |
|---|---|
| `G/codex/prefill-current-nsr2-source-v1` | Obsolete launch: environment guard failed before a cold request. Preserve frozen source, original result and restoration receipt. |
| `G/codex/prefill-current-nsr2-source-v2` | Obsolete launch: request child lacked inherited EX, before HTTP. Preserve its source/result; root owns restoration and terminal evidence. |
| `G/codex/omp-static-graph-fixture-v2/parent-arm.py` and its historical outer | Completed old ixij/jf8, larger-pool/cadence4 evidence. Do not run unchanged against current production. |
| `G/codex/adaptive-session-supervisor-v1.py` | Historical OFF/ON workload evidence. ON restoration and later numerical qualification failed; no adaptive promotion. |
| Helper `measure.py --request` | Internal request primitive requiring the inherited descriptor. Use the reviewed parent, not a bare command or a new lock. |
| Saved rate doc/JSON, CPU receipts, source-plan and frozen G bundles | Retained evidence, not current operational entrypoints. No deletion or rewritten historical status. |

The [saved rate note](../../../../docs/glm53-prefill-rate-saved-2026-10-11.md)
reports older prompt/TTFT observations (static505.67 and experimental
adaptive589.32 input tokens/s), with their configuration and qualification
limits. Neither is a fresh current-production GPU-only prefill measurement.
Focused local checks remain `python3 -B test.py` from this directory; `cpu.json`,
`cpu-v2.json` and `cpu-v3.json` retain their separate historical scopes.
