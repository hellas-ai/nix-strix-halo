# Layer-0 KDA capture assets

Use the [current KDA investigation guide](../glm53-kda-boundary-replay-v2-recipe/README.md)
for completed results and the next collection. This directory supplies the
existing producer, guarded source hooks and CPU checks; it is not another
serving stack or controller. Capture is disabled unless
`SGLANG_GLM53_KDA_CACHE_BOUNDARY_PLAN` selects an explicit plan.

Two plan formats share the same writer and installed-source gate:

| Plan | Inputs and observations | Limits per rank |
| --- | --- | --- |
| V1 | Historical h6 fixture: prefix1024, suffix253; target operands, initial state, tracked/donor/CoW joins | 42 packets, 64 MiB total, 8 MiB per packet, 64 transfers |
| V2 `packed_range` | Explicit NSR2 base: selected 3072–3869 suffix, split256+541 versus whole797; all packed peers, pre/post recurrent state and convolution history | 18 packets, 128 MiB total, 20 MiB per packet, 32 transfers; at most1024 logical rows/four peers per forward |

The tracked `plan.json` and `capture.patch` retain the historical V1 bindings.
Generate V2 assets into fresh external paths, using independently sealed
requests and range hashes. Do not regenerate historical plans to fit new code.
The generator's default invocation reports metadata without writing files.

V2 selects three forwards. Each records projection QKV/forget/beta and GPU
IDs/positions, actual query starts and cache slots, addressed initial FP32 state
and BF16 history for every peer, convolution output, core output, and addressed
final state/history. Invocation and absolute range identify every packet.
Every peer must match a separately bound request identity and permitted input
slice, including peers that are not the selected target. Changed ranges,
unsupported modes, duplicates, overflow and missing completion fail collection.
Legacy donor/restore hooks produce no V2 packets.

Transfers freeze bytes on the consuming stream before the next mutation.
Byte/address metadata and nonfinite observations are retained. This is a
bounded raw-payload limit; allocator peaks, observer perturbation and executed
arithmetic selectors need their own observations. A complete collection does
not qualify model numerics or performance.

`generate.py` accepts an explicit source package. `installed-cpu.py` verifies
installed hashes, removes only observer hooks for full-AST correspondence,
checks default-OFF import without Torch/Triton/SGLang, and exercises the actual
copy methods with CPU stand-ins. Run the focused checks with:

```sh
PYTHONDONTWRITEBYTECODE=1 python3 lib/bench/experiments/glm53-kda-cache-boundary-v1/test.py
```

The existing Nix expression is `pkgs/sglang/glm53/kda-cache-boundary.nix`.
Its explicit `baseRuntime`, `capturePlan` and `capturePatch` arguments create an
observer overlay of the supplied immutable runtime. It copies that closure,
rebases only wrapper self paths, removes stale bytecode for patched modules,
and verifies every other package entry. The correspondence retains the
upstream NSR2 proof separately from the immediate observer base. A null base
retains the historical h6 build path. Production overlays and fleet defaults
are unchanged.

The new NSR2 collection must use the existing NSR2 bridge's request lifecycle;
the old focused parent has a different h6 fixture. Bind actual build/stage
receipts, a fresh capture namespace, independent scheduler identities and
checked fetch/reader results before running. Keep the existing EX/Owned,
restoration, idle and `42`/stop gates. The [saved reader](../glm53-kda-cache-boundary-reader-v1/README.md)
validates bytes and joins; the existing replay component then reproduces the
observed arithmetic with separately bound trained parameters.
