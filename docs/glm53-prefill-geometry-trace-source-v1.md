# Plain GLM prefill geometry trace, source proposal 0063

Patch 0063 is a separate diagnostic with `SGLANG_GLM53_PREFILL_GEOMETRY_TRACE=0` by default. It is based on the installed `zm7d3v2fi4wn4xswc0b5pxsj8wy896gx` runtime. It changes no sampler, sampling metadata, forced-reference hook, logits, RNG or collective code. No runtime has been built or deployed for this proposal, and no fleet requests were made.

The CPU qualification applies the wheel-layout patch to the pinned installed sources with zero fuzz. It executes the actual worker, eager preparation/forward dispatch, result copy and result-settlement prefixes, cache match, unfinished donation and finished donation methods. Trace-on/off worker tests produce identical tokens, logits and RNG states on each of four modeled TP ranks. The sampler and forced-reference source hashes are also pinned independently. These CPU tests do not establish real GPU trace-on/off numerical equivalence.

Every marked pure EXTEND snapshots every peer before deferred COW/clear metadata is consumed: origin and chunk token hashes, sequence/prefix/extend lengths, checkpoint depth, encoded track depth/mask, request row, clear/COW intent and integer slot views. The forward stream clones a small integer metadata packet before model execution, including the actual request-to-active mapping and actual track slot. After eager padding, it snapshots `input_ids.numel()`, executed batch size and the actual deferred COW/clear lists. The selected eager or prefill-graph dispatch is recorded. No full states are read or copied.

The packet travels through `GenerationBatchResult.copy_to_cpu`, using the existing pinned async D2H helper before `copy_done.record()`. Completion records are emitted immediately after the existing processor completion wait. Donation records wait for the producing checkpoint snapshot to complete; they name its event/depth/keep slot and require that slot to equal its recorded actual checkpoint write slot. Later matched COW sources must equal the recorded cached checkpoint slot. Cache reset records follow the actual tree/pool reset and refuse outstanding snapshots, lifecycle records or unfinished marked requests. These are bindings of readonly slot metadata and the source-selected checkpoint operation, not state-content equality or temporal immutability.

The maximum extra D2H payload at four peers is 736 bytes per forward: two 40-integer label packets plus at most three four-integer deferred-op vectors. The physical-label packet equals the logical packet only because the diagnostic checks the installed pool's identity-mapping property. The active state may be FP32, BF16 or another configured dtype; the trace never checks or copies that dtype. Its checkpoint namespace must be unquantized, with two allocated ping-pong slots and lazy allocation disabled. Moving unified mappings and int8 checkpoint slots are rejected explicitly.

The source qualifies the ordinary generation overlap path with PP=1. In actual TP4/PP1 group construction, every TP rank belongs to a singleton PP group and is therefore its group's last rank. Each rank executes the worker, existing HIP D2H and completion processor. The trace uses `model_runner.ps.tp_rank`; it has no TP-rank-zero gate. The CPU test runs the actual worker for ranks 0, 1, 2 and 3 and checks the actual PP-group source. Overlap-off, PP>1, split prefill, disaggregation and non-generation modes are refused before the marked model forward.

Mixed prefill/decode is a specific unresolved field gap. A decoding peer can carry a future input ID without an immutable CPU token mirror. This patch refuses a marked mixed batch rather than claim that its chunk hash is known. Pure EXTEND still snapshots all marked and unmarked peers; the prospective serial control must separately require one peer. Executed input M does not attest every projection's local M or dense arithmetic dispatch. Foreign allocator ownership, state contents, per-layer mapping reads and absence of concurrent mutations remain unassessed.

The only accepted diagnostic RIDs match:

```text
glm53-serial-prefix-control-v1-(scores|full)-(NORMAL|A|B)-(warm-[0-3]|measure-[1-3])
```

They are unique across the entire process: 42 possible RIDs, 4096 forward snapshots, 16384 records. A marked invalid namespace, budget overflow or optimized Python interpreter fails closed. RID hashes use SHA256 of UTF-8 bytes. Token hashes use SHA256 of concatenated unsigned uint32 little-endian token IDs, unlike the historical proposal's JSON-encoded provenance hashes.

`GLM53_PREFILL_GEOMETRY` records contain only the strict numeric/hash schema in `lib/bench/glm53-prefill-geometry-trace-check.py`. Each rank has a contiguous serial and hash chain starting at zero. The local checker requires exact expected request hashes, submitted/completed bijection, valid checkpoint donor/match bindings, complete request lifecycle and a closing completed-reset summary. Missing, duplicated, dropped, altered, wrong-rank and unexpected-request records are rejected. The serial driver must additionally compare NORMAL/A/B geometry, one-peer coverage, cross-rank equality and slot-role bijections; the inventory checker does not establish numerical or sampling-law PASS.

Reproduce without GPU or network:

```sh
env ROCR_VISIBLE_DEVICES='' HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
  PYTHONDONTWRITEBYTECODE=1 \
  /nix/store/zm7d3v2fi4wn4xswc0b5pxsj8wy896gx-sglang-rocm-gfx1151-0.5.20/bin/sglang-python \
  pkgs/sglang/glm53/tests/test-prefill-geometry-trace.py \
  --source /nix/store/zm7d3v2fi4wn4xswc0b5pxsj8wy896gx-sglang-rocm-gfx1151-0.5.20/lib/python3.13/site-packages/sglang
```

The source/patch/test/checker hashes and CPU result are archived in `lib/bench/results/glm53-prefill-geometry-trace-source-v1.json`. Parent review and Nix integration/build remain required before freezing a runnable serial driver. Existing sealed controls, failed arms, anchors and numerical limits remain unchanged.

Root independently reproduced all 13 CPU groups against the pinned installed
baseline, with GPU initialization and selection explicitly forbidden. The
[root CPU receipt](../lib/bench/results/glm53-prefill-geometry-trace-root-cpu-v1.json)
has SHA256 `155d85b0c4419efcbdd4f00f91e7b8874276c7a4ba59691817e22146db85e717`;
its reported source hashes and check results match the original qualification.
This verifies the reviewed source and CPU stubs. Nix store-path test wiring,
package build and live GPU qualification remain pending.
