Source-only BF16 weight-layout control for the current ixij runtime. Nothing is
staged, frozen or run on the fleet by this source change.

The target operations are GLM5-Next's BF16 fused QKV/B/F/G projection
`W[6416,4096]` and output projection `W[4096,2048]`: 34 calls each per plain
decode step. With AITER disabled, the installed HIP path is
`UnquantizedLinearMethod.apply` → `F.linear`, outside the FP8 dense candidate.
The source-only dispatch ledger is
`G/codex/glm53-kda-projection-dispatch-source-v1.json` (SHA
`75e8ced64cfa942cee2f91afda2f9b7227701bdbb6fdd15b4fae397532105f50`).
The hypothesis is that changing weight traversal/BLAS layout selection can help
small-M calls. Neither a poor traversal nor a speedup has been measured here.

`component.py` compares row-contiguous weights with
`w.t().contiguous().t()` at M=1/4/16, preserving all weight and input bits.
Eighteen native cases cover random finite data, cancellation and signed
zero/nonfinite inputs and weights. They report actual F.linear cross-layout
bits, each layout's preallocated torch.mm-out versus F.linear bits, and finite
errors against FP32 Torch mm of those exact BF16 values. That reference shares
the Torch backend and is not FP64 ground truth. Output differences are reported
without a tolerance-based PASS or a claim that changing layouts preserves
arithmetic. Input/weight identity, fixed output pointers and canaries must hold.
Both output snapshots are cloned before subsequent calls can overwrite them.

Captured timing is labeled `TORCH_MM_LAYOUT_CONTROL`, since F.linear has no
`out` argument. It uses fixed, preallocated output buffers. Retained external
timing events must bracket a validated linear chain containing every actual
kernel node of a complete call; unexpected node kinds/topologies refuse timing.
Replay is completed and queried before each elapsed read and reuse. Sentinel
and changed-input checks require fresh, same-path output bits. Both layouts have
one-call and four-call graphs. All 18 native cases precede 24 timing groups:
two shapes × three row counts × warm/256-MiB pressure × one/four calls. Each has
16 alternating AB/BA pairs, four AA pairs and four raw empty-event controls.
Empty intervals are retained without subtraction. These intervals include
graph/event overhead and do not establish F.linear/model speed or DRAM traffic.

The inherited parent/guardian hold the existing owned lifetime, actual caller
lease and independent production checks. Guardian bytes are unchanged from
the dense component. Parent function bodies change only `verify_manifest`;
its bundle/schema/file inventory constants select this prospective 11-file
fixture. `__HELPER_SHA__` and `__PLAN_SHA__` intentionally remain unbound, so
the parent refuses before fleet work. No installed dispatch is changed.
The same 600/630/660-second fixture/guardian/parent bounds and strict <1-GiB
allocated/reserved checks apply. The largest simultaneous numeric payload is
two BF16 weights (105,119,744 bytes) plus a temporary FP32 weight reference
(105,119,744 bytes); timing pressure adds 268,435,456 bytes. Actual allocator
memory is checked natively, rather than inferred from these payload counts.

Default check, which does not import Torch or initialize/select a GPU:

```sh
python3 -B lib/bench/experiments/bf16-layout/component.py
```

`source-cpu.json` records compile/source pins and exact reused bodies.
Only the root may review, stage via `prepare`, bind and seal this source, copy
the runtime closure and run the existing owned parent under the campaign lease.
Native bit outcomes, capture support, performance and full-model quality remain
unmeasured.

Root reviewed and froze `G/codex/bf16-layout-fixture-v1` with manifest SHA
`7dc05dac6b787aa7d6cdb7b4242c4a3635ed8a84ddbc5e12e126d00a8f695e2e`.
The bound parent SHA is
`bb055e819a5e0c5d686870c84afc366512787e918dbc4ccfc814ad13407d5096`.
The source parent above retains its unbound placeholders; the frozen copy binds
the reviewed helper and plan. No fleet staging or GPU run occurred while freezing.

`lib/bench/glm53-bf16-layout-supervisor.py` reuses the dense component's EX lease,
owned runtime copy, bounded parent, independent health checks and owned cleanup.
It additionally requires exit zero and complete `gpu.json` evidence: 18 native
cases, six complete captured-call controls, 24 raw timing groups, fresh changed-input
outputs, fixed pointers/canaries and the memory bound. Cross-layout differences
are retained; they do not qualify an arithmetic or model-quality change.
The focused CPU refusal checks are in
`lib/bench/test-glm53-bf16-layout-supervisor.py`.

Once four-rank production health is restored, the future root invocation is:

```sh
/nix/store/d64q19q1xjdwfhqx6czvrjgrhq0n3lcc-python3-3.14.7/bin/python3 -B \
  lib/bench/glm53-bf16-layout-supervisor.py --run
```

Omitting `--run` reads the local plan without a lock, child or fleet operation.
