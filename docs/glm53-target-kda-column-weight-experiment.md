`0065-glm53-target-kda-column-weight.patch` adds the experimental flag
`SGLANG_GLM53_KDA_COLUMN_WEIGHT=1`. It is off by default. The patch has not
been built, deployed or run in a model. It is based on installed ixij source;
the current worktree's older Nix patch list is intentionally not modified.

The ownership marker is assigned inside `Glm5NextDecoderLayer.__init__` only
for `glm5_next_text`, a KDA layer, `is_nextn=False`, and an existing fused
QKV/B/F/G input projection. It marks that exact `fused_qkvbfg_a_proj` module.
Shape matching alone cannot opt a module in. Full attention, `o_proj`,
F/B and G/B batched projections, routers, shared experts and the head are
excluded. The installed GLM NextN class inherits the separate Deepseek
NextN model, whose decoder is constructed with `is_nextn=True`; both that
actual constructor path and the explicit marker exclusion are CPU checked.
EAGLE/NextN draft weights are not repacked by this flag.

`UnquantizedLinearMethod.process_weights_after_loading` repacks a marked
module only on HIP, with AITER off, cuTeDSL not selected, BF16 weight shape
`[6416,4096]`, device placement on HIP/CUDA and original stride `[4096,1]`.
The operation is `weight.data = weight.data.t().contiguous().t()`, producing
stride `[1,6416]`. Forward arithmetic and dispatch remain the existing
`F.linear` path. Ineligible weights retain their existing layout.

The existing Parameter object, requires_grad, input/output dimensions and
checkpoint-loader attributes survive. No old weight or duplicate Parameter
is retained. Each transpose needs one temporary 52,559,872-byte backing
allocation while its original storage is still alive; steady weight payload
is unchanged. Allocator reserved memory can retain released blocks and is
not claimed unchanged. The actual merged six-shard loader still copies into
the strided destination. An already-column-contiguous weight is not repacked
again, preserving its pointer across a subsequent postprocess/reload. CPU
checks cover all 65,536 BF16 encodings, loader shard placement and attributes,
idempotence and exclusion/default-off paths. They use real CPU Torch storage
operations with only the is_cuda placement predicate substituted and GPU
initialization/selection trapped. They do not qualify HIP execution or
startup-overlap graph semantics.

The pinned checkpoint config SHA is
`bb8f01c42cb92a52ca72e65afb4d5bd8d11aef083cd210e8de25dfb904f23e9f`.
Its actual `is_kda_layer` method selects 34 of 45 target layers. At TP4/PP1
with the currently fused unquantized projection, local rows are
`(3*64*128 + 64)/4 + 2*128 = 6416`: 34 eligible target weights per rank,
1,787,035,648 bytes in total. This is a source/configuration expectation,
not an observation of a loaded flagged model; PP partitions, disabled
fusion, another dtype/shape or AITER can reduce the eligible count.

The completed small-M component gave 16–17% faster complete Torch-mm calls
at M1 and about 12% at M4/M16, while cross-layout BF16 outputs differed.
Changing weight stride applies at every row count and may change BLAS
kernel selection/reduction order during prefill. Root completed the separate
larger-M component on 2026-10-10; see
[the native results](../lib/bench/results/glm53-bf16-layout-prefill-native-2026-10-10.json).
Column layout was faster at M32/512/1024, but slower at M128 by 2–4% across
all four groups, with no faster pair. All tested complete calls captured one
library kernel in each layout. This is a mixed component result, requiring
workload-level measurement; it does not qualify blanket dispatch or model
quality. Rows above 1024 remain uncovered; adaptive prefill and its
cache/chunk geometry are a separate qualification scope.

After the component evidence, a model trial must toggle only this flag
against the same source/runtime/configuration and use the existing static
normal/forced numerical controls: same sealed IDs, resets/warms, chosen-ID
and complete-vector comparisons, original 0.002/0.0005 thresholds, and
observed prefix/chunk/slot lifecycle fields where the control provides
them. Include representative cached and uncached prefill lengths plus
C1/C4 decode. Attest actual target weight count/strides and draft exclusions
before graph capture. Production restoration, boot/source/configuration
and owned-cleanup checks remain required. No existing component result or
adaptive control is a model-quality PASS for this layout.

CPU entrypoint (the wrapper takes a script path, not Python `-B`):

```sh
ROCP_TOOL_LIBRARIES='' \
  /nix/store/ixij0z28hx9j656rk2vw6l71aj4hi94d-sglang-rocm-gfx1151-0.5.20/bin/sglang-python \
  lib/bench/test-glm53-kda-column-weight.py -v
```
