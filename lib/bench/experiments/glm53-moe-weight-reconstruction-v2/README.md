Fresh CPU-only checkpoint reconstruction/source rebase for the declared-field observer v3. Historical v1 plans, range probes and evidence remain untouched.

The successful observer build is pinned by root receipt `57681128f9c3cda58fe3ae47147fa410e21b66a7de8f2e3e08d0ed567d036c32`, schema `GLM53_MOE_DECODE_OBSERVER_BUILD_V2`, runtime `/nix/store/0wm0d9hfnj9fz6kkr3l18a6hir5h5z47-sglang-rocm-gfx1151-moe-operands-0.5.20`. The source-only rebaser verifies all 24 observer source pins, complete 3739→3740 Python inventories and zero-fuzz reproduction of the reviewed patch. The only new observer-runtime delta from the old observer is the declared ForwardBatch packet field; the helper and kernel/loader transforms are unchanged.

`reconstruct.py` and its existing source/CPU test are byte-identical to v1. The 11 weight-loading/kernel source pins, checkpoint/config/header descriptors, TP gate-first/up-second slices, scale order, layouts and selection limits are unchanged. `observer-plan.json` is bound only to the successful local build/source provenance; it does not bind a capture, producer identity, native environment, output namespace or loaded-weight equality. `observer-plan-unbound.json` preserves the pre-build template. See the v1 README for exact transform/range semantics and limitations.

Reproduce the rebase with fresh output paths outside the source tree:

```sh
python3 -B rebase-observer-plan.py --rebase \
  --build-receipt /absolute/glm53-moe-decode-observer-build-v2.json \
  --out /absolute/fresh-observer-plan.json --receipt /absolute/fresh-source-receipt.json
python3 -B test-rebase.py -v
```

Default `rebase-observer-plan.py` prints local plan metadata only. No model payload, Torch/Triton import, GPU, build, network or lease is used by this rebase. Three focused controls cover unchanged transforms, actual new source pins, explicit unbound/wrong/boolean build refusals before inventory, and unclaimed native/capture qualification. Real captured baseline C must still be reproduced bit-for-bit on all four ranks before any candidate timings.
