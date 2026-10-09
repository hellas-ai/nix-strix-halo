The safe-gate-v4 prefix-1 output gap is compatible with the installed chunk readout's extra BF16 rounding sites. The final FP32 state comparison does not compare the operands used by that readout. This audit changes no kernel, fixture, control, or runtime setting.

Generic decode normalizes Q/K in FP32, scales Q in FP32, updates the FP32 recurrent state, and reduces that state against Q before the BF16 output store. Extend instead materializes normalized Q/K in BF16. Its state kernel writes each chunk's **entry** state to `h = k.new_empty(...)`, which is BF16 for this fixture, before updating the separate FP32 pool. The output kernel reads that BF16 entry state, casts scaled Q to BF16, casts gated Q to BF16, and adds a separate intra-chunk term using BF16 `Aqk` and `v_new`. It never reads the final FP32 pool state being compared at prefix 1. [report.json](report.json) records exact installed source lines and hashes.

At prefix 1 the fixture starts with a synthetic FP32 state of scale 32 and raw beta −10, whose sigmoid is about 0.0000454. The small update leaves state agreement dominated by the shared initial state. That does not protect output readout precision. Raw-gate FP32 control at layer 0 retains the 0.0625 maximum output gap, so the BF16 raw-gate cast cannot be its sole explanation.

The saved aggregate metrics establish additional pre-store arithmetic difference, assuming BF16 round-to-nearest, ties-to-even stores. All relevant prefix-1 output/reference values are below magnitude 16; such a final store contributes at most 0.03125 absolute error. Extend-versus-FP64 maxima exceed that bound. With the same normalized query and scale `1/sqrt(128)`, the readout error due only to a compared state difference is at most its maximum elementwise error. The hypothetical same-query final-state readout therefore cannot account for the measured minimum pre-store error:

| Layer / raw-gate dtype | Extend vs generic output max | Minimum pre-store error vs FP64 | Compared final state vs FP64 max |
| --- | ---: | ---: | ---: |
| 0 / BF16 | 0.0625 | 0.0025993 | 0.000011254 |
| 0 / FP32 | 0.0625 | 0.0026040 | 0.000011156 |
| 22 / BF16 | 0.0625 | 0.0085046 | 0.000024855 |
| 44 / BF16 | 0.03125 | 0.0046634 | 0.000013656 |

Generic-versus-FP64 maxima around 0.029–0.030 are consistent with a final-store-only error bound; the saved metrics do not prove that is their only source. Nor do maximum-error magnitudes alone establish that every differing coordinate is one BF16 ULP. Coordinates, unrounded outputs, and intermediate tensors were not saved.

The stdlib-only illustration keeps one FP32 state and its query unchanged and varies only a BF16-rounded state copy used for readout. Unrounded outputs −8.3504438400 and −8.3382101059 become BF16 −8.375 and −8.3125: exactly one ULP (0.0625). It uses separate deterministic synthetic data and `math.fsum` of FP32 products. It is not v4 tensor reconstruction, a recurrence simulation, or GPU reduction/WMMA/FMA emulation.

Individual contributions from state-copy rounding, Q normalization/scale/gate rounding, BF16 correction intermediates, exp versus exp2, and accumulation order remain source-derived hypotheses. The fixture reports core KDA output before the model's output RMS/gate and projection. Its synthetic state and QKV are not captured model activations. No model-logit, cache-race, PM4, numerical tolerance, or performance conclusion follows.

`../glm53-kda-readout-audit.py` verifies immutable v4 manifest `e4201d9f5f2f9c82f388568797045c4c672dba397cb4af3b35da34ef7d4b7399`, helper `ab4550dd95b2d9e8f054d2574724a242f8cb7b238a98882a6da8e6f2f22a7f89`, saved GPU report `fe1261443986b3568328d3f09d12c4c212ce286c5b84792dc73476db83146751`, all copied fixture hashes, and all 20 actual installed source pins in runtime 96558. It only parses local files and performs Python arithmetic.

Reproduce from the repository root:

```sh
PYTHONDONTWRITEBYTECODE=1 python3 lib/bench/glm53-kda-readout-audit.py --output /tmp/glm53-kda-readout-audit.json
```

A discriminating future fixture could save FP32 outputs before their final store and quantize the FP64 reference to BF16 as a final-store-only comparator. It could then vary entry-state rounding and Q rounding separately while keeping other operands fixed. Such a fixture would need its own parent-owned GPU slot; no GPU work is included here.
