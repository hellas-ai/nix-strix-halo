This is a standalone per-route FN decoder experiment. It changes neither the
installed runtime nor the original BN2/KG16/grid/scales/dot128/32-group
accumulation. Both lanes use the original axes and gather OFF. Only the
candidate `widen_e4m3fn_to_fp32` body changes.

`offline.py` executes both actual decoder AST bodies with CPU IEEE scalar
casts: all 256 FP32 bit patterns match, including signed zeros and signed
canonical NaNs. It also compiles the full kernel and a direct all256 decoder
probe for explicit `hip/gfx1151/wave32`, while trapping Torch initialization /
device selection and Triton active/default driver selection. Run it with the
current runtime's `sglang-python` (that wrapper takes a script, not `-B`):

```
PYTHONDONTWRITEBYTECODE=1 /nix/store/ixij0z28hx9j656rk2vw6l71aj4hi94d-sglang-rocm-gfx1151-0.5.20/bin/sglang-python /mnt/Home/src/nix-strix-halo-glm53-vk/lib/bench/experiments/fp8-fn-carry/offline.py --out /fresh/existing-parent/directory
python3 -B lib/bench/experiments/fp8-fn-carry/test-carry.py
```

The saved compile is
`/mnt/Home/src/nixos-config/artifacts/glm53-campaign/codex/fp8-fn-carry-offline-v2`.
Full kernel VGPRs102→100, code10168→9696 bytes, whole-function VALU bundles
1072→1040 and SALU282→214. The latter includes delay sites130→66; these are
static counts, not cycles. LDS58, VMEM-load sites50, shared128 bytes, static
occupancy12 and zero spills/scratch are unchanged. Widen×256 lowers to48
`v_fma_mix_f32` sites, with half input `op_sel_hi:[1,0,0]` and `neg(0)` addend.
Both denormal modes are3 and IEEE mode is1; LLVM fpext/fmul have no fast/nsz
flags. This is not a native subnormal or zero-sign qualification.

The fresh, unexecuted bundle is
`/mnt/Home/src/nixos-config/artifacts/glm53-campaign/codex/fp8-fn-carry-fixture-v1`.
Its 17-file manifest SHA is
`297a02751a509e0b60f0c7f39118dc665f3969c5cc6467ce464eae0d48ef81cd`.
It derives from the sealed route-transpose fixture, keeping the original
95 numerical case/gate functions, native helper and captured event helper.
Parent ownership/health/cleanup bodies remain unchanged. Guardian functions
remain unchanged; its runtime pin changes to ixij. The repository parent is
an unbound template; the fresh bundle parent is hash-bound. No parent has
been called live.

Before those 95 comparisons and before any timing, the new untimed native
probe must match both GPU decoders against every original CPU FP32 bit.
It explicitly gates signed zeros0/128, all14 half-subnormal inputs1..7 and
129..135, and both signed NaN payloads127/255. The same 95 exact non-NaN /
NaN-sign-payload / masks / canaries / scale-index / group-order comparisons
then gate the existing 16 captured timing groups with raw ABBA, AA and empty
controls. Six focused CPU checks pass; they are not a native PASS.

Root must review and own any bounded native execution under the existing
exclusive lease and production identity/health checks. Timing, native bit
identity, model quality and physical roofline remain unassessed. Prior
frozen fixtures remain unchanged.
