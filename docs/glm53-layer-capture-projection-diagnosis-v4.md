# Saved v4: projection placement and recurrent-history boundaries

The completed v4 capture localizes two differences. It does not establish their
cause or qualify model numerics. The supplemental stdlib-only reproducer is
`lib/bench/glm53-layer-capture-projection-audit-v4.py`; its result binds the
original completed receipt, all four saved binary/record hashes, the installed
h6 source and checkpoint headers. It reads local saved bytes only. It does not
load Torch, native code, or a model, and does not contact the fleet.

This is the diagnostic v4 lane: saved expected-env SHA
`b7b469c2840f29fd2fe3fc6d7cdaf3735d63cabe2afc2f2047331cd0bfc6675c`
has adaptive0, forced-decode-reference1, fused-QKVBFG1 and KDA-NOSYNC1.
Its PM4 environment value1 does not attest the actual replay backend. This
archive is not an ordinary uninstrumented OMP or capture-disabled control.

At absolute position1023, the cold and aligned cases have prefix0, M1024 and
physical row1023. The original seed has prefix576, M1024 and physical row447.
The packed seed has prefix576, M448 and physical row447. Both seed QKV rows and
both seed core rows are identical on every rank. Consequently, M1024 versus
M448 alone does not explain the observed split: the original M1024 seed already
has the packed result. These calls have different complete operands and row
placement. Equal matrix dimensions are not an identical invocation.

All sampled layer0 attention-input, residual, h_res and h_post fields match.
The BF16 attention-input row also has the same hash across all four ranks.
The first sampled QKV difference changes just3/9/5/4 of6144 elements on
ranks0/1/2/3. The maximum absolute differences are respectively
3.814697265625e-6, .001953125, .00390625 and3.0517578125e-5. Most differing
elements are adjacent BF16 values, but rank1 includes36/49 ordered-value steps
and rank2 includes2/3 steps. Thus a universal one-ULP explanation is unsupported.
Beta, forget and norm-gate rows are bitexact at this boundary.

The source places this sample before convolution and recurrent-state lookup
(`glm5_next.py:562`). The fused projection is selected by the saved
`SGLANG_GLM53_FUSED_QKVBFG=1` and is consistent with the observed output
stride6416:6144 local QKV,16 beta,256 repeated f/g-a channels. The official
config excludes the fused module from FP8 conversion; `fp8.py:379` selects
`UnquantizedLinearMethod`, and `linear.py:1782` calls its apply method.
`unquant.py:500` uses `F.linear` after its alternate-backend guards. No FP8
activation quantizer, FP8 weight decoder or BF16-shadow threshold occurs on this
source-selected path. The saved metadata does not include the actual selected
BLAS kernel/solution, pointers, loaded-weight digest or every backend override;
this is source selection evidence, not a GPU-kernel attestation.

A checkpoint-conditioned exact reference checks all21 changed channels.
For segmentQ/K/V, local channel within2048 maps to checkpoint row
`rank*2048+channel`, using separate BF168192×4096 tensors. It sums products of
the captured BF164096-wide row and header-pinned BF16 checkpoint row as exact
dyadic rationals, then rounds to nearest-even BF16 with exact comparisons.
Cold is correctly rounded in4/21 changed channels; seed/packed in13/21.
Cold is closer to the exact dot in5/21; seed/packed in16/21. Neither result is a
universal exact-sum oracle. The checkpoint row bytes and loader map are pinned,
but executed weight bytes are uncaptured. This reference therefore does not
prove a native reduction method, weight integrity, or model-error cause.

At position1276, all four cases execute M253, prefix1024 and physical row252.
The sampled input and all four projection fields match. Cold and aligned-cache
core rows are bitexact. Branch-cache and packed-cache core rows match each other,
but differ from cold in109/95/116/40 of2048 elements on ranks0/1/2/3; maximum
absolute differences are9.5367431640625e-7,3.814697265625e-6,
1.9073486328125e-6 and4.76837158203125e-7. Cache slot numbers differ by lifecycle,
as expected; recorded indices alone do not establish the bytes read from them.

`kda_backend.py:839` constructs the core input through conv history and
`kda_triton.py:237` passes the state pool and selected slots into chunk KDA.
The recorded row does not include preceding suffix projection rows, convolution
output/history or initial FP32 state. `kda.py:1100` uses chunks64; the known
intra fusion condition is B×chunks×heads≤256 (`kda.py:1148`). For these observed
single-peer shapes,1024/448/253 imply16/7/4 chunks and256/112/64 CTAs. All stay
on the same source-derived selector side; native flags were not recorded.
`chunk_delta_h.py:149` reads the initial FP32 state, and casts it for dot products
at213; the core readout also casts chunk states in `kda.py:840`. Arithmetic
partition/history effects and incorrect state/copy contents remain separable
hypotheses; the saved bytes do not choose between them.

The capture performs2992 blocking D2H packets per rank. The writer makes a
contiguous byte view and immediate consuming-stream copy before later mutation
(`glm53_layer_input_capture.py:180`–196); the saved field/packet hashes validate
what was exported. There is no paired capture-disabled numerical measurement.
It cannot establish absence of timing-sensitive interference or prove what the
uninstrumented execution would produce.

The owned projection placement control subsequently completed in actual root
session83531, exit0, using the reviewed ixij runtime and its pinned Torch/HIP
provider. The independent receipt is
`lib/bench/results/glm53-bf16-projection-placement-actual-v1.json`, SHA256
`bb37d9897484683b708da32593d08187fd1012fd6ae256ae75090059403964aa`.
It ran32 BF16 F.linear calls, serially testing all four original fused checkpoint
shards on strix-3, with an identical captured input row repeated throughout each
M1024/M448 input. All48 selected output rows are retained:615936 bytes, SHA256
`a51d860bf158f63971fad2fee8e12e1c97dd23d7f2ffa2b00a3d07ca5996e991`.

Inside every M1024 call, rows447 and1023 differ by3/9/5/4 BF16 elements across
the four shards. Row447 matches between M1024 and M448 in all16 comparisons.
Every repeated same-geometry call is bitexact. This reproduces stable
row-placement dependence within one call, without original temporal input
differences or recurrent-state lookup. The subsequent authenticated saved-byte
comparison is `lib/bench/results/glm53-bf16-projection-capture-comparison-v1.json`,
SHA256 `cb2ad1ac6932c2770b03cfcf35048c5875813f0b4ef99f241b780c10b61a7b7a`.
Root independently repeated its CLI with the actual completed terminal/closure
packet and reproduced the same report bytes. All48 rows and144 reference
comparisons are retained. In every repetition on every shard, M1024 row1023
matches the original cold full QKV6144 bits; M1024 row447 matches seed; M448
row447 matches both seed and packed. Each Q/K/V segment also matches exactly.
The remaining272 fused channels lack an equivalent raw captured reference.
This isolates the observed projection row-placement discrepancy in the
reconstructed component; it does not establish the full prefix-quality cause.
Actual allocated and reserved Torch peaks remained below1GiB
(157450240/169869312 bytes). Loaded
HIP identity matched before/after, while model-loaded weights and the actual
BLAS solution remain unobserved. Other GEMM rows repeat the captured row;
the original full temporal GEMM is not reconstructed.

All19 normal and two outer cleanup receipts passed. Root independently checked
absence of22 recorded local births and three remote births. Four production
PID/birth/boot/drop-in identities remained unchanged; exact untrimmed42/stop,
seven integer-zero idle counters and the retained same-open EX closure passed.
This is a numerical component collection, not a timing or model-quality pass.

A separate reduction control completed actual root session69078, exit0, with
the same ixij runtime, Torch/HIP provider and owned lifecycle. Its independently
validated receipt is `lib/bench/results/glm53-bf16-projection-reduction-actual-v1.json`
(SHA256 `131f9d3d629a8cc439e3dc72eb6c1d37443f7551084b9cc56489cffd622e8607`).
There are24 calls in two balanced default-BF16/strict-BF16/FP32-cast orders for
each shard. The captured input row is again repeated1024 times. All72 snapshots
are retained in1,316,352 raw bytes, SHA256
`8ca916090062cc1662d536cae7b1ea2daa44c064842bf08d54483b9e74159741`.
Each call archives all1024 positions of every original changed channel and
nine predeclared unchanged Q/K/V controls, plus complete rows447 and1023.

The initial backend flags were reduced-precision-reduction TRUE, split-K TRUE,
TF32 FALSE. Strict BF16 explicitly applied `(False,False)` and restored both
flags. Its full-output producer hashes and archived values match default BF16
on every shard/repetition; rows447/1023 still differ by3/9/5/4 elements. The
exposed strict settings therefore do not remove this observed discrepancy.
The effect of those settings on the selected HIP implementation is unobserved.

FP32 F.linear with TF32 disabled followed by a BF16 cast gives identical
archived rows447/1023 on all eight calls, and every selected channel is constant
through all1024 positions. It matches exact-dyadic BF16 rounding for18/21
original changed channels, with three exceptions on rank1; the nine unchanged
controls per shard match the exact reference in every lane. Default and strict
changed-channel sequences vary with row position, with minimum divisor-of1024
period1024; this does not establish a repeating hardware-tile pattern. Settings
restoration and repeated same-lane raw snapshots pass independently. Full-matrix
hashes are producer evidence because only selected columns and two full rows
are archived. FP32 is neither a universal exact-rounding oracle nor a qualified
model fix. No BLAS solution or full-prefix error cause is assigned.

Allocated/reserved Torch peaks are302,940,160/320,864,256 bytes, both below the
preserved1GiB limits. All19 normal and two outer cleanup pairs, independent
absence of22 local and three remote recorded births, unchanged four production
identities,42/stop, seven idle zeros and same-open EX closure pass. The numerical
control did not change production configuration. The cached-core/history
boundary remains a separate prospective measurement below.

The completed saved reduction analysis is
`lib/bench/results/glm53-bf16-projection-reduction-saved-analysis-v1.json`,
SHA256 `7e2ac0f113f4bdc4ce5a8b07c3a402b299d4b59b8b46b204d764b37403509bec`.
Root independently executed its CLI and reproduced identical bytes. It
authenticates the original cold/seed/packed capture as well as all24 calls and
72 snapshots. Every default/strict row1023 matches original cold full QKV;
every row447 matches original seed and packed, on every rank/repetition.
The selected vectors have7/8/6/4 finite row classes in default/strict, with
transitions at multiples128, versus one class per shard for FP32-cast. These
observed class boundaries do not identify a BLAS tile or stationary period.
FP32-cast still changes6/11/11/9 full-QKV elements versus default row1023 and
7/8/8/7 versus row447, including channels outside the original21 differences.
Rank1 exact-rounding exceptions3691/5415/5962 are1/5/3 BF16 value steps away.
It therefore cannot be promoted as a bit-preserving replacement. All12
same-lane repeats are exact in the archived values; producer hashes agree.

To discriminate the cached-core mechanisms, the focused follow-up was designed
to capture all253 suffix QKV/gate/beta rows, conv history and FP32 selected
initial state *before mutation*, plus tracked-depth1024 state before donation
and the addressed restored state. One FP32 state is16×128×128×4=1MiB;
conv history is3×6144×2=36KiB; raw suffix operands are about4MiB/case. The old
64MiB all-layer row budget is already nearly full, so this would require a fresh
focused budget, not extra fields appended to v4. Cloned operands/state and the
existing Extend-versus-Generic/FP64 component distinguish arithmetic from state
content; the KDA output path reuses V storage (`kda.py:1184`), so each replay
must get independent Q/K/V storage. The capture is completed below; controlled
component replay remains prospective, with no causal PASS implied.

The focused follow-up completed actual root session74830, exit0, on October11.
The independent root audit also completed, with an identical full saved-reader
result. Its [actual receipt](../lib/bench/results/glm53-kda-cache-boundary-capture-actual-v1.json)
has SHA256 `ff77528b76c3c35fa0f08c5aa1edb4b08ed1b78fa7faae043e5340a87f82a939`;
the [compact localization](../lib/bench/results/glm53-kda-cache-boundary-localization-actual-v1.json)
has SHA256 `3593f1e3b43c831918bf2be753c1a058044a3dd894ec5b242420242984d39478`.
Each rank retains56,893,040 raw bytes:27 positive packets and15 index packets,
with44 typed records including source/completion markers. Independent scheduler
PID/birth/boot queries match the writers before and after collection. All26
mandatory lifecycle joins per rank,104 total, match exact bytes and required
original view addresses through tracking, donation, copy and initial suffix use.

All253 rows at positions1024–1276 have identical input IDs, positions, QKV,
beta, forget and norm-gate projections across all four constructions. Cold and
aligned-cache cases match at every captured boundary. The original packed
branch and the truncated packed1024 construction also match each other at
every boundary. Relative to cold, both packed cases already enter the suffix
with different FP32 recurrent state and BF16 convolution history:

| TP rank | Initial state elements | History elements | Conv output elements | Core output elements |
| --- | ---: | ---: | ---: | ---: |
| 0 | 54,984 | 12 | 4 | 34,808 |
| 1 | 67,997 | 25 | 3 | 26,107 |
| 2 | 76,582 | 21 | 2 | 29,951 |
| 3 | 48,199 | 14 | 1 | 11,629 |

Counts are elements with different raw words, not individual flipped bits.
The state has262,144 FP32 elements; each full core suffix has518,144 BF16
elements. These full-suffix counts expand the old final-row observation and
remove the previously missing suffix-input/state/history evidence. The copies
faithfully preserve the observed donor values; this localizes the discrepancy
before suffix state use. It does not prove which prefix arithmetic produced
those values, the relative contribution of history versus recurrent state,
or GPU happens-before from slot/address/byte equality alone. The prepared
independent-clone Extend/Generic/FP64 replay will separate operand/state effects.
Original packed peers' operands and final actual-model suffix state are absent.

All32 normal cleanup pairs and the one outer pair pass. Root independently
observed absence of34 local original births and all four candidate scheduler
births, retained the same EX through cleanup, and observed the actual outer
terminal after descriptor close. Production returned exact42/stop and seven
idle integer zeros with original four boots/dropins restored; service PIDs
changed through the expected restart. There are207 pinned evidence files.
The numerical assessment remains `FAIL_BOUNDED_CHOSEN_ID_CHECK`; D2H capture
perturbs execution, so no timing, quality, candidate promotion or hardware
roofline conclusion follows from successful collection.

The first controlled replay attempt, actual root session72414, exited1 before
any recurrence comparison. Its first rank0 whole253 convolution completed:
all1,554,432 BF16 output elements match the captured output exactly, and
all18,432 final history elements match the final three raw input rows.
The following token-by-token update failed the installed frontend validation
because the harness omitted `intermediate_state_indices`. The corrected call
supplies the existing selected-slot index; two focused installed-API CPU groups
pass with intermediate-window, speculative and tree modes still disabled.
The [failed actual receipt](../lib/bench/results/glm53-kda-boundary-replay-actual-v1.json)
preserves the two raw snapshots and original terminal, with independently
verified unchanged production identities, exact42/stop, seven idle zeros,
owned cleanup and retained EX closure. Other ranks, updates and recurrence
remain uncollected in this attempt; the full saved analyzer refuses it.
