# Duplicate-DECODE control v2

The fresh `codex-duplicate-decode-control-v2-repeat1` run completed with an
outer-qualified `PASS_DECODE_SELF_CONTROL` on October 9, 2026. Production
restoration completed at 23:14:13.827 UTC, followed by all four independent
health snapshots, strict idle, preserved benign drop-ins and owned cleanup.
The 310 score and 18 full-trace positive chosen-ID comparisons had zero
differences between A/B. All 12 checked full-vocabulary vectors also had zero
raw and top-p TV. The calibrated limits are .002/.0005, with the original
.02/.005 caps unchanged. This qualifies prescribed-trace DECODE repeatability.
The [independent saved-evidence archive](../lib/bench/glm53-current-evidence/results/duplicate-control.json)
verifies all 55 sealed files and directly compares all 18 stored post-prefill
full-vector arrays, in addition to the report's 12 diagnostic vector points.
Root reproduced this archive with its exact committed hash.

This is a separate control. Forced-reference v1 remains unrun and
unchanged, and all historical controls, anchors and restoration failures retain
their original status. V2 does not run NEXTN or draw from a sampling law.

`lib/bench/glm53-forced-reference-arm-v2.py` inherits every reviewed v1 source
byte except relocating the private arm's rank-script directory to the new frozen
bundle. It preserves the v1 manifest as `base-v1-bundle.json`, the original v4
fixtures, corrected 0061 patch/test bytes, production ownership helpers, Nix
launcher/bootstrap provenance, and before/after scheduler identity/flag checks.
It uses runtime `zm7d3v2fi4wn4xswc0b5pxsj8wy896gx` and launcher
`fz2x8xncsh9gd9mfsld4j8mfil5p8ff1`, without a package change.

The model settings match the failed baseline: static 196608-token pool, memory
fraction .83, context 131072, chunk 1024, cadence 1, maximum 4 running requests,
PM4=1, BF16 shadow minimum M=16, adaptive prefill=0, bounded indexer graph=0,
and `disable_overlap_schedule=false` (overlap enabled). The forced-reference
hook remains enabled, with actual sanitation/original-logprob/WAR absence or
values recorded against pinned defaults. No raw environment or server arguments
are archived.

The frozen phase order is reset-A, A-scores, A-full, reset-B, B-scores, B-full.
Each pass uses the original 320/24 exact input/output IDs, request groups
`1,1,4,4` / `1,1,4`, sampling parameters and ordinary T1 one-output prefix warmups.
Only deterministic request IDs differ between passes. Every pass starts at
strict idle and receives a successful `/flush_cache` acknowledgement before
warmups. The deployed source resets radix, request, KV and Mamba cache pools
only when fully idle; those source files are pinned too. This controls prior
cache contents; it does not guarantee identical slot choices or execution
timing, which remain part of the measured reference variance.

Each reset has a 30-second bound and each collection has 300 seconds. The combined
reference deadline is 1260 seconds. Startup is bounded at 720 seconds, each of
the two configuration attestations and journal collection at 120 seconds,
local assessment at 300 seconds, removal at 360 seconds and production chat at
600 seconds. Existing independent owned-process cleanup and restoration run on
partial launch, interrupt, failed phase and numerical inconclusiveness.

All four ranks must report every one of the 688 distinct prescribed positions:
344 positions and 328 positive DECODE positions in each pass. Mode, token ID,
sequence length, request hash and original scheduler PID must match. Each C4
score group in both passes must show actual batch-4 DECODE. Full-trace C4 counts
are reported separately, with no C4 distribution claim when absent. A final
configuration readback must exactly match the initial scheduler identities and
tracked settings. Unknown journal fields and child stdout are hashed at source.

Assessment checks exact prefix IDs, labels, pass-specific request hashes,
sampling parameters, group order and completed warmups. It requires all 310/18
positive chosen-ID comparisons and all 12 full-vector points at positions 1/3.
All 24 vectors per full pass must contain 154880 finite, normalized entries,
with chosen-ID and top-3 alignment. Position 0 remains an EXTEND diagnostic.

For each corpus, the prospective limits are unchanged:

```
maximum = max(.002, 2 * max_abs(A - B) + 1e-5)
mean    = max(.0005, 2 * abs(mean_NLL(A - B)) + 1e-5)
```

If either limit exceeds .02 or .005, respectively, status is
`INCONCLUSIVE_CONTROL`. Otherwise status is `PASS_DECODE_SELF_CONTROL`, meaning
that these two prescribed DECODE traces provide calibration within the original
caps. This is neither model-wide numerical equivalence nor candidate quality.
Raw and top-p TV, top-1 agreement, cutoff margins/ties and support intersection,
union and Jaccard at positions 1/3 remain diagnostic. Original-versus-each-pass
metrics are retained as historical diagnostics; known EXTEND rescoring is not
recollected. Normal unforced-versus-forced preservation in the same runtime is
explicitly **unassessed**.

The driver requires an already-held exclusive cluster lease. A new local shared
probe must conflict before invoking the inherited lease attestation, so a shared
caller is refused without silently upgrading its lock. This scoped guard does
not change any common or frozen v1 helper. The parent must wrap v2 with the same
independent all-four-node benign-drop-in snapshots, active/99-absence checks,
strict final idle and zero-owned cleanup checks used for v1. Inner restoration
still requires exact chat42, the same four boots, stable source pins and complete
owned cleanup. A restoration failure invalidates the entire arm, including a
numerical PASS computed earlier.

Freeze offline with a fresh output directory:

```sh
python3 -B lib/bench/glm53-forced-reference-arm-v2.py prepare \
  --base-bundle /mnt/Home/src/nixos-config/artifacts/glm53-campaign/codex/forced-reference-arm-v1 \
  --out /mnt/Home/src/nixos-config/artifacts/glm53-campaign/codex/forced-reference-arm-v2
```

The parent-owned live wrapper calls the frozen module's `live` with its actual
EX descriptor and a fresh run directory. Do not use the offline preparation as
authorization to start an arm. Reproduce CPU checks with
`python3 -B lib/bench/test-glm53-forced-reference-arm-v2.py`. Preparation also
runs the existing corrected 0061 installed-source CPU tests against both derived
pass manifests, including the real sampling-parameter normalization and all
prescribed request hashes. No runtime, HTTP, GPU, SSH or service action is used
by those tests.
