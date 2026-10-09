# Local numeric-control comparisons

`lib/bench/glm53-numeric-control-compare.py` compares the immutable original
plain baseline with completed PM4-off v2 and shadow-off v2 archives. It never
contacts the cluster or changes run files. One completed arm is sufficient;
the missing arm and cross-control comparison are explicitly unavailable.
A supplied arm without a completion receipt is also unavailable. A malformed,
unaligned, edited or non-restored completed archive fails closed.

For one completed control:

```sh
G=/mnt/Home/src/nixos-config/artifacts/glm53-campaign
python3 -B lib/bench/glm53-numeric-control-compare.py \
  --pm4-off-run "$G/runs/codex-plain-pm4-off-control-v2" \
  --out /tmp/glm53-pm4-off-comparison.json
```

After both controls complete, add
`--shadow-off-run "$G/runs/codex-plain-shadow-off-control-v2"`. Each report must
have a fresh output path outside all supplied run directories. Existing output
files are never overwritten. Omitting both arms recomputes the original
control and reports both new arms unavailable. Local CPU checks run with:

```sh
python3 -B lib/bench/test-glm53-numeric-control-compare.py
```

Every data input is hashed, including completion receipts and before/after
configuration readbacks. The original four trace/replay files and each arm's
frozen bundle identity are pinned. Selected arm data must match hashes from its
completion receipt; scheduler PID/birth/source readbacks must remain equal.
Before finishing, the tool hashes all inputs again to reject concurrent edits.
It does not independently certify the live restoration or root parent snapshot
proof; those remain separately reviewed receipts.

The common-original comparison uses the same original prompt and output IDs
for every configuration. Suffix-prefill chosen-ID scores compare like geometry
at all320/24 positions, separately reporting first outputs and310/18 later
positions. Each request includes its exact chosen token ID, prefix length,
position, two logprobs and difference. Full-vector point-prefill comparisons
use exactly12 original prefixes at positions1,3. Each vector must have154880
finite logprobs and normalized mass; generated vectors must also match the
chosen-ID scalar logprob. The report recomputes raw TV, reconstructed top-p TV,
top1 agreement, support intersection/union/added/removed/Jaccard, and cutoff
margin/tie changes. With both arms available it also compares the two controls
on these identical original prefixes.

Each baseline/arm's own-generation versus own replay calibration is reported
independently. Its original .002/.0005 floors and .02/.005 caps are retained;
excess calibration returns INCONCLUSIVE. Own unseeded output IDs can differ
between arms and are never used to infer configuration causality. For this
calibration, the NLL sign matches the frozen helper: own generation NLL minus
own replay NLL. For common comparisons, logprob delta is second configuration
minus first and NLL delta reverses that sign. Baseline and arm own full-vector
TV diagnostics remain separate from the scalar calibration gate.

Parsed replay archives retain a trace SHA, labels, scalar scores and point
positions rather than raw response ID/null pairs. The original collectors
checked those ID/null pairs. The tool validates the exact trace binding,
complete unique labels, prompt lengths, output counts and exact point sets,
and reconstructs each prefix from the trace. It additionally checks explicit
prefix/ID arrays if present in a future archive. It does not claim stronger
stored-ID evidence than these archives provide.

Full TV/support and cutoff results are diagnostics. The top-p law is rebuilt
in float64 with the source's strict preceding-cumulative-mass rule and stable
token-ID ordering; GPU fp32 membership can differ near a cutoff. Nominal C4
submission groups do not prove actual C4 minibatch geometry. No comparison in
this tool establishes a causal claim, forced-reference numerical PASS or
sampled-law PASS. Large same-prefix differences require source/state/arithmetic
investigation before NEXTN qualification can proceed.

PM4-off v2 completed its six numeric phases but its final receipt is
`FAIL_RESTORATION`, `restored=false`. The comparator refused that entire arm;
the refusal and numeric/outer-parent/source fingerprints are bound in
[the invalidation receipt](../lib/bench/results/glm53-pm4-off-v2-invalidation-2026-10-09.json).
The two own-control INCONCLUSIVE summaries are retained only as unqualified
diagnostics. The common-original data are not admitted as an accepted-arm
comparison, and no causal or sampled-law conclusion follows. The refusal can
be reproduced locally using `glm53-numeric-control-invalidation.py` with the
sealed run, root-checks directory and a fresh output path outside those archives.
