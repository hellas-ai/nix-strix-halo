# Failed bridge: first divergence and observed prefill geometry

The restored normal/forced bridge failed numerical limits. This audit verifies
its89 sealed files,59 frozen bundle pins, inner receipt and final outer result,
then checks all six traces and688 forced journal positions on each of four ranks.
It preserves the failed result and does not assign a source cause. The earlier
duplicate-DECODE control remains bit exact on its separate original IDs.

The [audit receipt](../lib/bench/results/glm53-bridge-first-divergence-v1.json)
binds exact trace, derived request, journal and installed-source hashes. The
standalone [script](../lib/bench/glm53-bridge-first-divergence-audit.py) recomputes
every chosen-ID difference and full-vector diagnostic at every collected
position, including position0. Original310/18 positive-position gates and caps
are unchanged; additional vector positions are diagnostics only. Nine small CPU
tests refuse nonfinite data, wrong IDs/prefixes/RIDs, misaligned vectors,
normalization failures and missing/duplicated/wrong journal positions. The output
must use a fresh name outside every input archive and installed-source tree.

All paired input IDs, output IDs, sampling fields and prefix positions align.
Every forced record has the expected token and seq_len=prompt_len+position;
position0 is EXTEND and every later position is DECODE. All ranks agree on row,
batch size and mode. The two C1 requests and C4 prefix0 are bit exact A/B at every
chosen-ID position. Only C4 prefixes1/2/3 differ, starting at position0, in both
score groups and the full-vector group. The score A/B positive maximum is
.7075303793; the full chosen-ID positive maximum is .2422709465.
The full vectors for both C1 requests and C4 prefix0 are also bit exact at every
position. The original full-vector diagnostics at positions1/3 have maximum raw
TV .06804471. Additional inspection finds .07024357 at position0 and .09635575
at position2. These additional positions do not replace or expand a quality gate.

| Prefix | Input tokens | A/B cached tokens | Remaining prompt tokens | A/B chosen-ID result |
| --- | ---: | ---: | ---: | --- |
| 0 | 3869 | 3072 | 797 | Bit exact, including both C1 requests |
| 1 | 3788 | 3072 | 716 | First difference at EXTEND position0 |
| 2 | 4708 | 4096 | 612 | First difference at EXTEND position0 |
| 3 | 4168 | 4096 | 72 | First difference at EXTEND position0 |

The concurrent request groups did not reproduce prefill completion order:

| Corpus/group | Pass A EXTEND position0 record order | Pass B order |
| --- | --- | --- |
| Scores, sampled C4 | 0,1,2,3 | 0,2,1,3 |
| Scores, greedy C4 | 0,2,1,3 | 0,1,2,3 |
| Full, sampled C4 | 0,3,2,1 | 0,1,3,2 |

Every C4 score position0 record has raw_batch_size2. Prefix0/1/2 finish at row0
and prefix3 at row1 in both passes. Equal final row/batch size therefore does
not establish equal preceding chunk geometry or peer chunks. Full pass A records
prefix0 at batch1,row0, prefixes3/2 at batch3,rows0/1, then prefix1 at batch1,row0.
Pass B records prefix0 at batch1,row0, prefixes1/3 at batch3,rows0/1, then prefix2
at batch1,row0. These fields count requests, not projection-token M. Journal
ordinal is record order; it has no timestamp or forward-boundary identifier.

The source explains why the geometry is an unresolved variable. Both collectors
submit groups using ThreadPoolExecutor.map; server arrivals and prefill packing
remain independent. Schedule-policy admission charges the current chunk budget,
may truncate a new request and later resumes its continuation. Forced warmups
use the same four unique prefixes in the same order, but their receipts retain
only input hash, completion1 and unscored status. They do not retain warm cache
counts, output IDs or actual forward geometry. The real trace cached-token counts
match A/B, establishing equal cache lengths rather than equal state tensors.

Installed fp8_utils.py dispatches matching dense projections to a BF16 shadow
when actual flattened input M>=16, BF16/block shape checks pass and execution
is outside graph capture. Below that threshold it quantizes activations to FP8.
KDA prefill carries state through chunk boundaries and caches Mamba checkpoints;
changing batch/chunk geometry can expose arithmetic differences independently
of any state corruption. This archive does not identify which arithmetic branch
or exact intermediate chunk boundaries ran for each request. The source guard
does not prove that it caused the observed differences.

The0061 hook computes positions from CPU sequence mirrors, captures raw
log-softmax before sampler temperature/softmax, and replaces IDs only after
ordinary sampling, before returned logprob gathering and existing TP token sync.
The all-rank exact journal alignment and position0 divergence narrow the failure
beyond a positive-position indexing or ordinary returned-logprob-only problem.
They do not exclude corruption of the input cache/state, asynchronous ordering,
or shape-dependent arithmetic before those logits were produced.

The smallest prospective diagnosis should fix or record the *entire prefill
geometry*: per-forward peer hashes, EXTEND prefix/input lengths, total token M,
row order, chunk boundaries, cache checkpoint depth and relevant state-slot
mapping, alongside the existing exact position records. Existing0038 DECODE
spans and final EXTEND records cannot recover that history. A serial C1 rerun
of each affected prefix can isolate a concurrency dependence; it cannot qualify
C4. Any new tracing package requires review and fresh matched controls. Until a
qualified bridge exists, native NEXTN numerical/live qualification stays on hold.

Reproduce locally with a fresh output path; this reads archives and installed
source only:

```sh
G=/mnt/Home/src/nixos-config/artifacts/glm53-campaign
R=/nix/store/zm7d3v2fi4wn4xswc0b5pxsj8wy896gx-sglang-rocm-gfx1151-0.5.20
env PYTHONDONTWRITEBYTECODE=1 python3 lib/bench/glm53-bridge-first-divergence-audit.py \
  --run "$G/runs/codex-normal-forced-bridge-v1" \
  --checks "$G/runs/codex-normal-forced-bridge-v1-root-checks" \
  --bundle "$G/codex/normal-forced-bridge-arm-v1" \
  --source "$R/lib/python3.13/site-packages/sglang" \
  --out /tmp/glm53-bridge-first-divergence-fresh.json
```

Outerqualified=true means this is a complete, restored failed numerical result.
It does not mean numerical PASS. No sampled-law, exclusive-fleet, internal-state
equality or performance claim is made.
