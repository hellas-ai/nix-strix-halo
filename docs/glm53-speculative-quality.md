# Native NEXTN sampled-q quality qualification

The existing campaign `nll_text.py` requests one greedy output and compares
`input_token_logprobs`. It tests target prefill on fixed text, not NEXTN
verification, rejection sampling, or generation after a model-generated prefix.
`tf_logprobs.py` also rescored input in prefill and reconstructed text before
tokenization. Native HTTP graph smoke checks finite, aligned committed-token
logprobs/top-three rows and actual speculative counters. Those checks are useful,
but neither tests equality of the full target distribution or the sampled law.

This document and the scripts below are prepared offline. No new live quality
result is claimed. Run live commands under the parent campaign's exclusive
cluster lease; the client itself does not obtain the lease. It never flushes
caches, changes scheduler settings, or starts/stops services.

## Source guarantees and their conditions

Installed source audited:
`nvfjxp4r2vkkx0pgnwalqwjyyfy2czdy-sglang-rocm-gfx1151-0.5.20`.
The relevant implementation is native NEXTN using `EAGLEWorkerV2`, with one
checkpoint MTP head, chain `topk=1`, sampled-q rejection enabled and widths
`4,4,2,2`. This is separate from the external DFlash2 drafter and from DSpark.

* `srt/speculative/spec_utils.py:select_top_k_tokens`: sampled draft `q` is
  temperature-softmax over the target vocabulary. It need not use the target's
  top-p filter. Rank zero's proposal IDs are broadcast, and rejection uses the
  corresponding draft probabilities.
* `srt/speculative/eagle_utils.py:_glm53_hip_chain_target_probs`: target `p` is
  fp32 temperature-softmax, descending sort, then top-k/top-p/min-p masks and
  renormalization. The production test uses **temperature 1, top-p 0.95,
  top-k all, min-p zero, no penalties/bias/grammar**. The top-p mask is
  `(cumsum - current_probability) > top_p`. It retains the crossing token and
  also retains the next token at exact equality. Sorting ties at the cutoff
  require scrutiny; do not invent a tie convention for GPU sort.
* `kernels/ops/speculative/reject_sampling.py`: each draft token `x` is accepted
  when `coin * q(x) < p(x)`. Rejection samples normalized `max(p-q,0)`; the bonus
  token after all accepts samples `p`. Decisions and committed indices are
  broadcast from rank zero.
* `srt/layers/logprob_processor.py:compute_spec_logprobs`: returned output scores
  and requested vocabulary scores gather the same target-logit rows using
  `accept_index`, or the asserted identity-chain layout. At temperature 1 they
  are **raw target log-softmax**, without top-p renormalization. The singular
  request field is `token_ids_logprob`; the response field is
  `meta_info.output_token_ids_logprobs`. These work for actual verify outputs.

For one fixed, actual conditional prefix, define
`A = sum_x min(p(x),q(x))`. Accepted mass is `min(p(x),q(x))`. The rejected branch
has probability `1-A` and residual mass `max(p(x)-q(x),0)/(1-A)`. Their sum is
`p(x)`. Applying this identity at each realized prefix gives the target chain
law **without independence of acceptance events**. It requires the recorded
`q` to be the proposal's actual law and each target row to represent that prefix.
Graph metadata, KDA rollback, sparse attention, TP synchronization and RNG
implementation must still satisfy those conditions on the real model.

This is a mathematical identity, not bitwise equivalence with plain sampling.
The implementation has fp32 probabilities/CDF reductions and finite RNG coins.
Its serial kernel contains a last-vocabulary-token fallback if the residual or
CDF is numerically degenerate; theoretical zero-residual rejection has zero
probability. Hard out-of-support checks remain useful. Native `sampling_seed`
seeds verification coins but does not currently seed sampled-q draft generation.
Do not require candidate/plain token equality under the same seed. Use the
production unseeded path for the main distribution qualification.

## Exact-ID generated-prefix comparison

`lib/bench/glm53-generated-prefix-check.py` has four commands: `collect`,
`replay`, `compare` and `draws`. It uses only `/server_info`,
`/v1/loads?include=core` and `/generate`. Artifacts use the existing tested server
configuration whitelist, not raw launch arguments/credentials.

Tokenize the chosen fixture text once with the parent harness or `/v1/tokenize`
under the lease. Persist those exact IDs and reuse them across arms. A fixture is:

```json
{"groups": [[{"label": "c1-sampled", "input_ids": [1, 2, 3],
  "max_new_tokens": 64, "temperature": 1.0, "top_p": 0.95}],
  [{"label": "c4-a", "input_ids": [4, 5, 6], "max_new_tokens": 64},
   {"label": "c4-b", "input_ids": [7, 8, 9], "max_new_tokens": 64},
   {"label": "c4-c", "input_ids": [10, 11, 12], "max_new_tokens": 64},
   {"label": "c4-d", "input_ids": [13, 14, 15], "max_new_tokens": 64}]]}
```

The displayed IDs only illustrate the schema. Use actual GLM fixture IDs covering
code, prose and reasoning; include C1 greedy and an additional C4 greedy group.
Keep the same fixtures, server capacity, cadence, chunk and graph configuration
for both arms. Initially use roughly 5–15K contexts and 32–64 output tokens. After
these pass, add the 100–115K cached-main plus short-agent geometry and DSA boundary
cases. Generation ignores EOS so the bounded requested count is unambiguous.

1. On plain, `collect` records exact output IDs and raw output logprobs.
2. On plain, `replay` scores its own generated IDs. This is the geometry control.
3. On NEXTN, run graph smoke first, then `collect --expect-spec`. Every request
  must show actual target verification, positive proposed-draft counts and a
  nonempty **list** histogram indexed by width. Only widths 2 and 4 may occur;
  its count sum must equal `spec_verify_ct`, its `(width-1)` weighted sum must
  equal proposed drafts, and the acceptance rate must match correct/proposed.
  This prevents prefill-only and zero-proposal passes.
4. Return to plain and `replay` the candidate's exact generated IDs, then compare
   offline. Do not detokenize and re-tokenize the suffix.

Example commands, executed by the parent in the appropriate arms:

```sh
python3 lib/bench/glm53-generated-prefix-check.py collect \
  --url "$arm_url" --fixtures "$fixture_ids" --out "$plain_trace"
python3 lib/bench/glm53-generated-prefix-check.py replay \
  --url "$arm_url" --trace "$plain_trace" --geometry serial --out "$plain_control"
python3 lib/bench/glm53-generated-prefix-check.py collect \
  --url "$arm_url" --fixtures "$fixture_ids" --expect-spec --out "$nextn_trace"
python3 lib/bench/glm53-generated-prefix-check.py replay \
  --url "$arm_url" --trace "$nextn_trace" --geometry serial --out "$nextn_replay"
python3 lib/bench/glm53-generated-prefix-check.py compare \
  --trace "$nextn_trace" --replay "$nextn_replay" \
  --control-trace "$plain_trace" --control-replay "$plain_control" --out "$comparison"
```

Replay sends `input_ids=prompt_ids+generated_ids` and
`logprob_start_len=len(prompt_ids)-1`. The deployed `Req._compute_max_prefix_len`
caps prefix-cache matching there. Thus a cache hit cannot skip scoring the
generated suffix. The result processor returns one null entry for the last prompt
token, followed by every generated token's raw input logprob; the client checks
the entire ID sequence and null placement. A matching cached Mamba checkpoint can
require additional recomputation before this index. Record `cached_tokens`, the
chunk size and resolved pool geometry. No cache flush is necessary or performed.

The first output comes from prefill. The comparison reports it separately and
excludes it from the decode/verify metrics. Replay is still prefill computation,
not a forced plain decode step. Run serial replay first, then optional
`--geometry matched-submission` for both control and candidate replays to expose
prefill batching differences. Concurrent HTTP submissions and sampled scheduler
counts do not by themselves prove an actual C4 verify graph; use captured graph
width/timing evidence from the same arm.

Default provisional score gates are max absolute logprob error
`max(0.002, 2*plain_control_max+0.00001)` and absolute mean NLL shift
`max(0.0005, 2*abs(plain_control_mean)+0.00001)`. These are qualification thresholds,
not universal FP error bounds. Predeclare changes before viewing candidate
results. A required max-error tolerance above 0.02, or mean tolerance above 0.005,
produces **INCONCLUSIVE_CONTROL** rather than silently widening the gate. A scalar
score pass cannot rule out redistribution among other vocabulary tokens.

## Full vocabulary and greedy controls

Use a separate small fixture with at most 32 total outputs and at most eight per
request, e.g. one C1 greedy request, one C1 sampled request and four concurrent
sampled requests, each producing four tokens. Add `collect --vocab-size 154880` in
both arms. This returns full raw target rows for committed outputs, including
native verification. It is intentionally expensive and excluded from throughput
benchmarks.

Replay these small traces with `--point-positions 0,1,3 --point-budget 8` on plain.
For selected output position `i`, the point probe submits exactly
`prompt_ids+output_ids[:i]` and requests one output plus full vocabulary scores.
It scores the whole distribution for that generated prefix, not just the sampled
ID. Probes are serial cached-prefix prefill calls. The comparison reports raw TV,
raw KL, max logprob drift, reconstructed top-p TV/support, cutoff margins/ties,
and greedy argmax/margin, with the same plain-to-plain full-vector control.

Full-vector metrics are diagnostics, not part of `PASS_RAW_LOGPROBS`. Require an
explicit full-vector review before stochastic promotion. Set a TV tolerance from
the matched plain control with a predeclared hard cap; inspect support changes
and near-cutoff ties rather than treating raw logprobs as filtered logprobs.
For greedy cases, require the committed token to match plain's argmax when its
top-two margin exceeds twice the measured error of those logits/logprobs. A
changed token at a near tie needs a documented numerical review. Greedy exact
match does not qualify the temperature-1 path.

HTTP raw log-softmax allows a float64 reconstruction of the filtered distribution.
GPU fp32 softmax/cumsum may differ near the cutoff; the scripts report this limit.
For literal comparison with the actual sampler tensor at an ambiguous boundary,
capture the rank-zero filtered `p` from the verify path in a separate supervised
diagnostic or choose a fixture with a stable cutoff. Do not claim that HTTP
logprobs expose the exact fp32 filtered tensor.

## Bounded end-to-end sampled-law check

Repeated one-output requests only test prefill sampling. Instead choose a natural
fixture whose first target top-p support is a singleton: raw top-one probability
must be **strictly greater than 0.95**, with a safe margin. Its first token is then
the same anchor in every temperature-1/top-p-0.95 request. Choose the state after
that anchor to have a nontrivial next-token distribution (top-one below 0.8), and
inspect the complete candidate/plain target rows for that exact prefix first.
Do not force an anchor using a bias that also alters the next-token law.

`draws` submits independent two-output requests. In NEXTN every response must have
a positive `spec_verify_ct`; the second committed output exercises verification
at the fixed anchored prefix. It checks the anchor, the observed raw logprobs
against the fixture law, proposed/correct counts and width histograms. It records
only aggregates/ranges and the fixture hash, avoiding thousands of duplicated
long prompt-ID arrays. Request seeds are omitted. Use one fixture for C1 and four
for the concurrent case, keeping each fixture's law separate.

Prepare each draw case from the reviewed full-vector trace:

```json
{"cases": [{"label": "anchor-a", "input_ids": [1, 2, 3], "anchor_id": 4,
  "anchor_raw_logprobs": ["full raw vocabulary row for output 0"],
  "target_raw_logprobs": ["full raw vocabulary row for output 1"]}]}
```

The vectors must contain numeric logprobs in token-ID order; the strings above
describe the schema. Run `draws --fixtures FILE --rounds 1024 --max-seconds 450`
on the corresponding plain and candidate arms, adding `--expect-spec` for NEXTN.
Prepare a separate law from each arm's own reviewed target row: sampler fidelity
to candidate `p` and candidate/plain target agreement are separate questions.
Do not substitute independent samples from plain for the candidate reference law.

The checker selects the top 16 token bins plus one tail bin from the reference
law before viewing draws, checks any out-of-support token, and applies simultaneous
Hoeffding bounds with a family error probability allocated across fixtures.
At 1024 draws for one fixture, family alpha 0.001 gives an absolute bin-error
bound about 0.0714; four fixtures give about 0.0760 each. These checks reject
coarse errors such as accidental greedy verification but do not resolve a 0.1%
shift. Report the actual bound, counts and elapsed time. The wall budget is checked
between rounds; in-flight requests can extend it by their HTTP timeout. An early
budget stop returns **INCOMPLETE_DRAWS**, never a qualification pass.

The concentration bound assumes fresh independent request draws at the same fixed
conditional prefix. It does not assume independence between acceptance events,
between positions in one generated sequence, or between model-generated prefixes.
The main workload remains unseeded T1/.95; seeded replay is a separate diagnostic.
Complete these checks before using sampled acceptance/output speed as evidence of
a lossless full-model improvement.

## Offline verification

```sh
python3 lib/bench/test-glm53-generated-prefix-check.py
```

The optional `--source /path/to/site-packages/sglang` fixture, run with a
Torch-capable CPU interpreter, AST-extracts and executes the actual installed
functions. It checks full-vocabulary gather alignment for B1/W4 and B3/B4/W2,
padding/reordered `accept_index`, identity-chain layout, top-p masks, deployed input
result assembly, and cache-prefix bounds. It does not import the runtime, create
TP groups, or initialize CUDA. The standard-library fixture mocks `urlopen` at
the real request boundary to cover endpoints, exact-ID/null alignment, trace-hash
binding, credential whitelist, fixed-anchor failure and incomplete-draw handling.
An exact rational-probability rejection identity and biased-frequency negative
control provide additional CPU checks. These do not replace the live model gates.

## Frozen minimal campaign fixtures

The prepared exact IDs are in
`artifacts/glm53-campaign/codex/quality-plan-v1/` in the campaign repository.
The [plan manifest](../lib/bench/results/glm53-quality-plan-2026-10-09.json) is
byte-identical to its `plan.json`:
`1e2ff26c61340c49053a26f4a63055b5141f526cb853dc8ff0e9dca059f61f81`.
The [command protocol](../lib/bench/results/glm53-quality-protocol-2026-10-09.json)
contains stage-specific argument vectors; substitute the parent's arm/output
paths and execute each live stage only in its designated arm under the lease.

* `score-ids.json`: C1 greedy, C1 sampled, C4 sampled and C4 greedy groups;
  ten requests producing 32 tokens each. There are 320 outputs, **310 after
  prefill**. Four prompts contain 3869, 3788, 4708 and 4168 IDs, covering scheduler,
  model/MoE code and serving prose. They use the checkpoint's GLM template with
  `clear_thinking=true` and `reasoning_effort=low`, without DeepSeek role wrappers.
* `full-ids.json`: C1 greedy, C1 sampled and four C4 sampled requests, four outputs
  each, for 24 full raw vocabulary rows. Replay with
  `--point-positions 1,3 --point-budget 12`, so **every** C1/C4 case gets two
  generated-prefix probes after prefill. Starting with position zero would spend
  the small probe budget on prefill and leave some C4 verification rows unchecked.
* `anchor-screen-ids.json`: 32 frozen natural repository-code continuations, each
  exactly 1025 IDs and producing two tokens. The 1024+1 layout permits a cached
  checkpoint before the final input token when checkpoint grids divide 1024;
  actual cache-hit ranges must still be checked live. These are sampler fixtures,
  not evidence of chat-response usefulness.

Use `collect --warm-prefixes` for both arms. It serially warms every distinct
input prefix with one **unscored** output before submitting the real groups.
Warmup can never satisfy the NEXTN verification gate. This avoids cold prefill
staggering the nominal C4 group, but actual graph/timing evidence remains necessary.

The matched plain control must use adaptive prefill **off**, short indexer graph
**off**, pool 196608, context 131072, running cap four, chunk 1024, memory fraction
0.83 and cadence one, along with the same common kernel flags as NEXTN. A profile
arm with adaptive prefill enabled is unsuitable as this quality control. Record
the sanitized actual launch environment because custom environment flags are not
all exposed by public `/server_info`.

`glm53-quality-fixtures.py select` examines the plain screen in frozen label
order. The first four eligible cases must have first-token raw probability above
0.9505 and second-token raw top-one below 0.75. It writes a hashed selection and
five confirmation requests: the first case in C1 and all four in C4. **Freeze this
selection before loading NEXTN.** Fewer than four eligible cases stops the plan
as inconclusive. A separately frozen wider plain search is possible before any
candidate results; do not change eligibility or choices after observing NEXTN.

Collect full-vocabulary confirmation rows on plain and NEXTN using that same
selection. The offline `laws` command checks exact IDs, the same fixed anchor,
singleton support, nontrivial second-token law, stable cutoff, and actual
nonzero NEXTN proposals before writing each arm's own C1/C4 law files. A failed
confirmation cannot become a draw-test pass.

Predeclared draw budgets are **C1 180 seconds plus C4 270 seconds**, 450 seconds
per arm in total, with **1024 rounds each**. C4 has four separate fixed-prefix
laws, so each arm supplies 5120 second-output draws. Set C1 family alpha 0.0002
and C4 family alpha 0.0008, giving total family alpha 0.001 per arm and the same
per-fixture Hoeffding bin-error bound **0.07669** at 1024 draws. Budget exhaustion
is incomplete; do not reduce rounds after viewing the result. In-flight HTTP
timeouts can extend these soft budgets, so the parent retains its outer deadline
and restoration supervision.

Initial preparation used the installed CPU runtime with tokenizers **0.23.2**,
Transformers **5.17.0**, and `TokenizersBackend`. Local-file-only loading and
`trust_remote_code=false` were enforced. Direct `tokenizer.json` IDs matched HF
encoding and actual template tokenization; the latter returns a mapping in this
runtime and the helper handles its `input_ids` explicitly. Only `prepare` needs
these libraries; selection, law preparation and live clients use the standard
library. Reproduce into a fresh directory with the installed runtime's
`sglang-python` entrypoint, which takes a **script filename**, using
`HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false` and:

```sh
sglang-python lib/bench/glm53-quality-fixtures.py prepare \
  --campaign-root /path/to/artifacts/glm53-campaign \
  --model-dir /models/GLM-5.3-Flash-FP8 --out /fresh/existing/output/directory
python3 lib/bench/test-glm53-quality-fixtures.py --plan /path/to/quality-plan-v1
```

This plan can qualify the checked generated-prefix scores, inspect twelve full
target distributions, and detect coarse sampled-law errors at five fixed prefixes.
It cannot establish full-model exact equality, long-context/dynamic-arrival
behavior, functional coding reliability, physical DRAM traffic, or roofline
performance. All of those conclusions require their respective live evidence.
# Restoring parent arm driver

`lib/bench/glm53-quality-arm.py prepare` snapshots the protocol, exact-ID
manifests, helper sources and campaign guards. It checks the launcher's runtime
pin and runs CPU guard/fixture checks plus the pinned installed-source logprob
tests. This command performs no HTTP, SSH, GPU or service operations. Give it a
fresh `--out` bundle directory, explicit `--runtime`, `--serve`, and the frozen
`--plan` directory. Review the printed bundle SHA before live use.

The parent runs `plain`, `nextn`, then `replay` as separate stages. Every stage
requires the caller's already-held exclusive campaign flock, waits for idle,
checks the four scheduler environments and resolved configuration, then restores
production inside that lease. Exact chat `42`, a final strict idle poll, absent runtime drop-ins, active
production services and unchanged boot IDs are required for a restored receipt.
Partial startup, quality failures, timeouts, SIGINT and SIGTERM enter the same
restoration path. Local child process groups are cleaned before their leaders
are reaped, including descendants left by a successful command.

For example, after preparing and reviewing the bundle, run this in a dedicated
parent shell; the inherited FD is verified against the real cluster lock:

```bash
G=/mnt/Home/src/nixos-config/artifacts/glm53-campaign
B="$G/codex/quality-arm-v3"
O="$G/runs/codex-nextn-quality-v1"
exec 9>"$G/cluster.lock"
flock -w 7200 9
python3 "$B/src/lib/bench/glm53-quality-arm.py" run \
  --stage plain --bundle "$B" --out "$O" --lock-fd 9
```

Exit that shell to release the lease. The next dedicated shell uses the same
bundle/output and `--stage nextn`; the final one uses `--stage replay`.
NEXTN requires a passing, restored plain receipt with unchanged selection,
confirmation IDs and reference laws. Replay also requires the corresponding
candidate receipt. A failed or incomplete stage cannot authorize its successor.

The stages preserve all 22 frozen protocol commands. The two draw commands have
180+270 seconds of soft measurement budget and 200+290 seconds of hard process
deadline, including bounded final request/report overhead. The predeclared
quality-stage deadlines are 1200 seconds for plain and NEXTN, and 600 seconds for
replay, excluding startup/restoration. Progress receipts record every phase and
output hash. Both initial and final idle polls require running requests, waiting
requests, waiting uncached tokens and active tokens to be nonnegative integers
and all zero. Statistical sample counts stay fixed at 1024 per fixture; timeout
or incomplete draws fail without weakening the count after seeing results.

The matched normal launcher path uses PM4, the common qualified kernels,
cadence1, adaptive0, indexer0, total-token pool196608, context131072 and four
running requests. Cache-depth diagnostics stay off. Sampled graph timing stays
on every32 executions with eight event slots. Four-node journals are filtered at
the remote source to the timing-field whitelist and severity counts before
being persisted. Per-rank monotonic clock marks bracket the C4 draw command.
Actual C4 target `DECODE` (plain) and `TARGET_VERIFY` with eight live rows (NEXTN
width2) records inside each of those four local intervals are required; concurrent HTTP submissions
and width histograms alone do not establish C4 graph coverage. The receipt says
`PASS_STAGE`, which retains the narrower quality meanings in the frozen
protocol; it is not a certificate of exact distribution or physical roofline.
