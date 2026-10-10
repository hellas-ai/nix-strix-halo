This is a local exact-ID request fixture for the default-off eager MoE operand
collector. It submits no request and binds no runtime or capture namespace.
`data/requests.json` contains the ten measured input arrays, ten separate
warmup payloads, four native batched `/generate` payloads and the collector's
exact peer binding objects. `data/prompts.json` retains the source messages and
serialization parameters; the inventory contains file hashes and counts.

The source is the authoritative OMP static graph fixture-v2 (manifest
`77cd6ce3844f517f40953a18511c93edf85dbcdade140d757f534df8afed14c3`,
code `ce26cd0ab0d95b7f56f86b272a3bb80f5262f39c925c827e4271e9f7e309b5e4`).
The generator executes its actual initial-main and independent-review message
assignment ASTs with fixed diagnostic nonces. It uses the actual installed
SGLang Pydantic tool models, reasoning validator and pure render-and-encode
method, with the installed checkpoint tokenizer/template, tools, `auto` tool
choice and low reasoning effort. Native sampling is ordinary temperature1,
top_p.95; it supplies no grammar, forced IDs or speculative/reference options.
The main input array is identical between C1 and C4 for each length; RIDs and
cache salts remain independent. The prompt serialization is preserved, but
this does not reproduce generated
multi-turn/tool history or the OpenAI frontend's output processing/grammar.

| Cohort | Sealed prompt token counts | Prompt+64 outputs, rounded to64 |
| --- | --- | --- |
| 14k-c1 | 14500 | 14592 |
| 14k-c4 | 14500 +3×7586 | 37632 |
| long-c1 | 114998 | 115072 |
| long-c4 | 114998 +3×7583 | 138112 |

The 14k C4 layout is one 14.5K main and three approximately 8K independent
review peers, matching OMP concurrency. It differs from the earlier producer
source proposal's four approximately 14.5K peers. All individual prompt+output
windows fit 131072, and every cohort fits the 196608 token-pool budget. At least
four running request slots are needed for C4. These are explicit token bounds,
not measured GPU memory: cached/active KV and recurrent-state availability
must be verified during collection. The observer retains its5MiB/rank total
file bound; this fixture loads no model/draft or device tensors. Local request
and prompt files occupy less than 12MiB.

For each cohort, complete the four (or one) **unselected** `-warm` RIDs
sequentially, using the measured peer's exact input IDs and cache salt with
max_new_tokens1. Then issue the sealed native batch with distinct measured
RID strings and the corresponding per-peer salt list, max_new_tokens64. Keep
ordinary EOS behavior. Warm outputs are not appended to sealed input IDs.
Warmup RIDs do not match any collector cohort, so cannot consume four-step
counters. No request retry is implemented. Release the preceding cohort;
older cache entries may be evicted rather than counted as live reserved KV.

Warm reissue avoids the ragged cold case where8K peers finish before the115K
main starts decoding, but does not guarantee M4. Record actual cached depths,
residual prefills, ordered peer identities, sequence lengths and slots. Four
actual eager DECODE forwards with the complete sealed peer set are required;
early EOS, eviction or admission delay yields incomplete coverage. A row set
bound in the plan or one batched HTTP submission is not simultaneous-decode
evidence. Sequence windows are `[prompt_tokens+1, prompt_tokens+64]`, not
assertions of which four forwards will be observed.

The actual native `GenerateReqInput` accepts list RIDs without rewriting them
and per-peer salt lists. A scalar batch RID would be suffixed `_0`, `_1`, etc.,
so measured payloads use explicit lists even for C1. Source/CPU checks execute
the real dataclass normalizer and item extraction; duplicate/short RID lists,
short/non-string salt lists and corrupted IDs/bindings are rejected. The real
producer validator accepts these peer objects while its namespace remains
unbound; CPU metadata controls show reordered peers are matched by identity
and warmup RIDs are ignored. These controls are not native GPU execution.

Default/source plan and focused validation:

```sh
python3 -B lib/bench/experiments/glm53-moe-decode-requests-v1/prepare.py
python3 -B lib/bench/experiments/glm53-moe-decode-requests-v1/test-fixture.py
```

Reproduce into a fresh directory using the installed tokenizer environment
(the wrapper accepts a script path; bytecode suppression is an environment
setting):

```sh
USE_TORCH=0 USE_TF=0 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 \
  /nix/store/ixij0z28hx9j656rk2vw6l71aj4hi94d-sglang-rocm-gfx1151-0.5.20/bin/.sglang-python-wrapped_ \
  lib/bench/experiments/glm53-moe-decode-requests-v1/prepare.py --out /tmp/glm53-moe-requests-FRESH
```

Installed Transformers imports Torch/Triton despite `USE_TORCH=0`; GPU
initialization remains false and the generator blocks lazy/device init before
tokenizer work. All model/tokenizer reads use local files. No native timing,
model quality, route frequency or hardware bandwidth is qualified here.
