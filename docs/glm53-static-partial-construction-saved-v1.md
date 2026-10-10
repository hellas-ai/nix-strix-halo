# Static partial-prefix construction: numerical failure, restored

The completed static control fails the original chosen-ID limits. Its A/B
replays are exact. Cold input and an independently seeded 1024-token prefix
also agree exactly, while the original packed construction differs from both.
This narrows the observed difference to these construction paths without
identifying a kernel, state-copy or scheduling cause.

The [compact archive](../lib/bench/results/glm53-static-partial-construction-saved-independent-v1.json)
has SHA256 `5dfe3bc000b8f8efe8daa02cac8864a27a7eea53093afe5f1fa39e9be618cc6a`.
Its campaign copy is
`artifacts/glm53-campaign/codex/static-partial-construction-saved-independent-final-v1.json`.
The [saved-only extractor](../lib/bench/glm53-static-construction-saved-archive-v1.py)
reads all four original numeric files, independently recalculates the chosen
comparisons and scans every saved full-vector position. It hashes rather than
copies the two approximately 57 MB vocabulary-array files. Reproduce into a
fresh path with:

```sh
python3 -B lib/bench/glm53-static-construction-saved-archive-v1.py --out /tmp/static-construction-fresh.json
```

| Comparison, each A/B phase | Positive chosen positions | Max absolute logprob delta | Mean NLL delta |
|---|---:|---:|---:|
| Cold minus aligned cached, scores | 31 | 0 | 0 |
| Cold minus aligned cached, full | 3 | 0 | 0 |
| Cold minus packed cached, scores | 31 | 0.09308660589158535 | +0.004781743335526346 |
| Cold minus packed cached, full | 3 | 0.13481736183166504 | +0.03902712961037954 |
| Packed minus aligned cached | Same counts | Same maxima | Opposite signed means |

All three targets use the same 1277 input IDs and prescribed sealed output IDs:
32 for scores and four for full. Reported cache hits are respectively 0, 1024
and 1024. Source groups preserve the packed 448-token filler plus 1600-token
seed, and the separate aligned 1024-token seed. The original A/B controls have
zero error, so the unchanged absolute/mean limits are 0.002/0.0005. Position zero
is diagnostic and excluded from those positive-position limits: packed versus
cold/aligned differs there by 0.007894828915596008.

At all four full-vector positions, cold/aligned and A/B have exact equality of
every saved value. Packed versus either alternative differs in all 154880
JSON-decoded vocabulary values at each position. The maximum absolute vector
deltas at positions 0/1/2/3 are 2.234457015991211, 2.135435104370117,
2.990182876586914 and 2.3897972106933594. These are diagnostic distribution
observations, not a sampled-law qualification. The archive's vector hashes
encode decoded values as little-endian FP64; they do not attest GPU storage bits.

The source and restoration envelope is complete: 87 arm files and 12 supervisor
files are inventoried; all eleven launch/source pins, the reused fifteen-file
control bundle, and the three pinned outer ownership modules verify. The
historical reused control manifest names 96558; the actual saved request
environment names ixij/jf8, adaptive OFF, forced reference ON and cache-depth /
geometry tracing OFF. Requested PM4=1 is retained as configuration, without an
assertion about the backend actually replayed.

The exact original output seal is preserved. Each rank has the expected 228
forced records, including 204 positive DECODE positions, with the matching
request hashes, committed IDs and sequence lengths; no malformed hook records
are present. This proves the observed forced-mode coverage, not state contents,
per-layer arithmetic or complete computation geometry.

Fifteen parent-local children and one outer child have paired zero cleanup
receipts. The supervisor retained the same open exclusive lease through cleanup
and then closed it; its aggregate makes no child-leader reservation claim.
Parent exit 0 means collection and restoration completed, independently of the
numeric FAIL. Final production chat is untrimmed `42` with `stop`; all seven
integer idle counters are zero. All four boots and empty runtime drop-in sets
remain unchanged. PIDs/births change as expected across the intentional candidate
startup and production restoration.

No live requests, GPU initialization or fleet changes were made by the saved
auditor. There is no model-quality, sampled-law, physical roofline, fleet
exclusivity or cause PASS. Original arrays, assessments and control artifacts
remain unchanged.
