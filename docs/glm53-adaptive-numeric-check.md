The adaptive OMP comparison reduced cold TTFT from 242.17 to 195.14 seconds
on approximately 115K prompt tokens. Its sampled outputs differed, and the ON
parent's restoration failed during subsequently reported fleet boot activity.
The saved timing result does not establish numerical equivalence.

This small check reuses the reviewed OMP parent's ownership, exclusive lease,
startup and restoration paths on ixij/jf8. The jf8 launcher retains the same ixij runtime and adds the declarative shell
tool dependencies; restoration removes 99 and falls back to the current
y217/nsr2 production unit without creating 50. The only OFF/ON environment difference
is `SGLANG_GLM53_ADAPTIVE_PREFILL`. Both numerical lanes enable the existing raw
forced-DECODE reference and retain cadence 4, PM4, the 196608 pool and graph
buckets 1/2/3/4. Diagnostics and prefill geometry tracing remain off.

The preserved corrected-cache-tail token contexts produce final prompts of
1277, 7581 and 7707 IDs, cold and cached. Expected cached depths are 1024/7168.
The 448 filler and 1600 seed remain one ordered batch; the 7580 long seed precedes
both long cached targets. Independent cache namespaces and confirmed idle cache
resets separate every pass. Counts prove restored depth, not snapshot contents
or the exact interior chunk chronology.

Static NORMAL durably seals all output IDs before any forced pass. Warm targets
then follow their corresponding cold target's IDs, so each compared conditional
prefix is identical. Static A/B and adaptive A/B each capture 32 outputs for
scores and 4 for full vectors. The static lane submits 54 request rows through
48 generate calls; the adaptive lane submits 36 rows through 32 calls. Each
collection is bounded 600s within the owned 900s measurement; each
restoring parent has the existing 3000s outer bound.

The existing finite/aligned logprob parser is reused. Every prescribed position
must occur exactly once on all four unit journals with its ID and sequence
length: position 0 EXTEND, positive positions DECODE, raw logprobs before forcing.
The existing node filter persists only allowed metadata and hashes. Chosen-ID
limits are calibrated from static A/B with floors `.002/.0005` and caps
`.02/.005`; adaptive repeats and cold/cached comparisons cannot widen them.
An invalid static control is inconclusive. Position0 and full-vector TV/support
metrics at positions 1/3 are diagnostic; there is no sampled-law or full-vector
PASS. Normal-to-forced preservation is not newly qualified by this check.

Root can review and later run the published supervisor with the pinned Python:

```sh
/nix/store/d64q19q1xjdwfhqx6czvrjgrhq0n3lcc-python3-3.14.7/bin/python3 -B /mnt/Home/src/nixos-config/artifacts/glm53-campaign/codex/adaptive-numeric-supervisor-v1.py --run
```

Without `--run`, it only prints the local plan. All output names must be fresh.
Root must first establish current production health after the reported boots;
this source preparation performs no live operations. Numerical interpretation
requires the per-rank coverage file together with the numeric assessment and
the original parent/outer restoration result. Later health cannot rewrite a
failed original restoration.

Root completed the new OFF/ON collection and independent restoration on
2026-10-10. Both parents exited zero and restored production; both numerical
assessments are `FAIL_BOUNDED_CHOSEN_ID_CHECK`. The combined archive is
`lib/bench/results/glm53-adaptive-sealed-prefix-numerical-2026-10-10.json`,
SHA `49fda5c0b55a88b46cca292c6d7ee308bbbd9e6be40c8d51b217f08d15e8e849`.
The supervisor's `COMPLETE_OFF_ON_SESSION` denotes successful collection
and restoration, with numerical equivalence explicitly unassessed.

Static A/B and adaptive A/B repeat chosen-ID logprobs exactly. The resulting
static chosen-ID limits remain `.002` maximum and `.0005` absolute mean NLL;
neither arm widened them. Static cold/cached partial-1277 comparisons
already exceed the limits: maximum positive-position difference `.093087`
in scores and `.134817` in the full-vector pass. The same input/output IDs
are used for every corresponding comparison. Static versus adaptive
scores reach maximum `2.284065` on the cached append context, while the long
7581 context stays below `.000607`. The append full-vector TV diagnostics
also change substantially; no full-vector quality PASS is asserted.

Both arms share sealed-ID SHA
`3604f9da8192d140aeb88dc16e7bf1717a1191d486e51bbcd1bd3009b9a16b0b`.
Every rank has all 444 prescribed reference records, including 408 positive
DECODE positions. The only environment difference is adaptive 0/1. Both
parents passed boot/drop-in restoration, exact `42`/`stop`, seven-zero idle
and owned-zero cleanup under one actual EX session. Adaptive remains
unpromoted. The static cached-prefix discrepancy must be isolated, and the
source-level fused/unfused arithmetic differences investigated, before
using this performance candidate as a qualified model configuration.
