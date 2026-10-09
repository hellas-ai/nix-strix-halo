# Prospective forced-DECODE reference

The original plain numeric control failed before NEXTN qualification. This arm
reuses its exact input and 320 score/24 full-vector output IDs, forcing every
committed ID only after the sampler captures untempered, unmasked target
logsoftmax. It gives a decode reference for those generated prefixes. It does
not sample or certify the target law, select replacement anchors, widen the
original .02/.005 numeric caps, or authorize NEXTN performance work.

The frozen driver bundle is
`artifacts/glm53-campaign/codex/forced-reference-arm-v1`, manifest SHA
`f2ab4b1c3d4d09686a0d72bcebe55932b3295a7f3879f79455f9c06f29720165`.
Fixture v4 SHA is
`dcff3266df023376e21904e548bc2533e2080c02adc30c60174617a415ee00e4`.
The bundle pins runtime `zm7d3v2fi4wn4xswc0b5pxsj8wy896gx` and launcher
`fz2x8xncsh9gd9mfsld4j8mfil5p8ff1`, from package source `c8d25105`.
Its corrected wheel-layout 0061 patch and installed-source test are included by
hash; earlier fixture and quality bundles remain immutable. The compact source,
artifact, configuration and budget inventory is in
[the protocol receipt](../lib/bench/results/glm53-forced-reference-protocol-2026-10-09.json).

The original normal settings are static 196608 tokens/.83, context131072,
chunk1024, cadence1, maxrunning4, PM4=1, BF16 shadow minimum16, adaptive0 and
indexer0. `disable_overlap_schedule=false` means overlap is enabled. The only
new launch flag is `SGLANG_GLM53_FORCE_DECODE_REFERENCE=1`; runtime and launcher
pins also change to install the reviewed reference hook. The driver reads,
without injecting, actual scheduler sanitation/original-logprob/WAR values,
including absence, pinned false defaults and inferred effective values. When
sanitation is enabled the raw scope is explicitly after sanitation. Before and
after scheduler PID/birth/configuration and source readback must be identical.

The parent invokes the following only while it holds an inherited exclusive
cluster lock on FD9. The driver verifies the lock, strict initial idle, private
rank/arm/bootstrap sources and all frozen hashes before mutation:

Root also reviewed a separate [outer parent](../lib/bench/glm53-forced-reference-parent.py).
It acquires the actual exclusive lease and invokes the immutable driver in the
same process. Its additional checks independently attempt all four final
snapshots, compare complete benign drop-in path/hash lists and boot IDs, and
require strict idle and zero owned cleanup. The driver alone checks production
active/99 absence and boots but does not compare benign drop-ins. The
[outer-parent review](../lib/bench/results/glm53-forced-reference-parent-extra-v1-root-review-2026-10-10.json)
records all 35 reference and 23 helper pins, identical reviewed restoration code,
and independent CPU lease/failure controls. No live reference has run.

The root-owned entry is:

```sh
python3 -B lib/bench/glm53-forced-reference-parent.py
```

The lower-level driver entry, with FD9 already holding the lease, is:

```sh
B=/mnt/Home/src/nixos-config/artifacts/glm53-campaign/codex/forced-reference-arm-v1
G=/mnt/Home/src/nixos-config/artifacts/glm53-campaign
python3 -B "$B/src/lib/bench/glm53-forced-reference-arm.py" run \
  --bundle "$B" --out "$G/runs/codex-forced-reference-v1" --lock-fd 9
```

Startup is capped at720 seconds. Score collection, full collection, serial
score suffix replay, and serial full suffix/point replay each have300-second
caps inside a1200-second reference-stage deadline. Full point replay retains
positions1,3 and exactly12 points. Progress events and owned-child receipts are
persisted. Numeric records are filtered on each node before SSH; unknown hook
fields and other child output are hashed before persistence. No raw environment,
server arguments, launch commands or journal messages are stored.

Every prescribed position must have a unique record on all four ranks,
EXTEND at0 and DECODE thereafter, with matching request hash, token ID,
CPU sequence length and scheduler PID. Both C4 score groups must contain actual
batch4 DECODE records on every rank. The full-vector C4 counts are reported
separately; zero does not establish full-vector C4 geometry. Full vectors must
be aligned, complete and finite. Diagnostics compare the original generated
logprobs with forced decode and compare forced decode with prefill replay;
no numeric or sampling PASS is manufactured from structural coverage.

On launch, collection, timeout, interruption, restart or numeric failure the
driver removes the runtime drop-ins, checks actual production answer42, waits
for all four strict load counters to reach zero, verifies production service
state and the same four boot IDs, and checks every owned process cleanup.
Failure to restore is a separate failing receipt. The frozen source must also
match after the arm. The package and driver CPU checks passed without HTTP,
GPU, SSH or service operations; the live reference has not run.

The local numerical-position audit is reproducible with:

```sh
python3 -B lib/bench/glm53-numerical-reference-audit.py --out /tmp/glm53-reference-audit.json
```

[Its receipt](../lib/bench/results/glm53-numerical-reference-audit-2026-10-09.json)
binds the extra numeric-control parent reviewed source, all frozen inventories,
the original trace/replay hashes, 36 finite normalized full vectors, and actual
installed-source cold/warm position checks on both runtime pins. The original
numeric control remains INCONCLUSIVE. A numerical-control PASS calibrates the
own-generation suffix replay only; common-original and full-vector TV/support
results are diagnostics. `mean_nll_delta` is NLL of the first trace minus NLL of
the second reference. No result in this audit establishes a sampling-law PASS.
