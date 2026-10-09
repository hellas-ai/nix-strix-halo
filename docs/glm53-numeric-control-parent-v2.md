# Prospective numeric-control parent v2

`lib/bench/glm53-numeric-control-parent-v2.py` derives from the reviewed parent
v1 source SHA `f75f8cf81c270f2f4207815e23b2d701dab09216b94b2edde0063182fa8acaa4`.
It is a separate source file; v1, its frozen bundle and the failed PM4-off v2
archive remain unchanged. Both exact numeric-control v2 bundle hashes, flags,
calibration caps and driver restoration behavior are retained.

A prospective fresh repeat uses:

```sh
python3 -B lib/bench/glm53-numeric-control-parent-v2.py \
  --variant pm4-off --label codex-plain-pm4-off-control-v2-repeat1
```

The parent itself acquires the nonblocking exclusive cluster lease and keeps
that same descriptor open through the frozen driver and final parent checks.
The label selects `G/runs/<label>` and a separate
`G/runs/<label>-root-checks`. Labels must match
`codex-[a-z0-9][a-z0-9_-]{0,63}`. Omitting the label retains the old default
name, which fails if its prior archive exists. Existing files, directories or
dangling symlinks at either destination are refused. Both destinations are
checked before helpers load and again under the actual lease before any live
helper call; checks-directory creation is exclusive. The frozen driver still
creates its own fresh output directory exclusively.

The parent preserves all four initial/final source-filtered snapshots, active
service and experimental99 absence, exact boot and benign drop-in path/hash
equality, final strict idle and zero owned process cleanup. Its restoration
body and snapshot/helper verification functions are structurally unchanged
from v1. The new source receipt adds the v1 source SHA, output label and variant;
this changes administrative provenance only. Failed restoration or incomplete
final evidence remains a failing result.

CPU checks run with:

```sh
python3 -B lib/bench/test-glm53-numeric-control-parent-v2.py
```

They cover bounded labels, both destination collisions, dangling symlinks,
a collision introduced after initial preflight, real EX/shared contention and
actual same-process descriptor attestation through final snapshots/idle. No
campaign files, frozen source, GPU, HTTP, SSH or services were changed. Parent
v2 has not been frozen in G or run against the fleet; root review and a fresh
label precede any prospective live repeat. The original PM4-off v2 remains
permanently unqualified.
