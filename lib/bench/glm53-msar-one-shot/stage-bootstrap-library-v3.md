The separate v3 staging adapter derives from the exact archived KDA helper
`kda-runtime-stage-v1.py` (125f1234…). It retains pinned startup Ops/Owned,
exclusive lease, bounded child cleanup, all-four production snapshot and idle
checks. The changed payload is the v3 bootstrap compile/profile and b61p library;
copying becomes four sequential `nix copy --to ssh://root@strix-N` calls, each
bounded at 120 seconds. The verifier only hashes files and checks the five store
paths present in the actual executable plus pinned Python. No library is loaded,
no bootstrap rank runs, and no service/NIC settings are changed. The adapter also
checks owner/certificate correspondence and retained EX proof before FD close.

The default prints a local plan and may show `bootstrap_frozen_ready=false`.
Root `--run` requires v3 manifest
`59b0dd8772a5fc4153e196fa2b8ebf837b4765e688810b991090cce12ddfc04c`,
a fresh `G/runs/codex-msar-bootstrap-library-stage-v3`, and a dedicated process.
Root can copy the reviewed source bytes to a fresh immutable G/codex filename,
then invoke its pinned d64 Python through `setsid --fork --wait`, with a 1000-second
outer bound. All final snapshot and idle checks and owned cleanup are attempted
after copy failure. The KDA helper, bootstrap v3 prospective pins, failed v2 arm,
and every frozen bundle remain unchanged. The two CPU groups use actual verifier
source and mocked orchestration; they do not qualify fleet staging or ownership.
