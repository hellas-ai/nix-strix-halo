# Independent health parent for duplicate-DECODE v2

`lib/bench/glm53-duplicate-decode-parent.py` wraps the frozen duplicate driver
`aafd88434015ab17d9d640f21abdb83f62c6a14eecb305330ef24e0c09dcc1f8` using the
reviewed safe-v3 helper manifest
`436ab874c9bb2bb7f436fd51d0d3e372759bc3396357fc21e30e2bfcad5b2fb0`.
It is a separate source from the unchanged forced-v1 outer parent
`d9288a31e473afd3c958113c72ecd62cf0a73dab98b1bd6e3253c3e41672a55f`.

The default output is `G/runs/codex-duplicate-decode-control-v2`; independent
health checks go in the sibling `-root-checks` directory. Both names must be
unused, including dangling symlinks, before loading helpers and again under the
actual cluster lease. An optional safe `--label` names a fresh repeat archive.
Neither archive is reused or overwritten.

Without `--lock-fd`, the parent obtains a nonblocking EX flock itself. With an
inherited descriptor it duplicates that descriptor, proves an EX lock already
exists and attests the supplied open description against the exact cluster-lock
inode. SH and unlocked descriptors are refused without upgrading them. The
lease stays held through every final check; closing the duplicate leaves an
inherited caller's descriptor locked.

Before the driver, the parent checks strict idle and all four active production
units, 99-drop-in absence, boot IDs and hashes of all benign drop-ins. In its
`finally` it attempts every host's bounded snapshot, including when another host
fails, compares the four boots/drop-ins, and requires strict final idle. Extra
owned-process cleanup requires an exact filename bijection between nonempty
`*.owner.json` and `*.cleanup.json` ledgers and every cleanup reporting PASS with
zero descendants. Missing, extra or renamed receipts fail the gate. Frozen
helper/driver inventories and outer source bytes are checked again.

The inner `duplicate-decode-receipt.json` must bind the exact frozen bundle,
report independent restoration, and agree with the driver exit code and
`decode-control.json`. Every sealed run file is hashed again, required A/B,
reset, coverage and configuration files must exist, and before/after scheduler
identities must agree. False sampled-law, candidate-quality and normal-unforced
preservation markers are preserved. A failed or missing inner receipt cannot
become a qualified result merely because outer production health is good.

The outer result records raw `inner_driver_exit` separately from `wrapper_exit`.
`qualified_control_status` is null unless all outer gates and the complete
restored control receipt pass. `INCONCLUSIVE_CONTROL` remains inconclusive and
exits 1 even when its completed diagnostic arm passes restoration. No sampled
law, candidate quality or performance PASS is implied.

The frozen entrypoint is `G/codex/duplicate-decode-parent-extra-checks-v1.py`:

```sh
python3 -B /mnt/Home/src/nixos-config/artifacts/glm53-campaign/codex/duplicate-decode-parent-extra-checks-v1.py
```

Use `--lock-fd 9` only when that descriptor already holds EX on the exact
`G/cluster.lock`. This document is a handoff, not evidence that an arm ran.
`python3 -B lib/bench/test-glm53-duplicate-decode-parent.py` reproduces the local
CPU checks with mocked live helpers, real flock and actual lease attestation.
It checks both pinned inventories, namespace refusal, inherited/self ownership,
inner receipt binding, all-four final attempts, restoration identity, strict
idle failures and cleanup bijection. No HTTP, GPU, SSH or service calls are used.
