# Prospective two-shot MSAR TC0/TC106 control

This unrun component changes only the application's QP traffic class. Four
fresh process groups run TC0, TC106, TC106, TC0 sequentially; each contains four
TP ranks and two identical proven b61p two-shot handles. MSCCL++ caches its
environment, so each process sets the class before HIP initialization, `dlopen`,
or either first `env()` call. Both handles report their actual cached class and
the resolved library identity. TC106 is DSCP26 with ECN bits 2. The existing
DSCP26→priority3 mapping, PFC3 and global-pause policy receive no writes or
toggles from this fixture. With `--nic-counters`, each before/after snapshot also requires PFC priority3
enabled, DSCP26 mapped to priority3, and global RX/TX pause off. All tools and
the full observed policy must remain equal at every phase endpoint. These
snapshots do not prove there was no transient policy change during a phase,
and the QP getter does not prove on-wire classification.

The checkpoint archive and ixij runtime source pins in `shape-profile.json`
bind GLM's hidden4096: BF16 C1–C4 payloads 8192, 16384, 24576, 32768 bytes;
FP32 payloads 16384, 32768, 49152, 65536 bytes. The old hidden6144 supplemental
fixture and its results remain unchanged. Each phase retains the previous
mutating-input/special-bit/alias/odd-and-even graph checks and both proxy-core
placements. Timings label the handles `baseline-A` and `baseline-B`, both
two-shot. Cross-phase validation requires the same actual logical CPU/core
tuple and masks on each host. An inactive second proxy remains present; that
overhead is shared across classes and does not model production's one proxy.

The optional `--nic-counters` reads fixed `rx/tx_prio0/3` bytes, packets,
discards and pause counters immediately before/after each native phase and
before the final chat42. Missing driver counters are explicit. DCB pfc/app show and ethtool
`--show-pause` are read-only, bounded to five seconds per command with one MiB
outputs. The reader uses the same `sudo -n` Python route as the production
snapshot to avoid depending on unprivileged DCB netlink permissions. Actual
resolved tool paths/byte hashes and all raw stdout/stderr hashes
are retained; raw text is not. DCB falls back to the sibling of the resolved
`ip` binary when it is not exported globally. Unknown counter output is hashed. A reset, wrap, tool change or boot change fails validation. These
are NIC counters, not GPU counters. Shared physical ports and background
traffic prevent exclusive attribution; deltas can corroborate classification
but do not prove individual packets used a class or establish whole-model gain.

Root can review/freeze this fresh source after the compile-only preparation:

```sh
PY=/nix/store/d64q19q1xjdwfhqx6czvrjgrhq0n3lcc-python3-3.14.7/bin/python3
W=/mnt/Home/src/nix-strix-halo-glm53-trace-lifecycle-fix
G=/mnt/Home/src/nixos-config/artifacts/glm53-campaign
"$PY" -B "$W/lib/bench/glm53-msar-tc-abba-v1/prepare.py"
# Root only, after source review:
"$PY" -B "$W/lib/bench/glm53-msar-tc-abba-v1/prepare.py" \
  --freeze "$G/codex/msar-tc-abba-arm-v1"
# Use the exact resulting manifest SHA; root owns future execution:
setsid --fork --wait "$PY" -B "$G/codex/msar-tc-abba-arm-v1/outer.py" \
  --manifest-sha256 ACTUAL_REVIEWED_MANIFEST_SHA --nic-counters --run
```

Default commands create no lease or child. The parent acquires one real EX
description, inherits it into every owned child and retains it through cleanup
and health checks. Native rank/guardian bounds are 300/325 seconds, each
concurrent phase has 350 seconds, and the full outer bound is 6000 seconds,
including staging, evidence collection and independent cleanup/health. Eight
distinct bootstrap ports 58631–58638 use the existing rank0 cx5fabric0 address.
Per rank, each phase requires 12 bit-check rows (260 paired comparison calls),
32 timing rows and 34 affinity attestations. Each timing measurement retains
20 warmups, 1000 eager calls, 1000 event-timed calls and 2000 graph calls. This
is four bounded component phases, not four serving deployments.

The existing remote guardian/launcher stop and ownership helpers are retained.
All rank evidence is fetched before raising launcher failure. Success requires
16 complete remote reports, unchanged four production PID/birth/boot/dropin
snapshots, exact42 with stop, seven integer-zero idle fields, and local/remote
owned-zero closure before closing the lease. A numerical or cleanup failure
remains failed. No QoS service, serving configuration or foreign process is
changed.

The new bench compiled on CPU for gfx1151; generated outputs were not executed.
The baseline `.so` is byte-identical to the proven b61p component output. Eight
focused CPU groups exercise actual guardian callbacks/arguments, strict TC and
shape schemas, unchanged cleanup AST, default no-child behavior and counter
parsing. The saved compilation receipt is
`G/codex/msar-tc-abba-offline-build-v1/compile-receipt.json`, SHA
`bb4b948d134847544c07b70d800c19ad5db77ed184a9b31f488d26fb6cddf6a2`.
Repository receipts bind the source, candidate manifest and build. Native bits,
RDMA performance, on-wire classification and model-quality/performance claims
remain unassessed until root executes and evaluates the reviewed fixture.
