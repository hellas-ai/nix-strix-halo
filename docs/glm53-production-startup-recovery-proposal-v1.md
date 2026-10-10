# Bounded startup recovery proposals

This is a source-reviewed proposal for root, without an executable recovery
driver or live authorization. The user has requested that the separate
Claude session remain running. Neither proposal signals that session,
provides fleet exclusivity, deploys an image, or changes model arithmetic.
Root's saved CPU observations place rank 0 in HSA signal polling during
executable loading for WORLD initialization. The v24 kernel collection
contains earlier GPU page faults and failed MES responses on rank 0. These
observations motivate a recovery decision but do not establish a runtime or
hardware cause. Root already tried an unchanged coordinated restart, which
did not achieve readiness; neither proposal repeats that trial blindly.

The source-pin receipt is
`lib/bench/results/glm53-production-startup-recovery-proposal-v1.json`.
Locally installed `l32sbq.../bin/glm53-serve` embeds the NSR runtime observed
in saved launcher metadata. Its line 29 checks `GLM_PM4` before adding the
bootstrap and exporting the custom HIP/HSA paths. This identifies an
eligible source, not the current unit's actual ExecStart. Root must attest
that binding before either operation.

Both proposals use these preconditions and evidence rules:

1. Retain the same open exclusive `cluster.lock` description through all
   phases and health checks. Validate device/inode, require separate fresh
   SH and EX probes to conflict, then attest EX on the inherited description.
   Never upgrade an inherited SH lease. An unrelated Claude or hardware
   action can still interfere; this lease does not exclude them.
2. Use a fresh, nonsymlink private result namespace. Bind the support source
   hashes and known saved boot/PID births, then capture current four-node
   boot, unit MainPID/birth, cgroup process membership, effective ExecStart
   hash and allowlisted executable paths, drop-in hashes and selected GPU
   client ownership. Saved identities are an expected reference, not a live
   attestation. A changed boot, source, unsupported override or unexplained
   client is a preflight failure requiring root review.
3. Preserve `50-path.conf` with SHA
   `004b712a80eaee4b45ea92e07ad6a7e441444599faaf87c11ffd02db99ae009a`;
   require no experiment override, including `99-glm53.conf`. Preserve other
   benign drop-ins only if separately reviewed and pinned. The unit command
   must retain its packaged launcher, rank/host arguments and lifecycle
   `/tmp/ds41-gpu.lock`, rather than a campaign `glm_rank.sh` command.
4. If the API responds, require all seven authoritative load counters to be
   zero before stopping. Busy or malformed responses abort. If the API is
   unavailable, record its failure type/hash and the failed health state;
   proceeding then requires root's explicit unhealthy-production recovery
   authorization. Unavailability is never an idle PASS.
5. Capture the current selected kernel fault counters/window and GPU-client
   membership before stop and after stop. Stop all four units concurrently
   through systemd and wait for completion, inactive units and absence of
   their prior cgroup/GPU clients. Do not signal model PIDs through an owned
   helper cleanup table. Foreign GPU clients or surviving unit clients
   invalidate a controlled recovery precondition.
6. Every SSH/helper is an exec-gated new-session owned child, with a durable
   PID/birth/boot receipt before command release, WNOWAIT leader retention,
   bounded descendant cleanup and zero-owned certificates. Remote mutation
   stages need the same durable intent, deadline and cancellation marker as
   read-only guardians so a delayed SSH cannot apply an old action. This
   requires a newly reviewed mutation schema; the frozen B3 query guardian
   is read-only and must not be treated as an existing mutation interface.
   Unknown stdout/stderr is bounded and hashed before persistence. No raw
   environment, command line, journal or credentials are archived.

The frozen B3 `transport.Adapter.remove` delegates to `glm_arm.sh --remove`.
That shell restarts units and returns 0 without checking individual parallel
stop/start results. Its installation path also retries re-provisioning after
reboots. Reuse its reviewed lease, identity, ownership and strict health
contracts; use individually checked fixed service stages for these
proposals. Do not use the shell's retry loop or substring-42 readiness test
as a success gate.

## PM4-off fallback differential

Install exactly these UTF-8 bytes, including the final newline, at
`/run/systemd/system/glm53-serve.service.d/99-codex-pm4-off-startup-v1.conf`
on all four hosts after the complete stop:

```ini
[Service]
Environment=GLM_PM4=0
UnsetEnvironment=DS41_PM4_CLR DS41_PM4_ROCR DS41_PM4_SITE DEBUG_HIP_GRAPH_PM4 DEBUG_HIP_GRAPH_PM4_UNQUALIFIED DEBUG_HIP_GRAPH_PM4_SPLIT PYTHONPATH
Restart=no
```

The `UnsetEnvironment` line prevents an inherited bootstrap from defeating
the launcher's skipped PM4 branch. `Restart=no` bounds failed launches to one
controlled start per host. Both are temporary lifecycle/selection controls;
ExecStart, model/runtime package, graph enablement, rank geometry, transport,
cache paths and arithmetic remain the reviewed production settings. A
preflight must reject other inherited injection variables, rather than
silently change them. Install with a fresh exclusive file, fsync/readback
the same hash on every host, daemon-reload, and recheck boots and the base
command. No closure copying is needed if the guarded production closure is
already present; a missing source/closure aborts this proposal.

Start all four once, checking every systemd result. Capture new PID/birth
identities and filtered startup milestones. Attempt exact untrimmed `42`
with `finish_reason=stop` within 600 seconds, then one independent chat
within 60 seconds and strict seven-counter idle within 30 seconds. If the
API is absent at the deadline, capture a bounded source-pinned process/map
and kernel summary and mark startup FAIL; do not restart again.

On all available Python launchers and schedulers, verify selected HIP and
HSA maps bind the wheel files listed in the receipt and that no custom PM4
HIP/HSA, PM4 bootstrap injection or profiler attachment is selected.
`GLM_PM4=0` alone and empty scheduler environment dictionaries are
insufficient. Ordinary wheel `librocprofiler-register` is not an injected
profiler. Filename/file-hash matches do not attest complete mapped-page
integrity. Require actual phase advancement and health evidence separately
from runtime-selection evidence.

In `finally`, independently stop all four once, remove only the owned
override after checking its exact hash, daemon-reload, and re-attest base
ExecStart and original drop-in hashes. Start original production once and
attempt ready600, independent chat60, strict idle30, final snapshots and
owned cleanup. Preserve new production PIDs after this authorized restart;
require stable boots, then unchanged final PID/birth identities across chat.
Always attempt chat and final idle independently even if another check
fails. Failed restoration remains `FAIL_RESTORATION`, with no health PASS.
Do not leave a delayed recovery queue or claim the default runtime is
healthy merely because the temporary file was removed.

This comparison selects wheel HIP/HSA on the same kernel/GPU boot. It is not
a GPU reset. Existing MES/page-fault state can make both selections fail;
such failure cannot rule out a PM4-specific effect. Success likewise does
not identify the individual PM4 change responsible or qualify model quality.

## Single rank-0 reboot proposal

Root obtains the necessary hardware-action authorization after the fresh
client/source proof is reviewable. The only reboot target is **strix-3**.
Stop and attest all four TP peers first as above. Under the same EX lease,
submit exactly one orderly systemd reboot of rank 0 through an owned fixed
action. An SSH disconnect is an expected possibility, not proof that a
reboot occurred. Do not use KVM reset, PCI reset, driver unloading or reboot
another node as an automatic fallback.

Bound reconnection to 180 seconds. Require the returned host to be strix-3,
its boot ID to differ from the recorded old boot, and the other three boots
to remain unchanged. Rank 0's signed image may auto-start its normal unit
before SSH returns; explicitly stop that new unit and attest its clients
gone before preparing the synchronized start. No persistent unit mask or
image modification is proposed to suppress this normal boot behavior.

The reboot removes runtime drop-ins. Restore only the already reviewed
benign rank-0 `50-path.conf`, if absent, with these exact bytes:

```ini
[Service]
Environment=PATH=/run/current-system/sw/bin
```

Require the pinned hash above. If a different file already exists, source
paths/closure are missing, or the boot's base command differs from the
recorded production command, stop and record the failure for root review.
Do not substitute a historical launcher or silently copy a candidate
closure. Re-attest the same production executable/source pins and benign
drop-ins on all four; all experiment overrides must be absent. Daemon-reload
and issue one coordinated start of unchanged production.

Attempt ready600 with exact untrimmed `42` and stop, independent chat60,
strict idle30 and final four-node identity/source/drop-in checks. Rank 0 is
required to have the new boot; peers retain their original boots. Post-start
PIDs naturally differ from pre-stop PIDs and must remain stable across the
final checks. Inspect selected GPU-client and kernel projections separately;
API success is not proof of every device state. A readiness failure is
recorded as recovery FAIL, with no second reboot or blind restart. Always
complete owned helper cleanup and independent final health attempts before
releasing the lease. The foreign Claude session remains running throughout.

## Finite phase budgets

These are proposed wall-clock limits, not executed measurements. Root may
shorten them after reviewing current client and kernel evidence. Each start
occurs once; a single absolute outer deadline prevents phase retries from
resetting the total budget.

| Stage | Maximum seconds |
| --- | ---: |
| Current source/client/boot preflight | 120 |
| Each coordinated complete stop | 360 |
| Drop-in install or removal/readback | 60 |
| Each coordinated start submission | 30 |
| Rank-0 reboot submission plus reconnection | 180 |
| Exact readiness | 600 |
| Independent chat / strict idle | 60 / 30 |
| Final source/map/kernel snapshots | 120 |
| Owned remote/local closure | 90 |

Use an outer bound of 3,000 seconds for the PM4 differential plus one
original-production restoration, and 2,100 seconds for the single-reboot
proposal. Reserve the original-production removal/start/health budget before
the differential starts. The controller must still save a typed failure and
complete bounded cleanup when a phase cannot finish; it cannot label an
unhealthy cluster restored to satisfy the deadline.
