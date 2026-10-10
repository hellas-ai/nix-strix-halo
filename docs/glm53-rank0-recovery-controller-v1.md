# Rank-0 reboot controller draft

`lib/bench/glm53-rank0-recovery.py` defaults to source/local plan output.
`--preflight` collects unit configuration, cgroup identities and proc FD GPU
clients without stopping, starting or rebooting a unit. `--execute-approved`
requires a separately hashed approval plan bound to a completed, cleaned
preflight and these exact controller bytes. No mode has been executed
remotely by its author; the five accompanying checks are local only.

Root must review the complete source and retain one open EX lease across
preflight, the authorization wait and execution. Both invocations attest
that their inherited descriptor currently holds EX using the pinned B3
lease helper. Matching saved device/inode alone does not prove that the
description was continuously held between invocations. Root's lease holder
is responsible for that continuity; the controller does not assert it.

After root's read/compile, a preflight invocation uses the pinned standard
Python and an already inherited exclusive descriptor:

```sh
/nix/store/d64q19q1xjdwfhqx6czvrjgrhq0n3lcc-python3-3.14.7/bin/python3 \
  lib/bench/glm53-rank0-recovery.py --preflight --lock-fd 9 \
  --out /mnt/Home/src/nixos-config/artifacts/glm53-campaign/runs/codex-rank0-preflight-NEWLABEL
```

Descriptor 9 is an example; do not acquire a replacement lease implicitly.
No `--execute-approved` command is proposed before actual preflight and
authorization review. A successful preflight writes `approval-template.json`
with `approved=false`. Root supplies the reviewed authorization receipt hash
in a new approval file, pins that file's hash and invokes an independently
fresh `codex-rank0-approved-*` namespace. The original preflight/controller
copy is never overwritten.

Snapshots hash normalized ExecStart argv after removing systemd's dynamic
execution metadata and hash the sorted declared unit environment. Only
strict launcher/flock/fragment paths and file pins are exposed. Declared
unit environment is not a complete effective process environment proof.
The only accepted base command is the L32/NSR production launcher with the
original flock, rank and host arguments; other bindings abort without fixes.
Benign `50-path.conf` is the only supported drop-in. GPU-client reads open
proc files, not device files; errors and other clients fail the guards.
These finite snapshots do not guarantee exclusion of later foreign activity.

Approved execution issues one stop request per peer and polls to completed
inactive/empty-cgroup/zero-client proof, bounded by 350 seconds. It then
requests one orderly strix-3 reboot, waits at most 360 seconds for its new
boot, verifies unchanged peer boots, stops rank-0's possible auto-start and
recreates only the lost pinned PATH file. It verifies original command,
declared environment, fragment, launcher/runtime and drop-in hashes before
one all-four start. Exact readiness is bounded by 600 seconds, independent
chat by 60 and strict idle by 30, within an overall 2,100-second execution
budget. No second reboot or blind restart occurs after failure.

Remote stages use pinned exec-gating ownership helpers and a new narrow
fixed-action guardian. Shared, hashed tickets contain expected configuration,
source, action, expiry and approval pins. A stage's shared cancellation file
must be durable before its final cancellation SSH. A failed marker write
is retained as a failure, skips that stage's SSH and permits independent
stages and local aggregate cleanup to continue. The actual-method local
failure test checks those attempts and the preserved failure receipt.
Deadline checks require the observed node clock
to fit a loose request/response bound; this is a refusal guard, not a claim
that node clocks are synchronized for analysis.

Cancellation discovers only an exact private source/context/hash command
tuple to close the guardian's pre-receipt gap, without persisting raw argv.
It seeds no service identities. Historical anchors are not WNOWAIT-reserved
children of the cancelling process: cancellation uses birth/boot pidfd
signals, records each signal pass and derives remaining identities from
actual scans. It does not call group-kill cleanup or claim anchor retention.
Normal local/helper children retain the pinned gated-child lifecycle.

Expected configuration is retained before the first mutation and updated
when the new rank-0 boot is attested. Readiness failures still trigger
independent final chat, idle, snapshots/config checks and owned closure.
Failures remain typed failures; stopping peers or requesting reboot does
not itself qualify production health. The foreign Claude session remains
running and unsignaled. No numerical, performance, full runtime or fleet
exclusivity claim follows from this controller.
