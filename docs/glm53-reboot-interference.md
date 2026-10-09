# Fleet reboot interference

Another active Claude thread issued explicit remote `systemctl reboot`
commands around three root-owned model runs. Independent local transcript
inspection and netconsole records match all five affected host/command pairs:

| Command time in Zurich | Hosts | Claude transcript line |
| --- | --- | --- |
| 2026-10-09 22:35:37.477 | strix-1, strix-4 | 8621 |
| 2026-10-09 23:42:56.240 | strix-4 | 9057 |
| 2026-10-10 00:05:37.804 | strix-1, strix-4 | 9195 |

Each host logs orderly reboot 5.567–6.824 seconds after its corresponding
command. The original quality arm had already failed its numerical control and
restored production before the first command; that reboot interrupted subsequent
fleet checks. The other two commands occurred during later arms. External
reboots do not explain the earlier numerical discrepancies.
The [attribution receipt](../lib/bench/results/glm53-reboot-external-command-attribution-2026-10-10.json)
binds the transcript prefix, command hashes, fixed control-token classification,
and birth-pinned current Claude identity. It retains no raw commands or foreign
conversation text. The former child-shell identity is root-reported; that shell
had exited before independent inspection. The thread is
`/home/grw/.claude/projects/-home-grw/b810a791-be20-4183-8be0-e7e602e36774.jsonl`.

[Filtered netconsole evidence](../lib/bench/results/glm53-reboot-netconsole-2026-10-10.json)
records orderly shutdown, reboot and fresh kernel sequences. Collector arrival
timestamps can include delayed boot printk batches. [Filtered central-journal evidence](../lib/bench/results/glm53-reboot-filtered-Loki-2026-10-10.json)
ends before the last shutdown requests and supplies no requester record.
The source default watchdog is 15 seconds with a local Strix override of
60 seconds. A later [read-only deployed inspection](../lib/bench/glm53-current-evidence/results/service-watchdog.json)
found current manager RuntimeWatchdogUSec of 60 seconds and RebootWatchdogUSec
of 30 seconds on strix-1 and strix-4. These current properties do not establish
hardware programming or the values at a historical reboot. The observations
establish external reboot interference without assigning a GPU or watchdog fault.

The model arm's exclusive campaign lease remained held during the third reboot
command. That lease did not isolate the experiment from this other session.
The shadow-off and PM4-off arms remain invalid. No hardware utilization,
arithmetic comparison or performance winner is qualified by those runs.
Root requested approval to pause the separate Claude session, PID 2567550,
birth tick 141549878, and its local descendants. The user answered **Leave it
running**. No signals have been sent to that external Claude session, and this
task has issued no host reboot, reset or HID reports. The user also confirmed
hardware or reboot activity since an earlier recovery; that answer supplies no
exact event time or requester for the fourth and fifth reboots. Production PATH
recovery uses a separate
reviewed parent after the failed arm releases its lease; it does not validate
historical failed arms.

A [fourth orderly reboot](../lib/bench/results/glm53-fourth-strix4-reboot-observation.json)
affected strix-4 at 00:22:37.982 Zurich on October 10
during PATH recovery v4. Its requester remains unassigned. The only recorded
recent tool command was later than the reboot record and did not match the
reviewed control-token classifier; this does not exclude an earlier background
request or a route that the classifier cannot recognize.
The [same-thread subagent follow-up](../lib/bench/results/glm53-fourth-strix4-reboot-subagent-followup.json)
found no recently modified logs in the specified window; it read only their
metadata. That result also leaves earlier background helpers unassessed.

Root [stopped and killed only its own birth-pinned v4 recovery helper](../lib/bench/results/glm53-production-path-recovery-v4-cancelled.json) after
independently verifying its nine completed owned-process cleanup pairs and
absence of remaining descendants. V4 is `INVALIDATED_INTERRUPTED`; its final
chat, idle and snapshot checks did not finish. A [fresh v5 recovery](../lib/bench/results/glm53-production-path-recovery-v5.json) subsequently
passed exact chat42, strict final idle, unchanged boots on all four hosts,
production service checks, preserved benign drop-ins, and all thirteen owned
cleanup checks. V5 establishes production health at its final idle check,
22:31:29.978 UTC, and does not qualify any interrupted numerical or performance
arm.

A [fifth orderly strix-4 reboot](../lib/bench/results/glm53-fifth-strix4-reboot-observation.json)
followed at 00:35:06.783 Zurich. The new boot's printk backlog arrived at
00:35:43.629. Its requester remains unassigned. The bounded preceding window
contains no panic or GPU-fault marker, which does not rule out a fault or missing
delivery. No tool command fields were recorded in the selected Claude thread
between 22:34:00 and 22:35:15 UTC; earlier background helpers remain unassessed.

The first duplicate-DECODE attempt subsequently
[failed preflight before any model arm ran](../lib/bench/results/glm53-preflight-refusal-readonly-snapshots.json).
Saved read-only snapshots found strix-4's new boot with MainPID zero and no
runtime PATH drop-in. A [fresh v6 recovery](../lib/bench/results/glm53-production-path-recovery-v6.json)
passed exact chat42, strict idle at 22:55:26.578 UTC, unchanged four boot IDs,
active production services, restored PATH, absent experimental overrides and
all thirteen owned cleanup checks. Its zero before-PID fields are explicit
sentinels; no unchanged-PID claim is made.

The fresh duplicate control `codex-duplicate-decode-control-v2-repeat1` then
passed its initial idle and production snapshots at 22:59 UTC. It is a numerical
repeatability test that completed with an outer-qualified
`PASS_DECODE_SELF_CONTROL` and production restoration at 23:14:13.827 UTC,
while the separate Claude session remained running at the user's direction.
Any observed interruption invalidates a matched arm;
the campaign lock alone does not prove fleet exclusivity.
The [independent saved-evidence archive](../lib/bench/glm53-current-evidence/results/duplicate-control.json)
binds all 55 sealed files, four-rank coverage, direct recorded-array equality,
and the completed outer health checks. Root reproduced both compact archives
locally with identical hashes and no live calls.

The recovered PATH is a runtime drop-in and disappears on reboot. The persistent
NixOS service fix adds `pkgs.gawk` to the unit's `path` in
`nixos-config/machines/x86/strix-halo/glm53-serve.nix`, commit `e4bef95`.
That configuration change is prepared and has not been deployed to the hosts.
