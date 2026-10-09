# Fleet reboot interference

Another active Claude thread issued explicit remote `systemctl reboot`
commands during three root-owned model runs. Independent local transcript
inspection and netconsole records match all five affected host/command pairs:

| Command time in Zurich | Hosts | Claude transcript line |
| --- | --- | --- |
| 2026-10-09 22:35:37.477 | strix-1, strix-4 | 8621 |
| 2026-10-09 23:42:56.240 | strix-4 | 9057 |
| 2026-10-10 00:05:37.804 | strix-1, strix-4 | 9195 |

Each host logs orderly reboot 5.567–6.824 seconds after its corresponding
command. The [attribution receipt](../lib/bench/results/glm53-reboot-external-command-attribution-2026-10-10.json)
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
60 seconds; the deployed setting was not assessed. These observations establish
external reboot interference without assigning a GPU or watchdog fault.

The model arm's exclusive campaign lease remained held during the latest reboot
command. That lease did not isolate the experiment from this other session.
The shadow-off and PM4-off arms remain invalid. No hardware utilization,
arithmetic comparison or performance winner is qualified by those runs.
Root requested approval to pause the separate Claude session, PID 2567550,
birth tick 141549878, and its local descendants. No signals, reboot, reset or
HID reports were issued by this task. Production PATH recovery uses a separate
reviewed parent after the failed arm releases its lease; it does not validate
historical failed arms.
