This is a prospective node-local CPU diagnostic. It has not been run against a
system bus or deployed. Importing the module and running its tests do neither.

The separately callable `inspect-watchdog` mode performs two read-only
`get-property` calls for `RuntimeWatchdogUSec` and `RebootWatchdogUSec`. It requires
typed unsigned 64-bit responses and records boot IDs before and after. The
values describe the current manager configuration/override. They do not prove
the hardware's programmed timeout, successful watchdog initialization, or the
setting during a previous boot. Zero disables the configured runtime watchdog;
UINT64_MAX is the special infinity/default value. The source configuration has
a 15-second fleet default overridden by 60 seconds for these machines, but that
does not attest the deployed configuration.

The exact busctl source distinguishes property variants (`data` is a scalar)
from method replies (`data` is an argument array). The parser enforces each
operation's shape rather than accepting both representations interchangeably.

The root reviewer can independently run that mode after approving the pinned
binary and helper. A node invocation has this shape; substitute an approved
absolute Python/helper path, node's actual busctl SHA256, hostname, and a new
task-owned persistent output directory whose parent already exists:

```sh
setsid --wait PINNED_PYTHON PINNED_HELPER/collector.py inspect-watchdog \
  --busctl /run/current-system/sw/bin/busctl --busctl-sha256 ACTUAL_NODE_SHA256 \
  --hostname strix-1 --out NEW_TASK_OWNED_DIRECTORY
```

No entrypoint performs installation, SSH, model requests, service changes or
reboot operations. The controller must lead its own session. Its boot/PID/birth
receipt is fsynced before queries. Each child starts behind an exec gate; its
exact PID/birth/session and argument hash are fsynced before execution. The
approved ownership implementation reserves child leaders with WNOWAIT until
cleanup, handles inherited/adopted forks, and only signals owned identities.
Successful and failed queries receive cleanup receipts; final cleanup checks
all owned descendants. A helper killed by a machine shutdown may have no final
receipt; that is incomplete evidence, never a clean completion.

The prospective `monitor` mode first makes the same watchdog inspection, then
uses `busctl --json=short monitor` with method-call match rules restricted to
login1 `Reboot`/`RebootWithFlags`/`ScheduleShutdown` and systemd1 `Reboot` or the
three StartUnit variants for fixed halt/poweroff/reboot/kexec/soft-reboot targets.
It has a five-second readiness deadline and a 1–900-second observation window.
The private abstract sd_notify socket validates SCM_CREDENTIALS against the
owned busctl PID/birth; READY=1 follows successful BecomeMonitor in the inspected
source. No pager, authorization agent, or arbitrary service auto-start is used.

Raw JSON only exists transiently in node-side pipes/memory. Before any file or
stdout write, the collector validates the fixed method/path/unit/schema and
removes the payload, unique sender name, and all other fields. Unknown content
and stderr become byte counts and SHA256 hashes. It never reads environment,
command lines, prompts, stacks or journals. A request is fsynced before sender
resolution, so a disappearing sender cannot erase that observation. Resolution
uses two GetConnectionUnixProcessID lookups around a pidfd and stable /proc birth
reads. Disconnection, PID reuse, a zombie or lookup failure yields UNPROVABLE;
it never assigns a guessed birth. The requester can be an intermediary such as
logind, rather than the original user/remote controller. The collector does not
establish request success or reboot causation.

Queries have two-second bus timeouts and three-second controller deadlines.
The reused cleanup has bounded TERM/KILL waits, followed by bounded reap/reader
joins. Conservative user-space bounds are 65 seconds for inspection and
observation-window plus 140 seconds for monitoring, excluding filesystem/kernel
stalls. A reviewing parent should additionally reserve an owned external timeout
and cleanup plan. Queue overflow is counted; the output never claims complete
coverage. Output belongs in a task-owned persistent directory, not solely /run,
so a reboot does not erase the already-fsynced observations. No existing paths
are chmod/chowned, and no previous frozen helpers are changed.

The system-bus observation has explicit blind spots:

- Local root manager clients can connect directly to `/run/systemd/private`.
  A system-bus monitor cannot see this. Ordinary systemctl reboot first tries
  login1, while force/fallback routes can use the private manager socket.
- The narrow match rules use the approved well-known destinations. Calls sent
  directly to a unique destination name are outside this observation scope.
- PID1 SIGRTMIN+5 starts reboot.target; +15 selects immediate reboot. +3/+4/+6/+7
  and +13/+14/+16/+17 select halt/poweroff/kexec/soft-reboot variants. SIGINT can
  invoke the Ctrl-Alt-Del policy. These routes do not need a system-bus request.
- Direct reboot syscalls, kernel panic/lockup, hardware/firmware/KVM reset,
  watchdog expiry and internal service failure actions can bypass this bus.
- A scheduled request may have preceded the observation window, or the bus/
  monitor may terminate before a final record. Absence of a request proves no
  cause. A StartUnit sender can be logind forwarding an earlier request.

The source receipt pins the locally available systemd 261.2 source tree and the
specific functions inspected, plus configuration and helper hashes. This tree
is available through another retained derivation. The current local busctl's
recorded deriver is missing, so exact source-to-binary derivation correspondence
is unproved. Its binary is separately hashed. Deployed node source/version,
binary hash, DBus permissions and an actual benign monitored-method control
still require root review and qualification. The tests are parser, identity,
actual-method and source checks; they do not claim a real bus or trace run.

Run the CPU checks with `python3 test-collector.py`. They call no subprocesses,
signals, system buses, SSH or tracing. Source results are in `results/`.
