This separate prospective helper inspects `glm53-serve.service` on any of the
four named nodes. It has not been called against a live service. It does not
change the requester/watchdog helper or any previously frozen source/receipt.

The entry is `inspect-service.py`. Root must review and pin a node's systemctl
binary, the helper and its two adjacent support files before execution. Launch
it in its own session, with a fresh task-owned output directory whose parent
already exists:

```sh
setsid --wait PINNED_PYTHON PINNED_HELPER/inspect-service.py \
  --hostname strix-4 --systemctl /run/current-system/sw/bin/systemctl \
  --systemctl-sha256 ACTUAL_NODE_SHA256 --out NEW_PERSISTENT_TASK_DIRECTORY
```

Only two fixed `systemctl show` queries execute. `--all` ensures an empty
DropInPaths is printed, and property filters select ActiveState, SubState,
MainPID, NRestarts and DropInPaths. Fixed source-derived service-state enums and
uint32 counters are required. Missing, duplicate or other properties fail
closed. Validated properties are persisted separately before later inspection
work, so partial failure does not erase a successful query. Raw output and
stderr are never stored or transported; unapproved output is hash/count only.

The helper records boot before/after, a pidfd and stable process birth when a
positive MainPID remains provable, or an explicit NOT_RUNNING/UNPROVABLE result.
It inventories loaded and on-disk unit drop-ins in fixed standard systemd
directories. Only approved unit paths and content hashes are persisted; expected
runtime 50-path.conf and 99-glm53.conf presence is explicit. A symlink may resolve
to /nix/store, but not arbitrary non-unit paths. File/count limits are 256KiB and
64 files. The inventory is a contemporaneous observation, not an atomic snapshot.

PASS means the diagnostic was captured and owned processes cleaned; it does not
mean the service is active, the model is healthy, or a restart cause is known.
Inactive/failed/auto-restart states are useful outputs, not preflight failures.
NRestarts is current manager metadata, not a historical reboot count.

The controller's exact PID/birth/boot and helper/binary hashes are fsynced before
any child query. Child commands remain behind exec gates until their PID/birth/
session ownership receipt is fsynced. Five-second query deadlines, bounded
TERM/KILL/reap/readers and final aggregate descendant cleanup reuse the reviewed
collector implementation. Child leaders remain reserved via WNOWAIT through
their individual cleanup. The aggregate uses historical identities and makes
no leader-reservation claim. The conservative user-space bound is 70 seconds,
excluding filesystem/kernel stalls; root should also provide an owned external
timeout and cleanup plan. No installer, SSH, API, journal reader, service
mutation or model request exists in this helper.

`owned-query.py` contains selected AST-identical functions from requester
collector SHA07e04b213e012e836f48992c64d8f2ef420ad35199bbd3a01b15a9c78eff02cb.
`owned-process.py` is copied unchanged from the previously reviewed ownership
code (SHAbd52ce852f4c08890b5f21f5069fcbc0f021d21cfa444c55d3ad2390cc89107e).
The nine tests are pure CPU/source tests; they execute no processes, signals,
buses, tracing, SSH, service or API operations. Run `python3 test-inspect.py`.

For a follow-up cause diagnostic, prepare a separate bounded node-side journal
classifier rather than persisting raw messages. Select only this unit and PID1,
classify fixed service lifecycle/exit/signal/OOM/watchdog/job-failure records,
and output timestamp/boot, approved class, numeric exit/signal when exact, and
hashes for other text. Keep failed assertions, unknown message content, worker
tracebacks, environment and credentials out of transport and files. A finite
time window plus separately owned exec-gated journal child and explicit zero
descendant cleanup is required. That classifier is a proposal here, not code
that was run or a claim about the present restart cause.
