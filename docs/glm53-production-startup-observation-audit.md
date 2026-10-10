# Startup observations remain inconclusive

The completed v10 collector preserves four selected stop/start sequences in
the journal window `2026-10-10 02:34:00–02:46:30 UTC`. Unit starts span
`02:34:25.926690–02:34:25.946295 UTC`. Each sampled unit is active with zero
reported restarts and the same MainPID and boot as the saved recovery's final
snapshot. No selected API-listen, exception, exit, or kernel-error pattern
appears in this projection. These bounded absences neither identify nor exclude
a startup cause. Linux `MemAvailable` is 119,799,268–121,994,152 KiB, or
114.2495–116.3427 GiB; it does not measure GPU allocation or model readiness.

Root session `38531` completed v11 with collector exit 0, but its result is
`INCOMPLETE_READONLY_STARTUP_OBSERVATION`: all four queries failed and `nodes`
is empty. No process, wait-channel, socket, or loaded-runtime conclusion can
be drawn. The 22 saved files certify four local diagnostic SSH child cleanup
pairs and a local aggregate with zero owned descendants. No exported remote
cleanup certificate was collected by v11. V10 separately contains four
exported remote aggregate-zero certificates and four local cleanup pairs.

The exact v11 source builds service rows in local dictionaries. They never
flow into `diagnostic_known`, ownership scans, or cleanup. The pinned identity
reader performs reads only; the supervisor seeds ownership from its own
exec-gated new-session child and its descendants. CPU checks execute the
actual reader and scan functions on controlled rows: an unrelated service
tree stays outside the owned set, stale PID births cannot select it, and
real ancestry remains the ownership criterion. Neither collector module is
imported or executed by the auditor.

The locally installed `db3` launcher has a standard-Python staging preflight
that reads verification metadata and stats checkpoint files before execing
SGLang. In the local `96558` source, HTTP startup waits through scheduler
initialization; the scheduler-ready loop checks child liveness every five
seconds but has no overall deadline while children remain alive. Those source
stages offer hypotheses for subsequent observations. Their execution by the
current production processes, the loaded runtime, and the actual stall stage
are unproven by v10/v11.

The reproducible auditor and eight CPU checks live in
`lib/bench/fp8-route-transpose-wrapper/audit-startup-observation.py` and
`test-audit-startup-observation.py`. The independent receipt
`8154b85e6b46d5f082df392c4050d8073449433b75d79cfe6ae01971bf801454`
binds both completed run inventories, source/function pins, and explicit
incomplete-observation limits. No SSH, API, GPU, service, or signal action was
performed by this review. Production health and numerical/performance
qualification remain false, with no cause assigned.

V12 retained the same query AST and added hashed failure locations. Root
session `42456` completed with exit 0 and an incomplete collection. Its four
query receipts point to line 59, the strict wait-channel label assertion,
followed by the node wrapper's child-exit assertion. This is a collector
validation failure location. The rejected value was not persisted, so empty
or unavailable labels cannot be distinguished from other nonmatching labels
using these records. Failure precedes descriptor enumeration; it establishes
neither a descriptor-cap failure nor a future successful cap check. All 22
saved files and four local cleanup pairs are independently audited; remote
cleanup certificates and process observations remain missing. Three added
CPU checks reject altered failure classes/locations, raw content, and absent
completion. The v12 receipt is
`bbbeb32623c7222d2d36081a51caebeca619cfa3700ab031581e162584d29307`.

V13 session `40412` completed with four process observations, four exported
remote aggregate-zero certificates, and four local cleanup pairs. Its 22-file
inventory binds 17 sampled service processes with stable recovery unit
PID/birth/boot identities. Each launcher advertises the `nsr2b0ff...` runtime
in argv, not `96558`. Returned sockets include established connections to
distributed port `51041`, but no API `31041` listener in the captured TCP
scope. Wait-label classification records nonempty unrecognized labels as
`OTHER_HASHED`; no sampled task is classified `UNAVAILABLE_EMPTY`. Threads,
socket ownership and argv paths do not attest loaded libraries, GPU work or
model state, and this collection is not atomic. Five CPU controls validate
identity, ancestry, histogram/hash scope and socket holder/port negatives.
The independent v13 receipt is
`41514d3d1df4b291a843b210973d36a02cbcdf8eef0b395183135a8021a46165`.

V14 session `21603` collected source-pinned log milestones in the longer
fixed window ending `03:01:20 UTC`. Each `configuration_logged` PID matches
the v13 NSR launcher, and each `distributed_begin` PID matches its sampled
child. Begin messages occur `02:34:42.929570–02:34:51.592799 UTC`. These
positive messages demonstrate INFO journal routing for those milestones;
the earlier v10 filters had omitted them. No distributed-end, weight-load,
or graph-capture milestone is selected afterward. This narrows the observed
progress boundary without proving which operation blocked or excluding a
later logging change. The 24 saved files, four local cleanup pairs and four
remote aggregate exports are verified, with three additional CPU controls.
The v14 receipt is
`723e0e7133a1776871f85aa194350370a018280548dd38e24ec28200a06cd451`.

In the corresponding local NSR source, `init_torch_distributed` brackets
backend and memory setup, group creation, conditional device collective
prewarm/synchronization, optional gated launch, and distributed pre-model
memory measurement and balance checks. Socket establishment cannot identify
one of those operations as the cause or prove device communication complete.
The source pins, log fragments and sampled ancestry supply a bounded
diagnostic lead; production health and the actual loaded runtime remain
unqualified. All earlier incomplete collections are preserved.
