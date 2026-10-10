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

V17 session `85126` completed with four projected process observations. The
four scheduler processes accumulated 63, 63, 91 and 71 user CPU ticks over
their respective 0.62924, 0.63674, 0.91325 and 0.71438 second windows, with
`HZ=100` and zero system-tick increments. These `/proc/PID/stat` counters
cover all threads in each process and exclude child-process CPU. They show
approximately one user CPU per scheduler during independent node-local
windows; they do not attribute that activity to the sampled main thread.

All four schedulers report the same selected HIP, HSA, Torch HIP and RCCL
library filenames and file hashes. Their selected environment dictionaries
are empty, which does not establish that flags were disabled. The launchers
retain the selected `DS41_PM4_CLR`, `DS41_PM4_ROCR` and device-zero metadata.
These projections attest selected file names and bytes, rather than mapped
page integrity, complete loaded-code identity or a vendor-specific cause.

V18 session `57703` completed nonblocking, projected Python stack collection
for each launcher and its distributed-begin child. Launchers are sampled in
`engine._wait_for_scheduler_ready`. Rank 0's child is at NSR
`GroupCoordinator.__init__`, `parallel_state.py:386`, the device
`torch.ones` allocation. The other three children are at Torch
`distributed_c10d.py:2169`, the `ProcessGroupGloo` constructor, reached from
NSR's CPU-group creation at line 401. This is a sampled WORLD-group
initialization asymmetry. Python frames do not identify the native operation
consuming CPU or prove a GPU, PM4, HIP or collective-library cause. The
nonblocking snapshots may be inconsistent; their positive wall timestamps
and bounded monotonic capture durations do not attest synchronized clocks.

The independent v17/v18 receipt
`dd61c76f9f43f16552cd575b0908cd6fc6a3256e2c080a5df4d8ff812b3c1a67`
binds both 22-file inventories, stable service PID/birth/boot/parent
identities, source and selected-library pins, four local ownership/cleanup
pairs and four exported remote aggregate-zero certificates per run. Seven
CPU controls exercise the actual source projection on synthetic environment
files and reject corrupted identity, timing, source pins or stronger scope
claims. The auditor reads saved files only; collector modules are not
imported or executed. Production health, model readiness, numerical and
performance qualification remain unproven, with no cause assigned.

Reproduce the saved audit from the repository with a fresh absolute output
outside completed runs and frozen bundles:

```sh
python3 -B lib/bench/fp8-route-transpose-wrapper/audit-startup-observation-v17-v18.py \
  --completed-v17-session 85126 --completed-v18-session 57703 \
  --out /tmp/glm53-startup-v17-v18-independent-new.json
python3 -B lib/bench/fp8-route-transpose-wrapper/test-audit-startup-observation-v17-v18.py
```

V19's one-second CPU software-clock sample targeted only rank 0's scheduler
main TID. V21 decoded the same retained data into 49 identical 18-frame
callchains. The leaf is ROCr `InterruptSignal::WaitRelaxed`, reached through
`BlitKernel::SubmitLinearCopyCommand`, executable freezing and HIP program
loading. This places the sampled host wait in executable-loading copy
completion before the requested device fill kernel launches. It does not
measure GPU progress or identify the initiating fault. V20's incomplete
decode remains preserved; V21 compacted identical chains to fit the owned
reader's line bound. The independent receipts are archived as
`glm53-production-native-CPU-v19-vk-independent-v1.json` and
`glm53-production-native-CPU-decode-v20-v21-vk-independent-v1.json`.

V24 groups the fixed, boot-filtered 02:09–03:24 UTC kernel window by message
SHA. Only strix-3 exports AMDGPU/KFD groups: 90 page-fault records, 90
fault-status records, and four records carrying both MES-failure tags.
Those two tags count the same four messages. No problem PID or ring was
extracted, and no GPU-reset group was selected. V23 found nine device-FD
holders matching known production identities, with no exported other-client
or proc-error records. This non-atomic snapshot does not establish ongoing
exclusivity. The 70 saved files, 12 local ownership/cleanup pairs and 12
exported remote zero aggregates are bound in
`glm53-production-diagnostics-v22-v23-v24-vk-independent-v1.json`; detailed
remote query ledgers remain unexported.

The exact prepared ROCr source review binds the selected HSA library and
the observed stack. This synchronous `DmaCopy` uses a utility-queue compute
blit and waits for its completion; `HSA_ENABLE_SDMA` does not select this
path. Executable freezing uses that copy when large BAR is unavailable or
the segment exceeds the code-copy threshold. Actual integrated-device,
large-BAR and segment-mapping state were not observed. Raising the threshold
has no effect when large BAR is unavailable. The source receipt
`glm53-hsa-executable-copy-source-review-v1.json` records these conditions
without changing runtime settings. Production health and initiating
software or device cause remain unqualified.
