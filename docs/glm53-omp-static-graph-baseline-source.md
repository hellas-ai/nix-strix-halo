`lib/bench/glm53-omp-session-graph-arm.py` is a prospective static OMP session
baseline. It is a source derivative of the current adaptive-session parent,
with its existing owned launcher, lease check and independent removal,
chat/idle/boot/drop-in restoration attempts. It has not been frozen, staged,
run or deployed. Existing live G dependencies are unchanged.

The declared runtime is ixij and the launcher is jf8, with its executable SHA
`18f7024b657d9f35523392ed441d059eafc65b53be87f2daaa09fd9260b53237`.
It reads the current pinned numeric environment, then sets only the requested
reference/cache-depth/geometry-trace/adaptive flags to zero, cadence 4,
decode buckets 1/2/3/4 and the existing pinned PM4 bootstrap. Other numerical
environment settings remain the same, including graph timing every 32 steps,
eight slots and configured PM4=1. That environment value does not attest the
retained PM4 backend. No numerical reference or profiler is enabled.

The measurement argument builder is AST-identical to the adaptive-session
parent: code115k.txt, three agents, four turns, 12000 appended code characters,
32000 agent-context characters, 1024 main/512 agent output caps and one repeat.
It requires all seven actual request labels. The source/fixture hash is pinned;
actual token counts and throughput come from the unchanged session report,
not from the filename or SSE chunk counts. This approximates the specified
OMP request pattern and does not instrument an actual OMP client.

Before that unchanged measurement call, each node takes a typed scheduler
PID/birth/boot/cgroup/clock observation. It checks the scheduler is in the
actual unit cgroup, its rank and selected environment, and that its birth and
boot remain stable during the observation. The end observations run in a
finally immediately after the bounded measurement call. Cohorts are sequential;
they are not atomic or synchronized fleet snapshots.

All four journal harvests are attempted before candidate removal/restoration,
even if one fails. Each journalctl query selects the exact worker PID and boot,
with a bounded node-local real-time seek around the measurement. The query is
limited to 10001 matching lines and 35 seconds; more than 10000 lines or
32 MiB refuses the result rather than silently truncating it. Raw messages
exist only in node memory. The unchanged numeric filter functions are extracted
from pinned profile_native_remote.py (SHA d61365f1...) and project only their
fixed schema, counts and hashes. Node output is an exclusively created shared
JSON file, using the numerical arm's transport pattern; raw journal text and
stderr never leave the node or enter persisted logs. Invalid/unknown fields
or changed identities prevent completed-span qualification.

The final selection uses each sample's host-submit monotonic timestamp inside
that node's start/end bracket. The source checks that perf_counter and
monotonic share an implementation, and refuses a wall-clock discontinuity
large enough to invalidate the padded seek. Journal boot IDs are normalized
to the actual 32-hex journal representation. Scheduler identity is checked
again around the read. The complete filtered projection is retained; only
DECODE records feed the pinned unchanged graph-timing summarizer. It reports
per-rank distributions, never sums ranks or CPU/GPU intervals. Pending samples
at idle are not drained, cadence leaves unsampled steps, and cumulative ring
drops include prior worker activity. These are graph replay intervals including
dependencies/TP waits, excluding host metadata and post-forward sampling;
they are neither kernel attribution nor physical DRAM/roofline evidence.

Startup/session/removal/readiness bounds remain 720/900/360/600 seconds.
New start/end observations have 12 seconds per node and each journal harvest
has 45 seconds including its 35-second query. The outer root-owned lifetime
must allow those additional bounded reads before restoration; 3300 seconds
avoids cutting off the existing worst-case restoration budget. No lease or
outer supervisor is created by the source/CPU check.

Four focused CPU controls execute the actual generated journal body with
mocked identity/subprocess output, verify 32-hex boot/PID selection and clock
windowing, refuse identity/bound/unknown-field errors without leaking a raw
canary, compare the exact measurement builder and static settings, and check
harvest-before-removal ordering. They never call HTTP/SSH/GPU/service code:

```sh
python3 -B lib/bench/test-glm53-omp-session-graph-arm.py -v
```

The failed static partial-prefix numerical control is not promoted by this
performance baseline. Model quality, adaptive behavior, retained PM4 backend
and physical roofline remain unqualified.
