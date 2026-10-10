The route-axis gate/up experiment needs actual eager C1/C4 operands at OMP
context depths before any component speedup can qualify for a model trial.
The observer retains BF16 inputs, quantized FP8 inputs/scales and unchanged
gate/up outputs at layers3/24/44, plus route/dispatch data at all42 MoE layers.
Four selected decode steps in each of four cohorts must complete on all ranks.
The exact request fixture preserves a14.5K or115K main with three approximately
8K review peers, ordinary temperature1/top-p.95 and independent request IDs.
Observation uses blocking transfers and provides no serving performance result.

Explicit Nix observer packages now build successfully (session90843, exit0).
The actual receipt is `lib/bench/results/glm53-moe-decode-observer-build-v1.json`,
SHA `1ab05cf6132bbc8a7e4a80d20b4048703f58194a2de62f7a529be4d111846f20`.
Seven installed producer groups passed in the Nix sandbox. The installed
saved-reader check also passed (session79644, exit0), including complete
four-rank CPU writer fixtures and25 corruption controls. Full source inventory
comparison finds exactly four hook insertions and one new observer among
3739 baseline Python files; all22 planned installed source pins match.
Native MSAR C++ is unchanged but its rebuilt ELF differs. Model numerical
equivalence remains unassessed. The failed first build's missing companion-file
error and terminal exit1 are preserved separately; the directory packaging fix
does not weaken a source or installed qualification check.

The runtime is `/nix/store/9dwlgp9bzb16p1xz0jp3bw3x59ya1v8z-sglang-rocm-gfx1151-moe-operands-0.5.20`
and launcher `/nix/store/vibfqh6226242gcipjqr2jqzqn81xc39-glm53-serve`.
The fresh staging controller uses the reviewed owned lifecycle and26 exact
remote file pins. Staging completed in session44317 with terminal exit0,
all26 pins on each of four hosts and16 zero-descendant owned command closures.
Root independently checked the owner/cleanup bijection, retained exclusive
lease, identical before/after production identities and seven typed integer-zero
idle counters. Those identities also match the completed v4 capture's restored
production. The actual stage result SHA is
`3d1820a4e1093158cabde4650cd228a7bf33af0569a9d2b95dccef51e7255076`;
the independent archive is `lib/bench/results/glm53-moe-observer-runtime-stage-v1.json`.
Staging has no serving mutation or GPU initialization. Live
collection still requires a source-bound root-owned arm, independent scheduler
PID/birth/boot identities, complete reader coverage and healthy restoration.
Checkpoint reconstruction must reproduce captured baseline C bit for bit
before timing the route-axis candidate. Balanced component trials and model
quality/OMP throughput checks remain prerequisites for promotion. Physical
DRAM traffic and the hardware roofline remain unqualified.

The reviewed request arm is now bound in separate `arm-bound-v1` and
`supervisor-bound-v1` files, preserving the unbound source proposals. Their
bodies match the reviewed originals exactly except the six build/stage/namespace
bindings and outer parent path/hash. Binding evidence is
`lib/bench/results/glm53-moe-operand-capture-bindings-v1.json`. Root checked
the actual build/stage hashes,26 local source/binary pins, fresh namespaces,
assembled candidate environment and6600-second outer without a live call.
Five focused CPU groups also passed, including the actual execute preparation
prefix: the previous copy order fails and the corrected order loads the copied
request fixture. The enlarged outer covers5534 seconds of command, idle and
cleanup allowances plus1066 seconds of setup headroom. Collection is a single
root-owned lane; successful HTTP requests alone do not qualify its captures.

The bound outer was launched as tool session56575. The latest poll confirms
it is live in candidate startup; no capture completeness, restoration or
performance result is available yet. Its fresh run label is
`codex-moe-operand-capture-v1`, with a separate outer supervisor namespace and
`codex-moe-operands-raw-v1` producer directory. The same handle must be polled;
an observation timeout does not authorize a duplicate launch.

That first actual operand run has now terminated with exit 1. Its independent
archive is `lib/bench/results/glm53-moe-operand-capture-actual-v1.json`, SHA256
`cabb348cfec194f57e71296ddafde2e69019c4d39ef204813781de1c9185f169`.
All ten warmups and four native batches completed with no request or protocol
errors, but the first rank-0 file fetch failed. The raw namespace and fetched
snapshot were empty after restoration. No operand dataset was qualified.

Restoration passed independently: all four boot/drop-in identities matched,
the production health request returned exactly `42` with finish reason `stop`,
all seven idle counters were integer zero, and all 32 parent children plus the
one outer child had matching successful cleanup receipts. The outer retained
its exclusive lease through cleanup, closed it before the observed terminal
exit and preserved the failed result. Production PIDs changed during restart.

The cause of the missing Writer remains unassigned. The saved environment
contains the observer plan path. A source/CPU audit of the actual launcher and
KEEP filter finds no variable-dropping defect; sealed request bindings also
match the saved responses. Source/CPU success does not attest the actual
scheduler environment, imported package or callback execution. Those facts
must be checked directly in a bounded diagnostic before another long capture.

The saved-only route inventory analyzer and a default-refusing native replay
scaffold are integrated. The inventory passed seven focused root CPU checks.
The replay scaffold requires all four captured-baseline receipts to pass before
candidate timing, then repeats every local baseline and candidate comparison.
Its live capture, scope and native-environment bindings remain unset. Neither
asset supplies a model speedup or physical DRAM/roofline result.

The subsequent source diagnosis found a sufficient packet-loss defect in eager
decode. `ForwardBatch` declares the existing layer-input capture packet as a
dataclass field, but the MoE packet was attached only as a dynamic attribute.
Both actual eager-copy paths use `dataclasses.replace`, which drops that
attribute before the GLM MLP observer context. `prepare` can consume all four
step counters while no Writer is created. The complete source-only reproduction
is `experiments/glm53-moe-callback-diagnostic-v1`; root independently reproduced
both losses and the one-declared-field control. The control preserves the exact
packet object through both paths. It does not establish that this was the sole
live failure, since old scheduler enablement was not recorded.

An independent import audit resolves the experimental runtime on the clean
launcher path and confirms that Python rejects the stale checked bytecode and
uses current hook-containing source. Inherited `NIX_PYTHONPATH` can shadow that
path in a concrete counterexample, but no saved evidence assigns it as a live
cause. The next arm will explicitly clear and attest that variable along with
its fixed observer/configuration allowlist. The producer correction will use a
new source variant, preserving v2 and its failed actual run, and its installed
CPU gate must exercise the actual eager-copy methods.

The fresh `glm53-moe-decode-operands-v3` source variant is now integrated. Its
only functional runtime change from v2 declares
`ForwardBatch.glm53_moe_decode_operands: Optional[dict] = None`; producer,
reader and numerical-kernel bytes are unchanged. Root repeated the source
correspondence and producer checks: both actual eager-copy methods retain the
same packet object, all 16 selected CPU surrogate forwards traverse the registry
copy before the unchanged hooks, and the old v2 negative controls still lose
the packet. The experimental Nix package now selects v3 and its stronger
installed CPU gate. Its plan pins 24 runtime files, including both unchanged
copy-path modules. These source checks do not qualify a live capture or speedup.

The v3 runtime subsequently built in root session 96313 (terminal exit 0).
The independent build receipt is
`lib/bench/results/glm53-moe-decode-observer-build-v2.json`, SHA256
`57681128f9c3cda58fe3ae47147fa410e21b66a7de8f2e3e08d0ed567d036c32`.
The actual installed producer gate passed eight groups and all 16 copied
forwards; the separate installed reader check also passed (session 35375,
exit 0). All 24 source pins match. The complete 3740-file Python inventory
differs from the earlier observer only by the declared packet field in
`forward_batch_info.py`. The runtime is
`/nix/store/0wm0d9hfnj9fz6kkr3l18a6hir5h5z47-sglang-rocm-gfx1151-moe-operands-0.5.20`,
with launcher `/nix/store/fwd550rb4369f244b4dlkv445zky3cz6-glm53-serve`.
Actual logs, tool chunks and source correspondence are archived under
`glm53-campaign/codex/moe-observer-build-v2`. No live operand capture follows
from this successful package build.

Fresh staging then passed in root session 55901 (terminal exit 0), with all
28 pins matching on all four nodes. The independent archive is
`lib/bench/results/glm53-moe-observer-runtime-stage-v2.json`, SHA256
`48ae28b92b43b55834c1dd3103ecf7827caad1d5a9d84e80fe55925c83e5941d`.
The actual stage result SHA256 is
`6a9344d0620711a4b1ce747e85753cb091a23fa69aabc1d1c42d4c695d5eb4bd`.
Production identities matched before/after and the previous phase-package
stage. All seven idle counters were integer zero in both checks, all 16 owned
commands had matching successful cleanup receipts, and the same exclusive
lease was retained through zero cleanup and closed before terminal exit.
This stage copied and checked the new package closure without activation.

The corrected bound capture was launched as root tool session 86431, using
`codex-moe-operand-capture-v2` and a separate outer supervisor namespace. Its
first actual 14k C1 cohort passed on all four ranks: four steps, 42 layer marks
per step and all three selected-layer operand bundles, with 705 records,
196 transfers and 356448 payload bytes per rank. All 29 fixed scheduler
configuration checks passed against independently read cgroup identities.
The saved first-cohort archive is
`lib/bench/results/glm53-moe-operand-capture-first-cohort-actual-v2.json`, SHA256
`63a49e23775ce7157e2390e811c5c393c533860c3f195c5f786c0b92fd2896e4`.
That immutable receipt records `PARTIAL_FIRST_COHORT_ONLY`, at the point when
the remaining cohorts were still running under the same collection deadline.

The complete capture subsequently passed and session 86431 terminated with
exit 0. The independent archive is
`lib/bench/results/glm53-moe-operand-capture-actual-v2.json`, SHA256
`fcd57b2469659b0c61bf9f44d4f106736cbc630fa4bc362ce68fd8c80b38064d`.
Each rank contains 2818 records, 784 transfers and 3564480 payload bytes,
covering all four cohorts and their four selected decode steps. Root repeated
the complete reader on both original files and the fetched snapshot, verified
byte identity, and matched each first-cohort prefix to its earlier saved hash.
All 14 request intents and responses completed without errors. Both independent
scheduler snapshots matched all 29 fixed configuration checks. Production was
restored on the same four boots with empty drop-ins, exact `42`/`stop`, seven
integer-zero idle counters and matching successful cleanup for all 41 parent
commands plus the outer child. The retained EX closed before actual terminal.

The actual saved route inventory also passed, with 672 forward/layer records
per rank and identical observed routes across all four ranks. The compact
receipt is `lib/bench/results/glm53-moe-route-inventory-actual-v2.json`, SHA256
`013246e5b2b26328734ab5984f5f79711ed8a61b20142eddd97e978ffb1697c0`.
The complete 27.96 MB inventory remains in the campaign artifact directory,
hash-bound by that receipt. Every top-K slot was active and every request had
eight distinct expert IDs. Actual sharing differs substantially by cohort:

| Cohort | Active slots per layer | Mean distinct experts per layer | Repeated slots within batch | Conditional expert storage per decode forward/rank |
| --- | ---: | ---: | ---: | ---: |
| 14k C1 | 8 | 8 | 0% | 2.114 GB |
| 14k C4 | 32 | 21.988 | 31.29% | 5.812 GB |
| Long C1 | 8 | 8 | 0% | 2.114 GB |
| Long C4 | 32 | 28.125 | 12.11% | 7.434 GB |

The storage column sums each step's distinct experts across 42 layers and
averages over four captured steps, using the pinned standard gate/up plus down
weight/scale layout. It excludes fixed model weights. These are logical
references, not measured DRAM reads or realized cache savings. Four-step unions
are also saved, but no cross-step cache residency is claimed. Captured-C bitwise
baseline replay, candidate performance and model quality remain unqualified.

The first actual captured route-axis replay subsequently completed all eight
native lanes, but root tool session 1459 terminated with exit 1. The immutable
archive is `lib/bench/results/glm53-moe-captured-route-axis-actual-v1.json`,
SHA256 `cadc081c2daf3f47f3d6fc1455c364eefe92f0d49712d19aad8d50e6aa85d5d7`.
Root independently repeated the all-rank gate and candidate validator: all 192
baseline packets and all 192 candidate packets matched captured C bitwise.
Each rank retained 96 eager timing groups, eight ABBA quartets, four AA pairs
and four empty controls per group. Timings vary substantially by rank and
condition; no fleet, model or physical-roofline speedup is qualified.

The parent failed its aggregate cleanup check because `scan(0, known)` selected
2009 entries with process group/session zero and chose PID 2 as its earliest
anchor. Cleanup reported `PermissionError`; the precise failing syscall was
not captured. All 132 normal command cleanup receipts and all eight remote
lane closures passed. The independent outer cleanup passed, retained EX was
closed before authoritative terminal, and root subsequently checked that all
140 outer-recorded process births were absent. Production identities remained
unchanged, exact `42`/`stop` passed, and all seven idle counters were integer
zero. These independent checks preserve the original failed parent status.

Fresh parent-v3 scopes aggregate selection to the actual positive controller
and ledger-derived births. Root repeated its real-process isolation test:
owned children are cleaned, a missing cleanup receipt remains a failure, and
an unrelated sibling session survives unchanged.

The repeat16 graph control subsequently completed in root session 71683 with
exit 0. Its independent archive is
`lib/bench/results/glm53-moe-repeat16-captured-route-axis-actual-v1.json`, SHA256
`d19481bd83dfa2f5539da33a385db0841a8d54de68a919566b4d66cb3114c2a7`.
All four ranks passed eager and graph captured-C bitwise gates for baseline
and candidate. Each timing graph retained 16 kernel nodes bracketed by two
external timing-event nodes; final sentinel overwrite passed. All 132 normal
cleanup receipts, eight remote closures and the positive-controller aggregate
passed. Root independently checked absence of all 146 outer-recorded births.
Production identities, exact `42`/`stop`, seven integer-zero idle counters and
same-open retained EX closure all passed.

The saved analyzer accepted all 384 groups on its first attempt. Root repeated
it independently and reproduced the full result SHA256
`6316dfbbd9c4d4930ed3c2bff480fda3492c25a0f45b82e03219fbe5e3c89e64`.
All eight ABBA quartets, four AA pairs and four empty controls per group remain
in `lib/bench/results/glm53-moe-captured-route-axis-repeat16-abba-2026-10-11.json`.
The compact result pools 12 layer/step cases per rank/cohort/condition without
discarding losses or subtracting empty spans. Warm C4 raw-span ratios are:

| Rank / host | 14k B/A | Long B/A |
| --- | ---: | ---: |
| 0 / strix-3 | 0.86486 | 0.94179 |
| 1 / strix-4 | 0.88667 | 0.94940 |
| 2 / strix-2 | 0.91642 | 0.95559 |
| 3 / strix-1 | 0.97888 | 0.98857 |

Strix-1 has the largest baseline span and smallest measured C4 reduction.
C1 shows no consistent advantage. Some AA drift exceeds the smaller paired
effects. These are whole repeat16 graph spans, including event and scheduling
effects; division by 16 is a diagnostic call average. A single pressure-buffer
write precedes the whole graph, and only the final output is observed. No model,
OMP, physical traffic, causal or hardware-roofline gain is established.

A GPU-only expert-pair prototype now preserves original output slots and C1
baseline while sharing explicit B/Bs loads between two routes. Root repeated
CPU ownership/API checks across all 192 saved geometries; native bitwise and
performance gates remain pending. Candidate timing must include both metadata
and projection, so 16 C4 calls require 32 kernel nodes. The separate owned BF16
projection placement adapter retains all 48 raw selected output rows for later
cold/seed comparison. Its source checks pass; native binding and collection
remain pending.
