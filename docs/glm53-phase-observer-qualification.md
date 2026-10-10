# GLM-5.3 phase observer qualification

The separate phase observer runtime built successfully in root tool session
18408 (terminal exit 0). The committed build receipt is
`lib/bench/results/glm53-phase-observer-build-v1.json`; its SHA256 is
`0607e15804a0df266b63f17556103a9b745596bb050ae899895324c1be43a09b`.
The actual build used clean source commit `e0bef925`.

The runtime is
`/nix/store/nqz6xizwl226zxlp75cxmd32mgfl7dv2-sglang-rocm-gfx1151-phase-clock-0.5.20`,
and its launcher is
`/nix/store/phzk7dfj5wl1bc2y40vn8wzvpnfz3pvp-glm53-serve`.
These are explicit experimental packages; the default production package is
unchanged and the observer remains disabled by default.

All 24 installed source pins match the proposal. The complete Python inventory
has 3740 files versus 3739 in the pinned baseline: exactly the 16 intended hook
modules changed, one observer helper was added, and no Python files disappeared.
All 15 CPU test groups passed inside the actual Nix installed-package gate.
That gate also reversed the observer patch with zero fuzz and zero offset and
checked restoration of the original byte pins, including existing capture hooks.
The gate did not initialize a GPU or load the marker library.

Actual logs, build outputs, terminal tool chunks, the installed gate report and
full source correspondence are hash-bound under
`/mnt/Home/src/nixos-config/artifacts/glm53-campaign/codex/phase-observer-build-v1`.
The MSAR native source matches the baseline, but its resulting ELF differs;
source agreement alone does not establish runtime numerical equivalence.

This runtime includes the phase marker native source, not a newly built marker
ELF. The external marker library, actual HIP provider, private output directory,
scheduler identities, fleet staging and whole-arm workload/quality bindings
remain unqualified. The build itself performed no fleet staging or activation.
The failed MoE operand arm restored production before the package staging below.

Before phase attribution, root must bind those inputs and qualify the observer
with balanced OFF/ON controls, baseline reproducibility, full-vector sampling
checks and a declared perturbation limit. Whole-forward stamps measure the
source interval and its dependencies, stalls and marker overhead; they do not
prove physical GPU busy time or DRAM traffic. The existing strict timestamp
calibration failure is preserved. No empirical clock correction, model
performance improvement or hardware-roofline qualification follows from this
CPU package build.

Root then staged the package in tool session 93904 (terminal exit 0), after the
MoE arm's lease was closed. All four nodes matched the exact 28 source/binary
pins. Their production PID/birth/boot/drop-in identities were identical before
and after staging and matched the MoE restoration snapshot. Both idle checks
required all seven counters to be integer zero. All 16 command owner/cleanup
pairs closed successfully; the same exclusive lease was retained through
cleanup and closed before terminal completion.

The independent stage archive is
`lib/bench/results/glm53-phase-observer-runtime-stage-v1.json`, SHA256
`bfb30f8c945235fe166ca2506ce551e089cce439a9a4975420c0411277e45743`.
The actual stage result SHA256 is
`543123dbeecb0c51bc2c09c451231ed9b5a98f006b27202f7a30d910faa4c538`.
This stage copied and checked the package closure. It did not enable the
observer or initialize GPU/RDMA work; external marker/provider/output/identity
and live numerical/timing qualification remain unbound.

The source-only staging adapter is
`lib/bench/glm53-phase-observer-runtime-stage-v1.py`. Its default invocation
prints a local plan and opens no lease or child. An explicit root-owned `--run`
uses the reviewed v2 stage body without changing its owned execution, snapshot,
strict idle, cleanup or retained-EX checks; only result schema/status labels
change. The adapter binds the successful receipt above and checks all 24 source
files plus the launcher, native MSAR, MSCCL++ and Python (28 files per host).
Its fresh label is `codex-glm53-phase-observer-runtime-stage-v1`, with the
existing 1000-second root outer envelope.

Four focused local CPU groups pass: unbound/wrong build refusal before owned
operations, exact reused execution body, actual 24+4 package pins, and strict
boolean/integer-zero domains. No staging was performed by these checks. The
external marker ELF/HIP provider, private output, scheduler identities and live
qualification remain explicitly unbound; successful package copying alone
would not qualify phase timing or activate the observer.
