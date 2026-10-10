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
remain unqualified. No phase runtime was staged or activated for this build.
The live MoE operand collection retains the fleet experiment lease.

Before phase attribution, root must bind those inputs and qualify the observer
with balanced OFF/ON controls, baseline reproducibility, full-vector sampling
checks and a declared perturbation limit. Whole-forward stamps measure the
source interval and its dependencies, stalls and marker overhead; they do not
prove physical GPU busy time or DRAM traffic. The existing strict timestamp
calibration failure is preserved. No empirical clock correction, model
performance improvement or hardware-roofline qualification follows from this
CPU package build.
