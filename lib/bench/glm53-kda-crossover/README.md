# KDA target72 selector diagnostic

This standalone synthetic fixture changes no installed kernel body, model
runtime or service. Root completed the frozen v3 GPU diagnostic and restored
the production health checks. It reuses the immutable reviewed
safe-gate-v4 helper/reference and five layer0 trained parameter slices. All20
reviewed KDA/conv/model source hashes match the selected current zm7 runtime.
The copied helper is source-verified before its functions are imported.
This is an eager standalone correctness diagnostic, not a graph replay,
retained-PM4 attribution, hardware-counter or timing measurement.

The target uses exactly the safe-v4 layer0 recurrent recipe's192-token random
draw order (including the later initial-state/history draws). Its first72
full-conv BF16 QKV values, gate/beta bytes and FP32 state remain fixed. The
peer has a separate generator/seed and is generated once for897 tokens;
shorter peers consume prefixes of that same common-conv input and seed.
Convolution is performed once independently for each sequence, so the KDA
comparison does not include differences in packed conv execution.

There are six Extend calls and72 Generic recurrent steps. An independent CPU
FP64 direct delta recurrence consumes the original target inputs/state, not
a state copied from a GPU result. The installed functions remain unchanged.

| Extend lane | Target/peer lengths | Pool slots | Actual selector expected |
| --- | --- | --- | --- |
| target alone | 72 | target3 | 2 chunks, fused |
| peer895 | 72/895 | target3/peer0 | 16 chunks, fused |
| peer896 | 72/896 | target3/peer0 | 16 chunks, fused |
| peer897 | 72/897 | target3/peer0 | 17 chunks, separate |
| permutation896 | 896/72 | peer1/target4 | 16 chunks, fused |
| wrong-slot896 | 72/896 | incorrect target1/peer0; intended target3 untouched | negative control |

All calls contain at most969 tokens, under the declared1024 budget. This is
a synthetic selector control; it does not attest a deployed cache/page/track
setting or that these rows were packed by the model scheduler.

The fixture-local observer records the actual intra function's q shape,
chunk-index row count and two passed fusion booleans, then forwards its
arguments unchanged. It restores the imported symbol in `finally`. Its own
restoration is checked. Every call clones Q, K and V: Extend writes output
into V. Original raw/conv/gate/state/history bytes are hashed before/after.

State pools have six slots and a three-layer envelope, using the middle
layer's noncontiguous view. Unaddressed slots and neighboring layers must
remain byte exact. The wrong-slot control independently checks that the
intended slot remained unchanged while another slot changed. It need not
assume that incorrect initial-state influence survives through all72 tokens.
It also reports state/output differences from the correct destination.

Reports contain state max/RMS/relative-L2 and same-dtype bit differences,
BF16 output bits/ULPs, errors against the independent FP64 state/output and
its BF16 rounding, first-token errors, and the first differing output token.
Numeric differences are reported without a tolerance-based PASS. Completion
only means the declared diagnostics, finite checks, input/canary guards and
negative control completed. Model causality/quality/law/performance remain
unassessed. Generic uses the existing direct `decode()` reference path, not
an assertion about the full model's packed-decode path.

`prepare --out FRESH_DIRECTORY` is local-only and creates a private copy of
the helper, layer0 bytes, plan and wrappers. It rejects existing paths,
symlinks and protected origins/runtime. CLI result files must also be fresh
and outside their frozen bundle. The reusable repository parent is a
template; prepare binds its absolute bundle path plus exact helper/plan
hashes. Root must review and run only that bound frozen parent.

Ownership/health machinery comes from the reviewed native-FP8-v5 wrapper:
the caller must pass the actual already-exclusive cluster.lock descriptor;
the parent rejects SH/unheld/foreign locks, holds its lease until return,
uses durable pre-exec receipts and WNOWAIT to reserve owned leaders, kills
successful-leader survivors as well as timeout descendants, and independently
attempts strict authoritative idle, four unchanged PID/birth/boot/drop-in
snapshots, no99 experiment, and exact production42 after the component.
The remote guardian runs a fresh owned session, performs a second strict
idle check before releasing the GPU exec gate, and reserves the child leader
through cleanup. Source-only additions pin remote boot in PID receipts,
refuse stale-boot signals, and hash child stdout/stderr node-side before
disk/transport. Progress/error files contain controlled fields or error
type/hash; raw exception/traceback text is excluded. No service restart or
override operation exists in this parent.

Bounds remain fixture600s, guardian630s, parent remote-call660s, with final
cleanup/health attempts separate. Fixture Torch allocated **and reserved**
peaks must each remain below1GiB. No model/checkpoint load occurs: only the
five frozen trained slices (about56KiB) are read. Diagnostic CPU/GPU copies
and synchronization make these results unsuitable for performance timing.
The parent requires the existing zm7 Nix closure on the selected node; it
does not copy a closure during the diagnostic. Root owns any preflight,
lease acquisition, execution, cancellation and final artifact review.

CPU tests use actual installed Extend/Generic forwarding bodies with capture
stubs, source/parameter tamper controls, input-clone and observer exception
controls, fresh-output guards, actual temporary flock descriptions, mocked
HTTP/SSH, and owned fake CPU children including successful/escaped survivors,
partial-copy failure, timeout and node-side output redaction. No GPU/API/SSH
action is part of preparation or these tests.

The completed saved-data audit is in `results/completed-v3.json` (SHA
`8674f217ebcf5831cfec33bb0efd740202c3d099ead4f960a71e10877d4fd963`).
It preserves the complete saved GPU metrics and input/output/state hashes,
all125 sealed file pins,18 launch pins, three exact14-file source copies,
20 installed source pins, trained-parameter provenance and health/cleanup
receipts. Root's independent final receipt is bound by SHA
`7c56effc9b68f0bbb3347e98b1a2192719331d166ca562e48bf4a341b440cde9`.
The GPU report SHA is
`8f70954875019936e3c3cdfc53d614e13417cfdee740c1cd45e7eb36213bb03a`;
the parent result SHA is
`48ab498f57311075a25b0947f4f41db8b28dbfefb48d68dbace880eac7326fb1`.

The five valid Extend lanes have identical saved target BF16 output and
FP32 final-state hashes. This includes the actual16→17-chunk crossover:
both observed fusion flags change from true to false at peer897. The
peer895/896 same-selector control and peer896 sequence/slot permutation
also match. These observations do not establish equivalence for other
inputs, lengths, trained layers, kernel settings or packed model requests.

Extend differs from Generic at the first output token, with maximum output
difference0.0625 and final-state relative-L2 difference0.0024377148. Against
the independent FP64 recurrence, Extend has state relative-L2 error
0.0024377106 and output relative-L2 error0.0034339820; Generic has
6.9600390e-8 and0.0016653879 respectively. The raw max/RMS/ULP/bit and prefix
metrics are retained without tolerance-based numerical PASS.

The deliberate wrong-slot lane changes early outputs (first difference at
token1, maximum difference27.65625). Its wrongly addressed final state
matches the correct final state at token72. Independently, the intended
destination remains unchanged and the wrong addressed slot changes. Thus
this negative control is detected despite final-state convergence; a final
state comparison alone would miss it. No cause of the convergence is
assigned by this saved-data audit.

The parent exited0 with no failures. All19 local owner/cleanup pairs and
remote cleanup report no remaining owned descendants. All four production
PID/birth/boot/drop-in identities remain unchanged; the strict seven-key
idle gates and untrimmed production answer42 pass. This attests the owned
campaign lease and completed checks, not fleet hardware exclusivity.

`python3 -B lib/bench/glm53-kda-crossover/audit-saved.py --out FRESH_FILE`
reproduces the archive locally, with no runtime imports, network, subprocess
or GPU execution. It checks the pinned completed root receipt before reading
run content, verifies exact inventories/source pins and saved metric/hash/
selector consistency, and writes exclusively outside the protected saved
run/frozen/runtime trees. `test-saved.py` has17 CPU tests, including changed
inventory/source observations, contradictory hashes/metrics, lost reference
coverage, wrong-slot storage controls, strict idle/chat and output guards.
These are saved-data checks, not an independent numerical GPU rerun. Full
GPU arrays were not archived. Model cause/quality, global numerical
equivalence, deployed page/track settings and physical roofline remain
unassessed. This eager diagnostic contains copies/synchronization and does
not qualify timing or hardware-counter behavior.

**Wrapper qualification runs from the bound frozen copy**, for example
`python3 -B G/codex/kda-crossover-fixture-v3/test-parent-guardian.py`.
Its20 tests verify the actual frozen parent/guardian and plan/helper pins.
Running that test file directly from the repository instead loads the
unbound parent template: the three main-parent cases intentionally cannot
pass its checksum assertions while `__HELPER_SHA__`/`__PLAN_SHA__` remain
unbound. Such template failures do not reproduce the frozen qualification.
The14 helper tests may also run locally, but the sealed CPU receipt records
both suites executed from the frozen v3 copy with bytecode writes disabled.

The reviewed and completed frozen copy is
`G/codex/kda-crossover-fixture-v3`, with34 CPU tests passing and no unlisted
files. Earlier v1/v2 preparation directories are superseded; v3 is the only
handoff. `results/preparation-v3.json` (SHA
`007da0202e2bf424dd609c02bc04e54cd1142bd43b7bde72883225c3d3b7e83e`)
contains the inventory, CPU-output hashes and origin/source-diff pins.

- Manifest SHA: `8d2ec7bb60f19947bfc637cf378ff8a3ed4e14592521f2c575fb7d3292adb44e`.
- Helper SHA: `12e431c8686e3805128f3bcc8c273627130e487f6fc0060942aac06df7fbf8c3`.
- Plan SHA: `0add516b90e2289c55efa46fb477dec25ba6722f54dd483ddf81c62b20223ba7`.
- Bound parent SHA: `56d82c66fbc8fe946f40d32a44327e9781db62cbe4bd975471919bd540bb5d0d`.
- Guardian SHA: `fa0b412eed11e230bc2014120bd7e83a2b0efac436f7951bd2124325353bdbf6`.

The intended root-reviewed entrypoint, only with an inherited EX lease and
an expressly authorized GPU slot, is that frozen `parent-arm.py` with
`--campaign-lock-held --label FRESH_CODEX_LABEL`. This document does not
authorize or perform that command. The selected existing runtime is
`/nix/store/zm7d3v2fi4wn4xswc0b5pxsj8wy896gx-sglang-rocm-gfx1151-0.5.20`.
