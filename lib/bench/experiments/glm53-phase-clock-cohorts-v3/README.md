This is an unapplied, default-OFF phase observer for the exact h6 runtime. v3
adds a durable same-process HIP provider proof and a strict **whole-only** node
journal filter. v1/v2 remain unchanged. No runtime or package was changed, no
native library was loaded, and no GPU, fleet or lease action was performed.

`prepare_patch.py` reads hash-bound h6 source and generates `phase-clock.patch`.
Its 16 module edits add only imports/decorators and runner hook blocks. Removing
only those edits restores the complete original AST and byte-bound baseline,
including all existing numerical-capture guards/calls. The typed-empty capture
helper is the unchanged h6 version. This proposal is a separate experimental
variant; it is not rebased to the newer MoE-operand observer.

The default `SGLANG_GLM53_PHASE_CLOCK=0` returns original callables exactly and
returns from the factory before Torch import, native work, process/maps reads
or identity output. The optional fixed cohorts remain:

| Cohort | Selected target scope | Maximum pairs / marker nodes per forward |
| --- | --- | --- |
| whole | target.forward only | 1 / 2 |
| kda | layer24 projection, conv/recurrent/state, norm/gate and output calls | 10 / 20 |
| dsa | layer23 preparation/indexer/top-k/sparse attention calls | 7 / 14 |
| moe | layer24 router/top-k, routed gate-up/down, activation/combine/shared calls | 9 / 18 |

Excluded wrappers return before geometry, device/capture queries, ordinals,
reservation or stamps. Warmups reserve no pairs or nodes. Registry pair caps
are4/40/28/36, including stream identity, and excess fails capture. Actual
branches may execute fewer calls; source caps are not promised phase counts.
The routed wrapper reaches the actual per-route GEMV, grouped and WMMA branches.
No all-collectives cohort, route snapshot or large all-phase capture is added.

Target guards bind ordinary HIP target/full DECODE graphs, TP4/PP1, no draft or
speculation, no TBO/PDMUX/compile, buckets1/2/3/4 and width1. Actual dimensions are
hidden4096, 45 layers, mHC4, KDA24 with16 local heads/head128/conv4, DSA23 and
MoE24. The public model config copy is byte-bound; no weights or prompts are
included. Reference, quality, adaptive, routing and numerical-capture flags are
not enabled by this observer.

When enabled, the factory requires explicit HIP ELF path/SHA and identity-output
environment values. These have **no default binding**. After Torch and the native
helper are loaded, `resolved_HIP_identity` performs CPU `dladdr` inspection, using
`RTLD_NOLOAD` for the existing Torch handle. All31 helper, Torch allocation and
Torch graph/event symbol entries must resolve to one expected realpath, SHA and
ELF base. The narrow mapped-libamdhip64 inventory and own PID/birth/boot must
remain stable. No HIP API is called by this inspection itself. A helper source
or ELF pin, configured PM4=1, or prior standalone proof is not model runtime or
retained-PM4 attestation.

`persist_identity` writes canonical JSON exclusively,0600, with file and directory
fsync, through nofollow directory FDs. Root must supply an existing target-UID
private directory and the fixed filename template `identity-rank{rank}-pid{pid}.json`; no
mkdir/chmod/chown or path fallback occurs. The file hash then binds all emitted
identity, capture, arm, part and drop records to that startup proof. Root must
bind the provider and target-private output path only after building/reviewing
the actual launch closure. Those bindings remain null here.

The native HIP source and expected ELF are unchanged: source62a79d6c… and
ELF8aa9d28c… . The CPU gate proves exact v2 AST identity of Native initialization,
checked/read, PhaseClock initialization/marker/poll/begin/end and all three
wrapper functions. Four slots retain4096 uint64 endpoints each:128KiB device and
128KiB pinned host,4B device control,20B selectors and four non-timing events.
Select clears32KiB and copies4B H2D before replay; end disables with4B H2D and
snapshots32KiB D2H after replay on the same forward stream. Only completion of
its retained event permits host reads and slot reuse. Event-driver allocation
is unquantified. Native source, stream dependencies and marker placement are
unchanged; no per-step synchronization/activity callbacks/PMC/reset is added.

Captured marker nodes execute on every replay, including control0. Cadence64
reduces clear/copy/export frequency, **never captured launches**. Existing replay
HIP events include marker nodes but exclude phase select and snapshot work.
Whole covers target.forward source boundaries, not all runner work. Nested or
cross-stream phases overlap: do not sum phases/ranks or infer busy time, DRAM,
roofline or per-kernel cost.

Publications retain raw ticks and actual queried kHz. Conversion is only
`(end-start)*1000/queried_kHz`; neither observed99810 nor empirical100001.49 is
used as a corrected rate. `COMPLETE` denotes event-qualified publication, not
clock precision, model arithmetic or performance qualification. Strict native
calibration-v2 FAIL is preserved.

`phase_journal.py` is the new stdlib-only whole filter. Its imports perform no
query. `collect_node` is callable only inside a future root-owned node controller:
it verifies target PID/birth/boot before/after a bounded journal read, then
filters node-side before returning anything. It selects only the fixed service,
PID, boot and phase marker, keeps at most10000 records/32MiB/65536B per line,
limits query time to35s, and kills/reaps only its own unreaped journalctl child
on timeout/overflow. It never stores/returns raw stdout/stderr/messages. Rejected
content is represented only by bounded hashes/counts; truncated hashes are
explicitly prefix-only.

The filter requires separately bound startup, measurement and publication
windows, exact expected capture keys/cadence/provider, one durable startup
identity and all capture inventories. It validates typed fixed schemas, arm to
part metadata, slots, stream tags, raw conversions and chronological cadence.
Warmup samples stay outside the measurement scope; a30s maximum publication
grace permits later polling to close measured arms. Pending/unmatched/duplicate,
partial/drop, unknown/malformed, identity/window and truncation outcomes remain
explicit and invalidate complete coverage. No final forced slot freedom or
unrelated-stream read is added. The existing graph-timing filter is unchanged.

The15 CPU groups cover the prior eight guards/source/dispatch/slot controls plus
actual factory identity/persistence, provider/base/mapping/birth negatives,
emitter-to-filter integration, structural/numeric/schema/secret negatives,
partial/drop/truncation and actual bounded pipe-reader cleanup controls. Loader,
Torch and native functions are mocked; filesystem identity persistence is real
local CPU IO. Local pipes exercise the reader without executing journalctl.
`support/phase-v1` contains byte-identical original support files and every
relative dependency needed to import them. The copied v3 folder is standalone.

```sh
python3 -B lib/bench/experiments/glm53-phase-clock-cohorts-v3/prepare_patch.py
python3 -B lib/bench/experiments/glm53-phase-clock-cohorts-v3/test_cohorts.py
python3 -B lib/bench/experiments/glm53-phase-clock-cohorts-v3/test_cohorts.py \
  --source /actual/lib/python3.13/site-packages/sglang --installed
```

The installed gate checks24 exact postpatch/context/helper/native source pins,
reverses only the observer in temporary CPU files with zero fuzz/offset, requires
all16 restored modules plus six untouched contexts, and tests actual installed
function/observer text. Model config and relative support are local to the folder;
no installed package import, modification or native load occurs. Root should
retain every original base postFixup gate first, apply this observer last, then
run the installed gate. Our installed test uses a temporary materialized h6 plus
proposal, **not a built package**. `cpu-source.json` pins that scope and source
inventory. `WHOLE-ARM.md` and `whole-arm-handoff.json` describe an unbound future
OFF/ON arm; package/launcher/provider/output/parent bindings are intentionally
null. No runnable fleet parent is provided.
