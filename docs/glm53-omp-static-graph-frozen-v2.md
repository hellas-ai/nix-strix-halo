# Static OMP graph baseline, local frozen v2

This prospective arm uses ixij/jf8 with the current numeric environment, setting
adaptive prefill, forced decode reference, cache-depth diagnostics and geometry
trace to zero. It keeps cadence 4, graph buckets 1/2/3/4 and the original session
payload: code115k, three agents, four main turns, 12000 appended characters per
turn, 32000 agent-context characters, 1024 main and 512 agent output tokens.
The original session/API producer bytes and all workload arguments are unchanged.
Actual token counts and committed output throughput come from their usage data.

Fresh local fixture:
`/mnt/Home/src/nixos-config/artifacts/glm53-campaign/codex/omp-static-graph-fixture-v2`.
Its nine listed files plus manifest bind the parent, graph reader, original
numeric filter, session/API producers, original summarizer, prompt and numeric
environment. Parent input paths are rebound to this private fixture. The existing
corrected-cache-tail-frozen-v5 parent/guardian, glm_arm/glm_rank, PM4 bootstrap and
route fixture's lease/idle helper retain their original immutable paths and pins.
The manifest also lists all reused dependency and installed-source hashes.

| Binding | SHA256 |
| --- | --- |
| Manifest | `77cd6ce3844f517f40953a18511c93edf85dbcdade140d757f534df8afed14c3` |
| Bound parent | `0f8e5ebaf6c7a2ca33287a909f744fc764fc5bd8487e6fea6b172218a6e2398c` |
| Bound graph reader | `evidence receipt / manifest files` |
| Original numeric environment | `9ff7d23887a8ec310ec1f577d042d005f57ef6139fca0472b2eb4bb620bf3899` |
| Original filter | `d61365f1d424817fe1188ac9ca0b16ca70397af05337cf4cd3ac8b1b6204ffbc` |
| ixij installed timing hook | `5aafc87462aa26e48bcb6d3ef18ca1557da9315ba70d9686e8fc9d5ee2ad9da1` |
| ixij installed decode runner | `7022dd5e5e769c95bb53c5937a49b80c4ccb4e36be3c429b54a8a6920f757f86` |

The single-lane outer is a derivative of the original adaptive-session supervisor
`4981e66a...`. It changes fixture bindings, labels, the deadline to 3300 seconds,
and the expected completion count/status to one. Its owned execution, inherited
exclusive descriptor, successful-leader descendant cleanup and retained-lease
cleanup bodies are otherwise identical. Its default invocation performs local
pin checks without opening a lease or launching a child. Root must review and
invoke `--run` explicitly; this preparation has not executed it.

The installed hook is default OFF. This arm explicitly enables
`SGLANG_GLM53_GRAPH_TIMING=1`, cadence 32 and eight ring slots. The existing arm
puts these values in the unit's Environment and KEEP_ENV; rank and packaged
launcher preserve them. CPU execution of the actual installed hook with a fake
device proves the default-off early return, 16 precreated event handles, first
sample on step 32 and later asynchronous collection on step 33. Actual runner
source orders begin → backend replay → end → host_done. Native model support is
still conditional on HIP, GLM target, FullCudaGraphBackend, no TBO and no PDMUX;
the real collection refuses missing/invalid records.

The original graph identity check required an unsuffixed cache-numerics ID.
The pinned bootstrap appends `-pm4` and schedulers spawn. The corrected check
requires exactly ixij plus that suffix when configured PM4 is one, and the
unsuffixed ID when zero. A CPU control executes the actual bootstrap ID block
without library imports and proves both positive and wrong-ID refusals. This is
an environment identity check; it does not establish retained PM4 execution.
The earlier unexecuted local v1 freeze is preserved and superseded.

Four node-local start/end clock brackets bind scheduler PID/birth/boot and flags.
Before restoration, bounded node-side journal reads emit only strict numeric
GLM53_GRAPH_TIMING records, with no raw journals. The original summary reports
per-rank DECODE elapsed, host submit and runner-submit distributions. Samples may
be pending after the final step; cadence/ring drop counts limit coverage. Brackets
are sequential, not an atomic fleet capture. Elapsed spans include dependencies
and TP waiting and exclude sampling; they are not kernel busy time. Rank timings
are never summed. PM4 backend, numerical equivalence, model quality and physical
roofline remain unassessed. The failed static partial-prefix numerical control is
not promoted by this performance baseline.

Qualification: four focused frozen/default/hook/body-correspondence CPU groups
and two existing node-journal integration/negative groups rebound to the actual
frozen parent/reader. No staging, SSH, API, service, model, GPU, profiler/counter,
lease or production actions occurred. Source preparation is reproducible by the
local-only `lib/bench/experiments/omp-static-graph/prepare-local.py`, which refuses
existing output. All hashes, commands and closure pins are in the matching CPU
receipt under `lib/bench/results` and campaign `codex`.
