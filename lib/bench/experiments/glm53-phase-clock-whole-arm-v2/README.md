# Whole-forward source handoff v2: cadence four and actual token progress

This separate proposal preserves v1. It changes phase collection cadence from
64 to **4**, keeps `--prefill-decode-interval 4`, and adds the concrete native
streaming timing driver. The observer Python/native source, four slots, two
captured whole-forward markers and queried-rate conversions are unchanged.
Cadence controls collection; both marker launches still execute on every replay.
The actual v3 factory, begin/end/poll and journal filter accept cadence four in
the CPU regression, with completed steps 4/8/12. This is source qualification.

The saved `codex-moe-operand-capture-v1/session-long.json` (SHA256
`7e2c27c721c0fc387342c0ffdb1e35a2ba9aef7287c1aac6f2212d13b224a33b`)
has error-free HTTP outcomes but main outputs of 13 tokens in every measured
cohort: `[13]`, `[13,64,64,64]`, `[13]`, `[13,64,64,64]`. It does not attest phase
clock coverage. The output cap cannot establish coverage; even cadence four
must yield at least two completed context-compatible samples per ON rank and
cohort in the later actual run. No EOS override or replacement request is added.

## Fixed timing inputs and source driver

The complete order is **OFF0, ON1, ON2, OFF3**. Each lane uses the original,
SHA-bound OMP input IDs, ordinary EOS, temperature 1, top-p .95 and a maximum
256 output tokens per peer. No tokenizer runs. Only fresh RIDs/salts and the
output cap change. The four cohorts, in fixed serial order, are:

| Cohort | Prompt lengths | Measured batch | 64-page token bound |
| --- | --- | ---: | ---: |
| `14k-c1` | 14500 | 1 | 14784 |
| `14k-c4` | 14500,7586,7586,7586 | 4 | 38400 |
| `long-c1` | 114998 | 1 | 115264 |
| `long-c4` | 114998,7583,7583,7583 | 4 | 138880 |

Each cohort first requires strict seven-counter idle, an acknowledged cache
reset, strict idle again, then each prescribed one-output warm request followed
by strict idle. Its measured batch follows once. Each lane therefore has four
resets, ten sequential warms, four measured native batches and twenty unique
RIDs. Four lanes have eighty unique RIDs and forty salts. Each salt belongs only
to its own warm/measure pair. Parent owns fresh namespace/global ledger binding.

`timing_driver.collect()` validates the complete derivative before file or
transport work. It accepts an **absolute controller-monotonic deadline** supplied
by the future parent: one shared 2400-second collection budget covering all four
lanes' resets, idle waits, warms and measured requests. There is no per-cohort or
per-lane reset of that budget. Every HTTP/read operation consumes the remaining
budget; socket timeouts are capped at 60 seconds. Idle is independently bounded
by 15 seconds/64 samples. Streams are bounded by 4096 events, 256 KiB per line
and 8 MiB total. The eventual owned parent must enforce the absolute process
deadline too: socket timeouts and checks around Python reads alone do not
preempt a trickling multi-receive operation. That parent remains unbound.

The actual pinned `/generate` producer supplies cumulative
`meta_info.completion_tokens`; native streaming needs no OpenAI
`stream_options`. A token-progress point is recorded only when that integer
increases. Multi-token blocks count their token increment; duplicate counts
remain durable zero-increment events. Empty/zero-count prefixes do not establish
TTFT. Terminal reasons are typed `stop`/`length`; decreasing counts, responses
after finish, missing peers/DONE, malformed metadata and transport failures are
retained failures. Ordinary early EOS is accepted. A successful HTTP outcome
without a common positive token window stays incomplete for timing.

The driver executes only the exact pinned pure `common_decode_window` function
from the existing decode helper. For C4 it uses the common first-to-last output
window, including the shorter main request; it does not substitute aggregate
whole-batch completion time. Peer TTFT is first observed positive usage, and
peer end/wall time is its actual terminal usage event. Individual tokens within
a block lack separate arrival timestamps.

Output is fresh, nonsymlink, outside source/installed/frozen trees. Submission
intents are exclusively created, flushed and fsynced **before** HTTP. Every
accepted event's typed cumulative usage, increment, timestamp and response hash
is durably written before the next iterator advance. Errors preserve previous
events and intents; the stream is closed and no request is retried. Final typed
reports include an exact evidence inventory. Model prose, prompts, raw loads,
finish payloads, raw errors and credentials are not written. This collector
does not issue any service, lease, child-process, GPU or native-library action.

The future owned adapter can call the collector directly, or bind the source
manifest and invoke its concrete CLI with:

```text
python3 -B timing_driver.py --run --requests DERIVED.json --requests-sha256 SHA
  --out FRESH_OUTPUT --deadline-monotonic-ns SHARED_ABSOLUTE_NS
  --base-url http://strix-3:31041
```

Currently `--run` refuses all null bindings before source/output/HTTP work.
Default invocation prints a local source plan. Preparing this folder does not
bind a runtime, provider, launcher, identity namespace or lifecycle.

## Coverage, perturbation and pending quality

The unchanged v3 node filter requires independent same-process HIP identity,
PID/birth/boot, exact captured keys, startup/measurement/publication brackets,
complete cadence and arm/part inventory, and no pending/drop/partial/unknown or
truncated records. A private independent identity file must match its journal
identity. The whole measurement bracket must retain warm and timing samples so
cadence is checkable; each narrower measured-batch window excludes warm, prefill
and quality records from cohort timing. Controller and node monotonic clocks
are separate: translation/brackets must be supplied and attested by the parent.

`context_compatible_sample_coverage()` checks observed live/captured batch size,
context lengths and at least two completed samples. It does not attest RID,
state bytes, physical mappings or every projection's local geometry. C4 has
one long main and three shorter peers; equal-context examples do not describe it.

Predeclared limits stay **5%** for median whole-graph event-span regression and
common committed-token throughput regression. OFF/OFF or ON/ON drift above 5%
is inconclusive. Exact matched-window aggregation still needs a bound policy.
The source handoff retains the complete restoration/cleanup deadline components
and 16460-second outer proposal; no lifecycle or restoration success is simulated.

All provider/output, same-process HIP, configuration, dataset/ordinary-output
seal, full-vector acceptance policy, sampled-law/RID-salt adapter and parent
bindings stay null. Existing diagnostic quality CLI spelling is preserved;
its old cadence-one protocol is not a cadence-four qualification. No static
logprob, sampled-law, model-quality, actual timing or retained-PM4 claim follows
from these tests. Model phase ticks use only the raw queried rate. Neither the
report-only empirical fit nor phase spans establish physical clock accuracy,
GPU busy time, DRAM traffic or hardware roofline utilization.

## Local CPU checks

```text
python3 -B test_handoff.py
python3 -B test_timing_driver.py
python3 -B handoff.py
python3 -B timing_driver.py
```

Seven handoff groups include exact input/RID/cap preservation, actual cadence
four factory/publication/filter execution, unbound refusal, unchanged quality
CLI parsing, durable independent identity and sample-coverage negatives. Six
driver groups exercise actual collector/HTTP code with CPU transports: token
blocks/early EOS, duplicate/delayed/empty progress, partial/error/finish rules,
reset ACK and strict counters, cumulative budget, native SSE framing/bounds and
protected outputs. No model/package/native execution or live calls occur.
