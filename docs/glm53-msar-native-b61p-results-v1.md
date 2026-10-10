The completed isolated four-rank MSAR control passed its native byte checks
and production/ownership closure. The table below describes its supplemental
hidden-6144 shapes, inherited from the component fixture. GLM's actual hidden
width is 4096; see the [corrected GLM payload analysis](glm53-msar-glm4096-results-v1.md).
The one-shot kernel is not a general replacement under either sizing.

| Payload | Bytes | Two-shot event p50, µs | One-shot event p50, µs | Same-core gain, µs |
| --- | ---: | ---: | ---: | ---: |
| BF16 C1 | 12,288 | 26.758 | 25.999 | +0.762 |
| BF16 C2 | 24,576 | 34.238 | 38.776 | −4.585 |
| BF16 C3 | 36,864 | 40.356 | 51.727 | −11.371 |
| BF16 C4 | 49,152 | 47.503 | 65.940 | −18.438 |
| FP32 C1 | 24,576 | 34.151 | 38.618 | −4.465 |
| FP32 C2 | 49,152 | 47.618 | 65.338 | −17.720 |
| FP32 C3 | 73,728 | 60.458 | 93.084 | −32.610 |
| FP32 C4 | 98,304 | 77.190 | 117.766 | −40.577 |

Each table entry is a descriptive median across the four ranks and two
physical-core assignments. Gain pairs use the same actual logical CPU:
baseline sample 0 with candidate sample 1, and baseline sample 1 with
candidate sample 0. Positive means the one-shot is faster. The ranks share
one collective and are not independent trials; no rank durations are summed.
The two algorithms each have only two observations per shape and rank.
Matching a core does not control measurement time/order or peer stragglers.

BF16 C1 event-p50 gains were 0.601–0.840 µs across all eight rank/core
pairs (median about 2.85%). Every pair lost for the other seven payloads.
Host eager and synchronized captured-batch measurements have much larger
variation. For example, BF16 C1 captured-p50 same-core gains range from
1.234 to 158.130 µs, while BF16 C4 has four positive and four negative
captured-p50 pairs. Per-call p99 also has millisecond-scale tails. The archive
preserves all five methods separately, every timing row, all original
8/16/32/64 KiB controls and per-rank/core comparisons. Those fields support
method-specific descriptions; their different values are not assigned a cause.

The eight reports contain 640 typed records, including 256 timing rows and
272 affinity attestations. Each rank passed 260 baseline/candidate output
comparisons in the normal phase and another 260 with the delayed peer,
2,080 comparisons across the fleet. Every native `bad_bytes` count is zero.
The source includes variable payloads/aliases, repeated seven/eight-call
graphs, NaN payloads, Inf, signed zero and subnormal cases. Full output arrays
are not saved, so this archive checks reported byte-count consistency against
the frozen source rather than independently rerunning those comparisons.

All eight environment records report both actual parsed traffic classes as
106 and both resolved `env()` library paths matching b61p. The library ELF
pin is `1766e76e9ceed8d7a2df97d8c1f8b5edd4d738b05951fe9d860dab25e8d49b30`.
The source-bound parent checked that library before launch. This attests
configuration and loaded-path identity; no TC0 comparison or switch/on-wire
classification was measured. Proxy TIDs/births and masks are recorded. Both
cores' SMT sets were reserved within each benchmark process; serving threads
and other processes were not moved or assumed absent.

The independent saved-data receipt binds 607 component files, nine supervisor
files, the 10-file frozen fixture and its manifest, 84 parent child ledgers,
one outer child ledger and 16 remote child ledgers. All paired cleanup
certificates report zero remaining owned descendants. The parent's actual
exclusive lease is attested through cleanup and recorded closed afterward;
the outer reports no lease of its own. All four production PID/birth/boot and
runtime-drop-in snapshots are identical before/after/after-chat. The final
untrimmed response is exactly `42` with `finish_reason=stop`, and all seven
integer load counters are zero. No production service configuration changed.

Saved artifact bindings:

- Component: `artifacts/glm53-campaign/runs/codex-msar-native-b61p-v1`.
- Supervisor: `artifacts/glm53-campaign/runs/codex-msar-native-b61p-v1-supervisor`.
- Frozen manifest: `82885346dea4d3a6e35976abce668a3ae01ed3d951568f0b24a4cfa1d0de0d98`.
- Parent result: `96d1186c5af2ab40c262bbf50dbe40aaeb442a2ff9770e840b8ff003a8789bb5`.
- Outer result: `f468a38c1fedc063d8153ff1de01a3876e83288df93f79cef6b0390f5d48ec23`.
- Independent archive: `b36fb4f6c7e297bc5ab1fd03e8cb8af9e640ad72967b0c4e879ca9b6fae4a3b7`.

`lib/bench/glm53-msar-native-b61p-saved-v1.py` reproduces the archive using
saved files only. Its two CPU checks verify same-core/opposite-sample pairing
and refusal of duplicate, incomplete or wrong-order inputs. The completed
native component does not qualify model equivalence or quality, retained-PM4
model replay, host-wide CPU exclusivity, physical DRAM traffic or roofline.
