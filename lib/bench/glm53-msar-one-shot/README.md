This is an experimental MSAR component. Production packaging and dispatch stay
unchanged. `baseline.hip.cpp` is the exact installed ixij source, SHA256
`fbfc86e322dd0c2a09b3ae7ed56ddea7af93b6ff2fb815ec9869788fe288fb09`.
`one-shot.hip.cpp` preserves its public C ABI, fixed rank FP32 accumulation,
BF16 conversion, and separate poster/waiter waves.

Each instance requires one ordered stream and identical collective order on all
four ranks. The candidate stages the complete local input before output writes,
including for `in == out`, into one of two fixed-size input slots. It sends the
full input to every peer's corresponding scratch slot. A device counter advances
once per executed collective; graph capture does not choose slot parity.

A fast rank can send call i+1 while another rank still consumes i. It cannot send
i+2 until that rank sends i+1, after finishing i. This makes two slots sufficient
under the ordered-stream assumption. Multiple concurrent streams are unsupported,
as in the baseline. Baseline and candidate use separate instances, connections,
semaphores and bootstrap ports; do not alternate algorithms on one instance.

The candidate keeps the unused baseline all-gather registration to minimize the
setup delta. Input staging takes 2Bmax and scratch takes 8Bmax for TP4, plus the
retained Bmax all-gather buffer and one 64-bit device counter. Wire payload rises
from 1.5B to 3B per rank and each rank reduces the full output rather than one
quarter. One proxy signaling/wait phase disappears. Benefit is unmeasured.

Compile locally without executing GPU code:

```sh
python3 -B lib/bench/glm53-msar-one-shot/build-local.py --out /absolute/fresh/output
```

Future root-owned execution requires the campaign EX lease, four owned rank
processes, bounded cleanup and production health/restoration. On each rank use
the same two distinct bootstrap addresses and a rank number 0 through 3:

```sh
OUT/paired-native OUT/baseline.so OUT/one-shot.so RANK BASE_IF:IP:PORT CAND_IF:IP:PORT 1000
```

The bench reuses `MSAR_TEST` setup, eager/event timings and a 100-call captured
graph. Native checks compare every output byte against the baseline with changing
rank/call input bits, variable sizes, in-place/separate outputs, special BF16/FP32
values, 7-call graphs replayed three times and 8-call graphs replayed four times.
It saves every call, including every replay. Timing follows correctness and covers
8/16/32/64 KiB for both dtypes. Each algorithm uses its own four-rank handle set;
their calls run sequentially. Timing excludes input generation and result saving.

Run a separate correctness-only pass on fresh instances/ports using
`one-shot-delay.so` and append `--check-only`. This test build delays rank 3 after
posting an input and before consuming scratch every third call. The normal
candidate has no delay/barrier from that test macro. This creates the overwrite
window that constant input tests can hide. Native bits and timing remain pending
until root runs these binaries; CPU compilation establishes neither.
