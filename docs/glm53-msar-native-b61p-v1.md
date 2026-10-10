The prospective control in `lib/bench/glm53-msar-native-b61p-v1` compares the
original two-shot and one-shot MSAR kernels against the same patched b61p
library. It is unsealed and its default parent/supervisor entrypoints only
check local source and compiled-file pins. `--run` refuses without an explicit
root-reviewed fresh manifest. No native output has been executed or staged.

The offline build is
`artifacts/glm53-campaign/codex/msar-native-b61p-offline-build-v2`.
Its compile receipt SHA256 is
`6c71c981eace5df36654d4f399c3f98bccda28b11df2276fabba05e3f8fa28b2`.
Three host syntax checks and the complete four-output gfx1151 compile passed.
The receipt pins all 35 installed headers, the library/derivation/patches,
five upstream producer files, the compiler, source inputs and output ELF
dynamic tables. The previous `...offline-build-v1` receipt is unchanged.

Both collective source files reproduce the frozen TCP-v3 sources exactly
after removing only the added environment-observer includes and two C ABI
getters. Their kernels, reductions, staging, launch grids and delayed-peer
behavior are unchanged. The getters read actual `mscclpp::env()->ibTrafficClass`
and resolve `env()` through `dladdr`. The paired executable sets
`MSCCLPP_IB_TC=106` before HIP initialization or either `dlopen`, requires both
parsed values to be 106, and checks the resolved library's realpath against
b61p. The parent independently hashes that library before execution. This is
configuration and loaded-path evidence; TC0 versus TC106, switch behavior and
on-wire classification remain unassessed. No service or NIC setting changes.

The paired producer retains variable payloads, aliases, seven/eight-call
captured graphs, odd/even repeated replay, cancellation, Inf, signed zeros,
subnormals and NaN payload bytes. Added cases cover hidden size 6144 at rows
1/2/3/4 in BF16 and FP32, each with separate and aliased output. These are
12,288/24,576/36,864/49,152 bytes for BF16 and
24,576/49,152/73,728/98,304 bytes for FP32. Capacity is 131,072 bytes. Each
normal and delayed rank must compare 260 baseline/candidate outputs byte for
byte (12 native result rows); no tolerance-based gate is used.

The normal phase measures eight sizes per dtype: the four original
8/16/32/64 KiB sizes plus all four hidden shapes. Each size uses ABBA ordering;
the second BA swaps the two proxy-core assignments. Its 64 timing rows retain
the original warm-up, 1,000-call eager/event methods and 100-call captured
graph batches. These are complete collective intervals, not GPU-only kernel
or wire times. The delayed peer phase runs correctness only. Each rank has a
300-second native bound, each concurrent phase has 350 seconds, and the
supervised parent has 3,000 seconds. Failure still attempts every rank's close
and evidence fetch, then independent remote cleanup and production checks.

`msar_proxy_tid` supplies the actual two proxy TIDs. The control chooses two
different physical `(package,core)` identities from its initial allowed CPU
mask, reserves both full SMT sibling sets, moves only its own nonproxy
threads off those cores, then pins the two proxies to one logical CPU each.
It records numerical TIDs, births, topology and verified masks at setup,
before every timing and at completion. Assignment swaps happen outside the
timed calls. The parser requires stable identities/masks and the exact ABBA
sequence. The normal output has 144 typed records and the delayed output 16,
below the reused guardian's 160-row cap.

This follows the intent of the installed ixij model's `_place_proxy` auto
policy while making two distinct proxy instances explicit. It does not
establish model equivalence, host-wide CPU exclusivity or serving-process
placement. The model's original auto policy chooses one highest allowed
logical CPU's physical core and tolerates some other-thread placement errors;
this component refuses errors and reserves two cores.

Explicit input/output/record/sequence and both instances' staging allocations
sum to 10 MiB plus 8 bytes per rank, excluding driver, graphs, FIFO/channel
metadata and events. Two simultaneously held comparison copies add at most
16 MiB of host memory. This is a small source-derived allocation budget, not
a measured physical-memory peak. No production weight allocation is added.

Run the source controls locally with:

```sh
/nix/store/d64q19q1xjdwfhqx6czvrjgrhq0n3lcc-python3-3.14.7/bin/python3 -B lib/bench/test-glm53-msar-native-b61p-v1.py
```

Four groups cover actual normal/delayed schema and negative controls, actual
all-rank failure collection, unchanged kernel/guardian source boundaries,
and the actual default/refused-unsealed CLI contracts. Numerical correctness,
performance, full-model quality and physical roofline remain unassessed.
